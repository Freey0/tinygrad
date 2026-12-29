"""How far the sums of a kernel go, from the constants that it reads, and the code for sums that are known to stay small"""
import itertools, random, unittest
from dataclasses import replace
import numpy as np
from tinygrad import Context, Device, Tensor, dtypes
from tinygrad.codegen import to_program
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, UOp
from extra.esp32s3.sum_ranges import sum_range, with_sum_ranges

class TestRanges(unittest.TestCase):
  def _case(self, seed:int) -> tuple[UOp, np.ndarray, np.ndarray, tuple[int, int]]:
    """a sum of k products for each of n outputs, the weights as they are stored, the factors that the kernel makes of them, the limits of the data"""
    rnd, rng = random.Random(seed), np.random.default_rng(seed)
    n, k, form = rnd.choice([2, 4]), rnd.choice([1, 3, 4]), seed % 6
    w = rng.integers(-128, 128, (n, k), dtype=np.int8)
    if rnd.random() < 0.3: w = np.minimum(w, 0)
    lo, hi = sorted((rnd.randint(-128, 127), rnd.randint(-128, 127)))
    o, i = UOp.range(n, 0), UOp.range(k, 1)
    at, stored, want = o*k + i, w, w.astype(np.int64)
    if form == 1: at, stored = (o//2)*2*k + i*2 + o%2, w.reshape(n//2, 2, k).transpose(0, 2, 1)
    val = UOp.param(0, dtypes.int8, (n*k,)).index(at).cast(dtypes.int32)
    if form == 2: val, want = val.maximum(-5), np.maximum(want, -5)
    if form == 3: val, want = (i < 2).where(val, val.const_like(0)), np.where(np.arange(k) < 2, want, 0)
    if form == 4: val, want = val >> 2, want >> 2
    if form == 5: val, want = val*3 - 7, want*3 - 7
    x = UOp.param(1, dtypes.int8, (k,), vmin_vmax=(lo, hi)).index(i).cast(dtypes.int32)
    return (val * x).reduce(i, arg=Ops.ADD), stored.reshape(-1), want, (lo, hi)

  def test_against_every_value(self):
    for seed in range(240):
      with self.subTest(seed=seed):
        red, stored, want, limits = self._case(seed)
        k = want.shape[1]
        sums = [sum(int(a)*x for a, x, p in zip(row, xs, part) if p) for row in want
                for part in itertools.product((0, 1), repeat=k) for xs in itertools.product(limits, repeat=k)]
        size = max(sum(abs(int(a)*x) for a, x in zip(row, xs)) for row in want for xs in itertools.product(limits, repeat=k))
        self.assertEqual(sum_range(red, lambda p: stored if p.arg.slot == 0 else None), (min(sums), max(sums), size))

  def test_nothing_is_known(self):
    red, *_ = self._case(0)
    self.assertIsNone(sum_range(red, lambda p: None))
    body = red.sink()
    self.assertIs(with_sum_ranges(body, lambda p: None), body)

def _kernel(w:np.ndarray, skip:bool=False, least:int=-128):
  """8 rows, 16 sums of k products each: (x @ w + 64) >> 7 as int8, plus another value if skip. least: x is known to be no less"""
  k = len(w)
  def f(o:UOp, x:UOp, weights:UOp, *y:UOp) -> UOp:
    x = x.replace(arg=replace(x.arg, vmin_vmax=(least, 127)))
    n, j, i, u = UOp.range(8, 0), UOp.range(16, 1, AxisType.UPCAST), UOp.range(k//16, 2), UOp.range(16, 3, AxisType.UPCAST)
    at = i*16 + u
    s = (x.index(n*k + at).cast(dtypes.int32) * weights.index(at*16 + j).cast(dtypes.int32)).reduce(i, u, arg=Ops.ADD)
    val = ((s + 64) >> 7).maximum(-128).minimum(127)
    if skip: val = (val + ((y[0].index(n*16 + j).cast(dtypes.int32) * 3 + 1) >> 1).maximum(-128).minimum(127)).maximum(-128).minimum(127)
    body = o.index(n*16 + j).store(val.cast(dtypes.int8)).end(n, j).sink(arg=KernelInfo(name="known_sums", opts_to_apply=()))
    return with_sum_ranges(body, lambda p: w.reshape(-1) if p.arg.slot == weights.arg.slot else None)
  return f

class TestKnownSums(unittest.TestCase):
  def _code(self, w:np.ndarray, skip:bool=False) -> str:
    with Context(DEV="NULL:ESP32S3:xtensa-lx7-pie,1c"):
      inputs = [Tensor.empty(n, dtype=dtypes.int8) for n in (8*len(w), w.size, *([8*16] if skip else []))]
      out = Tensor.empty(8*16, dtype=dtypes.int8).custom_kernel(*inputs, fxn=_kernel(w, skip))[0]
      return next(u.arg for u in to_program(out.schedule_linear().src[0].body, Device["NULL"].renderer).src if u.op is Ops.SOURCE)

  def test_one_read(self):
    # 20 bits hold 32 products of any int8. With small weights they hold more, and with large ones the sum is cut
    small, large = np.full((256, 16), 15, dtype=np.int8), np.full((256, 16), 100, dtype=np.int8)
    self.assertNotIn("__pie_qread_20((", self._code(small))
    self.assertIn("ee.srcmb.s8.qacc", self._code(small))
    self.assertIn("__pie_qread_20((", self._code(large))

  def test_an_accumulator_is_saved_once(self):
    """it is written with every product, but only what a later instruction reads has to go to the stack"""
    src = self._code(np.full((256, 16), 15, dtype=np.int8), skip=True)
    self.assertEqual(src.count("ee.srcmb.s8.qacc"), 2)
    self.assertLessEqual(src.count("ee.st.qacc_l.l.128.ip"), 2)  # before the loop, and at the end of its body

  @unittest.skipUnless("ESP32S3" in Device.DEFAULT, "runs the code")
  def test_values(self):
    rng = np.random.default_rng(5)
    up = np.where(np.arange(256)[:, None] < 128, 15, -15).repeat(16, 1).astype(np.int8)  # far up, and back
    # With positive data the first half adds up to more than 20 bits hold, and the other half takes all of it back. Neither half is too far for a
    # sum of which nothing comes back, but if the accumulator is full what comes back is too much
    x = np.full((8, 256), 127, dtype=np.int8)
    x[4:, 128:] = 0
    for w in (up*2+up//2, -(up*2+up//2)):
      with self.subTest("positive data"):
        got = Tensor.empty(8*16, dtype=dtypes.int8).custom_kernel(*[Tensor(a.reshape(-1)).realize() for a in (x, w)], fxn=_kernel(w, least=0))[0]
        np.testing.assert_array_equal(got.numpy().reshape(8, 16), np.clip((x.astype(int) @ w.astype(int) + 64) >> 7, -128, 127))
    for name, w in {"up": np.full((256, 16), 15, np.int8), "back": up, "any": rng.integers(-31, 32, (256, 16), dtype=np.int8)}.items():
      for skip in (False, True):
        with self.subTest(name, skip=skip):
          x, y = rng.choice(np.array([-128, 127], dtype=np.int8), (8, 256)), rng.integers(-128, 128, (8, 16), dtype=np.int8)
          x[:4] = np.array([127, -128, 127, -128], dtype=np.int8)[:, None]
          want = np.clip((x.astype(int) @ w.astype(int) + 64) >> 7, -128, 127)
          if skip: want = np.clip(want + np.clip((y.astype(int)*3 + 1) >> 1, -128, 127), -128, 127)
          inputs = [Tensor(a.reshape(-1)).realize() for a in ((x, w, y) if skip else (x, w))]
          got = Tensor.empty(8*16, dtype=dtypes.int8).custom_kernel(*inputs, fxn=_kernel(w, skip))[0]
          np.testing.assert_array_equal(got.numpy().reshape(8, 16), want)

if __name__ == "__main__": unittest.main()

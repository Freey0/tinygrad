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

def _sum_of_clamped(o:UOp, x:UOp, weights:UOp) -> UOp:
  """16 sums over 8 rows, each term is a sum of 32 products itself, clamped to int8 and not below 0"""
  n, j, i, u = UOp.range(8, 1), UOp.range(16, 0, AxisType.UPCAST), UOp.range(2, 2), UOp.range(16, 3, AxisType.UPCAST)
  at = i*16 + u
  s = (x.index(n*32 + at).cast(dtypes.int32) * weights.index(at*16 + j).cast(dtypes.int32)).reduce(i, u, arg=Ops.ADD)
  one = ((s + 64) >> 7).maximum(-128).minimum(127).cast(dtypes.int8).maximum(0)
  return o.index(j).store(one.cast(dtypes.int32).reduce(n, arg=Ops.ADD)).end(j).sink(arg=KernelInfo(name="sum_of_clamped", opts_to_apply=()))

def _kernel(w:np.ndarray, skip:bool=False, least:int=-128, shift:int=7, bias:np.ndarray|None=None, known:bool=True):
  """8 rows, 16 sums of k products each: (x @ w + 64) >> 7 as int8, plus another value if skip. least: x is known to be no less. known: the
  weights are constants"""
  k = len(w)
  def f(o:UOp, x:UOp, weights:UOp, *y:UOp) -> UOp:
    x = x.replace(arg=replace(x.arg, vmin_vmax=(least, 127)))
    n, j, i, u = UOp.range(8, 0), UOp.range(16, 1, AxisType.UPCAST), UOp.range(k//16, 2), UOp.range(16, 3, AxisType.UPCAST)
    at = i*16 + u
    s = (x.index(n*k + at).cast(dtypes.int32) * weights.index(at*16 + j).cast(dtypes.int32)).reduce(i, u, arg=Ops.ADD)
    if bias is not None: s = s + y[0].replace(arg=replace(y[0].arg, vmin_vmax=(int(bias.min()), int(bias.max())))).index(j)
    val = ((s + (1 << shift >> 1)) >> shift).maximum(-128).minimum(127)
    if skip: val = (val + ((y[0].index(n*16 + j).cast(dtypes.int32) * 3 + 1) >> 1).maximum(-128).minimum(127)).maximum(-128).minimum(127)
    body = o.index(n*16 + j).store(val.cast(dtypes.int8)).end(n, j).sink(arg=KernelInfo(name="known_sums", opts_to_apply=()))
    return with_sum_ranges(body, lambda p: w.reshape(-1) if known and p.arg.slot == weights.arg.slot else None)
  return f

class TestKnownSums(unittest.TestCase):
  def _code(self, w:np.ndarray, skip:bool=False, **options) -> str:
    with Context(DEV="NULL:ESP32S3:xtensa-lx7-pie,1c"):
      inputs = [Tensor.empty(n, dtype=dtypes.int8) for n in (8*len(w), w.size, *([8*16] if skip else []))]
      out = Tensor.empty(8*16, dtype=dtypes.int8).custom_kernel(*inputs, fxn=_kernel(w, skip, **options))[0]
      return next(u.arg for u in to_program(out.schedule_linear().src[0].body, Device["NULL"].renderer).src if u.op is Ops.SOURCE)

  def test_one_read(self):
    # 20 bits hold 32 products of any int8. With small weights they hold more
    small = self._code(np.full((256, 16), 15, dtype=np.int8))
    self.assertNotIn("__pie_qread_20((", small)
    self.assertEqual(small.count("ee.srcmb.s8.qacc"), 1)

  def test_large_sums_stay_in_vectors(self):
    # a sum that is too large for 20 bits is cut, and what it has above the rest goes to a vector of int8, not through int32
    for most in (60, 100):
      for known in (True, False):
        with self.subTest(most=most, known=known):
          src = self._code(np.full((256, 16), most, dtype=np.int8), shift=9, known=known)
          self.assertNotIn("__pie_qread_20((", src)
          self.assertIn("ee.vadds.s8", src)
    # what is known about the weights says how often: 256*60*128 is 4.3 times what the accumulator holds without a rest
    self.assertIn("< 8;", self._code(np.full((256, 16), 60, dtype=np.int8), shift=9))
    self.assertIn("< 16;", self._code(np.full((256, 16), 60, dtype=np.int8), shift=9, known=False))

  def test_a_clamped_sum_is_a_factor(self):
    with Context(DEV="NULL:ESP32S3:xtensa-lx7-pie,1c"):
      out = Tensor.empty(16, dtype=dtypes.int32).custom_kernel(*[Tensor.empty(n, dtype=dtypes.int8) for n in (8*32, 32*16)], fxn=_sum_of_clamped)[0]
      src = next(u.arg for u in to_program(out.schedule_linear().src[0].body, Device["NULL"].renderer).src if u.op is Ops.SOURCE)
    self.assertEqual(src.count("ee.srcmb.s8.qacc"), 1)
    self.assertEqual(src.count("__pie_qread_20(("), 1)  # only the 16 sums that are stored as int32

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

  @unittest.skipUnless("ESP32S3" in Device.DEFAULT, "runs the code")
  def test_values_of_a_clamped_factor(self):
    rng = np.random.default_rng(3)
    for most in (20, 127):
      with self.subTest(most=most):
        x, w = rng.integers(-128, 128, (8, 32), dtype=np.int8), rng.integers(-most, most+1, (32, 16), dtype=np.int8)
        want = np.clip((x.astype(int) @ w.astype(int) + 64) >> 7, 0, 127).sum(0)
        got = Tensor.empty(16, dtype=dtypes.int32).custom_kernel(*[Tensor(a.reshape(-1)).realize() for a in (x, w)], fxn=_sum_of_clamped)[0]
        np.testing.assert_array_equal(got.numpy(), want)

  @unittest.skipUnless("ESP32S3" in Device.DEFAULT, "runs the code")
  def test_values_of_large_sums(self):
    for seed in range(24):
      rng = np.random.default_rng(seed)
      k, most, shift = int(rng.choice([64, 160, 256, 640])), int(rng.choice([40, 80, 127])), int(rng.integers(5, 13))
      w = rng.integers(-most, most+1, (k, 16)).astype(np.int8)
      if seed % 4 == 1: w[:] = rng.choice([-most, most], (1, 16))
      if seed % 4 == 2: w = np.where(np.arange(k)[:, None] < k//2, abs(w), -abs(w)).astype(np.int8)  # far up, and back
      bias = rng.integers(-60000, 60001, 16).astype(np.int32) if seed % 3 else None
      x = rng.integers(-128, 128, (8, k)).astype(np.int8)
      x[0], x[1], x[2], x[3] = np.where(w[:, 3] > 0, 127, -128), np.where(w[:, 5] > 0, -128, 127), 127, -128
      want = np.clip((x.astype(int) @ w.astype(int) + (0 if bias is None else bias) + (1 << shift >> 1)) >> shift, -128, 127)
      inputs = [Tensor(a.reshape(-1)).realize() for a in ((x, w) if bias is None else (x, w, bias))]
      for known in (True, False):
        with self.subTest(seed=seed, k=k, most=most, shift=shift, bias=bias is not None, known=known):
          got = Tensor.empty(8*16, dtype=dtypes.int8).custom_kernel(*inputs, fxn=_kernel(w, shift=shift, bias=bias, known=known))[0]
          np.testing.assert_array_equal(got.numpy().reshape(8, 16), want)

if __name__ == "__main__": unittest.main()

"""Tests of the export to C for the ESP32-S3: with DEV=ESP32S3 or MOCK+ESP32S3 (QEMU) every model also runs, on the shared device. Without a device
the C only compiles, for which it needs xtensa-esp32s3-elf-gcc"""
import contextlib, importlib.util, io, os, pathlib, re, subprocess, sys, tempfile, unittest
from typing import Callable
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Device, Tensor, TinyJit, Variable, dtypes
from tinygrad.engine.jit import JitError
from tinygrad.helpers import DEV, Target, getenv, unwrap
from tinygrad.renderer.esp32s3 import ESP32S3Renderer
from tinygrad.runtime.ops_esp32s3 import ESP32S3Device, _xtensa_gcc
from tinygrad.runtime.ops_null import NullDevice
from tinygrad.uop.ops import KernelInfo, UOp
from extra.esp32s3 import export_esp32s3 as ex
from extra.esp32s3.espdl_bench.audit import PROFILES, audit
from extra.esp32s3.export_esp32s3 import esp32s3_program, export_esp32s3, export_esp32s3_component
from extra.esp32s3.row_schedule import in_chains
from test.device.esp32s3.test_esp32s3 import another_device, lookup

needs_gcc = unittest.skipIf(_xtensa_gcc() is None, "requires xtensa-esp32s3-elf-gcc")
RUNS = Device.DEFAULT == "ESP32S3"

# *** models: NHWC inputs and outputs, as in the firmware, and convs with nn.Conv2d's OIHW filters ***

def nchw(x:Tensor) -> Tensor: return x.permute(0, 3, 1, 2)
def nhwc(x:Tensor) -> Tensor: return x.permute(0, 2, 3, 1)
def stored(y:Tensor) -> Tensor: return nchw(nhwc(y).contiguous())  # how a conv reads what is stored
def req(y:Tensor, shift:int, dt=dtypes.int8) -> Tensor: return ((y + (1 << shift-1)) >> shift).clip(dt.min, dt.max).cast(dt)

class ExportTest(unittest.TestCase):
  """the models are made on the CPU, and run on the device of DEV"""
  def setUp(self):
    self.dev, self.rng = DEV.value, np.random.default_rng(123)
    self.cores = 1 if Device.DEFAULT == "ESP32S3" and DEV.arch.endswith(",1c") else 2
    self.enterContext(Context(DEV=[Target("CPU"), *DEV.value], PARALLEL=0))

  def ints(self, *shape:int, lo=-32, hi=32, dt=np.int8) -> np.ndarray: return self.rng.integers(lo, hi, shape, dtype=dt)
  def w(self, *shape:int, **kwargs) -> Tensor: return Tensor(self.ints(*shape, **kwargs)).realize()
  def image(self, *shape:int) -> np.ndarray: return self.ints(1, *shape, lo=-128, hi=128)

  def check(self, model:Callable, *xs:np.ndarray, again:Callable|None=None, weights=("flash",), scalar=0, **kwargs) -> tuple[str, str, dict]:
    """The C calculates what the model does for each of xs, or two times for one: a loop can go back then. again: the model with its first state.
    scalar: how many kernels with a sum or a maximum have no vector multiply-add, at most"""
    def outputs(x:np.ndarray) -> list[np.ndarray]:
      ret = model(Tensor(x).realize())
      return [t.numpy().copy() for t in (ret if isinstance(ret, tuple) else (ret,))]
    want = [outputs(x) for x in xs]
    header, src, stats = ret = export_esp32s3(again or model, Tensor(xs[0]), **{"cores": self.cores, **kwargs})
    if _xtensa_gcc() is None: return ret
    with Context(DEV=self.dev): compiler = Device["ESP32S3"].compiler if RUNS else None
    for w in weights:
      prg = esp32s3_program(header, src, stats["signature"], weights=w, compiler=compiler)
      self.assertLessEqual((a:=audit(prg, stats, PROFILES["standalone"])).sums - a.pie, scalar, [k["name"] for k in stats["kernels"]])
      if not RUNS: continue
      with Context(DEV=self.dev):
        f = (dev:=Device["ESP32S3"]).runtime(prg)
        for x, refs in [(Tensor(x).realize(), refs) for x, refs in zip(xs, want)]*(2 if len(xs) == 1 else 1):
          outs = [Tensor(np.full(y.size, 77, y.dtype)).realize() for y in refs]
          f(*[t.uop.base.buffer._buf for t in (x, *outs)])
          for out, ref in zip(outs, refs): np.testing.assert_allclose(out.numpy(), ref.flatten(), *(1e-4, 1e-4) if ref.dtype.kind == "f" else (0, 0))
        dev.unload(f)
    return ret

class TestModels(ExportTest):
  """the numbers"""
  def assertLanes(self, src:str, yes=True, int16=False):  # vector multiply-add; yes=False checks no qacc lane narrowing
    if yes: self.assertRegex(src, r"ee\.vs?mulas\.s16" if int16 else r"ee\.vs?mulas\.s8")
    else: self.assertNotIn("ee.srcmb.s16.qacc" if int16 else "ee.srcmb.s8.qacc", src)

  def test_layers_of_the_same_shape(self):
    """they are one function, also if the export knows other limits for the weights of each: gcc would find two, and keep the name of one"""
    layers = [(self.w(32, 32, lo=-n, hi=n), self.w(32, lo=-n, hi=n)) for n in (100, 60, 40)]
    def model(x:Tensor) -> Tensor:
      for w, b in layers: x = req(x.matmul(w, dtype=dtypes.int32) + b.int(), 7)
      return x
    stats = self.check(model, self.ints(4, 32, lo=-128, hi=128))[2]
    self.assertEqual(len({k["name"] for k in stats["kernels"]}), 1)
    # the second one stores a part of a larger output
    ws = [self.w(16, 16, lo=-127, hi=127) for _ in range(2)]
    def joined(x:Tensor) -> tuple[Tensor, Tensor]:
      y, z = [req(x.matmul(w, dtype=dtypes.int32), 7) for w in ws]
      return y.contiguous(), z.cat(x + 1).contiguous()
    stats = self.check(joined, self.ints(8, 16, lo=-128, hi=128), scalar=1)[2]
    self.assertEqual(len({k["name"] for k in stats["kernels"] if k["name"].startswith("r_")}), 1)

  def test_floats(self):
    """with the values between the layers in both kinds of memory"""
    ws = [Tensor(self.rng.standard_normal(s).astype(np.float32) * 0.25).realize() for s in ((16, 16), (16,), (16, 16), (16,), (16, 16))]
    def mlp(x:Tensor) -> Tensor: return ((x @ ws[0] + ws[1]).relu() @ ws[2] + ws[3]).relu() @ ws[4]
    x = self.rng.standard_normal((2, 16)).astype(np.float32)
    stats = [self.check(mlp, x, sram_budget=n, scalar=3)[2] for n in (196608, 128, 0)]
    sram, psram = [[s[f"{m}_arena_bytes"] for s in stats] for m in ("sram", "psram")]
    self.assertEqual((sram[1] <= 128, sram[2], psram[0]), (True, 0, 0))
    self.assertGreater(min(sram[0], psram[1], psram[2]), 0)

  def test_matmuls(self):
    a, b, c = self.w(32, 16), self.w(16, 16), self.w(16, 64)
    _, src, _ = self.check(lambda x: (x.matmul(a, dtype=dtypes.int32) // 64).clip(-128, 127).cast(dtypes.int8).matmul(b, dtype=dtypes.int32),
                           self.ints(4, 32, lo=-64, hi=64), weights=("flash", "psram"))
    self.assertRegex(src, r"ee\.vs?mulas\.s8")
    self.check(lambda x: x.matmul(c.T, dtype=dtypes.int32), self.ints(64, 64, lo=-64, hi=64))  # for two cores
    # the vector code needs aligned buffers: this part is copied
    self.check(lambda x: x[1:33].contiguous().matmul(a, dtype=dtypes.int32), self.ints(48, lo=-64, hi=64))

  def test_convs(self):
    a, b = self.w(16, 16, 2, 2), self.w(16, 1, 3, 3)
    self.check(lambda x: nhwc(stored(req(nchw(x.int()).conv2d(a, padding=1), 9)).int().conv2d(b, groups=16, padding=1)), self.image(6, 5, 16),
               scalar=1)  # int32 sums of single channels

  def test_convs_with_a_prelu(self):
    # the PReLU uses the clamped sum twice
    a, b, slope, bias = self.w(32, 16, 1, 1), self.w(32, 1, 3, 3), self.w(1, 32, 1, 1), self.w(32, lo=-500, hi=500, dt=np.int32)
    def f(x:Tensor) -> Tensor:
      z = ((stored(req(nchw(x.int()).conv2d(a, bias), 5)).int().conv2d(b, bias, groups=32, padding=1) + 32) >> 6).clip(-128, 127)
      return nhwc((z < 0).where(((z * slope.int() + 8) >> 4).clip(-128, 127), z).cast(dtypes.int8))
    self.assertLanes(self.check(f, self.image(6, 5, 16), weights=("flash", "psram"))[1])

  def test_weights_that_are_all_zero(self):
    # the program does not read what they are multiplied with
    a, zeros, bias = self.w(16, 16, 1, 1), Tensor(np.zeros((16, 16, 1, 1), np.int8)).realize(), self.w(16, lo=-500, hi=500, dt=np.int32)
    self.check(lambda x: nhwc(req(stored(req(nchw(x.int()).conv2d(a), 5)).int().conv2d(zeros, bias), 3)), self.image(4, 5, 16), scalar=1)

  def test_sums_that_do_not_fit_in_a_lane(self):
    """a lane has 20 bits. What can leave them is done in pieces, or as exact sums if the pieces do not help"""
    def conv(w:Tensor, shift:int, *args, **kwargs) -> Callable: return lambda x: nhwc(req(nchw(x.int()).conv2d(w, *args, **kwargs), shift))
    # the second one would wrap around, which the lanes do not
    self.assertLanes(self.check(conv(self.w(16, 128, 1, 1, lo=64, hi=128), 7), np.full((1, 2, 2, 128), 127, dtype=np.int8))[1])
    self.assertLanes(self.check(conv(self.w(32, 64, 3, 3, lo=-128, hi=128), 10, self.w(32, lo=-2**18, hi=2**18, dt=np.int32), padding=1),
                                self.image(5, 6, 64))[1])
    # biases that a lane cannot hold, and sums that bring them back into the range of int8
    sign, row = self.rng.choice([-1, 1], (32, 1)), self.rng.choice([-60, 60], 128)
    w, bias = [Tensor(v).realize() for v in ((sign*row).astype(np.int8).reshape(32, 128, 1, 1), (sign[:, 0]*-890000).astype(np.int32))]
    self.assertLanes(self.check(conv(w, 10, bias), (np.sign(row) * self.rng.integers(105, 128, (1, 4, 4, 128))).astype(np.int8))[1], False)
    # without a clamp the output wraps around too
    w = self.w(32, 16, 1, 1)
    self.assertLanes(self.check(lambda x: nhwc((nchw(x.int()).conv2d(w) >> 3).cast(dtypes.int8)), self.image(6, 5, 16))[1], False)

  def test_sums_that_come_back(self):
    # they reach the limit of a lane, but never as far as the values of int8 let them: no pieces, these are the only ones that store a lane
    w = self.rng.choice([-60, 60], (32, 128)).astype(np.int8)
    x = np.where(np.arange(128) < np.linspace(40, 128, 8, dtype=int)[:, None, None], w, -w).clip(-1, 1).astype(np.int8) * 127
    self.assertGreater(np.abs(np.cumsum(x * w.astype(int), axis=-1)).max(), 900000)
    wt = Tensor(w.reshape(32, 128, 1, 1)).realize()
    _, src, _ = self.check(lambda x: nhwc(req(nchw(x.int()).conv2d(wt), 8)), x.reshape(1, 16, 16, 128).astype(np.int8))
    self.assertLanes(src)
    self.assertNotIn("ee.st.qacc", src)

  def test_operations_between_convs(self):
    """16 values at a time: concat, sum, max pool, table, and a cast that must not wrap"""
    w, bias, table = self.w(32, 16, 1, 1), self.w(32, lo=-500, hi=500, dt=np.int32), self.w(256, lo=-128, hi=128)
    def f(x:Tensor) -> Tensor:
      a, b = stored(req(nchw(x.int()).conv2d(w, bias), 5)).split(16, dim=1)
      pool = stored(b.max_pool2d((3, 3), 1, 1, 1))
      return nhwc(a.cat(lookup(table, (a.int() + pool).clip(-128, 127).cast(dtypes.int8).bitcast(dtypes.uint8)), pool, dim=1))
    self.assertLanes(self.check(f, self.image(6, 5, 16), scalar=1)[1])  # the max pool
    # the vectors are signed: uint8 values above 127 are not compared with them
    def u8(x:Tensor) -> Tensor:
      y = x.bitcast(dtypes.uint8)
      return nhwc(nchw(y).max_pool2d((3, 3), 1, 1, 1)).cat(y.maximum(200), (x < 0).where(y, 200).cast(dtypes.uint8), dim=3)
    self.check(u8, self.image(6, 5, 16), scalar=1)

  def test_fused_convs(self):
    """whose input or output is calculated in the same kernel: a scale per channel, one part of a concat, a quantized softmax in a matmul"""
    a, b, scale, bias = self.w(32, 16, 1, 1), self.w(16, 32, 1, 1), self.w(1, 32, 1, 1), self.w(32, lo=-500, hi=500, dt=np.int32)
    def f(x:Tensor) -> Tensor:
      y = stored(req(nchw(x.int()).conv2d(a, bias), 5))
      z = req(req(y.int() * scale.int(), 4).int().conv2d(b, bias[:16]), 7)
      u = nhwc(z.relu().cat(y, dim=1)).reshape(40, 48).contiguous()
      attn = (nhwc(y).reshape(40, 32).float() * 0.05).softmax(1).mul(127).round().clip(-128, 127).cast(dtypes.int8)
      return req(attn.int().T.matmul(u.int()), 6)
    self.assertLanes(self.check(f, self.image(8, 5, 16), scalar=2)[1])  # the maximum and the sum of the softmax, both of floats

  def test_odd_channels(self):
    """no multiple of 16: vectors at any address, the last one is written in part, and a concat is cut where its parts start"""
    ws = [self.w(*s) for s in ((24, 16, 1, 1), (24, 1, 3, 3), (19, 24, 3, 3), (9, 59, 1, 1))]
    bs = [self.w(w.shape[0], lo=-500, hi=500, dt=np.int32) for w in ws]
    def f(x:Tensor) -> Tensor:
      def conv(y:Tensor, i:int, **kwargs) -> Tensor: return stored(req(y.int().conv2d(ws[i], bs[i], **kwargs), 6))
      c = conv(b:=conv(conv(nchw(x), 0), 1, groups=24, padding=1), 2, padding=1)
      return nhwc(conv(nchw(x).cat(b, c, dim=1), 3))
    self.assertLanes(self.check(f, self.image(6, 5, 16), weights=("flash", "psram"), scalar=1)[1])  # the one that reads the concat

  def test_tables(self):
    # the table of an activation is done in the kernel of the conv before it, but not if another read needs the values in between
    a, b, table, bias = self.w(16, 1, 3, 3), self.w(32, 16, 1, 1), self.w(256, lo=-64, hi=64), self.w(32, lo=-500, hi=500, dt=np.int32)
    def look(y:Tensor) -> Tensor: return lookup(table, nhwc(y).bitcast(dtypes.uint8))
    def f(x:Tensor) -> Tensor:
      y = look(req(nchw(x.int()).conv2d(a, bias[:16], groups=16, padding=1), 6))
      z = req(nchw(y.int()).conv2d(b, bias), 5)
      return look(z) + nhwc(z).flip(1) // 2
    # the width is the number of channels: axes of the same size must not be mixed up
    _, src, _ = self.check(f, self.image(4, 16, 16))
    self.assertLanes(src)
    self.assertIn("ee.ldxq.32", src)  # 16 values of a table without a scalar register

  def test_data_times_data(self):
    """like Q times K, scaled by one value, and then times V: factors are stored for 16 lanes first, one is read by columns. On one core, only there
    does a loop start where the one before it stopped"""
    w, bias, scale = self.w(64, 16, 1, 1), self.w(64, lo=-500, hi=500, dt=np.int32), Tensor(np.array([45], dtype=np.int8)).realize()
    def f(x:Tensor) -> Tensor:
      y = nhwc(req(nchw(x.int()).conv2d(w, bias), 5)).reshape(n:=x.shape[1]*x.shape[2], 64).contiguous()
      k = y.permute(1, 0)
      a = req(y.int().matmul(k[:, :n//2].cat(k[:, n//2:], dim=1).int()), 7).int()
      # one value for all: of a constant it is known, the other one is loaded
      a = req(req(a * scale.int(), 6).int() * y[0, :1].int(), 6).contiguous()
      return req(a.permute(1, 0).int().matmul(y.int()), 7)
    self.assertLanes(self.check(f, self.image(16, 12, 16), cores=1)[1])

  def test_int16(self):
    """8 lanes of 40 bits, with int64 sums and int32 biases, a table between two convs, int8 weights and an int8 output, 20 channels"""
    i16 = dtypes.int16
    ws = [*[self.w(*s, lo=-2000, hi=2000, dt=np.int16) for s in ((20, 16, 1, 1), (20, 1, 3, 3))], self.w(16, 20, 3, 3, lo=-128, hi=128)]
    bs = [self.w(w.shape[0], lo=-10**8, hi=10**8, dt=np.int32) for w in ws]
    table = self.w(2049, lo=-32768, hi=32768, dt=np.int16)
    def f(x:Tensor) -> Tensor:
      def conv(x:Tensor, i:int, n:int, dt, **kwargs) -> Tensor:
        return nhwc(req(nchw(x.int()).conv2d(ws[i].int(), dtype=dtypes.int64, **kwargs) + bs[i].reshape(1, -1, 1, 1), n, dt)).contiguous()
      y = conv(conv(x, 0, 10, i16), 1, 13, i16, groups=20, padding=1)
      return conv(lookup(table, (y.int() + 32784) // 32), 2, 17, dtypes.int8, padding=1)
    self.assertLanes(self.check(f, self.image(6, 5, 16))[1], int16=True)

  def test_channels_first(self):
    """like in DOANet: a matmul whose output is not consecutive for its channels, a table and floats behind it in the same kernel, and the channels as
    two axes of the output"""
    a, b = [self.w(*s, lo=-3000, hi=3001, dt=np.int16) for s in ((40, 16), (32, 40))]
    offset, bias = Tensor(self.rng.normal(0, 9, (40, 1)).astype(np.float32)).realize(), self.w(40, 1, lo=-10**8, hi=10**8, dt=np.int32)
    table = self.w(2049, lo=-32768, hi=32768, dt=np.int16)
    def f(x:Tensor) -> Tensor:
      def shifted(y:Tensor) -> Tensor: return ((y + (1 << 9)) >> 10).clip(-32768, 32767)
      y = (x.int() * 77).cast(dtypes.int16).permute(1, 0).contiguous()  # 16 channels, 9 steps
      z = lookup(table, (shifted(a.int().matmul(y.int(), dtype=dtypes.int64) + bias) + 32784) // 32)
      z = ((z.float() * 0.1 + offset) + 0.5).floor().clip(-32768, 32767).cast(dtypes.int16).contiguous()
      return (shifted(b.int().matmul(z.int(), dtype=dtypes.int64)) + 1).reshape(8, 4, 9).permute(1, 0, 2).contiguous()  # not int16 anymore
    self.assertLanes(self.check(f, self.ints(9, 16, lo=-128, hi=128))[1], int16=True)

  def test_nothing_to_do(self):
    self.check(lambda x: x, np.arange(16, dtype=np.float32))
    header, src, stats = export_esp32s3(lambda x, y: x + 1.0, Tensor.zeros(16), Tensor.zeros(8))  # y is an input all the same
    self.assertEqual([name for name, *_ in stats["signature"]], ["input0", "input1", "output0"])
    if _xtensa_gcc() is not None: esp32s3_program(header, src, stats["signature"])

class TestSums(ExportTest):
  """what is only known here, where the values of the weights are: which sums fit in the lanes, and how the weights are stored"""
  def test_order_of_a_sum(self):
    """This sum goes down to -370000 and comes back to 30000. In the other order it would be at the limit of a lane, 524287, before it goes down:
    a loop that goes back every second time, because it reads less from the flash then, can not be one of its loops"""
    def spread(total:int, n:int) -> np.ndarray: return np.array([total // n + (i < total % n) for i in range(n)], np.int8).reshape(-1, 5)
    ws = np.zeros((32, 176, 5, 5), np.int8)
    ws[:, :, 0], ws[:, :, 4] = -spread(3937, 176*5), spread(3149, 176*5)
    w, b = Tensor(ws).realize(), Tensor(np.full((1, 32, 1, 1), 130000, np.int32)).realize()
    def f(x:Tensor) -> Tensor: return nhwc(req(stored(x.maximum(0)).conv2d(w, dtype=dtypes.int32, dilation=2) + b, 8))
    src = self.check(f, np.full((1, 176, 10, 10), 127, np.int8))[1]
    self.assertRegex(src, r"ee\.vs?mulas\.s8")
    self.assertNotIn("__esp32s3_qsplit", src)  # it is known that the sum fits

  def test_few_outputs(self):
    """the weights of a layer with less outputs than lanes are stored as they are, not as a vector for each input"""
    for n_in, n_out in ((1024, 4), (1024, 3), (4096, 1), (64, 2)):
      with self.subTest(n_in=n_in, n_out=n_out):
        w = self.w(n_in, n_out)
        stats = self.check(lambda x, w=w: req(x.matmul(w, dtype=dtypes.int32), 9), self.ints(4, n_in), scalar=1)[2]
        self.assertEqual(stats["flash_weight_bytes"], n_in*n_out)

class TestRows(ExportTest):
  """kernels that take turns to do a row each, with a few rows of the values between them: for values that do not fit in the cache"""
  def residual(self) -> Callable:
    """an inverted residual, a window with a stride, a concat, a table, and the residual that is used later"""
    ws = [self.w(*s) for s in ((16, 16, 3, 3), (48, 16, 1, 1), (48, 1, 3, 3), (16, 48, 1, 1), (32, 32, 3, 3))]
    table = self.w(256, lo=-64, hi=64)
    def f(x:Tensor) -> Tensor:
      s = stored(req(nchw(x.int()).conv2d(ws[0], padding=1), 7))
      a = stored(req(s.int().conv2d(ws[1]), 5))
      b = lookup(table, stored(req(a.int().conv2d(ws[2], groups=48, padding=1), 6)).bitcast(dtypes.uint8))
      c = stored(req(b.int().conv2d(ws[3]), 6))
      d = (c.int() + s).clip(-128, 127).cast(dtypes.int8)
      return nhwc(req(d.cat(c, dim=1).int().conv2d(ws[4], stride=2, padding=1), 7))
    return f

  def in_turns(self, cores:int, **kwargs):
    # the weights are read once for every row: they are copied to PSRAM, the flash is slower
    stats = self.check(self.residual(), self.image(80, 80, 16), cores=cores, **kwargs)[2]
    taking_turns = [k for k in stats["kernels"] if k["turn"] is not None]
    self.assertEqual({k["calls"] for k in taking_turns}, {80, 78, 2})  # the rows that do not touch the border have a kernel of their own
    self.assertGreater(len(taking_turns), 3)
    self.assertTrue(any(k["copied"] for k in taking_turns))
    # of a value between two of them is less in memory than one of 80x80x16
    self.assertTrue(any(stores and size < 80*80*16 for k in taking_turns for *_, size, stores in k["bufs"].values()))
  def test_residual(self): self.in_turns(1, weights=("flash", "psram"))
  @unittest.skipIf(Device.DEFAULT == "ESP32S3" and DEV.arch.endswith(",1c"), "needs both cores")
  def test_residual_on_two_cores(self): self.in_turns(2)

  def test_windows_without_padding(self):
    """both factors of a depthwise conv are vectors then: its loops have to be the same for one row, where the steps between the rows are not known"""
    ws = [self.w(*s) for s in ((16, 16, 3, 3), (16, 1, 3, 3), (16, 16, 1, 1), (16, 1, 3, 3))]
    def f(x:Tensor) -> Tensor:
      a = stored(req(nchw(x.int()).conv2d(ws[0]), 7))
      b = stored(req(stored(req(a.int().conv2d(ws[1], groups=16), 6)).int().conv2d(ws[2]), 6))
      return nhwc(req(b.int().conv2d(ws[3], groups=16), 6))
    stats = self.check(f, self.image(100, 100, 16))[2]
    self.assertEqual([k["turn"] for k in stats["kernels"]], [0]*4)

  def test_one_output(self):
    """the range of its bias is one value: an export has that in the code, and the kernel does not read the buffer"""
    ws, bias = [self.w(*s) for s in ((32, 16, 3, 3), (1, 32, 1, 1))], self.w(1, lo=100, hi=500, dt=np.int32)
    def f(x:Tensor) -> Tensor: return nhwc(req(stored(req(nchw(x.int()).conv2d(ws[0], padding=1), 7)).int().conv2d(ws[1], bias), 6))
    # the first one is two kernels: the rows that do not touch the border have one without conditions
    self.assertEqual([(k["turn"], k["calls"]) for k in self.check(f, self.image(64, 64, 16), scalar=1)[2]["kernels"]], [(0, 2), (0, 64), (0, 62)])

  def test_small_values(self):
    stats = self.check(self.residual(), self.image(12, 10, 16), scalar=1)[2]  # the one that reads the concat
    self.assertEqual({k["turn"] for k in stats["kernels"]}, {None})

  def used(self, others:Callable, whole:bool, **kwargs):
    """a value between two kernels that take turns, and what else reads it: it stays whole if that is not done row by row"""
    ws, n = [self.w(*s) for s in ((16, 16, 3, 3), (48, 16, 1, 1), (48, 1, 3, 3), (16, 48, 1, 1))], 64
    def f(x:Tensor) -> tuple[Tensor, ...]:
      a = stored(req(stored(req(nchw(x.int()).conv2d(ws[0], padding=1), 7)).int().conv2d(ws[1]), 5))
      c = stored(req(stored(req(a.int().conv2d(ws[2], groups=48, padding=1), 6)).int().conv2d(ws[3]), 6))
      return others(nhwc(a), nhwc(c).contiguous())
    stats = self.check(f, self.image(n, n, 16), **kwargs)[2]
    self.assertGreater(sum(k["turn"] is not None for k in stats["kernels"]), 1)
    self.assertEqual(any(stores and size == n*n*48 for k in stats["kernels"] for *_, size, stores in k["bufs"].values()), whole)
  def test_value_with_one_reader(self): self.used(lambda a, c: (c,), False)
  def test_value_and_its_sum(self): self.used(lambda a, c: (c, a.int().sum()), False, scalar=2)  # the sum takes turns too
  def test_value_and_the_sum_of_its_rows(self): self.used(lambda a, c: (c, a.int().sum(1)), True)
  def test_value_and_an_element(self): self.used(lambda a, c: (c, a.flatten()[7].int()), True)
  def test_value_in_a_kernel_with_two_outputs(self):
    def two(*ps:UOp) -> UOp:
      vals = [p.flatten().index(UOp.const(i, dtypes.weakint)).cast(dtypes.int32) for i, p in enumerate(ps[2:], 3)]
      return UOp.sink(*(p.index(r:=UOp.range(1, i)).store(v).end(r) for i, (p, v) in enumerate(zip(ps, vals))), arg=KernelInfo(name="two"))
    def others(a:Tensor, c:Tensor) -> tuple[Tensor, ...]:
      return c, *Tensor.empty(1, dtype=dtypes.int32).custom_kernel(Tensor.empty(1, dtype=dtypes.int32), c, a, fxn=two)[:2]
    self.used(others, True)

  def test_joined_value_with_a_part_before_the_turns(self):
    """two kernels write a value, and only one of them takes turns with its reader: the value stays whole, or the part of the other one is lost"""
    for n1, n2, k in ((32, 16, 1), (16, 32, 3)):
      with self.subTest(copied=n1, calculated=n2):
        ws = [self.w(*s) for s in ((n1, 16, 3, 3), (n2, n1, k, k), (16, n1+n2, 3, 3))]
        def f(x:Tensor) -> Tensor:
          a = stored(req(nchw(x.int()).conv2d(ws[0], padding=1), 7))
          b = stored(req(a.int().conv2d(ws[1], padding=k//2), 6).cat(a, dim=1))
          return nhwc(req(b.int().conv2d(ws[2], padding=1), 7))
        kernels = self.check(f, self.image(28, 28, 16))[2]["kernels"]
        self.assertEqual(len({x["turn"] for x in kernels}), 2)  # some take turns, and some do not
        self.assertTrue(any(not stores and size == 28*28*(n1+n2) for x in kernels for *_, size, stores in x["bufs"].values()))

  def test_kernels_in_chains(self):
    # a value that one kernel reads is read right after it is written, if the output of that kernel is not larger and nothing else has to come first
    def kernel(outs:tuple[UOp, ...], ins:tuple[UOp, ...]) -> UOp:
      r, ps = UOp.range(64, 0), [b.param_like(i) for i, b in enumerate((*outs, *ins))]
      value = sum((p.index(r) for p in ps[len(outs)+1:]), ps[len(outs)].index(r))
      return UOp.group(*(p.index(r).store(value) for p in ps[:len(outs)])).end(r).sink().call(*outs, *ins)
    x, a, b, c, d, e, f = [UOp.new_buffer("NULL", n, dtypes.int8) for n in (64, 64, 64, 64, 64, 128, 64)]
    def order(*args:tuple) -> list[int]:
      calls = [kernel(out if isinstance(out, tuple) else (out,), ins) for out, *ins in args]
      return [calls.index(k) for k in in_chains(calls)]
    self.assertEqual(order((a, x), (b, x), (c, a), (d, b), (f, c, d)), [0, 2, 1, 3, 4])
    self.assertEqual(order((a, x), (b, x), (e, a), (d, b)), [0, 1, 3, 2])     # e is larger than a
    self.assertEqual(order((a, x), (b, a), (c, b), (d, a)), [0, 1, 2, 3])     # two kernels read a
    self.assertEqual(order((a, x), (b, c), (c, a), (d, c)), [0, 1, 2, 3])     # the old value of c is read first
    self.assertEqual(order((a, x), (b, c), ((d, c), a), (f, d)), [0, 1, 2, 3])  # also if it is the second output
    self.assertEqual(order(((a, e), x), (b, x), (c, e), (d, b)), [0, 2, 1, 3])  # a value is a second output

class TestMemory(ExportTest):
  """what a model keeps from call to call, and outputs that are something else too"""
  def state(self, v, dtype=np.float32) -> Tensor: return Tensor(np.broadcast_to(np.asarray(v, dtype=dtype), (8, 16)).copy()).realize()
  def memory(self, make:Callable, kernels:int, flash:int, x:np.ndarray|None=None, scalar=0):
    """flash: the bytes that are kept, of the weights and of the state, if it is not 0"""
    if x is None: x = np.random.default_rng(5).standard_normal((8, 16)).astype(np.float32)
    src, stats = self.check(make(), *[x + i for i in range(3)], again=(model:=make()), scalar=scalar)[1:]
    self.assertEqual((stats["num_kernels"], stats["flash_weight_bytes"]), (kernels, flash))
    return src, model, x

  def test_realize_inside(self): self.memory(lambda: lambda x: ((x * 2).realize() + 1).sum(0), 2, 0, scalar=1)
  def test_captured_function(self): self.memory(lambda: TinyJit(lambda x: (x * 2 + 1).realize()), 2, 0)

  def test_stream(self):  # more layers behind it, their values must not get the memory of the state
    def make() -> Callable:
      s = self.state(3)
      return lambda x: ((s.assign(s * 0.5 + x) * 2).T.contiguous() + 1).contiguous().T + 1
    src, model, x = self.memory(make, 4, 512)
    # an export does not change the model
    self.assertEqual(export_esp32s3(model, Tensor(x), cores=self.cores)[1], src)

  def test_counter(self):
    def make() -> Callable:
      n = self.state(0)
      def f(x:Tensor) -> Tensor:
        n.assign(n + 1).realize()
        return x * n
      return f
    self.memory(make, 2, 0)

  def test_swap(self):
    def make() -> Callable:
      a, b = self.state(1), self.state(2)
      def f(x:Tensor) -> Tensor:
        Tensor.realize(na:=b + x, nb:=a * 0.5)
        Tensor.realize(a.assign(na), b.assign(nb))
        return a - b
      return f
    self.memory(make, 5, 1024)

  def test_cache_from_the_first_call(self):
    def make() -> Callable:
      made: list[Tensor] = []
      def f(x:Tensor) -> Tensor:
        if not made: made.append(Tensor.zeros(4, 16).contiguous().realize())
        made[0].assign(made[0][1:].cat(x[:1])).realize()
        return made[0].sum(0)
      return f
    self.memory(make, 4, 0, scalar=1)

  def test_state_from_the_first_call(self):
    """a new model counts from the start, also if the counter is not realized before it changes. The export does not count itself"""
    zeros, x = lambda: Tensor.zeros(8, 16), np.ones((8, 16), dtype=np.float32)
    def make(first:Callable[[], Tensor], step:Callable[[Tensor, Tensor], Tensor]) -> Callable:
      made: dict[int, Tensor] = {}
      def layer(i:int, x:Tensor) -> Tensor:
        if i not in made: made[i] = first()
        return x * made[i].assign(step(made[i], x))
      return lambda x: layer(1, layer(0, x) + 1)
    def count(n:Tensor, x:Tensor) -> Tensor: return n + 1
    def mean(n:Tensor, x:Tensor) -> Tensor: return n * 0.5 + x
    for name, first, step in (("const", zeros, count), ("contiguous", lambda: zeros().contiguous(), count), ("clone", lambda: zeros().clone(), count),
                              ("realized", lambda: zeros().contiguous().realize(), count), ("mean", lambda: zeros().contiguous(), mean)):
      with self.subTest(name):
        self.check(make(first, step), x, x + 1, x + 2, again=(model:=make(first, step)))
        new = make(first, step)
        for i in range(3): np.testing.assert_array_equal(model(Tensor(x + i)).numpy(), new(Tensor(x + i)).numpy())

  def test_made_in_the_model(self):
    """a constant from a list is the same in each call, random numbers are not"""
    x = np.arange(32, dtype=np.float32).reshape(8, 4)
    with Context(CHECK_OOB=0):
      self.check(lambda x: (x + Tensor([1.0, 2.0, 3.0, 4.0]), x[[3, 1]], x.gather(0, Tensor([[7, 0, 1, 2]]))), x)
    def rand(x:Tensor) -> Tensor: return x + Tensor.rand(8, 4)
    Tensor.manual_seed(3)
    want = [rand(Tensor(x)).numpy() for _ in range(3)]
    self.assertFalse(np.array_equal(want[0], want[1]))
    self.addCleanup(Tensor.manual_seed)
    Tensor.manual_seed(3)
    header, src, stats = export_esp32s3(rand, Tensor(x), cores=self.cores)
    if not RUNS: return
    with Context(DEV=self.dev):
      f = (dev:=Device["ESP32S3"]).runtime(esp32s3_program(header, src, stats["signature"], compiler=dev.compiler))
      for ref in want:
        xt, out = Tensor(x).realize(), Tensor(np.zeros(32, dtype=np.float32)).realize()
        f(xt.uop.base.buffer._buf, out.uop.base.buffer._buf)
        np.testing.assert_allclose(out.numpy(), ref.flatten(), 1e-6)
      dev.unload(f)

  def test_empty_buffer(self):
    """a cache that starts empty is never allocated, that does not make it a state"""
    past = Tensor.zeros(0, 4).contiguous()
    self.check(lambda x: past.cat(x) + 1, np.arange(32, dtype=np.float32).reshape(8, 4))

  def test_unknown_first_value(self):
    made: list[Tensor] = []
    def last(x:Tensor) -> Tensor:
      if not made: made.append(x.clone())
      Tensor.realize(ret:=(x - made[0]).contiguous())
      made[0].assign(x).realize()
      return ret
    with self.assertRaisesRegex(JitError, "makes state in its first call"): export_esp32s3(last, Tensor(np.ones((8, 16), dtype=np.float32)))

  def test_reads_a_value(self):
    """a TinyJit allows it in the first call. That call runs at the export, the state is as before it"""
    x = np.ones((8, 16), dtype=np.float32)
    def make(once:bool=True, n:Callable[[], Tensor]|None=None) -> Callable:
      shape, count, read = Tensor([16, 8]), [] if n else [self.state(0)], list[list[int]]()
      def f(x:Tensor) -> Tensor:
        if not count: count.append(unwrap(n)())
        count[0].assign(count[0] + 1)
        if not read or not once: read.append(shape.tolist())
        return (x * count[0]).reshape(read[0])
      return f
    self.check(make(), x, x + 1, x + 2, again=(model:=make()))
    new = make()
    for i in range(3): np.testing.assert_array_equal(model(Tensor(x + i)).numpy(), new(Tensor(x + i)).numpy())
    for error, bad in (("cannot access tensor data", make(once=False)), ("cannot access tensor data", lambda x: x * x.sum().item()),
                       ("cannot access tensor data", make(n=lambda: Tensor.zeros(8, 16).contiguous().realize())),
                       ("makes state in its first call", make(n=lambda: Tensor.zeros(8, 16).contiguous()))):
      with self.assertRaisesRegex(JitError, error): export_esp32s3(bad, Tensor(x))

  @unittest.skipUnless(importlib.util.find_spec("onnx"), "requires onnx")
  def test_onnx(self):
    """the shape and the lengths are weights in the file, and the runner reads them in the first call"""
    from onnx import TensorProto, helper, numpy_helper
    from tinygrad.nn.onnx import OnnxRunner
    nodes = [helper.make_node("Shape", ["x"], ["s"], start=0, end=1), helper.make_node("Concat", ["s", "rest"], ["shape"], axis=0),
             helper.make_node("Reshape", ["x", "shape"], ["y"]), helper.make_node("Split", ["y", "lengths"], ["a", "b"], axis=1),
             helper.make_node("Gemm", ["a", "w"], ["c"]), helper.make_node("Concat", ["c", "b"], ["o"], axis=1)]
    weights = {"rest": np.array([-1]), "lengths": np.array([12, 4]), "w": np.arange(36, dtype=np.float32).reshape(12, 3) / 8}
    x, o = [helper.make_tensor_value_info(k, TensorProto.FLOAT, v) for k, v in (("x", [8, 4, 4]), ("o", [8, 7]))]
    graph = helper.make_graph(nodes, "g", [x], [o], [numpy_helper.from_array(v, k) for k, v in weights.items()])
    data = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10).SerializeToString()
    def make() -> Callable:
      run = OnnxRunner(Tensor(data, device="PYTHON"))
      return lambda x: run({"x": x})["o"]
    x = np.arange(128, dtype=np.float32).reshape(8, 4, 4)
    self.check(make(), x, x - 50, again=make(), scalar=1)

  def test_part_of_a_state(self):
    def make() -> Callable:
      s = self.state(np.arange(16))
      def f(x:Tensor) -> tuple[Tensor, ...]:
        s[1:2].assign(x[:1])
        return s.sum(0), s
      return f
    self.memory(make, 3, 512, scalar=1)

  def test_int8_state(self):
    w, x = self.w(16, 16, lo=-30, hi=30), self.ints(8, 16, lo=-90, hi=90)
    def make() -> Callable:
      s = self.state(np.arange(128).reshape(8, 16), np.int8)
      def f(x:Tensor) -> Tensor:
        s.assign(req(s.matmul(w, dtype=dtypes.int32), 7) + x // 4).realize()
        return s.matmul(w, dtype=dtypes.int32)
      return f
    self.memory(make, 3, 16*16 + 8*16, x)  # both kernels read the weights in the same order: they are there once

  def test_state_in_place_of_weights(self):
    first = self.ints(8, 16)  # weights with rows of two vectors would be laid out again
    def make() -> Callable:
      s = Tensor(first).realize()
      def f(x:Tensor) -> Tensor:
        s.assign(s // 2 + x // 4).realize()
        return req(x.T.matmul(s, dtype=dtypes.int32), 7)
      return f
    self.memory(make, 2, 128, self.ints(8, 16, lo=-90, hi=90))

  def test_outputs_that_are_something_else(self):
    def make() -> Callable:
      w = self.state(np.arange(16))
      def f(x:Tensor) -> tuple[Tensor, ...]:
        y = (x + 1).contiguous()
        return y, y, y[2:4], w, x, x[2:4], x.T, x.bitcast(dtypes.int32), Tensor.ones(4, 4)
      return f
    self.memory(make, 7, 576)

  def test_computed_weight(self):
    w, x = self.w(16, 16, lo=-30, hi=30), self.ints(8, 16, lo=-90, hi=90)
    self.memory(lambda: lambda x: req(x.matmul((w.int() // 2).cast(dtypes.int8).contiguous(), dtype=dtypes.int32), 7), 1, 256, x)

class TestKernels(ExportTest):
  """how many kernels a model has, and what is in them"""
  def test_tables_are_fused(self):
    w, table = self.w(16, 16), self.w(256)
    def conv(x:Tensor) -> Tensor: return (x.matmul(w, dtype=dtypes.int32) >> 6).clip(-128, 127).cast(dtypes.int8)
    def look(y:Tensor) -> Tensor: return lookup(table, y.bitcast(dtypes.uint8))
    def with_values(x:Tensor):  # the values before the table are an output of the model
      y = conv(x).contiguous()
      return y, look(y)
    def twice(x:Tensor): return look(y:=conv(x)) + y.flip(0) // 2
    for f, kernels, outputs in ((lambda x: look(conv(x)), 1, 1), (with_values, 2, 2), (twice, 2, 1)):
      stats = self.check(f, self.ints(8, 16))[2]
      self.assertEqual(stats["num_kernels"], kernels)
      written = {name for k in stats["kernels"] for _, name, *_, stores in k["bufs"].values() if stores}
      self.assertLessEqual({f"output{i}" for i in range(outputs)}, written)  # they are not copied

  def test_the_same_weights_are_one_array(self):
    # layers with the same scales have the same table, that is another buffer in each of them
    w, table = self.ints(32, 32), self.ints(256)
    def layers(same:bool) -> Callable:
      ws, ts = [Tensor(w + (0 if same else i)).realize() for i in range(3)], [Tensor(np.roll(table, 0 if same else i)).realize() for i in range(3)]
      def f(x:Tensor) -> Tensor:
        for m, t in zip(ws, ts): x = lookup(t, req(x.matmul(m, dtype=dtypes.int32), 6).bitcast(dtypes.uint8)).contiguous()
        return x
      return f
    one, three = [self.check(layers(same), self.ints(8, 32), weights=("flash", "psram"))[2]["flash_weight_bytes"] for same in (True, False)]
    self.assertEqual(one*3, three)

  def test_mean(self):
    # the mean of an image adds vectors, from memory or as they are calculated
    w = self.w(16, 32)
    def mean(x:Tensor) -> Tensor: return (x.int().sum(0).float() * 0.03 + 0.5).floor().clip(-128, 127).cast(dtypes.int8)
    for f in (mean, lambda x: mean((x.matmul(w, dtype=dtypes.int32) >> 6).clip(0, 127).cast(dtypes.int8))):
      _, src, stats = self.check(f, self.ints(49, 16, lo=-128, hi=128))
      self.assertEqual(stats["num_kernels"], 1)
      self.assertIn("qacc", src)

  def test_table_after_concat(self):
    # the index of the table has the axis of the concat as r//16 and r%16. That is not a reason to split this axis of the weights
    a, b, table = self.w(32, 16, 1, 1), self.w(64, 48, 1, 1), self.w(256)
    def shift(y:Tensor, n:int) -> Tensor: return (y >> n).clip(-128, 127).cast(dtypes.int8)
    def f(x:Tensor) -> Tensor:
      p, q = nhwc(shift(nchw(x.int()).conv2d(a), 6)).contiguous().split(16, dim=3)
      y = shift(p.int() * 4, 1).cat(shift(q.int() * 4, 1), x, dim=3)
      return lookup(table, nhwc(shift(nchw(y.int()).conv2d(b), 7)).bitcast(dtypes.uint8))
    _, src, stats = self.check(f, self.image(6, 5, 16))
    self.assertEqual(sum(sum(k["macs"].values()) > 0 for k in stats["kernels"]), 2)
    self.assertRegex(src, r"ee\.vs?mulas\.s8")

  def test_direct_run_is_the_export(self):
    """TinyJit(prune=True) runs the kernels of an export that does not know which values are in the weights"""
    data = [self.ints(*s) for s in ((32, 16, 1, 1), (32, 1, 3, 3), (256,))]
    data.append(self.ints(32, lo=-500, hi=500, dt=np.int32))
    def model() -> Callable:
      w1, w2, table, bias = [Tensor(d).realize() for d in data]
      def f(x:Tensor) -> Tensor:
        y = req(req(nchw(x.int()).conv2d(w1, bias), 5).int().conv2d(w2, bias, groups=32, padding=1), 6)
        y = lookup(table, y.bitcast(dtypes.uint8)).contiguous()
        return ((y.float() * 0.05).softmax(1) * 127).round().cast(dtypes.int8).int().mul(y).sum((2, 3)).contiguous()
      return f
    def body(src:str, name:str) -> str: return re.search(rf"void {re.escape(name)}(\(.*?^\}})", src, re.M | re.S)[1]
    xs = self.ints(3, 1, 6, 5, 16, lo=-128, hi=128)
    want = [model()(Tensor(x)).numpy() for x in xs]
    self.assertRegex(export_esp32s3(model(), Tensor(xs[0]), cores=self.cores)[1], r"ee\.vs?mulas\.s8")
    with patch.object(ex, "_state_bounds", lambda kept, _: kept): _, src, stats = export_esp32s3(model(), Tensor(xs[0]), cores=self.cores)
    if not RUNS or _xtensa_gcc() is None: return
    with Context(DEV=self.dev):
      f = TinyJit(model(), prune=True)
      for x, y in zip(xs, want): np.testing.assert_array_equal(f(Tensor(x).realize()).numpy(), y)
      prgs = [c.body for c in f.captured.src[0].src]
    self.assertEqual({body(p.src[2].arg, p.src[0].arg.function_name) for p in prgs}, {body(src, k["name"]) for k in stats["kernels"]})

class ESP32S3OtherRenderer(ESP32S3Renderer):
  """a second one for the same device"""
  def render_kernel(self, *args, **kwargs): return "// other\n" + super().render_kernel(*args, **kwargs)

class TestInterface(ExportTest):
  def test_renderer_of_dev(self):
    """DEV names it for the chip or for NULL. Without a name it is the first one of the chip"""
    w, x = self.w(16, 16), Tensor(self.ints(4, 16))
    def model(x:Tensor) -> Tensor: return req(x.matmul(w, dtype=dtypes.int32), 6)
    with patch.object(ESP32S3Device, "renderers", [*ESP32S3Device.renderers, ESP32S3OtherRenderer]), \
         patch.object(NullDevice, "renderers", [*NullDevice.renderers, ESP32S3OtherRenderer]):
      for dev, other in (("CPU", False), ("CPU;ESP32S3:ESP32S3", False), ("CPU;ESP32S3:OTHER", True), ("CPU;NULL:ESP32S3OTHER", True)):
        with self.subTest(dev), Context(DEV=dev):
          src = export_esp32s3(model, x)[1]
          self.assertEqual("// other" in src, other)
          self.assertIn("ee.srcmb.s8.qacc", src)
      with Context(DEV="CPU;ESP32S3:NONE"), self.assertRaisesRegex(RuntimeError, "ESP32S3 has no renderer 'NONE'"): export_esp32s3(model, x)

  @needs_gcc
  def test_disassembly(self):
    """DEBUG=7 shows the model as it runs"""
    w = self.w(16, 16)
    header, src, stats = export_esp32s3(lambda x: req(x.matmul(w, dtype=dtypes.int32), 6), Tensor(self.ints(4, 16)), cores=1)
    with Context(DEBUG=7), contextlib.redirect_stdout(out:=io.StringIO()): esp32s3_program(header, src, stats["signature"])
    for name in ("model_forward", stats["kernels"][0]["name"]): self.assertRegex(out.getvalue(), rf"<{name}[^+]*>:\n")
    self.assertIn("ee.vsmulas.s8.qacc", out.getvalue())

  def test_types(self):
    """the C types of the inputs and outputs, and which of them have to be aligned: what the vectors read and write"""
    def export(f:Callable, x:np.ndarray) -> tuple[str, list[str]]:
      header, src, _ = export_esp32s3(f, Tensor(x), cores=1)
      checked = "".join(re.findall(r"if \((.*)\) __builtin_trap", src))
      self.assertEqual("16-byte aligned" in header, bool(checked))
      return re.findall(r"void model_forward\((.*)\);", header)[0], [n for n in ("input0", "output0") if n in checked]
    w = Tensor(np.ones((8, 32), dtype=np.int8)).realize()
    for f, x, want in ((lambda x: x + 1, np.int8, ("const int8_t* input0, int8_t* output0", ["input0", "output0"])),
                       (lambda x: x.int(), np.uint8, ("const uint8_t* input0, int32_t* output0", ["input0"])),
                       (lambda x: x + 1, np.uint16, ("const uint16_t* input0, uint16_t* output0", ["input0", "output0"])),
                       (lambda x: x + 1, np.int64, ("const int64_t* input0, int64_t* output0", [])),
                       (lambda x: x * 2, np.float32, ("const float* input0, float* output0", [])),
                       (lambda x: x * 2, np.float64, ("const double* input0, double* output0", [])),
                       (lambda x: x.logical_not(), np.bool_, ("const bool* input0, bool* output0", []))):
      with self.subTest(x.__name__): self.assertEqual(export(f, np.zeros((4, 32), dtype=x)), want)
    # the kernel says what it reads, not the size of an element of the input
    with self.subTest("bitcast"):
      self.assertEqual(export(lambda x: x.bitcast(dtypes.int8).matmul(w.T, dtype=dtypes.int32), np.zeros((4, 8), dtype=np.float32))[1], [])
    for f in (lambda x: x * 2, lambda x: x.float()):
      with self.assertRaisesRegex(JitError, "no type for .*, cast"): export_esp32s3(f, Tensor(np.zeros((4, 32), dtype=np.float16)))

  @unittest.skipUnless(RUNS and DEV.interface == "MOCK", "a trap ends the emulator")
  @needs_gcc
  def test_pointer_that_is_not_aligned(self):
    w = self.w(32, 16)
    header, src, stats = export_esp32s3(lambda x: x.matmul(w, dtype=dtypes.int32), Tensor(self.ints(4, 32)), cores=self.cores)
    with another_device(self.dev[0]):
      f = (dev:=Device["ESP32S3"]).runtime(esp32s3_program(header, src, stats["signature"], compiler=dev.compiler))
      x, out = [Tensor(np.zeros(256, np.int8)).realize().uop.buffer._buf for _ in range(2)]
      f(x, out)
      with self.assertRaisesRegex(RuntimeError, "QEMU ended with code"): f(x + 4, out)

  def test_variable(self):
    x, n = Tensor(np.ones((8, 16), dtype=np.float32)).realize(), Variable("n", 1, 8).bind(3)
    header, _, stats = export_esp32s3(lambda x, n: x[:n].sum(0) * n, x, n)
    self.assertIn("void model_forward(const float* input0, int32_t n, float* output0);", header)
    self.assertEqual([name for name, *_ in stats["signature"]], ["input0", "n", "output0"])

  @unittest.skipUnless(RUNS, "runs on the device")
  @needs_gcc
  def test_variable_of_64_bits(self):
    """it is two words of the arguments, the output comes after it"""
    x, n = Tensor([1, 2, 3], dtype=dtypes.int32).realize(), Variable("n", 0, 2**40, dtype=dtypes.long).bind(2**35)
    header, src, stats = export_esp32s3(lambda x, n: x + (Tensor(n).clone(x.device) >> 33).cast(dtypes.int32), x, n, cores=self.cores)
    with another_device(self.dev[0]):
      f = (dev:=Device["ESP32S3"]).runtime(esp32s3_program(header, src, stats["signature"], compiler=dev.compiler))
      x, out = Tensor([1, 2, 3], dtype=dtypes.int32).realize(), Tensor([0, 0, 0], dtype=dtypes.int32).realize()
      f(x.uop.base.buffer._buf, 2**35, out.uop.base.buffer._buf)
      self.assertEqual(out.tolist(), [5, 6, 7])

  def test_errors(self):
    x, captured = Tensor(np.ones((8, 16), dtype=np.float32)).realize(), TinyJit(lambda x: (x + 1).realize())
    for _ in range(3): captured(x)
    with self.assertRaisesRegex(JitError, "TinyJit in the model"): export_esp32s3(captured, x)
    with self.assertRaisesRegex(JitError, "writes to its input"): export_esp32s3(lambda x: x.assign(x + 1).realize() * 2, x)
    @TinyJit
    def outer(x:Tensor) -> Tensor:
      export_esp32s3(lambda x: x * 2, x)
      return (x + 1).realize()
    outer(x)
    with self.assertRaisesRegex(JitError, "inside of a TinyJit"): outer(x)

  def test_compiles_in_parallel(self):
    from tinygrad.codegen import to_program_cache
    data = [self.ints(*s) for s in ((32, 16), (24, 32), (8, 24))]
    def export(parallel:int) -> str:
      def model(x:Tensor) -> Tensor:
        for w in ws: x = (x.matmul(w.T, dtype=dtypes.int32) >> 6).clip(-128, 127).cast(dtypes.int8).contiguous()
        return x
      with Context(PARALLEL=parallel), patch.object(ex, "lower_and_compile", side_effect=ex.lower_and_compile) as compiled:
        to_program_cache.clear()
        ws = [Tensor(d).realize() for d in data]
        src = export_esp32s3(model, Tensor(np.zeros((4, 16), dtype=np.int8)), cores=self.cores)[1]
      self.assertGreater(max(len(c.args[0].src) for c in compiled.call_args_list), 1)
      return src
    srcs = [export(0), export(getenv("PARALLEL", 2))]  # there are places where no process can be started: PARALLEL=0
    if RUNS:  # on the device itself the JIT prepares the weights
      with Context(DEV=self.dev): srcs.append(export(0))
    self.assertEqual(len(set(srcs)), 1)

  def test_script(self):
    # the processes that compile import it too
    with tempfile.TemporaryDirectory() as td:
      env = {"PARALLEL": "2", **os.environ, "PYTHONPATH": str(pathlib.Path(ex.__file__).parents[2]), "CACHELEVEL": "0"}
      for extra, token in (([], "void m_forward("), (["--int8"], "ee.vsmulas.s8.qacc")):
        p = subprocess.run([sys.executable, ex.__file__, *extra, "--out", td, "--name", "m"], env=env, capture_output=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr.decode())
        self.assertIn(token, pathlib.Path(td, "m.c").read_text())

  @needs_gcc
  def test_component(self):
    """ESP-IDF makes most warnings errors. With ESP_PLATFORM the second core has a task of FreeRTOS, without it there is only one"""
    freertos = {
      "sdkconfig.h": "", "esp_attr.h": "#define EXT_RAM_BSS_ATTR\n",
      "freertos/FreeRTOS.h": "#include <stdint.h>\ntypedef uint8_t StackType_t; typedef int BaseType_t; typedef unsigned UBaseType_t;\n"
        "typedef struct { int d; } StaticTask_t; typedef struct { int d; } StaticSemaphore_t;\n"
        "typedef void *TaskHandle_t; typedef void *SemaphoreHandle_t; typedef void (*TaskFunction_t)(void *);\n"
        "#define pdTRUE 1\n#define portMAX_DELAY 0xFFFFFFFFu\nBaseType_t xPortGetCoreID(void);\n",
      "freertos/semphr.h": "SemaphoreHandle_t xSemaphoreCreateBinaryStatic(StaticSemaphore_t *);\n"
        "BaseType_t xSemaphoreGive(SemaphoreHandle_t); BaseType_t xSemaphoreTake(SemaphoreHandle_t, uint32_t);\n",
      "freertos/task.h": "uint32_t ulTaskNotifyTake(BaseType_t, uint32_t); BaseType_t xTaskNotifyGive(TaskHandle_t);\n"
        "UBaseType_t uxTaskPriorityGet(TaskHandle_t);\nTaskHandle_t xTaskCreateStaticPinnedToCore(TaskFunction_t, const char *, uint32_t, void *, "
        "UBaseType_t, StackType_t *, StaticTask_t *, BaseType_t);\n"}
    table, w16 = self.w(2049, lo=-32768, hi=32768, dt=np.int16), self.w(16, 20, lo=-2000, hi=2000, dt=np.int16)
    def int16(x:Tensor) -> Tensor: return lookup(table, (req(x.int().matmul(w16.int(), dtype=dtypes.int64), 12, dtypes.int16).int() + 32784) // 32)
    models = {"rows": (TestRows.residual(self), self.image(80, 80, 16)), "int16": (int16, self.ints(64, 16, dt=np.int16)),
              "floats": (lambda x: (x.exp2() + 1).contiguous().sum(0), np.ones((64, 16), dtype=np.float32))}
    with tempfile.TemporaryDirectory() as td:
      for path, text in freertos.items():
        (f:=pathlib.Path(td, path)).parent.mkdir(exist_ok=True)
        f.write_text(text)
      for name, (model, x) in models.items():
        out = export_esp32s3_component(model, Tensor(x), out_dir=td, model_name=name)
        for flags in ([], ["-DESP_PLATFORM"]):
          with self.subTest(name, flags=flags):
            p = subprocess.run([_xtensa_gcc(), "-c", "-O2", "-ffreestanding", "-nostdlib", "-mlongcalls", "-Wall", "-Werror", "-Wno-unused-variable",
                                *flags, "-I", td, out["source"], "-o", pathlib.Path(td, "out.o")], capture_output=True)
            self.assertEqual(p.returncode, 0, p.stderr.decode())

if __name__ == "__main__": unittest.main()

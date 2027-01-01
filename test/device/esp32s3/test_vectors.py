"""The vector code of the renderer: which instructions a kernel gets, and that its values are those of the CPU backend"""
import itertools, operator, re, unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Device, Tensor, dtypes
from tinygrad.codegen import to_program, to_program_cache
from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
from tinygrad.helpers import Target
from tinygrad.renderer.esp32s3 import ESP32S3Renderer
import tinygrad.renderer.esp32s3 as esp32s3
from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler, _xtensa_gcc
from tinygrad.uop.ops import AxisType, Ops, UOp

def _render(t:Tensor, arch:str="xtensa-lx7-pie") -> list[str]:
  ren = ESP32S3Renderer(Target("NULL", "ESP32S3", arch))
  with Context(DEV="NULL:ESP32S3"): return [to_program(c.body, ren).src[2].arg for c in t.schedule_linear().src if c.body.op is Ops.SINK]

def _qconv2d_nhwc(x:Tensor, w_khwkc:Tensor, bias:Tensor|None=None, stride:int=1, pad:int=0, shift:int=7) -> Tensor:
  n, h, w, ci = x.shape
  kh, kw, _, co = w_khwkc.shape
  xp = x.pad(((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad else x
  cols = xp.permute(0, 3, 1, 2)._pool((kh, kw), stride, 1).permute(0, 2, 3, 4, 5, 1).reshape(n, -1, kh * kw * ci)
  oh, ow = (h + 2 * pad - kh) // stride + 1, (w + 2 * pad - kw) // stride + 1
  y = cols.matmul(w_khwkc.reshape(kh * kw * ci, co), dtype=dtypes.int32).reshape(n, oh, ow, co)
  if bias is not None: y = y + bias
  return ((y + (1 << (shift - 1))) >> shift).clip(-128, 127).cast(dtypes.int8)


def _qprelu(x:Tensor, slope:Tensor, shift:int=7) -> Tensor:
  neg = ((x.cast(dtypes.int32) * slope.cast(dtypes.int32) + (1 << (shift - 1))) >> shift).clip(-128, 127).cast(dtypes.int8)
  return (x < 0).where(neg, x)

class TestVectorCode(unittest.TestCase):
  def test_instructions(self):
    """the vector instructions of a kernel, and that its code compiles. None has a bias"""
    comp = ESP32S3Compiler() if _xtensa_gcc() else None
    e8 = lambda *s: Tensor.empty(*s, dtype=dtypes.int8)  # noqa: E731
    e16 = lambda *s: Tensor.empty(*s, dtype=dtypes.int16)  # noqa: E731
    cases = [
      ("i8_vadds", lambda: (e8(64).int() + e8(64).int()).clip(-128, 127).cast(dtypes.int8),
       ["ee.vadds.s8"]),
      ("i16_vmin", lambda: e16(64).minimum(e16(64)),
       ["ee.vmin.s16"]),
      ("prelu_emergent", lambda: _qprelu(e8(64), e8(64), 7),
       []),
      ("vld_unaligned", lambda: (e8(80)[3:67].int() + e8(64).int()).clip(-128, 127).cast(dtypes.int8),
       ["ee.ld.128.usar.ip", "ee.src.q", "ee.vadds.s8"]),
      ("maxpool_padded",
       lambda: e8(1, 8, 8, 16).pad(((0, 0), (1, 1), (1, 1), (0, 0)), value=-128)
       .permute(0, 3, 1, 2)._pool((3, 3), 2, 1).permute(0, 2, 3, 1, 4, 5).max((-2, -1)),
       ["ee.vmax.s8"]),
      ("avgpool_qacc", lambda: (e8(1, 8, 8, 16).sum((1, 2), dtype=dtypes.int32) >> 6).clip(-128, 127).cast(dtypes.int8),
       []),
      ("conv1x1_vsmulas_2c", lambda: _qconv2d_nhwc(e8(1, 16, 16, 32), e8(1, 1, 32, 16)),
       ["ee.vsmulas.s8.qacc", "__gidx0"]),
      ("conv3x3_fused_prelu", lambda: _qprelu(_qconv2d_nhwc(e8(1, 8, 8, 16), e8(3, 3, 16, 16), pad=1), e8(16)),
       ["ee.vmulas.s8.accx"]),
      ("qsplit_qjoin_wide", lambda: (e8(4, 256).matmul(e8(256, 16), dtype=dtypes.int32) >> 8).clip(-128, 127).cast(dtypes.int8),
       ["ee.st.qacc_l.l.128.ip"]),
      ("accx_i8_n30_2c", lambda: (e8(32, 256).matmul(e8(30, 256).T, dtype=dtypes.int32) >> 7).cast(dtypes.int8),
       ["ee.vmulas.s8.accx", "rur.accx_0", "__gidx0"]),
      ("accx_i16_odd_2c", lambda: (e16(3, 45, 256).matmul(e16(3, 3, 256).transpose(1, 2), dtype=dtypes.int32) >> 8).cast(dtypes.int16),
       ["ee.vmulas.s16.accx", "rur.accx_0", "__gidx0"]),
      ("accx_i32_out_i8", lambda: e8(8, 32).matmul(e8(12, 32).T, dtype=dtypes.int32),
       ["ee.vmulas.s8.accx", "rur.accx_0"]),
      ("accx_i32_out_i16", lambda: e16(8, 16).matmul(e16(12, 16).T, dtype=dtypes.int32),
       ["ee.vmulas.s16.accx", "rur.accx_0"]),
      ("accx_unaligned_k", lambda: (e8(8, 20)[:, :16].matmul(e8(10, 16).T, dtype=dtypes.int32) >> 6).cast(dtypes.int8),
       ["ee.ld.128.usar.ip", "ee.vmulas.s8.accx"]),
      ("accx_linear_n1", lambda: (e8(16, 64).matmul(e8(1, 64).T, dtype=dtypes.int32) >> 7).cast(dtypes.int8),
       ["ee.vmulas.s8.accx", "rur.accx_0"]),
    ]
    for name, fn, must_contain in cases:
      with self.subTest(name=name):
        srcs = _render(fn())
        self.assertTrue(srcs, f"{name}: no kernel rendered")
        full = "\n".join(srcs)
        for tok in must_contain:
          self.assertIn(tok, full, f"{name}: missing {tok}")
        if comp is not None:
          for s in srcs:
            self.assertGreater(len(comp.compile(s)), 0)

  def test_estimates(self):
    """BEAM leaves out what has more operations than its best kernel: what is in the instructions counts too"""
    ren = ESP32S3Renderer(Target("NULL", "ESP32S3", "xtensa-lx7-pie"))
    def e8(*s): return Tensor.empty(*s, dtype=dtypes.int8)
    with Context(DEV="NULL:ESP32S3"):
      for name, t, least in (("add", (e8(4096).int() + e8(4096).int()).clip(-128, 127).cast(dtypes.int8), 4096),
                             ("matmul", e8(64, 64).matmul(e8(64, 32), dtype=dtypes.int32), 64*64*32)):
        with self.subTest(name):
          prg = to_program(t.schedule_linear().src[-1].body, ren)
          self.assertIn("ee.", prg.src[2].arg)
          self.assertGreaterEqual(prg.src[0].arg.estimates.ops, least)

  def test_residual_add_chain(self):
    """a chain of n clipped residual adds has vector code, found in few steps: each value is used twice, without a cache it takes 2**n or more"""
    def steps(n:int) -> int:
      y = Tensor.empty(64, dtype=dtypes.int8)
      for i in range(n): y = (y.int() + ((y.int() * (3 + i)) >> 3)).clip(-128, 127).cast(dtypes.int8)
      with (patch.object(esp32s3, "_min_max", wraps=esp32s3._min_max) as limits, patch.object(esp32s3, "_limits", wraps=esp32s3._limits) as merged):
        src, = _render(y, arch="xtensa-lx7-pie,1c")
      self.assertIn("ee.vst.128.ip", src)
      return limits.call_count + merged.call_count
    few = steps(7)  # first, the long chain has the short one in it
    self.assertLess(steps(14), 3*few)

  def test_values_that_are_used_twice(self):
    """they are lowered once: a chain of n of them takes n steps, not 2**n"""
    def steps(n:int) -> int:
      y, x = Tensor.empty(256, dtype=dtypes.int8), Tensor.empty(256, dtype=dtypes.int8)
      for i in range(n): y = (x < 3*i - 20).where(y.maximum(7*i - 100), y)
      with patch.object(esp32s3, "_pie_ins", wraps=esp32s3._pie_ins) as ins: src, = _render(y)
      self.assertIn("ee.vmax.s8", src)
      return ins.call_count
    few = steps(5)  # first: what is lowered twice is remembered
    self.assertLess(steps(10), 3*few)

  @unittest.skipIf(_xtensa_gcc() is None, "needs the compiler for the chip")
  def test_two_results_of_one_instruction(self):
    # an unaligned load has the value and a temporary as results. There are more values than registers here, and the value is used last
    with Context(DEV="NULL:ESP32S3:xtensa-lx7-pie,1c", SCACHE=0):
      w, x = Tensor.empty(2, 5, 24, dtype=dtypes.int8).permute(2, 0, 1), Tensor.empty(1, 2, 6, 24, dtype=dtypes.int8).permute(0, 3, 1, 2)
      out = x.int().conv2d(w.unsqueeze(1).int(), groups=24).permute(0, 2, 3, 1).contiguous()
      kernels = [u.src[0] for u in out.schedule_linear().toposort() if u.op is Ops.CALL and u.src[0].op is Ops.SINK]
      programs = [to_program(k, Device[Device.DEFAULT].renderer) for k in kernels]
    pairs = re.findall(r"ee\.src\.q q(\d), q(\d), q(\d)", "".join(u.arg for p in programs for u in p.src if u.op is Ops.SOURCE))
    self.assertTrue(pairs)
    self.assertEqual([p for p in pairs if p[1] == p[2]], [])

  def test_order_keeps_no_accumulator(self):
    """an instruction that only has to come after a sum does not read it: the sum of the convolution is not saved for the one of the PReLU"""
    x, w = Tensor.empty(1, 16, 16, 3, dtype=dtypes.int8), Tensor.empty(3, 3, 3, 16, dtype=dtypes.int8)
    src, = _render(_qprelu(_qconv2d_nhwc(x, w), Tensor.empty(16, dtype=dtypes.int8), 6), arch="xtensa-lx7-pie,1c")
    self.assertEqual(src.count("ee.vsmulas.s8.qacc") + src.count("ee.vmulas.s8.qacc"), 27 + 1)  # there are two sums
    self.assertNotIn(r"ee.st.qacc_l.l.128.ip %0, 16\nee.st.qacc_h.l", src)  # how the register allocator saves it. To read the sum is another order

  def test_clamped_sums_are_read_at_once(self):
    """the instruction that reads the accumulators also shifts and clamps: a sum is never stored as int32, whatever is done with the result"""
    def e8(*s): return Tensor.empty(*s, dtype=dtypes.int8)
    def fc() -> Tensor: return ((e8(64, 16).int().matmul(e8(16, 32).int(), dtype=dtypes.int32) + 64) >> 7).clip(-128, 127).cast(dtypes.int8)
    def add(a:Tensor, b:Tensor) -> Tensor: return (a.int() + b.int()).clip(-128, 127).cast(dtypes.int8)
    forms = {"alone": fc, "relu": lambda: fc().relu(), "prelu": lambda: _qprelu(fc(), e8(32)), "residual": lambda: add(fc(), e8(64, 32)),
             "residual relu": lambda: add(e8(64, 32), fc()).relu(), "scaled": lambda: add(fc(), (e8(64, 32).int()*3 >> 2).cast(dtypes.int8)),
             "maximum minimum": lambda: (((e8(64, 16).int() @ e8(16, 32).int()) >> 7).maximum(-128).minimum(127) + e8(64, 32)).cast(dtypes.int8)}
    for name, f in forms.items():
      with self.subTest(name):
        src = _render(f())[-1]  # the one before stores the weights
        self.assertIn("ee.srcmb.s8.qacc", src)
        self.assertNotIn("__pie_qread_20((", src)

  def test_a_clamped_sum_and_a_bias(self):
    """a sum that is read from its accumulator is a vector like any other one: the bias is added to it with one instruction"""
    for dt, acc, n in ((dtypes.int8, dtypes.int32, 32), (dtypes.int16, dtypes.int64, 256)):
      def e(*s, dt=dt): return Tensor.empty(*s, dtype=dt).int()
      y = ((e(72, n).matmul(e(n, 48), dtype=acc) + (1 << dt.bitsize)) >> dt.bitsize+1).cast(dtypes.int32).clip(dt.min, dt.max)
      src = _render((y + e(48)).clip(dt.min, dt.max).cast(dt), "xtensa-lx7-pie,1c")[-1]
      with self.subTest(dt.name):
        self.assertRegex(src, rf"ee\.srcmb\.s{dt.bitsize}\.qacc[^;]*ee\.vadds\.s{dt.bitsize}")
        self.assertNotIn("long long", src)

  def test_a_bias_is_prepared_once(self):
    """before the loop over the rows, for every block of channels, if it is known that no sum wraps. It does not change the order of the loops"""
    def e8(*s): return Tensor.empty(*s, dtype=dtypes.int8)
    def rows(add) -> str:
      sums = e8(56, 16).int().matmul(e8(16, 64).int(), dtype=dtypes.int32)
      return _render(((sums + add) >> 7).clip(-128, 127).cast(dtypes.int8), "xtensa-lx7-pie,1c")[-1]  # the one before stores the weights
    src = rows(Tensor.empty(64, dtype=dtypes.int16).int() + 64)
    self.assertEqual(re.findall(r"for \(int \w+ = 0; \w+ < (4|56);", src), ["4", "56", "4"])
    self.assertIn("1048575", src)
    self.assertNotIn("1048575", src[src.index("< 56;"):])
    self.assertEqual(re.findall(r"for \(int \w+ = 0; \w+ < (4|56);", rows(64)), ["56", "4"])

  def test_parts_of_a_sum_share_the_accumulator(self):
    """a sum over inputs that were joined is not saved between them, whether a part has a loop or not"""
    def e8(*s): return Tensor.empty(*s, dtype=dtypes.int8)
    for sizes in ((16, 32), (32, 16), (16, 24, 8), (16, 16)):
      with self.subTest(sizes=sizes):
        x, w = Tensor.cat(*[e8(56, n) for n in sizes], dim=1), e8(sum(sizes), 16)
        src = _render(((x.int().matmul(w.int(), dtype=dtypes.int32) + 128) >> 8).clip(-128, 127).cast(dtypes.int8), "xtensa-lx7-pie,1c")[-1]
        self.assertEqual(src.count("ee.srcmb.s8.qacc"), 1)
        self.assertNotIn("ee.st.qacc", src)

  def test_weights_in_the_order_of_the_loops(self):
    """what a vector of outputs needs is in a row in memory: with a step as large as the number of outputs every load is a miss of the cache"""
    for co in (16, 24, 40, 64, 256, 1280):  # 24 and 40: the last block is filled up
      with self.subTest(co=co), Context(DEV="NULL:ESP32S3:xtensa-lx7-pie,1c"):
        x, w = Tensor.empty(49, 64, dtype=dtypes.int8), Tensor.empty(64, co, dtype=dtypes.int8)
        srcs = _render(((x.int().matmul(w.int(), dtype=dtypes.int32) + 128) >> 8).clip(-128, 127).cast(dtypes.int8))
        src, = [s for s in srcs if "ee.vsmulas.s8.qacc" in s]  # another kernel may store the weights in a new order
        steps = [int(x) for block in src.split("{\n") for p in re.findall(r"(_p\d+) = \(const char\*\)\(\(data2_", block)
                 for x in re.findall(rf"%\[{p}\], (-?\d+)", block)]
        self.assertIn(16, steps)
        self.assertEqual([x for x in steps if abs(x) >= 64], [])

  def test_a_part_that_is_copied_has_no_sum(self):
    """one part of a joined output is a sum, the others are copied: no step of theirs calculates it, and no weights are stored for them"""
    def e8(*s): return Tensor.empty(*s, dtype=dtypes.int8)
    for sizes in ((256, 128), (128, 256), (64, 32), (32, 32)):
      for first in (False, True):
        with self.subTest(sizes=sizes, first=first):
          copied, co = sizes
          y = ((e8(100, 48).int().matmul(e8(co, 48).T, dtype=dtypes.int32) + 128) >> 8).clip(-128, 127).cast(dtypes.int8)
          srcs = _render(Tensor.cat(*([y, e8(100, copied)] if first else [e8(100, copied), y]), dim=1), "xtensa-lx7-pie,1c")
          sums, = [s for s in srcs if "ee.vsmulas.s8.qacc" in s]
          sizes_read = {int(n) for n in re.findall(r"data\d+_(\d+)", sums[:sums.index("{")])}
          self.assertEqual(sizes_read & {co*48, (copied+co)*48}, {co*48})  # of the weights

  def test_grouped_conv_no_bad_blocking(self):
    """grouped conv with group size < vector lanes must not block weights across groups"""
    x, w = Tensor.empty(1, 16, 8, 8, dtype=dtypes.int8), Tensor.empty(16, 4, 3, 3, dtype=dtypes.int8)
    y = ((x.int().conv2d(w.int(), groups=4, padding=1) >> 7).clip(-128, 127).cast(dtypes.int8)).permute(0, 2, 3, 1).contiguous()
    srcs = _render(y, "xtensa-lx7-pie,1c")
    self.assertEqual(len(srcs), 1)  # no bogus weight-blocking reorder kernel
    self.assertLess(len(srcs[0].splitlines()), 400)

  def test_large_sum_and_clamped_factor(self):
    """a sum too large for 20 bits is added up in parts that fit, 16 at once as the factors are int8. A clamped sum that is a factor stays in QACC"""
    def e8(*s): return Tensor.empty(*s, dtype=dtypes.int8)
    src = _render(((e8(32, 112).int().matmul(e8(112, 16).int(), dtype=dtypes.int32) + 256) >> 9).clip(-128, 127).cast(dtypes.int8),
                  "xtensa-lx7-pie,1c")[-1]
    self.assertIn("ee.vsmulas.s8.qacc", src)
    self.assertNotIn(".s16.qacc", src)
    # clamped sum used as a factor of a subsequent product (e.g. Swish / gated conv)
    s = ((e8(32, 16).int().matmul(e8(16, 16).int(), dtype=dtypes.int32) + 64) >> 7).clip(-128, 127).cast(dtypes.int8)
    y = ((s.int() * e8(32, 16).int() + 64) >> 7).clip(-128, 127).cast(dtypes.int8)
    src = _render(y, "xtensa-lx7-pie,1c")[-1]
    self.assertIn("ee.srcmb.s8.qacc", src)
    self.assertNotIn("__pie_qread_20((", src)

  def test_a_product_does_not_wait_for_its_factor(self):
    """an instruction that reads the register that the one before it has loaded waits one cycle: every product would take two"""
    def e8(*s): return Tensor.empty(*s, dtype=dtypes.int8)
    src, = _render(((e8(64, 32).int().matmul(e8(32, 16).int(), dtype=dtypes.int32) + 64) >> 7).clip(-128, 127).cast(dtypes.int8), "xtensa-lx7-pie,1c")
    def waits(src:str) -> list[tuple[str, str]]:
      lines = re.findall(r'"(ee\.[^"]*?)(?:\\n)?"', src)
      return [(a, b) for a, b in zip(lines, lines[1:]) if (m:=re.match(r"ee\.(?:vld\S*|vldbc\S*|\S+\.ld\.incp|\S+\.ld\.ip) (q\d)", a)) and
              m[1] in re.findall(r"q\d", b.split(".ld.")[-1].split("],", 1)[-1] if ".ld." in b else b.split(" ", 1)[-1])]
    self.assertEqual(len(re.findall(r"ee\.vsmulas\.s8\.qacc", src)), 16)
    self.assertGreater(len(re.findall(r"ee\.vsmulas\.s8\.qacc\.ld\.incp", src)), 12)
    self.assertEqual(waits(src), [])
    # with two loaded factors
    i16 = dtypes.int16
    src, = _render(Tensor.empty(6, 24, dtype=i16).matmul(Tensor.empty(10, 24, dtype=i16).T, dtype=dtypes.int32), "xtensa-lx7-pie,1c")
    self.assertIn("ee.vmulas.s16.accx.ld", src)
    self.assertEqual(waits(src), [])

  def test_loops_of_the_hardware(self):
    """an innermost loop of nothing but vector instructions has no branch, and each address is moved by the instruction that reads or writes"""
    def e8(*s): return Tensor.empty(*s, dtype=dtypes.int8)
    def body(src:str) -> list[str]: return re.findall(r'^ *"(\w[^"]*)\\n"$', src[src.index("loopgtz"):], re.M)
    arch = "xtensa-lx7-pie,1c"
    src, = _render(e8(64, 64).maximum(e8(64, 64)), arch)
    self.assertRegex(src, r"for \(int (\w+) = 0;.*{\n(    int .*\n)*    {\n[^{}]*loopgtz[^{}]*}\n    \1 = 256;\n  }")  # it ends after one step
    self.assertIn('[n]"r"(256)', src)
    self.assertEqual([x.split(" ")[0] for x in body(src)], ["ee.vld.128.ip", "ee.vld.128.ip", "ee.vmax.s8", "ee.vst.128.ip"])
    self.assertEqual([x.split(", ")[-1] for x in body(src) if ".ip" in x], ["16"]*3)
    # the pointer goes to the next row by an instruction of its own if that is too far for the one that reads: a sum over rows of 4096 bytes
    src, = _render(e8(32, 4096).int().sum(0).rshift(5).cast(dtypes.int8), arch)
    self.assertIn("for (", src)
    self.assertEqual([x for x in body(src) if x.startswith("add")][-1:], ["addmi %[_p0], %[_p0], 4096"], src)
    # what is padded are loops of their own, so there is no branch
    src, = _render(e8(64, 64).maximum(e8(64, 64)).pad((None, (16, 16))).contiguous(), arch)
    self.assertIn("ee.vmax.s8", src)
    self.assertNotIn("beqz", src)
    # not with a table or a division by the loop in it
    for src in _render(e8(256)[Tensor.empty(64, dtype=dtypes.int32)].contiguous(), arch): self.assertNotIn("loopgtz %[n]", src)
    # a loop body larger than Xtensa's 255-byte loopgtz immediate stays a C loop
    def big_loop(out, a, b):
      from tinygrad.uop.ops import AxisType, KernelInfo, Ops, UOp
      o, k_out, k_in, c = (UOp.range(n, i, t) for i, (n, t) in enumerate([(4, AxisType.WEAK), (4, AxisType.WEAK),
                                                                          (48, AxisType.UPCAST), (16, AxisType.UPCAST)]))
      s = (a[o*(4*48*16) + k_out*(48*16) + k_in*16 + c].cast(dtypes.int32) *
           b[k_out*(48*16) + k_in*16 + c].cast(dtypes.int32)).reduce(k_out, k_in, c, arg=Ops.ADD)
      return out[o].store(s).end(o).sink(arg=KernelInfo(opts_to_apply=()))
    with Context(DEV=f"NULL:ESP32S3:{arch}"):
      out = Tensor.empty(4, dtype=dtypes.int32).custom_kernel(e8(4*4*48*16), e8(4*48*16), fxn=big_loop)[0]
      src = next(u.arg for u in to_program(out.schedule_linear().src[0].body, ESP32S3Renderer()).src if u.op is Ops.SOURCE)
      self.assertNotIn("loopgtz %[n]", src)

  def test_accumulators_with_equal_values_share_them(self):
    """three sums in one step that begin with the same values: with a pointer for each of them there are too many for a loop of the hardware"""
    def scaled(shift:int) -> Tensor:
      x, w = (Tensor.empty(n, 16, dtype=dtypes.int8, device="ESP32S3") for n in (1152, 1))
      return rq(x.int()*w.int(), shift)
    def added(x:Tensor, y:Tensor) -> Tensor: return (x.int() + y.int()).clip(-128, 127).cast(dtypes.int8)
    src, = _render(added(added(scaled(7), scaled(7)), scaled(6)), "xtensa-lx7-pie,1c")
    self.assertEqual((src.count("ee.srcmb.s8"), src.count("loopgtz"), src.count("static const unsigned int")), (3, 1, 2))

  def test_lanes_of_a_lookup_are_factors(self):
    """what is looked up in a table is in a register: it is not stored to load each lane of it again"""
    t, x, w = (Tensor.empty(*s, dtype=dtypes.int8, device="ESP32S3") for s in ((256,), (1, 16, 16, 48), (16, 48, 1, 1)))
    src = _render(nhwc(rq(nchw(lut(t, x.bitcast(u8))).int().conv2d(w.int()))).contiguous(), "xtensa-lx7-pie,1c")[-1]
    self.assertEqual((src.count("ee.vsmulas.s8.qacc"), src.count("ee.vldbc.8"), "ee.ldxq.32" in src), (16, 0, True))

  def test_loops_of_a_sum_of_floats(self):
    """the hardware adds no floats: the steps of their sum are not unrolled for a loop of it"""
    x, w = Tensor.empty(64, 256, dtype=dtypes.int8, device="ESP32S3"), Tensor.empty(256, device="ESP32S3")
    src, = _render(((x.int() - 3).float()*w).sum(1), "xtensa-lx7-pie,1c")
    self.assertEqual(len(re.findall(r"for \(", src)), 2)

  def test_a_limit_for_one_lane_or_for_all(self):
    """a constant is the same value, whether it is written for each lane or once"""
    x, each, once = UOp.param(0, dtypes.int32, (8,)), UOp.stack(*[UOp.const(5, dtypes.int32)]*8), UOp.const(5, dtypes.int32)
    for a, b in itertools.product((each, once), repeat=2):
      self.assertEqual(esp32s3._min_max(a.alu(Ops.CMPLT, x).alu(Ops.WHERE, b, x)), (esp32s3.P.VMIN, (b, x)))
      self.assertEqual(esp32s3._min_max(a.alu(Ops.CMPLT, x).alu(Ops.WHERE, x, b)), (esp32s3.P.VMAX, (x, b)))

  def test_lanes_and_parts(self):
    """lanes in a row are a part of their vector, wherever they begin, and a part of a part is one of the vector"""
    from tinygrad.uop.ops import Ops, UOp
    v16 = UOp(Ops.SHRINK, src=(UOp.param(0, dtypes.int8, 64), UOp.const(0, dtypes.int32), UOp.const(16, dtypes.int32))).load()
    v16 = v16.alu(Ops.ADD, v16)
    s4 = esp32s3._stacked(UOp.stack(*(v16.index(UOp.const(12 + i, dtypes.int32)) for i in range(4))))
    self.assertEqual((s4.op, s4.src[0], *(x.arg for x in s4.src[1:])), (Ops.SHRINK, v16, 12, 4))
    self.assertIs(esp32s3._part(s4, 2, 2), esp32s3._part(v16, 14, 2))

  def test_qdone_ranges(self):
    """nested QACC (clamped depthwise conv fused into average pool): outer QINIT must stay before the pool loop"""
    x = Tensor.empty(1, 4, 4, 48, dtype=dtypes.int8)
    w = Tensor.empty(7, 7, 48, dtype=dtypes.int8)
    b = Tensor.empty(48, dtype=dtypes.int32)
    y = (((pool(x.int(), 7, 3) * w.permute(2, 0, 1).int()).sum((-1, -2)) + b + 16) >> 5).clip(-128, 127).cast(dtypes.int8).maximum(0)
    out = ((y.sum((1, 2), dtype=dtypes.int32) + 8) >> 4).clip(-128, 127).cast(dtypes.int8)
    src, = _render(out, "xtensa-lx7-pie")
    first_for = src.index("for (")
    self.assertIn("ee.ld.qacc_l.l.128.ip", src[:first_for])
    self.assertIn("ee.st.qacc_l.l.128.ip", src[:first_for])

  def test_post_reduce_mul_no_accx_spill(self):
    """a post-reduce product (like PReLU slope along C_out) must not trick the optimizer into upcasting C_out on an AMAC reduction"""
    x, w, b = Tensor.empty(64, 256, dtype=dtypes.int8), Tensor.empty(128, 256, dtype=dtypes.int8), Tensor.empty(128, dtype=dtypes.int32)
    s = Tensor.empty(128, dtype=dtypes.int8)
    y = ((x.matmul(w.T, dtype=dtypes.int32) + b + 64) >> 7).clip(-128, 127).cast(dtypes.int8)
    src, = _render(_qprelu(y, s, shift=7), "xtensa-lx7-pie,1c")
    self.assertIn("ee.vmulas.s8.accx", src)
    self.assertNotIn("wur.accx_0", src)
    self.assertLess(src.count("rur.accx_0"), 4)

  def test_accumulator_is_read_after_its_sum(self):
    """there is only one: two sums follow each other, and one of them in a step of the other one is the only reason to store it, once"""
    x, w, k = Tensor.empty(63, 32, dtype=i8).int(), Tensor.empty(32, 24, dtype=i8).int(), Tensor.empty(32, dtype=i8).int()
    def stores(t:Tensor) -> int: return _render(t)[-1].count("ee.st.qacc_l.l.128.ip %[")
    self.assertEqual(stores(rq(x.matmul(w))), 0)
    self.assertEqual(stores(rq(rq(x*k).int().matmul(w[:, :16]))), 2)  # what it starts with, and what it has after a step

  def test_partial_stores_call_nothing(self):
    """gcc does not know which vector registers are in use, so a function that it calls, like memcpy/memset, could overwrite them"""
    src, = _render((Tensor.empty(3, 37, dtype=dtypes.int8)[:, 8:].int() * 2).clip(-128, 127).cast(dtypes.int8))
    self.assertRegex(src, r"ee\.vst\.(l\.64|128)\.ip")
    if _xtensa_gcc() is not None:
      # a kernel for an export is static, without these flags nothing of it is in the program
      elf = ESP32S3Compiler().link(src, "-fkeep-static-functions -Wl,--no-gc-sections")
      self.assertNotIn(b"memcpy", elf)
      self.assertNotIn(b"memset", elf)

i8, i16, i32, i64, u8 = dtypes.int8, dtypes.int16, dtypes.int32, dtypes.int64, dtypes.uint8
def I(*s, lo=-128, hi=128, dt=np.int8, seed=0): return np.random.default_rng(seed + sum(s)).integers(lo, hi, s, dtype=dt)
def I16(*s, lim=32768, seed=0): return I(*s, lo=-lim, hi=lim, dt=np.int16, seed=seed)
def full(v, *s, dt=np.int8): return np.full(s, v, dtype=dt)
def updown(n, k=16): return np.where(np.arange(n)[:, None] < n // 2, full(100, n, k), full(-100, n, k))  # the sum goes far up and comes back
GATE, U8 = np.array([[True], [False], [True], [False]]), I(256, lo=0, hi=256, dt=np.uint8, seed=9)

def rq(y, s=7, dt=i8, half=True): return ((y + (1 << s-1) if half else y) >> s).clip(dt.min, dt.max).cast(dt)
def joined(sh:int): return lambda w, b, *xs: rq(Tensor.cat(*xs, dim=1).matmul(w, dtype=i32) + b, sh)
def nchw(x): return x.permute(0, 3, 1, 2)
def nhwc(x): return x.permute(0, 2, 3, 1)
def lut(t, x): return Tensor(t.uop.index(x.uop))
def pool(x, k, pad=0, val=0, stride=1):
  return nchw(x.pad(((0, 0), (pad, pad), (pad, pad), (0, 0)), value=val) if pad else x)._pool((k, k), stride, 1).permute(0, 2, 3, 1, 4, 5)
def qconv(x, w, pad=0, shift=7, val=0, clip=True):  # w: kh kw ci co
  (n, h, wd, ci), (kh, kw, _, co) = x.shape, w.shape
  xp = x.pad(((0, 0), (pad, pad), (pad, pad), (0, 0)), value=val) if pad else x
  cols = nchw(xp)._pool((kh, kw), 1, 1).permute(0, 2, 3, 4, 5, 1).reshape(n, -1, kh*kw*ci)
  y = cols.matmul(w.reshape(kh*kw*ci, co), dtype=i32).reshape(n, h+2*pad-kh+1, wd+2*pad-kw+1, co)
  return rq(y, shift) if clip else (y >> shift).cast(i8)

# the cases of TestVectorValues that no kernel has vector code for. A case that had it only gets here if the hardware is the reason:
# cat3, store_cat_short: no row is stored at a multiple of 8 bytes. dot_mod, dot_shr: no instruction for a factor. dot_halves_8: 4 bytes of a register
SCALAR = """
cat3 dot_halves_8 dot_mod_8 dot_mod_24 dot_mod_40 dot_shr_8 dot_shr_24 dot_shr_40 float_to_i64 i16_mul_wrap pad_store round_shr_f2
softmax store_cat_short u8i16_neg u8i16_shl u8i16_sub
""".split()

@unittest.skipUnless(Device.DEFAULT == "ESP32S3", "needs DEV=MOCK+ESP32S3 (QEMU) or a board")
class TestVectorValues(unittest.TestCase):
  def same(self, name, f, *xs, want=None):
    """the values of the CPU backend, or these, and vector code"""
    with self.subTest(name):
      if want is None:
        with Context(DEV="CPU"): want = f(*[Tensor(x, device="CPU").realize() for x in xs]).numpy()
      ts = [Tensor(x).realize() for x in xs]
      codes = [to_program(c.body, Device[Device.DEFAULT].renderer).src[2].arg for c in f(*ts).schedule_linear().src]
      np.testing.assert_array_equal(f(*ts).numpy(), want)
      self.assertEqual(any("ee." in x for x in codes), name not in SCALAR, "only scalar code, or it has vector code now and leaves SCALAR")

  def test_wrapping(self):
    """what does not fit in the type wraps around, the instructions saturate"""
    case = self.same
    case("add_i8_wrap", lambda a, b: a + b, I(64), I(64, seed=1))
    case("add_i8_100", lambda a, b: a + b, full(100, 64), full(100, 64))
    case("add_i16_wrap", lambda a, b: a + b, I16(64), I16(64, seed=1))
    case("sub_i8_wrap", lambda a, b: a - b, I(64), I(64, seed=1))
    case("mul_i8_wrap", lambda a, b: a * b, I(64), I(64, seed=1))
    case("mul_i16_wrap", lambda a, b: a * b, I16(64), I16(64, seed=1))
    big = [I(64, lo=-2**31, hi=2**31, dt=np.int32, seed=k) for k in range(2)]
    big[0][:4], big[1][:4] = (2**31-1, -2**31, -2**31, 2**31-1), (1, -1, -2**31, 2**31-1)
    case("add_i32_wrap", lambda a, b: a + b, *big)
    case("add_i32_wrap_shr", lambda a, b: ((a + b + 32) >> 25).clip(-60, 60).cast(i8), *big)
    case("shl_i8_wrap", lambda a: a.lshift(1), I(64))
    case("shl_i16_wrap", lambda a: a.lshift(3), I16(64))
    case("add_const_wrap", lambda a: a + 100, I(64))
    case("neg_i8", lambda a: -a, I(64))
    case("cast_i32_i8", lambda a: (a.int() * 3).cast(i8), I(64))
    case("cast_i32_i8_add", lambda a, b: (a.int() + b.int()).cast(i8), I(64), I(64, seed=1))
    case("shr_nocast", lambda a, b: (a.int() * b.int() >> 3).cast(i8), I(64), I(64, seed=1))
    case("conv_noclip", lambda x, w: qconv(x, w, shift=3, clip=False), I(1, 4, 4, 16), I(1, 1, 16, 16, seed=1))
    case("float_cast", lambda a: a.int().float().cast(i32), I(64))
    case("float_to_i64", lambda a: a.cast(i64).rshift(2).clip(-128, 127).cast(i8), I16(64, lim=300).astype(np.float32))
    case("u8_add", lambda a, b: a + b, I(64, lo=0, hi=256, dt=np.uint8), I(64, lo=0, hi=256, dt=np.uint8, seed=2))
    case("u8_max", lambda a, b: a.maximum(b), I(64, lo=0, hi=256, dt=np.uint8), I(64, lo=0, hi=256, dt=np.uint8, seed=2))
    case("u8_lt", lambda a, b, c, d: (a < b).where(c, d), I(64, lo=0, hi=256, dt=np.uint8), I(64, lo=0, hi=256, dt=np.uint8, seed=2), I(64, seed=3),
         I(64, seed=4))
    case("u8_i8_cmp", lambda a, c, d: (a < 100).where(c, d), I(64, lo=0, hi=256, dt=np.uint8), I(64, seed=3), I(64, seed=4))

  def test_wrapping_uint8_in_int16(self):
    """a lane of int16 has room for the exact value of an operation of uint8, but it wraps around too. The constant -1 is 255 there"""
    a, b, c, d = I(64, lo=0, hi=256, dt=np.uint8, seed=1), I(64, lo=0, hi=256, dt=np.uint8, seed=2), I16(64, seed=3), I16(64, seed=4)
    def case(name, f): self.same(name, lambda a, b, c, d: f(a, b).where(c, d), a, b, c, d)
    case("u8i16_add", lambda a, b: a + b < 100)
    case("u8i16_sub", lambda a, b: a - b < 100)
    case("u8i16_mul", lambda a, b: a * b < 100)
    case("u8i16_shl", lambda a, b: a.lshift(2) < b)
    case("u8i16_neg", lambda a, b: -a < b)
    case("u8i16_add_shr", lambda a, b: (a + b).rshift(1) < 60)
    case("u8i16_or", lambda a, b: a | -2 < b)
    case("u8i16_xor", lambda a, b: a ^ -2 < b)
    case("u8i16_max", lambda a, b: a.maximum(b) < 100)
    case("u8i16_not", lambda a, b: a.bitwise_not() < b)
    self.same("u8i16_where", lambda a, b, c, d: ((c < 3).where(a, -1) < b).where(c, d), a, b, c, d)
    self.same("u8i16_sum", lambda a, c: ((a & 1).sum(0, dtype=u8) - 5 < 20).where(c, 0), a.reshape(4, 16), c[:16])
    self.same("u8i16_table", lambda t, a, b: lut(t, a + b).cast(i16), I(256), a, b)
    self.same("u8_where_const", lambda a, c: (c < 3).where(a, -1), a, I(64, seed=5))

  def test_what_has_wrapped_is_used(self):
    """a value that wraps around in a small type is not the exact one in the sums, products and comparisons that it goes into"""
    for (dt, lo, hi), op, n in itertools.product([("int8", -128, 128), ("int16", -32768, 32768)], (operator.add, operator.mul), (8, 20)):
      a, b = (np.random.RandomState(seed).randint(lo, hi, (4, n)).astype(dt) for seed in (1, 2))
      x, y, w = Tensor(a).realize(), Tensor(b).realize(), (small:=op(a.astype(np.int32), b.astype(np.int32)).astype(dt)).astype(np.int32)
      v = op(x.int(), y.int()).cast(getattr(dtypes, dt))
      for name, got, want in (("plus", v.int() + x.int(), w + a), ("times", v.int()*(y.int() >> 8), w*(b.astype(np.int32) >> 8)),
                              ("sum", v.int().sum(1), w.sum(1)), ("xor", v ^ x, small ^ a),
                              ("limit", v.int().maximum(y.int()), np.maximum(w, b)), ("minus", y.int() - v.int(), b - w)):
        with self.subTest(type=dt, op=op.__name__, n=n, used=name): np.testing.assert_array_equal(got.contiguous().numpy(), want)

  def test_conditions(self):
    """one value of a bool buffer for a whole vector, or one for each lane"""
    case = self.same
    case("bool_where", lambda c, a, b: c.where(a, b), np.array([[True], [False]]), I(2, 32), I(2, 32, seed=1))
    case("bool_where4", lambda c, a, b: c.where(a, b), np.array([[False], [True], [False], [True]]), I(4, 16), I(4, 16, seed=1))
    case("bool_where_vec", lambda c, a, b: c.where(a, b), I(4, 16, lo=0, hi=2) != 0, I(4, 16), I(4, 16, seed=1))
    case("bool_gate_matmul", lambda c, a, w: rq(c.where(a, 0).matmul(w, dtype=i32)), GATE, I(4, 32), I(32, 16, seed=1))
    case("bool_gate_exact", lambda c, a, w: c.where(a, 0).matmul(w.T, dtype=i32), GATE, I(4, 32), I(8, 32, seed=1))

  def test_bool_to_int(self):
    """True is 1, a mask of the instructions is -1"""
    a, b, x = I(64, lo=-5, hi=5), I(64, lo=-5, hi=5, seed=1), I16(64)
    for dt in ("int8", "uint8", "int16", "int32"):
      self.same(f"lt_const_{dt}", lambda a, dt=dt: (a < 3).cast(dt), a)
      self.same(f"lt_{dt}", lambda a, b, dt=dt: (a < b).cast(dt), a, b)
      self.same(f"ne_{dt}", lambda a, dt=dt: (a != 3).cast(dt), a)
      self.same(f"and_{dt}", lambda a, x, dt=dt: ((a < 3) & (x < 5)).cast(dt), a, x)
    self.same("lt_add", lambda a, b: (a < b).cast(i8) + b, a, b)
    self.same("lt_sum", lambda a, b: (a < b).cast(i8).sum(dtype=i32), a, b)

  def test_bias(self):
    """a bias that does not fit in a lane, or only with the sum"""
    case = self.same
    case("bias_big", lambda x, w, b: rq(x.matmul(w, dtype=i32) + b, 13, half=False), full(0, 4, 16), I(16, 16), full(600000, 16, dt=np.int32))
    case("bias_big_neg", lambda x, w, b: rq(x.matmul(w, dtype=i32) + b, 13, half=False), I(4, 16), I(16, 16), full(-900000, 16, dt=np.int32))
    case("bias_small", lambda x, w, b: rq(x.matmul(w, dtype=i32) + b, 9), I(4, 16), I(16, 16), I(16, lo=-5000, hi=5000, dt=np.int32))
    case("bias_i32_max", lambda x, w, b: rq(x.matmul(w, dtype=i32) + b, 18), full(127, 4, 16), full(127, 16, 16),
         full(2 ** 31 - 1 - 300000, 16, dt=np.int32))
    case("bias_i16layer", lambda x, w, b: rq(x.int().matmul(w.int(), dtype=i64) + b, 15, i16), I16(4, 16, lim=3000), I16(16, 16, lim=3000),
         I(16, lo=-10 ** 8, hi=10 ** 8, dt=np.int32))

  def test_any_bias(self):
    """nobody knows its values: they may not fit in a lane, or the sum wraps around. It is added to what the accumulator has"""
    lo, hi = -2**31, 2**31-1
    for n in (24, 48):
      x, w, most = I(12, n), I(n, 16, seed=1), n << 14
      x[:2], w[:, :2] = [[127], [-128]], [127, -128]
      wraps = np.where((s:=x[2].astype(int) @ w) > 0, hi, lo) - s + np.arange(-8, 8)
      edges = [lo, hi, lo + most, lo + most - 1, hi - most, hi - most + 1, 2**19, 2**19 - 1, -2**19, -2**19 - 1, 600000, -600000, most, -most, 0, -1]
      for name, b in (("wraps", wraps), ("edges", np.array(edges))):
        for kind, f in (("round", rq), ("relu", lambda y: (y >> 6).clip(0, 127).cast(i8))):
          def model(x:Tensor, w:Tensor, b:Tensor, f=f) -> Tensor: return f(x.matmul(w, dtype=i32) + b)
          xs = (x, w, b.clip(lo, hi).astype(np.int32))
          self.same(f"{name}_{kind}_{n}", model, *xs)
          self.assertRegex("".join(_render(model(*map(Tensor, xs)))), "ee.vs?mulas.s8.qacc")

  def test_a_loop_that_is_too_long(self):
    """a lane has no room for the products of all steps of the one loop there is: some of its steps are a loop of their own"""
    for n in (96, 150, 192):  # by columns: the steps are not next to each other in memory
      model, xs = lambda a, b: rq(a.permute(1, 0).matmul(b, dtype=i32), 11), (I(n, 16), I(n, 32, seed=1))
      self.same(f"columns_{n}", model, *xs)
      self.assertIn("ee.vmulas.s8.qacc", "".join(_render(model(*map(Tensor, xs)))))

  def test_dot_of_calculated_factors(self):
    """the accumulator adds up all lanes of the registers: half a register that is calculated, not loaded, has something in the other half"""
    for n in (8, 24, 40):
      a, b, p, q = I(3, n), I(3, n, seed=1), I16(3, n), I16(3, n, seed=1)
      def case(name, f, *xs, n=n): self.same(f"{name}_{n}", lambda *ts: f(*ts).sum(1, dtype=i32), *xs)
      case("dot_clip", lambda a, b: (a.int() + 1).clip(-128, 127) * (b.int() + 1).clip(-128, 127), a, b)
      case("dot_clip_load", lambda a, b: (a.int() + 1).clip(-128, 127) * b.int(), a, b)
      case("dot_xor", lambda a, b: (a ^ 5).int() * (b ^ 9).int(), a, b)
      case("sum_xor", lambda a: (a ^ 5).int(), a)
      case("dot_halves", lambda a, n=n: (a[:, :n//2].int() + 1) * (a[:, n//2:].int() + 1), a)
      case("dot_i16", lambda p, q: (p >> 1).int() * (q >> 1).int(), p >> 4, q >> 4)
      # there is no instruction for one of the factors
      case("dot_mod", lambda a, b: (a.int() % 3) * b.int(), a, b)
      case("dot_shr", lambda a, b, c: (a.bitcast(dtypes.uint8) >> c.bitcast(dtypes.uint8)).int() * b.int(), a, b, I(3, n, lo=0, hi=8, seed=2))

  def test_values_in_between(self):
    """a value that does not fit is not cut before it is used"""
    case = self.same
    case("residual", lambda x, w, s: ((x.matmul(w, dtype=i32) >> 7) + s).clip(-128, 127).cast(i8), I(4, 16, lo=60), I(16, 16, lo=60),
         I(4, 16, lo=-128, hi=-60, seed=2))
    case("residual_rnd", lambda x, w, s: ((x.matmul(w, dtype=i32) >> 7) + s).clip(-128, 127).cast(i8), I(4, 16), I(16, 16), I(4, 16, seed=2))
    case("and_unfit", lambda a, b: (a.int() + b.int() & 15).cast(i8), I(64), I(64, seed=1))
    case("or_unfit", lambda a, b: (a.int() + b.int() | 15).clip(-128, 127).cast(i8), I(64), I(64, seed=1))
    case("xor_unfit", lambda a, b: (a.int() * 3 ^ b.int()).clip(-128, 127).cast(i8), I(64), I(64, seed=1))
    case("mul_factor_unfit", lambda a, b, c: rq((a.int() * b.int() >> 4) * c.int(), 9), I(64), I(64, seed=1), I(64, seed=2))
    case("cmp_unfit", lambda a, b, c: (a.int() * b.int() >> 5 < c.int()).where(a, b), I(64), I(64, seed=1), I(64, seed=2))
    case("where_unfit_add", lambda a, b, c: ((a < b).where(a.int() * 2, b.int() * 2) + c.int()).clip(-128, 127).cast(i8), I(64), I(64, seed=1),
         I(64, seed=2))
    case("shl_unfit", lambda a, b, c: ((a.int() * b.int() >> 5).lshift(1) + c).clip(-128, 127).cast(i8), I(64), I(64, seed=1), I(64, seed=2))
    case("max_unfit_add", lambda a, b, c: ((a.int() * b.int() >> 5).maximum(0) + c).clip(-128, 127).cast(i8), I(64), I(64, seed=1), I(64, seed=2))
    case("prelu_unclipped", lambda a, b, c: ((y := (a.int() * b.int() >> 5)) < 0).where(y >> 2, y).clip(-128, 127).cast(i8), I(64), I(64, seed=1),
         I(64, seed=2))

  def test_average_pools(self):
    """what is outside of the image does not count, also in a last vector that is not full"""
    case = self.same
    for ch in (16, 24, 32, 40):
      for pad in (0, 1):
        case(f"avg_{ch}_{pad}", lambda x, pad=pad: rq(pool(x.int(), 3, pad).sum((-1, -2)), 3), I(1, 6, 5, ch))
    # two loops of the sum have parts outside of the image
    def wide(x): return pool(x, 3, 1).pad(((0, 0), (0, 0), (0, 0), (0, 0), (1, 1), (1, 1)))[..., 1:, 1:]
    case("avg_2d_ends", lambda x: rq(wide(x).sum((-1, -2), dtype=i32), 3), I(1, 3, 3, 16))
    case("avg_i8pad", lambda x: rq(pool(x, 3, 1).sum((-1, -2), dtype=i32), 3, half=False), I(1, 6, 5, 24))
    case("avg_i16", lambda x: rq(pool(x, 3, 1).sum((-1, -2), dtype=i64), 3, i16), I16(1, 6, 5, 20, lim=3000))

  def test_max_pools(self):
    """the value of the padding counts"""
    case = self.same
    for ch in (16, 24, 32):
      for val in (0, -128, -5, 3):
        case(f"maxpad_{ch}_{val}", lambda x, val=val: pool(x, 3, 1, val).max((-1, -2)), full(-7, 1, 6, 5, ch))
      case(f"maxpad_rnd_{ch}", lambda x: pool(x, 3, 1, 0).max((-1, -2)), I(1, 6, 5, ch, lo=-128, hi=2))
    case("maxpool_after", lambda x: pool(x.maximum(-20), 3, 1, -128).max((-1, -2)), I(1, 6, 5, 16))
    case("maxpool_5", lambda x: pool(x, 5, 2, -128).max((-1, -2)), I(1, 8, 8, 16))
    case("maxpool_7", lambda x: pool(x, 7, 3, -128).max((-1, -2)), I(1, 8, 8, 16))
    case("maxpool_i16", lambda x: pool(x, 3, 1, 0).max((-1, -2)), I(1, 6, 5, 16, lo=-3000, hi=1, dt=np.int16))

  def test_tables(self):
    """a lookup that is padded or one part of a concat reads nothing outside of its index"""
    case = self.same
    case("lut", lambda t, x: lut(t, x.bitcast(u8)), I(256), I(4, 16))
    case("lut_pad", lambda t, x: lut(t, x.bitcast(u8)).pad(((1, 1), (0, 0))), I(256, lo=1), I(4, 16))
    case("lut_padh", lambda t, x: lut(t, x.bitcast(u8)).pad(((1, 1), (16, 0))), I(256, lo=1), I(4, 16))
    case("lut_cat", lambda t, x, y: lut(t, x.bitcast(u8)).cat(lut(t, y.bitcast(u8)), dim=0), I(256), I(4, 16), I(4, 16, seed=5))
    case("lut_cath", lambda t, x, y: lut(t, x.bitcast(u8)).cat(lut(t, y.bitcast(u8)), dim=1), I(256), I(4, 16), I(4, 16, seed=5))
    case("lut_i16", lambda t, x: lut(t, x.int() + 32784 >> 5), I16(2049), np.linspace(-32768, 32767, 64).astype(np.int16))
    case("lut_i16_pad", lambda t, x: lut(t, x.int() + 32784 >> 5).reshape(4, 16).pad(((1, 1), (0, 0))), I16(2049),
         np.linspace(-32768, 32767, 64).astype(np.int16))
    case("lut_conv", lambda t, x, w: lut(t, rq(x.matmul(w, dtype=i32)).bitcast(u8)), I(256), I(4, 16), I(16, 16, seed=5))

  def joined_inputs(self, sh:int):
    for sizes in ((16, 32), (32, 16), (32, 48, 64), (5, 40), (16, 256, 16)):
      bias, xs = I(32, lo=-9000, hi=9000, dt=np.int32), [I(6, x, seed=x) for x in sizes]
      self.same(f"cat_{sizes}_{sh}", joined(sh), I(sum(sizes), 32), bias, *xs)
  def test_joined_inputs(self): self.joined_inputs(7)
  def test_joined_inputs_with_a_larger_shift(self): self.joined_inputs(11)

  def test_a_part_that_no_step_reads(self):
    """two groups of a convolution have other parts of its joined input: which ones is known for each lane, not for all of a vector"""
    def f(x, y, w):
      x = nchw(x).pad(((0, 0), (0, 0), (0, 2), (1, 1)))
      return rq(x.cat(x, y, dim=1).int().conv2d(w.int(), groups=2))
    self.same("groups_of_joined", f, I(1, 6, 6, 8), I(1, 4, 8, 8), I(32, 10, 1, 1))

  def test_parts_of_a_sum(self):
    """inputs that follow each other: joined with the largest values, or the halves of one"""
    for sizes in ((16, 32), (32, 16), (32, 48, 64), (5, 40), (16, 256, 16)):
      self.same(f"cat_extreme_{sizes}", joined(9), full(-128, sum(sizes), 32), full(0, 32, dt=np.int32),
                *[full(-128 if i % 2 else 127, 6, x) for i, x in enumerate(sizes)])
    self.same("cat_of_split", lambda x, w: rq(Tensor.cat(*x.split(16, dim=1), dim=1).matmul(w, dtype=i32)), I(6, 32), I(32, 32))
    self.same("cat_of_halves", lambda x, w: rq(x[:, :32].cat(x[:, 32:], x[:, 32:], dim=1).matmul(w, dtype=i32)), I(6, 64), I(96, 16))
    for n in (30, 40, 45, 100):
      x, w = I(5, n), I(7, n)
      # not the values of the CPU backend: clang 20 for x86_64 gets 5 of those with n=30 wrong, without -fno-slp-vectorize
      want = np.clip((x.astype(np.int32) @ w.T.astype(np.int32) + 128) >> 8, -128, 127)
      self.same(f"rest_{n}", lambda x, w: rq(x.matmul(w.T, dtype=i32), 8), x, w, want=want)
    self.same("heads", lambda x, y: rq(x.permute(0, 2, 1).matmul(y, dtype=i32), 8), I(2, 32, 50), I(2, 32, 48))

  def test_rows_of_a_sum(self):
    """sums over rows that start anywhere"""
    case = self.same
    for n in (4, 5, 9):
      case(f"taps_unal_{n}", lambda w, x, n=n: rq((w.int() * x[3:3 + 16 * n].reshape(n, 16).int()).sum(0)), I(n, 16), I(200, seed=1))
      case(f"taps_al_{n}", lambda w, x, n=n: rq((w.int() * x[16:16 + 16 * n].reshape(n, 16).int()).sum(0)), I(n, 16), I(200, seed=1))
      case(f"taps_rev_{n}", lambda w, x, n=n: rq((x[3:3 + 16 * n].reshape(n, 16).int() * w.int()).sum(0)), I(n, 16), I(200, seed=1))
    case("dw_conv", lambda x, w: rq((pool(x.int(), 3, 1) * w.permute(2, 0, 1).int()).sum((-1, -2)), 8), I(1, 6, 5, 16), I(3, 3, 16, seed=1))
    case("dw_conv24", lambda x, w: rq((pool(x.int(), 3, 1) * w.permute(2, 0, 1).int()).sum((-1, -2)), 8), I(1, 6, 5, 24), I(3, 3, 24, seed=1))
    case("dw_conv_stack", lambda x, w, t: rq((pool(x.int(), 3, 1) * w.permute(2, 0, 1).int()).sum((-1, -2)), 8).maximum(t), I(1, 6, 5, 16),
         I(3, 3, 16, seed=1), I(16, seed=9))

  def test_convs_of_small_images(self):
    """all of them have padding, some have nothing else"""
    case = self.same
    for h in (1, 2, 3):
      for ch in (16, 32):
        case(f"conv_h{h}_{ch}", lambda x, w: qconv(x, w, 1, 10), I(1, h, 6, ch), I(3, 3, ch, 16, seed=1))
    case("conv_w1", lambda x, w: qconv(x, w, 1, 10), I(1, 6, 1, 16), I(3, 3, 16, 16, seed=1))
    case("conv_1x1img", lambda x, w: qconv(x, w, 1, 10), I(1, 1, 1, 16), I(3, 3, 16, 16, seed=1))

  def test_channels_of_convs(self):
    """also those that fill no vector"""
    case = self.same
    for ch in (3, 8, 17, 24):
      case(f"conv_ch{ch}", lambda x, w: qconv(x, w, 1, 10), I(1, 4, 5, ch), I(3, 3, ch, 16, seed=1))
    for co in (5, 8, 16, 24, 40):
      case(f"conv_co{co}", lambda x, w: qconv(x, w, 1, 10), I(1, 4, 5, 16), I(3, 3, 16, co, seed=1))

  def test_padded_convs(self):
    case = self.same
    case("conv_padval", lambda x, w: qconv(x, w, 1, 10, val=-110), I(1, 4, 5, 16), I(3, 3, 16, 16, seed=1))
    case("conv5x5", lambda x, w: qconv(x, w, 2, 11), I(1, 7, 6, 16), I(5, 5, 16, 16, seed=1))
    case("conv5x5_96", lambda x, w: qconv(x, w, 2, 12), full(127, 1, 3, 3, 96), full(100, 5, 5, 96, 16))
    case("conv3x3_64", lambda x, w: qconv(x, w, 1, 11), full(-128, 1, 5, 5, 64), I(3, 3, 64, 32, lo=100, seed=1))

  def test_int16(self):
    """a sum of int32 wraps around, one of int64 does not"""
    case = self.same
    case("i16_wrap_sum", lambda a, b: ((a.int() * b.int()).sum(0) >> 15).clip(-32768, 32767).cast(i16), full(30000, 4, 16, dt=np.int16),
         full(30000, 4, 16, dt=np.int16))
    case("i16_sum64", lambda a, b: ((a.int() * b.int()).sum(0, dtype=i64) >> 15).clip(-32768, 32767).cast(i16), full(30000, 4, 16, dt=np.int16),
         full(30000, 4, 16, dt=np.int16))
    case("i16_mm", lambda a, b: (a.int() @ b.int() >> 15).clip(-32768, 32767).cast(i16), I16(4, 16), I16(16, 16, seed=1))
    case("i16_mm_small", lambda a, b: (a.int() @ b.int() >> 12).clip(-32768, 32767).cast(i16), I16(4, 16, lim=3000), I16(16, 16, lim=3000, seed=1))
    case("i16_mul_wrap", lambda a, b, c: (a.int() * b.int() * c.int() >> 12).clip(-32768, 32767).cast(i16), I16(64, lim=3000),
         I16(64, lim=3000, seed=1), I16(64, lim=3000, seed=2))

  def test_half_a_vector_in_a_loop_of_the_hardware(self):
    """an instruction that loads 8 bytes leaves the upper half of its register as it was: that has to be 0 when a sum takes all of it"""
    case = self.same
    case("conv_3x2_c20", lambda x, w: nhwc(nchw(x).int().conv2d(w.int(), stride=2)).contiguous(), I(1, 6, 4, 20), I(12, 20, 3, 2, seed=1))

  def test_products_of_twice_the_size(self):
    """a product or a value in a type of two or four times the size, without a sum around it"""
    case, U16 = self.same, I(64, lo=0, hi=65536, dt=np.uint16)
    case("mul_i8_i32", lambda a, b: a.int() * b.int(), I(64), I(64, seed=1))
    case("mul_i8_i32_min", lambda a, b: a.int() * b.int(), full(-128, 64), full(-128, 64))
    case("mul_u8_i32", lambda a, b: a.int() * b.int(), U8[:64], U8[64:128])
    case("mul_i16_i32", lambda a, b: a.int() * b.int(), I16(64), I16(64, seed=1))
    case("mul_i8_i16", lambda a, b: a.cast(i16) * b.cast(i16), I(64), I(64, seed=1))
    case("mul_i8_i32_const", lambda a: a.int() * -77, I(64))
    case("mul_i8_i32_value", lambda a, b: a.int() * b.int(), I(4, 16), I(4, 1, seed=1))
    case("mul_u16_i32", lambda a, b: a.int() * b.int(), U16 // 2, U16[::-1] // 2)
    case("add_i8_i32", lambda a, b, c: a.int() * b.int() + c, I(64), I(64, seed=1), I(64, lo=-2**31, hi=2**31, dt=np.int32, seed=2))
    # C calculates them with int
    case("mul_i8_i8_cast", lambda a, b: (a * b).int(), I(64), I(64, seed=1))
    case("mul_i16_i16_cast", lambda a, b: (a * b).int(), I16(64), I16(64, seed=1))
    case("cast_i8_i32", lambda a: a.int().contiguous(), I(64))
    case("cast_u16_i32", lambda a: a.int().contiguous(), U16)
    case("mm_33", lambda a, b: a.int() @ b.int(), I(4, 33), I(33, 16, seed=1))
    # partial i8->i16 slices (4 lanes out of 16) stay scalar and bit-exact (no mis-indexed VZIP)
    for name, sl in (("cast_i8_i16_slice4", slice(12, 16)), ("cast_i8_i16_slice4_mid", slice(4, 8))):
      with self.subTest(name):
        a = I(4, 16)
        np.testing.assert_array_equal(Tensor(a)[:, sl].cast(i16).contiguous().numpy(), a[:, sl].astype(np.int16))
    # nested QACC: clamped 7x7 depthwise conv fused directly into 4x4 average pool
    case("nested_qacc_dwconv_pool",
         lambda x, w, b: rq(rq((pool(x.int(), 7, 3) * w.permute(2, 0, 1).int()).sum((-1, -2)) + b, 5).maximum(0).sum((1, 2), dtype=i32), 4),
         I(1, 4, 4, 48), I(7, 7, 48, seed=1), I(48, lo=-200, hi=200, dt=np.int32, seed=2))

  def test_small_types_of_a_sum(self):
    """a sum of int16 or int8 wraps around, also if it is cast to int32 before the shift. If it can not, it has vector code"""
    case, x, w = self.same, I(4, 64, lo=90), I(64, 16, lo=90)
    case("sum16_wrap", lambda x, w: rq(x.matmul(w, dtype=i16).int()), x, w)
    case("sum16_add_wrap", lambda x, w: rq(x.matmul(w, dtype=i16)), x, w)
    case("sum16_long_wrap", lambda x, w: rq(x.matmul(w, dtype=i16).int()), I(4, 512), I(512, 16))
    case("sum16_pool_wrap", lambda x: rq(x.sum(0, dtype=i16).int(), 9), I(512, 16, lo=100))
    # C calculates with int, what is not stored in between is not cut to the small type. So the CPU backend has other values than NumPy
    x16, w16 = I16(4, 16), I16(16, 16, seed=1)
    sums = np.einsum("ij,jk->ik", np.clip(x16, -100, 100).astype(np.int64), w16).astype(np.int16).astype(np.int32)
    case("sum16_i16_wrap", lambda x, w: rq(x.clip(-100, 100).matmul(w, dtype=i16).int(), 3, i16), x16, w16, want=(sums+4 >> 3).astype(np.int16))
    case("sum8_wrap", lambda x: rq(x.sum(0, dtype=i8).int(), 1), x8:=I(5, 16), want=x8.sum(0, dtype=np.int8).astype(np.int32)+1 >> 1)
    case("sum16_fits", lambda x, w: rq((x & 3).matmul(w, dtype=i16).int(), 5), I(4, 64), I(64, 16, seed=1))
    case("sum16_pool_fits", lambda x: rq(x.sum(0, dtype=i16).int(), 6), I(64, 16, lo=100))

  def test_long_sums(self):
    """sums that need the pieces of QSPLIT, with every shift"""
    case = self.same
    for sh in (4, 5, 6, 7, 9):
      for n in (128, 512, 1024):
        case(f"updown_s{sh}_{n}", lambda x, w, sh=sh: rq(x.matmul(w, dtype=i32), sh), full(120, 2, n), updown(n))
    case("wide_cut", lambda x, w: rq(x.matmul(w, dtype=i32), 9), I(4, 1024), I(1024, 32, seed=1))
    case("wide_max", lambda x, w: rq(x.matmul(w, dtype=i32), 12), full(127, 4, 512), full(127, 512, 16))
    case("wide_odd", lambda x, w: rq(x.matmul(w, dtype=i32), 11), I(4, 300), I(300, 16, seed=1))

  def test_elementwise(self):
    case = self.same
    case("minmax", lambda a, b: a.maximum(b).minimum(50), I(64), I(64, seed=1))
    case("satadd", lambda a, b: (a.int() + b.int()).clip(-128, 127).cast(i8), I(64), I(64, seed=1))
    case("satsub", lambda a, b: (a.int() - b.int()).clip(-128, 127).cast(i8), I(64), I(64, seed=1))
    case("clip_narrow", lambda a, b: (a.int() + b.int()).clip(-100, 90).cast(i8), I(64), I(64, seed=1))
    case("clip_wide", lambda a, b: (a.int() + b.int()).clip(-1000, 900).cast(i8), I(64), I(64, seed=1))
    case("clip_i16_in_i8", lambda a, w: (a.matmul(w, dtype=i32) >> 3).clip(-32768, 32767).cast(i16), I(4, 16), I(16, 16, seed=1))
    case("round_shr_f", lambda a: (a.float() * 0.25 + 0.5).floor().clip(-128, 127).cast(i8), I(64))
    case("round_shr_f2", lambda a: (a.int().float() * 2.0 ** (-32) + 0.5).floor().clip(-128, 127).cast(i8), I(64))
    case("round_shr_i16", lambda a: (a.float() * 0.0625 + 0.5).floor().clip(-128, 127).cast(i8), I16(64))
    case("round_mm_f", lambda a, w: (a.matmul(w, dtype=i32).float() * 2.0 ** (-7) + 0.5).floor().clip(-128, 127).cast(i8), I(4, 16),
         I(16, 16, seed=1))
    case("pad_store", lambda a: a.pad(((1, 1), (3, 4))), I(4, 9))
    case("pad_val", lambda a: a.pad(((1, 1), (16, 0)), value=9), I(4, 16))
    case("cat3", lambda a, b, c: a.cat(b, c, dim=1), I(3, 24), I(3, 8), I(3, 17))
    case("shrink", lambda a: a[1:5, 3:35].contiguous(), I(6, 40))
    case("shrink_add", lambda a, b: (a[1:5, 3:35].int() + b[:, 5:37].int()).clip(-128, 127).cast(i8), I(6, 40), I(4, 40, seed=2))
    case("shrink_end", lambda a: (a[:, 8:].int() * 2).clip(-128, 127).cast(i8), I(3, 37))
    case("odd_len", lambda a, b: (a.int() + b.int()).clip(-128, 127).cast(i8), I(7, 37), I(7, 37, seed=1))
    case("lt16", lambda a, b: (a.int() + b.int()).clip(-128, 127).cast(i8), I(5, 11), I(5, 11, seed=1))
    case("i16_i8_mix", lambda a, b: (a.int() + b.int()).clip(-32768, 32767).cast(i16), I(5, 24), I16(5, 24, seed=1))
    case("i16_to_i8", lambda a: (a.int() >> 4).clip(-128, 127).cast(i8), I16(5, 24, seed=1))
    case("i16_to_i8_trunc", lambda a: a.cast(i8), I16(5, 24, seed=1))
    case("i16_to_i8_vst", lambda a: a.clip(-128, 127).cast(i8), I16(5, 20, lim=3276, seed=1))
    case("i16_pos", lambda a, b: a.minimum(b) + b.maximum(a) // 2, I16(5, 24, lim=9000, seed=1), I16(5, 24, lim=9000, seed=2))
    def res_chain(x, d):
      for i in range(d): x = (x.int() + ((x.int() * (3 + i)) >> 3)).clip(-128, 127).cast(i8)
      return x
    case("res_chain_4", lambda a: res_chain(a, 4), I(64))
    case("res_chain_7", lambda a: res_chain(a, 7), I(64))

  def test_branches(self):
    """values that are used in a branch, in both and after them"""
    case = self.same
    case("branch_reuse", lambda c, a, b, d: (lambda q: c.where((q.int() + d).clip(-128, 127).cast(i8), q.minimum(d)).maximum(q))(a.maximum(b)), GATE,
         I(4, 16), I(4, 16, seed=1), I(4, 16, seed=2))
    case("branch_two", lambda c, e, a, b, d: c.where(e.where(a, b), d).maximum(a).minimum(b), GATE, np.array([[True], [True], [False], [False]]),
         I(4, 16), I(4, 16, seed=1), I(4, 16, seed=2))
    case("branch_conv_prelu", lambda x, w, s: (lambda y: (y < 0).where(rq(y.int() * s.int(), 7), y))(qconv(x, w, 1, 10)), I(1, 6, 5, 16),
         I(3, 3, 16, 16, seed=1), I(16, seed=4))
    case("branch_conv_res", lambda x, w: (qconv(x, w, 1, 10).int() + x).clip(-128, 127).cast(i8), I(1, 6, 5, 16), I(3, 3, 16, 16, seed=1))
    case("branch_conv_cat", lambda x, w: qconv(x, w, 1, 10).cat(x, dim=3), I(1, 6, 5, 16), I(3, 3, 16, 16, seed=1))
    case("branch_conv_avgsub", lambda x, w: (qconv(x, w, 1, 10).int() - rq(pool(x.int(), 3, 1).sum((-1, -2)), 3)).clip(-128, 127).cast(i8),
         I(1, 6, 5, 16), I(3, 3, 16, 16, seed=1))
    def sat(x): return x.clip(-128, 127).cast(i8)
    def many(*a):  # more values than there are registers
      m = [a[i].maximum(a[(i + 1) % 8]) for i in range(8)]
      y = sat(m[0].int() + m[1]).maximum(m[2]).minimum(m[3]).maximum(sat(m[4].int() - m[5]))
      return y.minimum(sat(m[6].int() + m[7])).maximum(m[0].minimum(m[7]))
    case("many_live", many, *[I(64, seed=i) for i in range(8)])
    case("many_live_lut",
         lambda t, *a: lut(t, a[0].maximum(a[1]).bitcast(u8)).maximum(a[2].minimum(a[3])).minimum(a[0].maximum(a[4])).maximum(a[1].minimum(a[3])),
         I(256), *[I(64, seed=i) for i in range(5)])

  def test_more_sums(self):
    case = self.same
    case("mean", lambda x: (x.int().sum(0).float() * 0.03 + 0.5).floor().clip(-128, 127).cast(i8), I(49, 16))
    case("sum_i32", lambda x: x.int().sum((0, 1)), I(12, 16, 32))
    case("sum_many", lambda x: x.int().sum(0), full(-128, 5000, 16))
    case("mm_i32", lambda a, b: a.matmul(b, dtype=i32), I(64, 16), I(16, 32, seed=1))
    case("mm_i32_t", lambda a, b: a.matmul(b.T, dtype=i32), I(8, 48), I(12, 48, seed=1))
    case("conv_i32", lambda x, w: nhwc(nchw(x.int()).conv2d(w.int(), padding=1)), I(1, 5, 6, 16), I(8, 16, 3, 3, seed=1))
    case("conv_i32_pad", lambda x, w: nhwc(nchw(x).pad(((0, 0), (0, 0), (1, 1), (1, 1)), value=-110).conv2d(w, dtype=i32)), I(1, 5, 6, 16),
         I(8, 16, 3, 3, seed=1))
    case("mm_cat", lambda a, b, w: rq(a.cat(b, dim=1).matmul(w, dtype=i32), 8), I(4, 16), I(4, 32), I(48, 32, seed=3))
    case("mm_cond", lambda c, a, b, w: rq(c.where(a, b).matmul(w, dtype=i32), 8), GATE, I(4, 32), I(4, 32, seed=1), I(32, 16, seed=3))
    case("mm_cond_lane", lambda c, a, b, w: rq(c.where(a, b).matmul(w, dtype=i32), 8), I(4, 32, lo=0, hi=2) != 0, I(4, 32), I(4, 32, seed=1),
         I(32, 16, seed=3))
    case("two_mm", lambda a, b, w: (rq(a.matmul(w, dtype=i32), 8).int() + rq(b.matmul(w, dtype=i32), 8)).clip(-128, 127).cast(i8), I(4, 32),
         I(4, 32, seed=1), I(32, 16, seed=3))
    case("mm_twice", lambda a, b, w: ((y := rq(a.matmul(w, dtype=i32), 8)) < b).where(y.maximum(-20), y ^ b), I(4, 32), I(4, 16, seed=1),
         I(32, 16, seed=3))
    case("pool_twice", lambda x, b: ((y := pool(x, 3, 1).max((4, 5))) < b).where(y.maximum(-20), y ^ b), I(1, 6, 6, 32), I(1, 6, 6, 32, seed=1))
    case("softmax", lambda x: (x.float() * 0.05).softmax(1).mul(127).round().clip(-128, 127).cast(i8), I(8, 32))
    case("mm_neg_shift0", lambda a, w: a.matmul(w, dtype=i32).clip(-128, 127).cast(i8), I(4, 16, lo=-3, hi=4), I(16, 16, lo=-3, hi=4, seed=3))

  def test_tables_and_stores(self):
    """bytes in kernels with int16 lanes, and stores that are partly or never valid"""
    case = self.same
    case("lut_pad_both", lambda t, x: lut(t, x.bitcast(u8)).pad(((1, 1), (5, 6))), I(256), I(5, 21))
    case("lut_pad_in", lambda t, x: lut(t, x.pad(((1, 1), (5, 6))).bitcast(u8)), I(256), I(5, 21))
    case("lut_cat_three", lambda t, x, y: lut(t, x.bitcast(u8)).cat(y, lut(t, y.bitcast(u8)), dim=1), I(256), I(5, 16), I(5, 24, seed=2))
    case("lut_cat_in", lambda t, x, y: lut(t, x.cat(y, dim=1).bitcast(u8)), I(256), I(5, 16), I(5, 24, seed=2))
    case("lut_i8_as_i16", lambda t, x: (lut(t, x).int() << 8).cast(i16), I(256), U8[:64])
    case("lut_i8_as_i16_raw", lambda t, x: lut(t, x).cast(i16), I(256), U8[:64])
    case("lut_u8_as_i16", lambda t, x: lut(t, x).cast(i16), U8, I(256, lo=0, hi=256, dt=np.uint8, seed=3)[:64])
    case("lut_u8_as_i16_mul", lambda t, x, a: rq(lut(t, x).int() * a, 7, i16), U8, I(256, lo=0, hi=256, dt=np.uint8, seed=3)[:64],
         I16(64, lim=128))
    case("lut_mix16", lambda x, t, u, a, b: (x.int() << 8).cast(i16).cat((lut(t, u).int() << 8).cast(i16), (u < 200).where(a, b), dim=1), I(4, 16),
         I(256), U8[:64].reshape(4, 16), I16(4, 16, lim=3000), I16(4, 16, lim=3000, seed=2))
    case("lut_mix16_odd", lambda x, t, u: (x.int() << 8).cast(i16).cat((lut(t, u).int() << 8).cast(i16), dim=1), I(4, 13), I(256),
         U8[:52].reshape(4, 13))
    case("lut_i16_512", lambda t, x: lut(t, x.int() + 32784 >> 5), I16(2049), np.linspace(-32768, 32767, 512).astype(np.int16))
    case("lut_i16_branch", lambda c, t, x, y: c.where(lut(t, x.int() + 32784 >> 5), y), GATE, I16(2049), I16(4, 64), I16(4, 64, seed=3))
    for sh in (3, 4, 5, 6):
      case(f"split_shift{sh}", lambda a, w, sh=sh: rq(a.matmul(w, dtype=i32), sh),
           np.stack([updown(512, 1)[:, 0], full(127, 512), full(-128, 512)]), full(-128, 512, 16))
    for sh in (4, 5):
      case(f"split_shift{sh}_rand", lambda a, w, sh=sh: rq(a.matmul(w, dtype=i32), sh), I(4, 512), I(512, 16, seed=1))
    case("max_pad2", lambda x: pool(x.pad(((0, 0), (1, 1), (1, 1), (0, 0)), value=-7), 3, 1, -7).max((-1, -2)), I(1, 6, 5, 16, hi=-20))
    case("max_pad_two_vals", lambda x: pool(x.pad(((0, 0), (1, 1), (1, 1), (0, 0)), value=-7), 3, 1, 9).max((-1, -2)), I(1, 6, 5, 16, hi=-20))
    case("max_pad_stride", lambda x: pool(x, 3, 1, -128, 2).max((-1, -2)), I(1, 8, 8, 16))
    case("store_len", lambda x: (x.int() * 3).clip(-128, 127).cast(i8).pad(((0, 0), (0, 40))), I(3, 20))
    case("store_cat_short", lambda x, y, z: x.cat(y, z, dim=1).maximum(-90), I(3, 2), I(3, 3, seed=1), I(3, 60, seed=2))

  def test_options_of_beam(self):
    """BEAM can make vectors out of the loops of an exact sum. They are no lanes of a vector: every step has its own sum"""
    rng = np.random.default_rng(0)
    a, b, w = [rng.integers(-20, 20, s, dtype=np.int8) for s in ((8, 32), (12, 32), (32, 16))]
    def split(axis, n): return Opt(OptOps.SPLIT, axis, (n, AxisType.UPCAST))
    models = {"both rows": (lambda a, b, w: a.matmul(b.T, dtype=i32), [(0, 2), (0, 4), (1, 4)]),
              "one row": (lambda a, b, w: a.matmul(w, dtype=i32), [(0, 2), (0, 4), (1, 4)]),
              "padded": (lambda a, b, w: a.pad(((1, 1), (0, 0))).matmul(b.T, dtype=i32), [(0, 2), (0, 5), (1, 4)])}
    for name, (f, opts) in models.items():
      with Context(DEV="CPU"): want = f(*[Tensor(x, device="CPU") for x in (a, b, w)]).numpy()
      for some in ([], *[[o] for o in opts], [(0, 2), (1, 3)]):
        def optimize(k, some=some):
          k = k.copy()
          for axis, n in some: k.apply_opt(split(axis, n))
          return k
        with self.subTest(name, opts=some), patch("tinygrad.codegen.opt.postrange.optimize_scheduler", optimize), Context(PARALLEL=0):
          to_program_cache.clear()
          try: got = f(*[Tensor(x).realize() for x in (a, b, w)]).numpy()
          except KernelOptError: continue  # not every split is possible
          np.testing.assert_array_equal(got, want)
    to_program_cache.clear()

  def test_generalized_accx_bit_exact(self):
    rng = np.random.default_rng(7)
    cases = [
      ("i8_32x30x16",
       lambda: ((a:=rng.integers(-64, 64, (32, 16), dtype=np.int8)), (b:=rng.integers(-64, 64, (30, 16), dtype=np.int8)),
                (Tensor(a).matmul(Tensor(b).T, dtype=dtypes.int32) >> 7).cast(dtypes.int8),
                ((a.astype(np.int32) @ b.astype(np.int32).T) >> 7).astype(np.int8))),
      ("i16_45x16x256",
       lambda: ((a:=rng.integers(-128, 128, (45, 256), dtype=np.int16)), (b:=rng.integers(-128, 128, (16, 256), dtype=np.int16)),
                (Tensor(a).matmul(Tensor(b).T, dtype=dtypes.int32) >> 8).cast(dtypes.int16),
                ((a.astype(np.int32) @ b.astype(np.int32).T) >> 8).astype(np.int16))),
      ("i32_8x12x32_i8in",
       lambda: ((a:=rng.integers(-128, 127, (8, 32), dtype=np.int8)), (b:=rng.integers(-128, 127, (12, 32), dtype=np.int8)),
                Tensor(a).matmul(Tensor(b).T, dtype=dtypes.int32),
                a.astype(np.int32) @ b.astype(np.int32).T)),
      ("i32_8x12x16_i16in",
       lambda: ((a:=rng.integers(-512, 512, (8, 16), dtype=np.int16)), (b:=rng.integers(-512, 512, (12, 16), dtype=np.int16)),
                Tensor(a).matmul(Tensor(b).T, dtype=dtypes.int32),
                a.astype(np.int32) @ b.astype(np.int32).T)),
      ("i8_unaligned_k",
       lambda: ((a:=rng.integers(-64, 64, (8, 20), dtype=np.int8)), (b:=rng.integers(-64, 64, (10, 16), dtype=np.int8)),
                (Tensor(a)[:, :16].matmul(Tensor(b).T, dtype=dtypes.int32) >> 6).cast(dtypes.int8),
                ((a[:, :16].astype(np.int32) @ b.astype(np.int32).T) >> 6).astype(np.int8))),
      ("i8_linear_n1",
       lambda: ((a:=rng.integers(-64, 64, (16, 64), dtype=np.int8)), (b:=rng.integers(-64, 64, (1, 64), dtype=np.int8)),
                (Tensor(a).matmul(Tensor(b).T, dtype=dtypes.int32) >> 7).cast(dtypes.int8),
                ((a.astype(np.int32) @ b.astype(np.int32).T) >> 7).astype(np.int8))),
      ("i8_k128_prelu",
       lambda: ((a:=rng.integers(-64, 64, (16, 128), dtype=np.int8)), (b:=rng.integers(-64, 64, (32, 128), dtype=np.int8)),
                (y:=((Tensor(a).matmul(Tensor(b).T, dtype=dtypes.int32) + 64) >> 7).clip(-128, 127).cast(dtypes.int8),
                 s:=rng.integers(1, 64, (32,), dtype=np.int8), _qprelu(y, Tensor(s), shift=7))[2],
                (r:=np.clip((a.astype(np.int32) @ b.astype(np.int32).T + 64) >> 7, -128, 127).astype(np.int8),
                 np.where(r < 0, np.clip((r.astype(np.int32) * s.astype(np.int32) + 64) >> 7, -128, 127).astype(np.int8), r))[1])),
    ]
    for name, fn in cases:
      with self.subTest(name=name):
        _, _, t, ref = fn()
        np.testing.assert_array_equal(t.numpy(), ref)

  def test_fused_conv3x3_prelu_and_qsplit_bit_exact(self):
    rng = np.random.default_rng(11)
    x = rng.integers(-64, 64, (1, 8, 8, 16), dtype=np.int8)
    w = rng.integers(-64, 64, (3, 3, 16, 16), dtype=np.int8)
    b = rng.integers(-512, 512, (16,), dtype=np.int32)
    s = rng.integers(1, 64, (16,), dtype=np.int8)
    got = _qprelu(_qconv2d_nhwc(Tensor(x), Tensor(w), Tensor(b), pad=1, shift=8), Tensor(s), shift=7).numpy()
    xp = np.pad(x.astype(np.int32), ((0, 0), (1, 1), (1, 1), (0, 0)))
    acc = np.zeros((1, 8, 8, 16), dtype=np.int32)
    for dy in range(3):
      for dx in range(3):
        acc += np.einsum("nhwc,co->nhwo", xp[:, dy:dy+8, dx:dx+8, :], w[dy, dx].astype(np.int32))
    y = np.clip((acc + b + 128) >> 8, -128, 127).astype(np.int8)
    ref = np.where(y < 0, np.clip((y.astype(np.int32) * s.astype(np.int32) + 64) >> 7, -128, 127).astype(np.int8), y)
    np.testing.assert_array_equal(got, ref)

  def test_qread_extremes(self):
    """20-, 40-, and 64-bit QACC readout: positive/negative extremes and -1 on every lane"""
    def check(name, tok, fn, *xs):
      with self.subTest(name=name):
        with Context(DEV="CPU"): want = fn(*[Tensor(x, device="CPU").realize() for x in xs]).numpy()
        ts = [Tensor(x).realize() for x in xs]
        codes = [to_program(c.body, Device[Device.DEFAULT].renderer).src[2].arg for c in fn(*ts).schedule_linear().src]
        self.assertTrue(any(tok in c for c in codes), f"{name}: missing {tok}")
        np.testing.assert_array_equal(fn(*ts).numpy(), want)

    # 20-bit (16 lanes, int8 -> int32): alternating +/- near 2^19 extremes and -1 on every lane
    a20, b20 = np.zeros((4, 31), dtype=np.int8), np.zeros((31, 16), dtype=np.int8)
    a20[0, :], a20[1, :], a20[2, 0], a20[3, :] = -128, 127, -1, np.arange(-15, 16, dtype=np.int8)
    b20[:, 0::2], b20[:, 1::2], b20[0, :] = -128, 127, 1
    check("qread_20", "__pie_qread_20", lambda a, b: a.matmul(b, dtype=i32), a20, b20)

    # 40-bit (8 lanes, int16 -> int32): exact INT32_MAX, INT32_MIN, and -1 on every lane
    a40, b40 = np.zeros((3, 9), dtype=np.int16), np.zeros((9, 8), dtype=np.int16)
    a40[0, :4] = a40[1, 4:8] = [-32768, -32768, 1, -32768]
    a40[2, 8] = -1
    for j in range(8):
      pos, neg = [-32768, -32767, 32767, 0], [32767, 32767, 0, 2]
      b40[:4, j], b40[4:8, j], b40[8, j] = (pos, neg, 1) if j % 2 == 0 else (neg, pos, 1)
    check("qread_40", "__pie_qread_40", lambda a, b: a.matmul(b, dtype=i32), a40, b40)

    # 64-bit (8 lanes, int16 -> int64): alternating +/- near 2^39 extremes and -1 on every lane
    a64, b64 = np.zeros((4, 511), dtype=np.int16), np.zeros((511, 8), dtype=np.int16)
    a64[0, :], a64[1, :], a64[2, 0] = -32768, 32767, -1
    a64[3, :] = np.resize(np.array([-32768, 32767, -12345, 23456], dtype=np.int16), 511)
    b64[:, 0::2], b64[:, 1::2], b64[0, :] = -32768, 32767, 1
    check("qread_64", "__pie_qread_64", lambda a, b: a.matmul(b, dtype=i64), a64, b64)

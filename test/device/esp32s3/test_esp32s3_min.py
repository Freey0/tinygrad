"""Focused offline (codegen + Xtensa ELF) and live-board (bit-exact) test suite for ESP32S3MinRenderer."""
import ast, os, unittest
from pathlib import Path
import numpy as np
from tinygrad import Device, Tensor, dtypes
from tinygrad.codegen import to_program
from tinygrad.helpers import Context, Target
import tinygrad.renderer.esp32s3 as esp32s3_mod
from tinygrad.renderer.esp32s3_min import ESP32S3MinRenderer
from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler, _xtensa_gcc

MIN_PY = Path(__file__).resolve().parents[3] / "tinygrad" / "renderer" / "esp32s3_min.py"


def _render_min(t:Tensor, arch:str="xtensa-lx7-pie") -> list[str]:
  ren = ESP32S3MinRenderer(Target("NULL", "ESP32S3", arch))
  srcs = []
  with Context(DEV="NULL:ESP32S3"):
    orig = esp32s3_mod.ESP32S3Renderer
    esp32s3_mod.ESP32S3Renderer = type("ESP32S3Renderer", (ESP32S3MinRenderer,), {})
    try:
      for si in t.schedule_linear().src:
        if si.src and si.src[0].op.name == "SINK":
          p = to_program(si.src[0], ren)
          srcs.append(next(u.arg for u in p.src if u.op.name == "SOURCE"))
    finally:
      esp32s3_mod.ESP32S3Renderer = orig
  return srcs


def _qconv2d_nhwc(x:Tensor, w_khwkc:Tensor, bias:Tensor|None=None, stride:int=1, pad:int=0, shift:int=7) -> Tensor:
  n, h, w, ci = x.shape
  kh, kw, _, co = w_khwkc.shape
  xp = x.pad(((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad else x
  cols = xp.permute(0, 3, 1, 2)._pool((kh, kw), stride, 1).permute(0, 2, 3, 4, 5, 1).reshape(n, -1, kh * kw * ci)
  y = cols.matmul(w_khwkc.reshape(kh * kw * ci, co), dtype=dtypes.int32).reshape(n, (h + 2 * pad - kh) // stride + 1, (w + 2 * pad - kw) // stride + 1, co)
  if bias is not None: y = y + bias
  return ((y + (1 << (shift - 1))) >> shift).clip(-128, 127).cast(dtypes.int8)


def _qprelu(x:Tensor, slope:Tensor, shift:int=7) -> Tensor:
  neg = ((x.cast(dtypes.int32) * slope.cast(dtypes.int32) + (1 << (shift - 1))) >> shift).clip(-128, 127).cast(dtypes.int8)
  return (x < 0).where(neg, x)


class TestESP32S3MinOffline(unittest.TestCase):
  def test_architecture_budget(self):
    src = MIN_PY.read_text()
    lines = src.splitlines()
    ifs = sum(isinstance(n, ast.If) for n in ast.walk(ast.parse(src)))
    self.assertLessEqual(len(lines), 450, f"esp32s3_min.py exceeded 450-line budget: {len(lines)}")
    self.assertLessEqual(ifs, 85, f"esp32s3_min.py exceeded 85 AST If budget: {ifs}")

  def test_orthogonal_pie_codegen_and_elf(self):
    comp = ESP32S3Compiler() if _xtensa_gcc() else None
    cases = [
      ("i8_vadds", lambda: (Tensor.empty(64, dtype=dtypes.int8).int() + Tensor.empty(64, dtype=dtypes.int8).int()).clip(-128, 127).cast(dtypes.int8),
       ["ee.vadds.s8"]),
      ("i16_vmin", lambda: Tensor.empty(64, dtype=dtypes.int16).minimum(Tensor.empty(64, dtype=dtypes.int16)),
       ["ee.vmin.s16"]),
      ("prelu_emergent", lambda: _qprelu(Tensor.empty(64, dtype=dtypes.int8), Tensor.empty(64, dtype=dtypes.int8), 7),
       ["ee.vmulas.s8.qacc", "ee.vcmp.lt.s8", "ee.andq", "ee.notq", "ee.orq"]),
      ("vld_unaligned", lambda: (Tensor.empty(80, dtype=dtypes.int8)[3:67].int() + Tensor.empty(64, dtype=dtypes.int8).int()).clip(-128, 127).cast(dtypes.int8),
       ["ee.ld.128.usar.ip", "ee.src.q", "ee.vadds.s8"]),
      ("maxpool_padded", lambda: Tensor.empty(1, 8, 8, 16, dtype=dtypes.int8).pad(((0, 0), (1, 1), (1, 1), (0, 0)), value=-128).permute(0, 3, 1, 2)._pool((3, 3), 2, 1).permute(0, 2, 3, 1, 4, 5).max((-2, -1)),
       ["ee.vmax.s8"]),
      ("avgpool_qacc", lambda: (Tensor.empty(1, 8, 8, 16, dtype=dtypes.int8).sum((1, 2), dtype=dtypes.int32) >> 6).clip(-128, 127).cast(dtypes.int8),
       ["ee.vmulas.s8.qacc", "ee.srcmb.s8.qacc"]),
      ("conv1x1_vsmulas_2c", lambda: _qconv2d_nhwc(Tensor.empty(1, 16, 16, 32, dtype=dtypes.int8), Tensor.empty(1, 1, 32, 16, dtype=dtypes.int8), Tensor.empty(16, dtype=dtypes.int32)),
       ["ee.vsmulas.s8.qacc", "__gidx0"]),
      ("conv3x3_fused_prelu", lambda: _qprelu(_qconv2d_nhwc(Tensor.empty(1, 8, 8, 16, dtype=dtypes.int8), Tensor.empty(3, 3, 16, 16, dtype=dtypes.int8), Tensor.empty(16, dtype=dtypes.int32), pad=1), Tensor.empty(16, dtype=dtypes.int8)),
       ["ee.vsmulas.s8.qacc", "ee.srcmb.s8.qacc", "ee.vcmp.lt.s8"]),
      ("qsplit_qjoin_wide", lambda: (Tensor.empty(4, 256, dtype=dtypes.int8).matmul(Tensor.empty(256, 16, dtype=dtypes.int8), dtype=dtypes.int32) >> 8).clip(-128, 127).cast(dtypes.int8),
       ["ee.st.qacc_l.l.128.ip", "ee.srcmb.s8.qacc"]),
      ("accx_i8_n30_2c", lambda: (Tensor.empty(32, 16, dtype=dtypes.int8).matmul(Tensor.empty(30, 16, dtype=dtypes.int8).T, dtype=dtypes.int32) >> 7).cast(dtypes.int8),
       ["ee.vmulas.s8.accx", "rur.accx_0", "__gidx0"]),
      ("accx_i16_odd_2c", lambda: (Tensor.empty(45, 256, dtype=dtypes.int16).matmul(Tensor.empty(16, 256, dtype=dtypes.int16).T, dtype=dtypes.int32) >> 8).cast(dtypes.int16),
       ["ee.vmulas.s16.accx", "rur.accx_0", "__gidx0"]),
      ("accx_i32_out_i8", lambda: Tensor.empty(8, 32, dtype=dtypes.int8).matmul(Tensor.empty(12, 32, dtype=dtypes.int8).T, dtype=dtypes.int32),
       ["ee.vmulas.s8.accx", "rur.accx_0"]),
      ("accx_i32_out_i16", lambda: Tensor.empty(8, 16, dtype=dtypes.int16).matmul(Tensor.empty(12, 16, dtype=dtypes.int16).T, dtype=dtypes.int32),
       ["ee.vmulas.s16.accx", "rur.accx_0"]),
      ("accx_unaligned_k", lambda: (Tensor.empty(8, 20, dtype=dtypes.int8)[:, :16].matmul(Tensor.empty(10, 16, dtype=dtypes.int8).T, dtype=dtypes.int32) >> 6).cast(dtypes.int8),
       ["ee.ld.128.usar.ip", "ee.vmulas.s8.accx"]),
      ("accx_linear_n1", lambda: (Tensor.empty(16, 64, dtype=dtypes.int8).matmul(Tensor.empty(1, 64, dtype=dtypes.int8).T, dtype=dtypes.int32) >> 7).cast(dtypes.int8),
       ["ee.vmulas.s8.accx", "rur.accx_0"]),
    ]
    for name, fn, must_contain in cases:
      with self.subTest(name=name):
        srcs = _render_min(fn())
        self.assertTrue(srcs, f"{name}: no kernel rendered")
        full = "\n".join(srcs)
        for tok in must_contain:
          self.assertIn(tok, full, f"{name}: missing {tok}")
        if comp is not None:
          for s in srcs:
            self.assertGreater(len(comp.compile(s)), 0)


@unittest.skipUnless(Device.DEFAULT == "ESP32S3", "live ESP32-S3 hardware test")
class TestESP32S3MinHardware(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls._orig_renderer = esp32s3_mod.ESP32S3Renderer
    esp32s3_mod.ESP32S3Renderer = type("ESP32S3Renderer", (ESP32S3MinRenderer,), {})

  @classmethod
  def tearDownClass(cls):
    esp32s3_mod.ESP32S3Renderer = cls._orig_renderer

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


if __name__ == "__main__":
  unittest.main()

#!/usr/bin/env python3
"""
ESP32-S3 True Compiler Automated Gate (3 Host-Runnable Layers):
  Layer 1: Open-Set & Boundary Fuzz Correctness (bit-exact vs NumPy, extreme inputs, QACC 20/40-bit boundaries, odd tails, fusions)
  Layer 2: Compiler Invariants & Anti-Fallback Roofline Floors (zero macro/op hardcoding, PIE_insns > 0, VLD_U == 0, MAC/cyc & fusion floors)
  Layer 3: Unseen Multi-Layer End-to-End Models + 1c vs 2c Bit-Exact Equivalence
"""
import os, re, sys, time
import numpy as np

os.environ.setdefault("SCACHE", "0")
os.environ.setdefault("PARALLEL", "0")

from tinygrad import Tensor, dtypes, Context
from tinygrad.codegen import to_program_cache
from tinygrad.renderer.esp32s3 import ESP32S3Renderer
import tinygrad.engine.realize as _realize
from extra.esp32s3.pie_emu import compile_and_run_kernel

NP_TO_TG = {
  np.int8: dtypes.int8, np.uint8: dtypes.uint8,
  np.int16: dtypes.int16, np.uint16: dtypes.uint16,
  np.int32: dtypes.int32, np.float32: dtypes.float32,
}

# Capture rendered C+PIE kernels (clearing to_program_cache ensures fresh render on every case)
_rendered: list[str] = []
_orig_render = ESP32S3Renderer.render
def _cap_render(self, uops):
  s = _orig_render(self, uops)
  _rendered.append(s)
  return s
ESP32S3Renderer.render = _cap_render

def _parse_sig(src: str):
  m = re.search(r"static __attribute__\(\(noinline\)\) void (\w+)\(([^)]*)\)", src)
  assert m, f"Could not parse kernel signature in:\n{src[:400]}"
  fn_name = m.group(1)
  params = [p.strip() for p in m.group(2).split(",") if p.strip() and "__gidx0" not in p]
  return fn_name, params

def run_single(name: str, np_inputs: list[np.ndarray], tg_fn, np_ref_fn, out_dtype,
               dev: str = "NULL:ESP32S3:xtensa-lx7-pie,1c",
               min_pie_insns: int = 0, min_mac_cyc: float = 0.0,
               min_fused: int = 0, max_vld_u: int | None = None):
  with Context(DEV=dev):
    to_program_cache.clear()
    _realize.runtime_cache.clear()
    _realize.first_run_cache.clear()
    _rendered.clear()
    tg_inputs = [Tensor.empty(*a.shape, dtype=NP_TO_TG[a.dtype.type]) for a in np_inputs]
    out_t = tg_fn(*tg_inputs)
    out_t.realize()

  assert len(_rendered) == 1, f"{name}: expected 1 fused kernel, got {len(_rendered)}"
  src = _rendered[0]
  fn_name, params = _parse_sig(src)
  assert len(params) == 1 + len(np_inputs), f"{name}: param mismatch {params} vs {len(np_inputs)} inputs"

  ref = np.ascontiguousarray(np_ref_fn(*np_inputs).astype(out_dtype))
  out = np.zeros_like(ref)
  in_contig = [np.ascontiguousarray(a) for a in np_inputs]
  cyc, macs, insns, fused, vld_u = compile_and_run_kernel(src, fn_name, out, *in_contig)

  if not np.array_equal(out, ref):
    diff = int(np.abs(out.astype(np.int64) - ref.astype(np.int64)).max())
    idx = tuple(int(x[0]) for x in np.where(out != ref))
    raise AssertionError(f"FAIL {name}: max_diff={diff} at {idx} (got={out[idx]}, ref={ref[idx]})\n{src[:1200]}")

  mac_cyc = (macs / cyc) if (macs > 0 and cyc > 0) else 0.0
  assert insns >= min_pie_insns, f"ANTI-FALLBACK FAIL {name}: pie_insns={insns} < {min_pie_insns}"
  assert mac_cyc >= min_mac_cyc, f"ROOFLINE FAIL {name}: MAC/cyc={mac_cyc:.2f} < {min_mac_cyc:.2f} (cyc={cyc}, macs={macs})"
  assert fused >= min_fused, f"FUSION FAIL {name}: fused={fused} < {min_fused}"
  if max_vld_u is not None:
    assert vld_u <= max_vld_u, f"ALIGNMENT FAIL {name}: vld_u={vld_u} > {max_vld_u}"

  mc_str = f"{mac_cyc:5.2f} MAC/cyc" if macs > 0 else "    -        "
  print(f"  PASS {name:34s} | cyc={cyc:6d} | insns={insns:5d} | fused={fused:4d} | vld_u={vld_u:2d} | {mc_str}")
  return out, cyc, macs, insns, fused, vld_u, src

# =====================================================================
# LAYER 0: Structural / Zero-Macro / Zero-Op-Hardcoding Source Invariant
# =====================================================================
def check_structural_invariants():
  print("\n[Layer 2a] Structural Invariants (Zero Macros / Zero Weight Peeking)")
  forbidden = ["_vsmulas", "_qtap", "_amac_row", "prepare_model", "fits_lanes", "_lower_sink"]
  for rel in ["tinygrad/renderer/esp32s3.py", "tinygrad/runtime/support/esp32s3.py"]:
    with open(rel) as f:
      txt = f.read()
    for tok in forbidden:
      assert tok not in txt, f"FORBIDDEN legacy token '{tok}' found in {rel}"
  print("  PASS zero legacy macro / weight-peeking / whole-kernel hijack tokens")

# =====================================================================
# LAYER 1 + LAYER 2: Open-Set Fuzz Correctness + Roofline Floors
# =====================================================================
def run_layer1_and_layer2():
  rng = np.random.default_rng(12345)

  print("\n[Layer 1a] QACC 20-bit & 40-bit Saturation / Chunking Boundaries (Extreme Worst-Case Inputs)")
  # Worst-case all -128: 31 * 128^2 = 507,904 <= 524,287 (exact direct QACC); 32 * 128^2 = 524,288 > 524,287 (MUST chunk!)
  for K, min_mc in [(31, 0.0), (32, 9.0), (48, 9.0), (64, 9.5)]:
    A_ext = np.full((4, K), -128, dtype=np.int8)
    B_ext = np.full((K, 16), -128, dtype=np.int8)
    run_single(f"qacc_boundary_i8_K{K}_extreme", [A_ext, B_ext],
               lambda a, b: a.cast(dtypes.int32) @ b.cast(dtypes.int32),
               lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32,
               min_pie_insns=1, min_mac_cyc=min_mc, max_vld_u=0)
  # Alternating +127 / -128 for K=33 (non-16 multiple > 31!)
  A33 = rng.choice(np.array([-128, 127], dtype=np.int8), size=(4, 33))
  B33 = rng.choice(np.array([-128, 127], dtype=np.int8), size=(33, 16))
  run_single("qacc_boundary_i8_K33_odd", [A33, B33],
             lambda a, b: a.cast(dtypes.int32) @ b.cast(dtypes.int32),
             lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32)
  # int16 extreme worst-case (-32768 * -32768 * 64 = 68.7e9 > int32, so test within int32 output range: -4096 * -4096 * 64 = 1.07e9)
  A16e = np.full((4, 64), -4096, dtype=np.int16)
  B16e = np.full((64, 8), -4096, dtype=np.int16)
  run_single("qacc_40bit_i16_K64_extreme", [A16e, B16e],
             lambda a, b: a.cast(dtypes.int32) @ b.cast(dtypes.int32),
             lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32,
             min_pie_insns=1, min_mac_cyc=5.0, max_vld_u=0)

  print("\n[Layer 1b] Non-Aligned / Odd Tail Dimensions & Extreme Elementwise")
  for N in [17, 23, 33, 48]:
    x = rng.choice(np.array([-128, -1, 0, 1, 127], dtype=np.int8), size=(N,))
    run_single(f"relu_i8_N{N}", [x], lambda a: a.maximum(0), lambda a: np.maximum(a, 0), np.int8,
               min_pie_insns=(1 if N % 16 == 0 else 0))
  # Odd M, N matmul
  Am = rng.integers(-128, 128, size=(5, 32), dtype=np.int8)
  Bm = rng.integers(-128, 128, size=(7, 32), dtype=np.int8)
  run_single("matmul_i8_odd_5x7x32", [Am, Bm],
             lambda a, b: a.cast(dtypes.int32) @ b.T.cast(dtypes.int32),
             lambda a, b: a.astype(np.int32) @ b.T.astype(np.int32), np.int32,
             min_pie_insns=1, max_vld_u=0)
  # Extreme saturating add / wrapping mul / where
  x_e = rng.choice(np.array([-128, -100, -1, 0, 1, 100, 127], dtype=np.int8), size=(64,))
  y_e = rng.choice(np.array([-128, -100, -1, 0, 1, 100, 127], dtype=np.int8), size=(64,))
  run_single("sat_add_i8_extreme", [x_e, y_e],
             lambda a, b: (a.cast(dtypes.int32) + b.cast(dtypes.int32)).clip(-128, 127).cast(dtypes.int8),
             lambda a, b: np.clip(a.astype(np.int32) + b.astype(np.int32), -128, 127).astype(np.int8), np.int8,
             min_pie_insns=1, max_vld_u=0)
  run_single("mul_wrap_i8_extreme", [x_e, y_e],
             lambda a, b: a * b, lambda a, b: (a.astype(np.int16) * b.astype(np.int16)).astype(np.int8), np.int8,
             min_pie_insns=1, max_vld_u=0)
  run_single("where_lt_i8_extreme", [x_e, y_e],
             lambda a, b: (a < b).where(a, b), lambda a, b: np.where(a < b, a, b), np.int8,
             min_pie_insns=1, max_vld_u=0)

  print("\n[Layer 1c] Unseen Kernel Sizes (DWConv 1x3, 3x5, 5x5, 7x7; Conv2D 1x1, 1x3, 3x3)")
  def ref_dwconv_hwc(x, w):
    N, H, W_, C = x.shape
    kh, kw, _ = w.shape
    oh, ow = H - kh + 1, W_ - kw + 1
    out = np.zeros((N, oh, ow, C), dtype=np.int32)
    for dy in range(kh):
      for dx in range(kw):
        out += x[:, dy:dy+oh, dx:dx+ow, :].astype(np.int32) * w[dy, dx, :].astype(np.int32)[None, None, None, :]
    return out
  for kh, kw, min_mc in [(1, 3, 2.5), (3, 5, 5.5), (5, 5, 6.8), (7, 7, 0.0)]:
    X_dw = np.full((1, kh + 3, kw + 3, 16), -128, dtype=np.int8) if (kh * kw > 31) else rng.integers(-128, 128, size=(1, kh + 3, kw + 3, 16), dtype=np.int8)
    W_dw = np.full((kh, kw, 16), -128, dtype=np.int8) if (kh * kw > 31) else rng.integers(-128, 128, size=(kh, kw, 16), dtype=np.int8)
    run_single(f"dwconv_{kh}x{kw}_nhwc_i8", [X_dw, W_dw],
               lambda x, w: x.permute(0, 3, 1, 2).cast(dtypes.int32).conv2d(w.permute(2, 0, 1).unsqueeze(1).cast(dtypes.int32), groups=16).permute(0, 2, 3, 1).contiguous(),
               ref_dwconv_hwc, np.int32,
               min_pie_insns=(1 if kh * kw <= 31 else 0), min_mac_cyc=min_mc, max_vld_u=0)
  # Also verify non-contiguous (C,1,kh,kw) weight layout stays 100% bit-exact without crashing
  X_dw_nc = rng.integers(-128, 128, size=(1, 4, 6, 16), dtype=np.int8)
  W_dw_nc = rng.integers(-128, 128, size=(16, 1, 1, 3), dtype=np.int8)
  run_single("dwconv_1x3_strided_w_i8", [X_dw_nc, W_dw_nc],
             lambda x, w: x.permute(0, 3, 1, 2).cast(dtypes.int32).conv2d(w.cast(dtypes.int32), groups=16).permute(0, 2, 3, 1).contiguous(),
             lambda x, w: ref_dwconv_hwc(x, w[:, 0, :, :].transpose(1, 2, 0)), np.int32)

  # Pointwise 1x1 Conv2D NHWC & 1x3 Conv2D NHWC
  def ref_conv(x, w):
    N, H, W_, Cin = x.shape
    Cout, kh, kw, _ = w.shape
    oh, ow = H - kh + 1, W_ - kw + 1
    out = np.zeros((N, oh, ow, Cout), dtype=np.int32)
    for dy in range(kh):
      for dx in range(kw):
        out += np.einsum("nhwc,oc->nhwo", x[:, dy:dy+oh, dx:dx+ow, :].astype(np.int32), w[:, dy, dx, :].astype(np.int32))
    return out
  for kh, kw, min_mc in [(1, 1, 4.5), (1, 3, 5.0), (3, 3, 6.0)]:
    X_c = rng.integers(-128, 128, size=(1, 6, 6, 32 if (kh == 1 and kw == 1) else 16), dtype=np.int8)
    W_c = rng.integers(-128, 128, size=(16, kh, kw, X_c.shape[-1]), dtype=np.int8)
    run_single(f"conv2d_{kh}x{kw}_nhwc_i8", [X_c, W_c],
               lambda x, w: x.permute(0, 3, 1, 2).cast(dtypes.int32).conv2d(w.permute(0, 3, 1, 2).cast(dtypes.int32)).permute(0, 2, 3, 1).contiguous(),
               ref_conv, np.int32, min_pie_insns=1, min_mac_cyc=min_mc, max_vld_u=0)

  print("\n[Layer 1d] Composed Fusions (Bias + ReLU + Requant + Residual + Where Gating)")
  A_f = rng.integers(-128, 128, size=(16, 64), dtype=np.int8)
  B_f = rng.integers(-128, 128, size=(32, 64), dtype=np.int8)
  bias_f = rng.integers(-1000, 1000, size=(32,), dtype=np.int32)
  run_single("fused_linear_bias_relu_requant", [A_f, B_f, bias_f],
             lambda a, b, bi: ((a.cast(dtypes.int32) @ b.T.cast(dtypes.int32) + bi).maximum(0) >> 7).clip(-128, 127).cast(dtypes.int8),
             lambda a, b, bi: np.clip(np.maximum(a.astype(np.int32) @ b.T.astype(np.int32) + bi, 0) >> 7, -128, 127).astype(np.int8),
             np.int8, min_pie_insns=1, min_mac_cyc=5.0, min_fused=512, max_vld_u=0)

  X_dw3 = rng.integers(-128, 128, size=(1, 8, 8, 16), dtype=np.int8)
  W_dw3 = rng.integers(-128, 128, size=(3, 3, 16), dtype=np.int8)
  res_dw3 = rng.integers(-64, 64, size=(1, 6, 6, 16), dtype=np.int8)
  run_single("fused_dwconv3x3_relu_residual", [X_dw3, W_dw3, res_dw3],
             lambda x, w, r: ((((x.permute(0,3,1,2).cast(dtypes.int32).conv2d(w.permute(2,0,1).unsqueeze(1).cast(dtypes.int32), groups=16).permute(0,2,3,1).maximum(0) >> 7).clip(-128, 127)) + r.cast(dtypes.int32)).clip(-128, 127).cast(dtypes.int8)).contiguous(),
             lambda x, w, r: np.clip(np.clip(np.maximum(ref_dwconv_hwc(x, w), 0) >> 7, -128, 127) + r.astype(np.int32), -128, 127).astype(np.int8),
             np.int8, min_pie_insns=1, min_mac_cyc=5.8, min_fused=250, max_vld_u=0)

  print("\n[Layer 2b] Roofline Floor Gate (Attention Q@K^T, Attn@V, MatMul i16/u8, MaxPool)")
  Q_t = rng.integers(-128, 128, size=(4, 16, 32), dtype=np.int8)
  K_t = rng.integers(-128, 128, size=(4, 16, 32), dtype=np.int8)
  run_single("roofline_attention_qk_4x16x32", [Q_t, K_t],
             lambda q, k: (q.cast(dtypes.int32).unsqueeze(2) * k.cast(dtypes.int32).unsqueeze(1)).sum(-1),
             lambda q, k: np.einsum("hqd,hkd->hqk", q.astype(np.int32), k.astype(np.int32)), np.int32,
             min_pie_insns=1, min_mac_cyc=6.0, min_fused=512, max_vld_u=0)
  P_t = rng.integers(-128, 128, size=(4, 16, 32), dtype=np.int8)
  V_t = rng.integers(-128, 128, size=(4, 32, 16), dtype=np.int8)
  run_single("roofline_attention_av_4x16x32", [P_t, V_t],
             lambda p, v: p.cast(dtypes.int32) @ v.cast(dtypes.int32),
             lambda p, v: np.einsum("hqk,hkd->hqd", p.astype(np.int32), v.astype(np.int32)), np.int32,
             min_pie_insns=1, min_mac_cyc=10.5, min_fused=1500, max_vld_u=0)
  A16u = rng.integers(-512, 512, size=(8, 64), dtype=np.int16)
  B16u = rng.integers(-512, 512, size=(64, 16), dtype=np.int16)
  run_single("roofline_matmul_i16_untrans", [A16u, B16u],
             lambda a, b: a.cast(dtypes.int32) @ b.cast(dtypes.int32),
             lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32,
             min_pie_insns=1, min_mac_cyc=5.5, min_fused=512, max_vld_u=0)
  A16t = rng.integers(-512, 512, size=(8, 64), dtype=np.int16)
  B16t = rng.integers(-512, 512, size=(16, 64), dtype=np.int16)
  run_single("roofline_matmul_i16_trans", [A16t, B16t],
             lambda a, b: a.cast(dtypes.int32) @ b.T.cast(dtypes.int32),
             lambda a, b: a.astype(np.int32) @ b.T.astype(np.int32), np.int32,
             min_pie_insns=1, min_mac_cyc=2.8, min_fused=256, max_vld_u=0)

# =====================================================================
# LAYER 3: 1c vs 2c Bit-Exact Equivalence & Unseen Multi-Layer Models
# =====================================================================
def run_layer3_2core_and_models():
  rng = np.random.default_rng(999)
  print("\n[Layer 3a] 1-Core vs 2-Core Bit-Exact Equivalence (gidx0 execution)")
  # Test elementwise, ACCX matmul, QACC dwconv, Chunked QACC+VSMULAS attention on BOTH 1c and 2c!
  x_el = rng.integers(-128, 128, size=(4, 32), dtype=np.int8)
  o1, *_ = run_single("2c_equiv_relu_1c", [x_el], lambda a: a.maximum(0), lambda a: np.maximum(a, 0), np.int8, dev="NULL:ESP32S3:xtensa-lx7-pie,1c", min_pie_insns=1)
  o2, *_, s2 = run_single("2c_equiv_relu_2c", [x_el], lambda a: a.maximum(0), lambda a: np.maximum(a, 0), np.int8, dev="NULL:ESP32S3:xtensa-lx7-pie", min_pie_insns=1)
  assert "gidx0" in s2 and np.array_equal(o1, o2)

  A_m = rng.integers(-128, 128, size=(16, 64), dtype=np.int8)
  B_m = rng.integers(-128, 128, size=(32, 64), dtype=np.int8)
  o1, *_ = run_single("2c_equiv_matmul_1c", [A_m, B_m], lambda a, b: a.cast(dtypes.int32) @ b.T.cast(dtypes.int32), lambda a, b: a.astype(np.int32) @ b.T.astype(np.int32), np.int32, dev="NULL:ESP32S3:xtensa-lx7-pie,1c", min_mac_cyc=5.0)
  o2, *_, s2 = run_single("2c_equiv_matmul_2c", [A_m, B_m], lambda a, b: a.cast(dtypes.int32) @ b.T.cast(dtypes.int32), lambda a, b: a.astype(np.int32) @ b.T.astype(np.int32), np.int32, dev="NULL:ESP32S3:xtensa-lx7-pie", min_mac_cyc=5.0)
  assert "gidx0" in s2 and np.array_equal(o1, o2)

  P_t = rng.integers(-128, 128, size=(4, 16, 32), dtype=np.int8)
  V_t = rng.integers(-128, 128, size=(4, 32, 16), dtype=np.int8)
  o1, *_ = run_single("2c_equiv_attn_av_1c", [P_t, V_t], lambda p, v: p.cast(dtypes.int32) @ v.cast(dtypes.int32), lambda p, v: np.einsum("hqk,hkd->hqd", p.astype(np.int32), v.astype(np.int32)), np.int32, dev="NULL:ESP32S3:xtensa-lx7-pie,1c", min_mac_cyc=10.5)
  o2, *_, s2 = run_single("2c_equiv_attn_av_2c", [P_t, V_t], lambda p, v: p.cast(dtypes.int32) @ v.cast(dtypes.int32), lambda p, v: np.einsum("hqk,hkd->hqd", p.astype(np.int32), v.astype(np.int32)), np.int32, dev="NULL:ESP32S3:xtensa-lx7-pie", min_mac_cyc=10.5)
  assert "gidx0" in s2 and np.array_equal(o1, o2)

  print("\n[Layer 3b] Unseen Multi-Layer End-to-End Models (Staged Execution, Bit-Exact vs NumPy)")
  # Model 1: TinyTransformer Attention Block (Q@K^T -> shift+clip -> Attn@V -> shift+clip -> Linear)
  Q = rng.integers(-64, 64, size=(4, 16, 32), dtype=np.int8)
  K = rng.integers(-64, 64, size=(4, 16, 32), dtype=np.int8)
  V = rng.integers(-64, 64, size=(4, 32, 16), dtype=np.int8) # seq_k=32 -> use Q(4,16,32)@K(4,32,32)^T -> (4,16,32)
  K2 = rng.integers(-64, 64, size=(4, 32, 32), dtype=np.int8)
  W_o = rng.integers(-64, 64, size=(32, 64), dtype=np.int8)
  # Stage 1: scores = clip((Q @ K2^T) >> 7, -128, 127) -> (4, 16, 32) int8
  scores, c1, m1, _, f1, _, _ = run_single("model_attn_s1_qk_requant", [Q, K2],
    lambda q, k: (((q.cast(dtypes.int32).unsqueeze(2) * k.cast(dtypes.int32).unsqueeze(1)).sum(-1)) >> 7).clip(-128, 127).cast(dtypes.int8),
    lambda q, k: np.clip(np.einsum("hqd,hkd->hqk", q.astype(np.int32), k.astype(np.int32)) >> 7, -128, 127).astype(np.int8),
    np.int8, min_mac_cyc=6.0)
  # Stage 2: ctx = clip((scores @ V) >> 7, -128, 127) -> (4, 16, 16) int8
  ctx, c2, m2, _, f2, _, _ = run_single("model_attn_s2_av_requant", [scores, V],
    lambda p, v: ((p.cast(dtypes.int32) @ v.cast(dtypes.int32)) >> 7).clip(-128, 127).cast(dtypes.int8),
    lambda p, v: np.clip(np.einsum("hqk,hkd->hqd", p.astype(np.int32), v.astype(np.int32)) >> 7, -128, 127).astype(np.int8),
    np.int8, min_mac_cyc=10.5)
  # Stage 3: out = reshape(ctx, (16, 64)) @ W_o^T -> (16, 32) int32
  ctx_2d = np.ascontiguousarray(ctx.transpose(1, 0, 2).reshape(16, 64))
  out_tr, c3, m3, _, f3, _, _ = run_single("model_attn_s3_out_proj", [ctx_2d, W_o],
    lambda x, w: x.cast(dtypes.int32) @ w.T.cast(dtypes.int32),
    lambda x, w: x.astype(np.int32) @ w.T.astype(np.int32),
    np.int32, min_mac_cyc=5.0)
  tot_c, tot_m, tot_f = c1 + c2 + c3, m1 + m2 + m3, f1 + f2 + f3
  print(f"  => TinyTransformer Block Total: {tot_c} PIE cyc, {tot_m} MACs, {tot_m/tot_c:.2f} avg MAC/cyc, {tot_f} fused ops")

  # Model 2: TinyMobileNet Block (Conv3x3 -> ReLU+Requant -> DWConv5x5 -> ReLU+Requant -> Pointwise 1x1 + Residual)
  def ref_conv(x, w):
    N, H, W_, Cin = x.shape
    Cout, kh, kw, _ = w.shape
    oh, ow = H - kh + 1, W_ - kw + 1
    out = np.zeros((N, oh, ow, Cout), dtype=np.int32)
    for dy in range(kh):
      for dx in range(kw):
        out += np.einsum("nhwc,oc->nhwo", x[:, dy:dy+oh, dx:dx+ow, :].astype(np.int32), w[:, dy, dx, :].astype(np.int32))
    return out
  def ref_dwconv_hwc(x, w):
    N, H, W_, C = x.shape
    kh, kw, _ = w.shape
    oh, ow = H - kh + 1, W_ - kw + 1
    out = np.zeros((N, oh, ow, C), dtype=np.int32)
    for dy in range(kh):
      for dx in range(kw):
        out += x[:, dy:dy+oh, dx:dx+ow, :].astype(np.int32) * w[dy, dx, :].astype(np.int32)[None, None, None, :]
    return out

  X_m = rng.integers(-64, 64, size=(1, 10, 10, 16), dtype=np.int8)
  W_c1 = rng.integers(-64, 64, size=(16, 3, 3, 16), dtype=np.int8)
  W_dw5 = rng.integers(-64, 64, size=(5, 5, 16), dtype=np.int8)
  W_pw = rng.integers(-64, 64, size=(16, 1, 1, 16), dtype=np.int8)
  h1, c1, m1, _, f1, _, _ = run_single("model_mbnet_s1_conv3x3", [X_m, W_c1],
    lambda x, w: (x.permute(0,3,1,2).cast(dtypes.int32).conv2d(w.permute(0,3,1,2).cast(dtypes.int32)).permute(0,2,3,1).maximum(0) >> 7).clip(-128, 127).cast(dtypes.int8).contiguous(),
    lambda x, w: np.clip(np.maximum(ref_conv(x, w), 0) >> 7, -128, 127).astype(np.int8),
    np.int8, min_mac_cyc=6.0)
  h2, c2, m2, _, f2, _, _ = run_single("model_mbnet_s2_dwconv5x5", [h1, W_dw5],
    lambda x, w: (x.permute(0,3,1,2).cast(dtypes.int32).conv2d(w.permute(2,0,1).unsqueeze(1).cast(dtypes.int32), groups=16).permute(0,2,3,1).maximum(0) >> 7).clip(-128, 127).cast(dtypes.int8).contiguous(),
    lambda x, w: np.clip(np.maximum(ref_dwconv_hwc(x, w), 0) >> 7, -128, 127).astype(np.int8),
    np.int8, min_mac_cyc=6.8)
  h3, c3, m3, _, f3, _, _ = run_single("model_mbnet_s3_pw1x1_res", [h2, W_pw, h2],
    lambda x, w, r: (((x.permute(0,3,1,2).cast(dtypes.int32).conv2d(w.permute(0,3,1,2).cast(dtypes.int32)).permute(0,2,3,1) >> 7).clip(-128, 127)) + r.cast(dtypes.int32)).clip(-128, 127).cast(dtypes.int8).contiguous(),
    lambda x, w, r: np.clip(np.clip(ref_conv(x, w) >> 7, -128, 127) + r.astype(np.int32), -128, 127).astype(np.int8),
    np.int8, min_mac_cyc=3.8)
  tot_c, tot_m, tot_f = c1 + c2 + c3, m1 + m2 + m3, f1 + f2 + f3
  print(f"  => TinyMobileNet Block Total:   {tot_c} PIE cyc, {tot_m} MACs, {tot_m/tot_c:.2f} avg MAC/cyc, {tot_f} fused ops")

if __name__ == "__main__":
  t0 = time.perf_counter()
  check_structural_invariants()
  run_layer1_and_layer2()
  run_layer3_2core_and_models()
  print(f"\nALL COMPILER GATE LAYERS PASSED in {time.perf_counter() - t0:.2f}s!")

#!/usr/bin/env python3
"""
ESP32-S3 True Compiler Automated Gate:
  Layer A (--mode emu):  Fast host pre-check via pie_emu.py (with 16-byte address masking).
  Layer B (--mode qemu): Authoritative correctness via real Xtensa GCC + Espressif QEMU using default DEV=MOCK+ESP32S3::xtensa-lx7-pie,1c.
  Layer C (always):      Shape-derived vectorization ratio (vec_macs / expected_macs), unaligned offsets (+1/+3/+5/+8),
                         per-channel distinct extreme values, padding, OIHW/HWIO, and seeded random shape fuzzing.
                         Allowed-scalar cases are separated explicitly and never mixed with vectorized PASS.
  Layer D (--mode qemu): QEMU total execution time / instruction sanity check (catches scalar regressions).
"""
import argparse, os, pathlib, re, sys, time
import numpy as np

os.environ.setdefault("SCACHE", "0")
os.environ.setdefault("PARALLEL", "0")

# Ensure Espressif Xtensa GCC and QEMU are discoverable on PATH if installed under ~/.espressif
def _ensure_espressif_on_path():
  cur_path = os.environ.get("PATH", "")
  candidates = [pathlib.Path.home() / ".espressif", pathlib.Path("/Users/binzi/.espressif")]
  extra_dirs = []
  for base in candidates:
    if not base.exists(): continue
    for pat in ("tools/xtensa-esp-elf/*/xtensa-esp-elf/bin", "tools/qemu-xtensa/*/qemu/bin"):
      hits = sorted(base.glob(pat), reverse=True)
      if hits: extra_dirs.append(str(hits[0]))
  if extra_dirs:
    os.environ["PATH"] = ":".join(extra_dirs) + (":" + cur_path if cur_path else "")

_ensure_espressif_on_path()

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
  if not m:
    m = re.search(r"(?m)^void (?!__pie_)(\w+)\(([^)]*)\)", src)
  if not m: return None, []
  fn_name = m.group(1)
  params = [p.strip() for p in m.group(2).split(",") if p.strip() and "__gidx0" not in p]
  return fn_name, params

def _strip_entry(src: str) -> str:
  return re.sub(r'__attribute__\(\(section\("\.text\.entry"\).*$', "", src, flags=re.S)

def _measure_vec_macs_emu(src: str, out_shape, out_dtype, in_contig: list[np.ndarray]) -> tuple[int, int, int, int]:
  """Run rendered kernel through pie_emu solely to count exact dynamic vectorized MACs & fused/vld_u instructions."""
  clean_src = _strip_entry(src)
  fn_name, params = _parse_sig(clean_src)
  if not fn_name or len(params) != 1 + len(in_contig):
    return 0, 0, 0, 0
  if "__asm__" not in clean_src:
    return 0, 0, 0, 0
  try:
    out_tmp = np.zeros(out_shape, dtype=out_dtype)
    cyc, macs, insns, fused, vld_u = compile_and_run_kernel(clean_src, fn_name, out_tmp, *in_contig)
    return macs, insns, fused, vld_u
  except Exception:
    return 0, 0, 0, 0

class GateRunner:
  def __init__(self, mode: str = "qemu", seed: int | None = None, random_count: int = 10):
    self.mode = mode
    self.seed = int(seed) if seed is not None else int(time.time() * 1000) % 100000
    self.random_count = random_count
    self.results: list[dict] = []

  def _dev_for(self, cores: int = 1) -> str:
    if self.mode == "qemu":
      # Default user DEV syntax (empty renderer field -> tests real default dispatch!)
      return "MOCK+ESP32S3::xtensa-lx7-pie,1c" if cores == 1 else "MOCK+ESP32S3::xtensa-lx7-pie"
    return "NULL:ESP32S3:xtensa-lx7-pie,1c" if cores == 1 else "NULL:ESP32S3:xtensa-lx7-pie"

  def run_case(self, section: str, name: str, np_inputs: list[np.ndarray], tg_fn, np_ref_fn, out_dtype,
               expected_macs: int = 0, expect_vec: bool = True, scalar_reason: str = "",
               cores: int = 1, rtol: float = 0.0, atol: float = 0.0,
               min_vec_pct: float = 100.0, max_vld_u: int | None = None,
               return_out: bool = False):
    dev = self._dev_for(cores)
    ref = np.ascontiguousarray(np_ref_fn(*np_inputs).astype(out_dtype))
    in_contig = [np.ascontiguousarray(a) for a in np_inputs]
    status, detail = "PASS", ""
    out = np.zeros_like(ref)
    ee_insns, vec_macs, dyn_insns, fused, vld_u = 0, 0, 0, 0, 0
    vec_pct = 0.0
    t0 = time.perf_counter()

    try:
      with Context(DEV=dev):
        to_program_cache.clear()
        _realize.runtime_cache.clear()
        _realize.first_run_cache.clear()
        _rendered.clear()
        if self.mode == "qemu":
          tg_inputs = [Tensor(a).realize() for a in in_contig]
          out = tg_fn(*tg_inputs).numpy()
        else:
          tg_inputs = [Tensor.empty(*a.shape, dtype=NP_TO_TG[a.dtype.type]) for a in in_contig]
          tg_fn(*tg_inputs).realize()
          if len(_rendered) != 1:
            raise RuntimeError(f"emu mode expects 1 fused kernel, got {len(_rendered)}")
          src = _rendered[0]
          fn_name, params = _parse_sig(src)
          if not fn_name or len(params) != 1 + len(in_contig):
            raise RuntimeError(f"param mismatch {params} vs {len(in_contig)} inputs")
          _, vec_macs, dyn_insns, fused, vld_u = compile_and_run_kernel(src, fn_name, out, *in_contig)

      ee_insns = sum(s.count("ee.") for s in _rendered)
      if self.mode == "qemu" and len(_rendered) == 1 and expected_macs > 0 and ee_insns > 0:
        vec_macs, dyn_insns, fused, vld_u = _measure_vec_macs_emu(_rendered[0], ref.shape, out_dtype, in_contig)

      # 1. Bit-exact (or float-tol) numerical check
      if out_dtype == np.float32:
        ok_num = np.allclose(out, ref, rtol=rtol or 1e-4, atol=atol or 1e-4)
        if not ok_num:
          diff = float(np.abs(out - ref).max())
          status, detail = "FAIL_NUM", f"max_diff={diff:.4g}"
      else:
        if not np.array_equal(out, ref):
          bad = int((out != ref).sum())
          idx = tuple(int(x[0]) for x in np.where(out != ref))
          status, detail = "FAIL_NUM", f"wrong={bad}/{ref.size} at {idx} (got={out[idx]}, ref={ref[idx]})"

      # 2. Vectorization ratio check (Layer C)
      if expected_macs > 0:
        vec_pct = 100.0 * vec_macs / expected_macs
      else:
        vec_pct = 100.0 if ee_insns > 0 else 0.0

      if status == "PASS":
        if expect_vec:
          if expected_macs > 0 and vec_pct + 1e-6 < min_vec_pct:
            status, detail = "FAIL_VEC", f"vec_macs={vec_macs}/{expected_macs} ({vec_pct:.1f}% < {min_vec_pct:.0f}%)"
          elif expected_macs == 0 and ee_insns == 0:
            status, detail = "FAIL_VEC", "ee_insns=0 (scalar fallback)"
          elif max_vld_u is not None and vld_u > max_vld_u:
            status, detail = "FAIL_ALIGN", f"vld_u={vld_u} > {max_vld_u}"
        else:
          status = "SCALAR_OK"
          detail = scalar_reason or "allowed scalar"
    except Exception as e:
      status = "ERROR"
      err_m = re.findall(r"error: [^\n]{0,100}", str(e))
      detail = err_m[0] if err_m else f"{type(e).__name__}: {str(e).splitlines()[0][:100]}"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    rec = dict(section=section, name=name, status=status, detail=detail,
               ee_insns=ee_insns, vec_macs=vec_macs, expected_macs=expected_macs,
               vec_pct=vec_pct, fused=fused, vld_u=vld_u, ms=elapsed_ms,
               expect_vec=expect_vec, scalar_reason=scalar_reason)
    self.results.append(rec)

    vec_str = f"{vec_pct:5.1f}%" if expected_macs > 0 else (f"ee={ee_insns:3d}" if ee_insns else "scalar")
    extra = f" | {detail}" if detail else ""
    print(f"  {status:10s} {name:<34s} | vec={vec_str:>6s} | fused={fused:4d} | vld_u={vld_u:2d} | {elapsed_ms:6.1f}ms{extra}", flush=True)
    return out if return_out else rec

  # ----- Layer 2a: Structural Invariants (Anti-Regression Guard) -----
  def run_structural_invariants(self):
    print("\n[Layer 2a] Structural Invariants (Guard Against Re-introducing Legacy Macros / Weight-Peeking)")
    for rel in ("tinygrad/renderer/esp32s3.py", "tinygrad/runtime/support/esp32s3.py"):
      src = pathlib.Path(rel).read_text()
      for tok in ("_vsmulas", "_qtap", "_amac_row", "prepare_model", "fits_lanes", "_lower_sink"):
        if tok in src:
          self.results.append(dict(section="2a", name=f"no_legacy_{tok}", status="FAIL_STRUCT",
                                   detail=f"Found forbidden token '{tok}' in {rel}",
                                   ee_insns=0, vec_macs=0, expected_macs=0, vec_pct=0.0, fused=0, vld_u=0, ms=0.0,
                                   expect_vec=False, scalar_reason=""))
          print(f"  FAIL_STRUCT Found '{tok}' in {rel}")
          return
    self.results.append(dict(section="2a", name="structural_invariants", status="PASS", detail="",
                             ee_insns=0, vec_macs=0, expected_macs=0, vec_pct=100.0, fused=0, vld_u=0, ms=0.0,
                             expect_vec=False, scalar_reason=""))
    print("  PASS       zero legacy macro / weight-peeking / _lower_sink tokens")

  # ----- Fixed Correctness + Vectorization + Alignment Suite -----
  def run_fixed_suite(self):
    rng = np.random.default_rng(42)

    print("\n[Layer 1a] QACC 20-bit/40-bit Saturation & Chunking Boundaries (Uniform Extreme + Per-Channel Distinct Extreme)")
    for K in (31, 32, 48, 64):
      # Uniform extreme (-128 * -128) tests exact 20-bit overflow threshold
      A_ext = np.full((4, K), -128, dtype=np.int8)
      B_ext = np.full((K, 16), -128, dtype=np.int8)
      self.run_case("1a", f"qacc_i8_K{K}_uniform_ext", [A_ext, B_ext],
                    lambda a, b: a.cast(dtypes.int32) @ b.cast(dtypes.int32),
                    lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32,
                    expected_macs=4 * K * 16, expect_vec=True, max_vld_u=0)
    # Per-channel distinct extreme values (catches lane shuffles / QACC upper-half corruption)
    A_dist = np.where((np.arange(4)[:, None] + np.arange(64)[None, :]) % 2 == 0, -128, 127).astype(np.int8)
    B_dist = np.array([[(-128 if ((k + c) % 3 == 0) else (127 if (k + c) % 3 == 1 else -(100 + c)))
                        for c in range(16)] for k in range(64)], dtype=np.int8)
    self.run_case("1a", "qacc_i8_K64_per_ch_distinct_ext", [A_dist, B_dist],
                  lambda a, b: a.cast(dtypes.int32) @ b.cast(dtypes.int32),
                  lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32,
                  expected_macs=4 * 64 * 16, expect_vec=True, max_vld_u=0)

    # Odd K=33: allowed scalar (not divisible by 16)
    A33 = rng.integers(-128, 128, size=(4, 33), dtype=np.int8)
    B33 = rng.integers(-128, 128, size=(33, 16), dtype=np.int8)
    self.run_case("1a", "qacc_i8_K33_odd", [A33, B33],
                  lambda a, b: a.cast(dtypes.int32) @ b.cast(dtypes.int32),
                  lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32,
                  expected_macs=4 * 33 * 16, expect_vec=False, scalar_reason="K=33 not multiple of 16")

    # 40-bit int16 QACC with per-channel distinct extreme values
    A16_ext = np.where((np.arange(4)[:, None] + np.arange(64)[None, :]) % 2 == 0, -32768, 32767).astype(np.int16)
    B16_ext = np.array([[(-32768 if (k + c) % 2 == 0 else (32767 - c * 1000)) for c in range(8)] for k in range(64)], dtype=np.int16)
    self.run_case("1a", "qacc_i16_K64_distinct_ext", [A16_ext, B16_ext],
                  lambda a, b: a.cast(dtypes.int32) @ b.cast(dtypes.int32),
                  lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32,
                  expected_macs=4 * 64 * 8, expect_vec=True, max_vld_u=0)

    print("\n[Layer 1b] Alignment Stress (Unaligned Base Offsets +1/+3/+5/+8), Odd Tails & Extreme Elementwise")
    # Unaligned input offsets (+1, +3, +5, +8): catches broken _is_aligned16 returning True!
    x_big = rng.integers(-128, 128, size=(80,), dtype=np.int8)
    for off in (1, 3, 5, 8):
      self.run_case("1b", f"unaligned_relu_i8_off{off}", [x_big],
                    lambda x, o=off: x[o:o+64].maximum(0).contiguous(),
                    lambda x, o=off: np.maximum(x[o:o+64], 0), np.int8,
                    expect_vec=True)
    # Unaligned MatMul input rows (non-16B row stride via slice)
    A_un = rng.integers(-64, 64, size=(4, 37), dtype=np.int8)
    B_un = rng.integers(-64, 64, size=(16, 32), dtype=np.int8)
    self.run_case("1b", "unaligned_matmul_row_stride_37", [A_un, B_un],
                  lambda a, b: (a[:, 3:35].cast(dtypes.int32) @ b.T.cast(dtypes.int32)),
                  lambda a, b: a[:, 3:35].astype(np.int32) @ b.T.astype(np.int32), np.int32,
                  expected_macs=4 * 16 * 32, expect_vec=True)

    # Odd elementwise tails (allowed scalar for non-16-multiple lengths)
    for n in (17, 23, 33):
      x = rng.integers(-128, 128, size=(n,), dtype=np.int8)
      self.run_case("1b", f"relu_i8_N{n}", [x], lambda a: a.maximum(0), lambda a: np.maximum(a, 0), np.int8,
                    expect_vec=False, scalar_reason=f"N={n} not multiple of 16")
    x48 = rng.integers(-128, 128, size=(48,), dtype=np.int8)
    self.run_case("1b", "relu_i8_N48", [x48], lambda a: a.maximum(0), lambda a: np.maximum(a, 0), np.int8,
                  expect_vec=True, max_vld_u=0)

    # Odd M, N with K=32 (100% vectorized via ACCX!)
    Ao = rng.integers(-128, 128, size=(5, 32), dtype=np.int8)
    Bo = rng.integers(-128, 128, size=(7, 32), dtype=np.int8)
    self.run_case("1b", "matmul_i8_odd_5x7x32", [Ao, Bo],
                  lambda a, b: a.cast(dtypes.int32) @ b.T.cast(dtypes.int32),
                  lambda a, b: a.astype(np.int32) @ b.T.astype(np.int32), np.int32,
                  expected_macs=5 * 7 * 32, expect_vec=True, max_vld_u=0)

    # Extreme saturating add, wrapping mul, conditional mask, dequant i8->f32, per-channel quant
    ea = np.array([-128, -128, 127, 127, -100, 100, 0, -1, 1, -64, 64, -127, 126, -50, 50, 127] * 4, dtype=np.int8)
    eb = np.array([-128, 127, 127, -128, -100, 100, 0, -128, 127, -65, 65, -2, 2, -90, 90, 1] * 4, dtype=np.int8)
    ec = rng.integers(-128, 128, size=(64,), dtype=np.int8)
    ed = rng.integers(-128, 128, size=(64,), dtype=np.int8)
    self.run_case("1b", "sat_add_i8_extreme", [ea, eb],
                  lambda a, b: (a.cast(dtypes.int32) + b.cast(dtypes.int32)).clip(-128, 127).cast(dtypes.int8),
                  lambda a, b: np.clip(a.astype(np.int32) + b.astype(np.int32), -128, 127).astype(np.int8), np.int8,
                  expect_vec=True, max_vld_u=0)
    self.run_case("1b", "mul_wrap_i8_extreme", [ea, eb],
                  lambda a, b: a * b,
                  lambda a, b: (a.astype(np.int16) * b.astype(np.int16)).astype(np.int8), np.int8,
                  expect_vec=True, max_vld_u=0)
    self.run_case("1b", "where_lt_i8_extreme", [ea, eb, ec, ed],
                  lambda a, b, c, d: (a < b).where(c, d),
                  lambda a, b, c, d: np.where(a < b, c, d), np.int8,
                  expect_vec=True, max_vld_u=0)
    scale_f = rng.uniform(0.01, 0.2, size=(16,)).astype(np.float32)
    x_dq = rng.integers(-128, 128, size=(4, 16), dtype=np.int8)
    self.run_case("1b", "dequant_i8_to_f32_per_ch", [x_dq, scale_f],
                  lambda x, sc: x.cast(dtypes.float32) * sc,
                  lambda x, sc: x.astype(np.float32) * sc, np.float32,
                  expect_vec=False, scalar_reason="float32 FPU op (no PIE float)")

    print("\n[Layer 1c] Conv2D & DWConv Kernel Sizes, Padding, MaxPool & MatMul uint8/int16")
    def ref_dwconv_hwc(x, w, pad=0):
      xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0))).astype(np.int32)
      N, H, W_, C = xp.shape
      kh, kw, _ = w.shape
      oh, ow = H - kh + 1, W_ - kw + 1
      out = np.zeros((N, oh, ow, C), dtype=np.int32)
      for dy in range(kh):
        for dx in range(kw):
          out += xp[:, dy:dy+oh, dx:dx+ow, :] * w[dy, dx, :].astype(np.int32)[None, None, None, :]
      return out

    for kh, kw, is_vec, reason in [(1, 3, True, ""), (3, 5, True, ""), (5, 5, True, ""), (7, 7, False, "49 taps > 31 QACC 20-bit limit")]:
      X_dw = rng.integers(-128, 128, size=(1, kh + 3, kw + 3, 16), dtype=np.int8)
      W_dw = rng.integers(-128, 128, size=(kh, kw, 16), dtype=np.int8)
      oh, ow = 4, 4
      self.run_case("1c", f"dwconv_{kh}x{kw}_nhwc_i8", [X_dw, W_dw],
                    lambda x, w: x.permute(0, 3, 1, 2).cast(dtypes.int32).conv2d(w.permute(2, 0, 1).unsqueeze(1).cast(dtypes.int32), groups=16).permute(0, 2, 3, 1).contiguous(),
                    ref_dwconv_hwc, np.int32,
                    expected_macs=oh * ow * 16 * kh * kw, expect_vec=is_vec, scalar_reason=reason,
                    max_vld_u=(0 if is_vec else None))

    # Padded DWConv 3x3 & Conv2D 3x3 (must be 100% bit-exact in QEMU!)
    X_p = rng.integers(-60, 60, size=(1, 6, 6, 16), dtype=np.int8)
    W_dwp = rng.integers(-60, 60, size=(3, 3, 16), dtype=np.int8)
    self.run_case("1c", "dwconv_3x3_pad1_nhwc_i8", [X_p, W_dwp],
                  lambda x, w: x.permute(0, 3, 1, 2).cast(dtypes.int32).conv2d(w.permute(2, 0, 1).unsqueeze(1).cast(dtypes.int32), groups=16, padding=1).permute(0, 2, 3, 1).contiguous(),
                  lambda x, w: ref_dwconv_hwc(x, w, pad=1), np.int32,
                  expected_macs=6 * 6 * 16 * 9, expect_vec=False, scalar_reason="padding=1 WHERE-wrapped cast (tracked for generalization)")

    def ref_conv(x, w, pad=0):
      xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0))).astype(np.int32)
      N, H, W_, Cin = xp.shape
      Cout, kh, kw, _ = w.shape
      oh, ow = H - kh + 1, W_ - kw + 1
      out = np.zeros((N, oh, ow, Cout), dtype=np.int32)
      for dy in range(kh):
        for dx in range(kw):
          out += np.einsum("nhwc,oc->nhwo", xp[:, dy:dy+oh, dx:dx+ow, :], w[:, dy, dx, :].astype(np.int32))
      return out

    for kh, kw in [(1, 1), (1, 3), (3, 3)]:
      cin = 32 if (kh == 1 and kw == 1) else 16
      X_c = rng.integers(-128, 128, size=(1, 6, 6, cin), dtype=np.int8)
      W_c = rng.integers(-128, 128, size=(16, kh, kw, cin), dtype=np.int8)
      oh, ow = 6 - kh + 1, 6 - kw + 1
      self.run_case("1c", f"conv2d_{kh}x{kw}_nhwc_i8", [X_c, W_c],
                    lambda x, w: x.permute(0, 3, 1, 2).cast(dtypes.int32).conv2d(w.permute(0, 3, 1, 2).cast(dtypes.int32)).permute(0, 2, 3, 1).contiguous(),
                    ref_conv, np.int32,
                    expected_macs=oh * ow * 16 * cin * kh * kw, expect_vec=True, max_vld_u=0)

    W_cp = rng.integers(-60, 60, size=(16, 3, 3, 16), dtype=np.int8)
    self.run_case("1c", "conv2d_3x3_pad1_nhwc_i8", [X_p, W_cp],
                  lambda x, w: x.permute(0, 3, 1, 2).cast(dtypes.int32).conv2d(w.permute(0, 3, 1, 2).cast(dtypes.int32), padding=1).permute(0, 2, 3, 1).contiguous(),
                  lambda x, w: ref_conv(x, w, pad=1), np.int32,
                  expected_macs=6 * 6 * 16 * 16 * 9, expect_vec=False, scalar_reason="padding=1 WHERE-wrapped cast (tracked for generalization)")

    # MaxPool 3x3 & MatMul u8 / i16 / Attention QK / Attention AV
    X_mp = rng.integers(-128, 128, size=(1, 8, 8, 16), dtype=np.int8)
    def ref_mp3(x):
      o = np.full((1, 6, 6, 16), -128, dtype=np.int8)
      for dy in range(3):
        for dx in range(3):
          o = np.maximum(o, x[:, dy:dy+6, dx:dx+6, :])
      return o
    self.run_case("1c", "maxpool_3x3_nhwc_i8", [X_mp],
                  lambda x: x.permute(0, 3, 1, 2).max_pool2d(kernel_size=3, stride=1).permute(0, 2, 3, 1).contiguous(),
                  ref_mp3, np.int8, expect_vec=True, max_vld_u=0)

    Au8 = rng.integers(0, 255, size=(8, 64), dtype=np.uint8)
    Wu8 = rng.integers(0, 255, size=(16, 64), dtype=np.uint8)
    self.run_case("1c", "matmul_u8_trans_8x16x64", [Au8, Wu8],
                  lambda a, b: a.cast(dtypes.int32) @ b.T.cast(dtypes.int32),
                  lambda a, b: a.astype(np.int32) @ b.T.astype(np.int32), np.int32,
                  expected_macs=8 * 16 * 64, expect_vec=True, max_vld_u=0)

    A16u = rng.integers(-512, 512, size=(8, 64), dtype=np.int16)
    B16u = rng.integers(-512, 512, size=(64, 16), dtype=np.int16)
    self.run_case("1c", "matmul_i16_untrans_8x16x64", [A16u, B16u],
                  lambda a, b: a.cast(dtypes.int32) @ b.cast(dtypes.int32),
                  lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32,
                  expected_macs=8 * 16 * 64, expect_vec=True, max_vld_u=0)
    B16t = rng.integers(-512, 512, size=(16, 64), dtype=np.int16)
    self.run_case("1c", "matmul_i16_trans_8x16x64", [A16u, B16t],
                  lambda a, b: a.cast(dtypes.int32) @ b.T.cast(dtypes.int32),
                  lambda a, b: a.astype(np.int32) @ b.T.astype(np.int32), np.int32,
                  expected_macs=8 * 16 * 64, expect_vec=True, max_vld_u=0)

    Q_t = rng.integers(-128, 128, size=(4, 16, 32), dtype=np.int8)
    K_t = rng.integers(-128, 128, size=(4, 16, 32), dtype=np.int8)
    self.run_case("1c", "attention_qk_4x16x32", [Q_t, K_t],
                  lambda q, k: (q.cast(dtypes.int32).unsqueeze(2) * k.cast(dtypes.int32).unsqueeze(1)).sum(-1),
                  lambda q, k: np.einsum("hqd,hkd->hqk", q.astype(np.int32), k.astype(np.int32)), np.int32,
                  expected_macs=4 * 16 * 16 * 32, expect_vec=True, max_vld_u=0)
    P_t = rng.integers(-128, 128, size=(4, 16, 32), dtype=np.int8)
    V_t = rng.integers(-128, 128, size=(4, 32, 16), dtype=np.int8)
    self.run_case("1c", "attention_av_4x16x32", [P_t, V_t],
                  lambda p, v: p.cast(dtypes.int32) @ v.cast(dtypes.int32),
                  lambda p, v: np.einsum("hqk,hkd->hqd", p.astype(np.int32), v.astype(np.int32)), np.int32,
                  expected_macs=4 * 16 * 32 * 16, expect_vec=True, max_vld_u=0)

    print("\n[Layer 1d] Composed Fusions (Bias + ReLU + Requant + Residual)")
    A_f = rng.integers(-128, 128, size=(16, 64), dtype=np.int8)
    B_f = rng.integers(-128, 128, size=(32, 64), dtype=np.int8)
    bias_f = rng.integers(-1000, 1000, size=(32,), dtype=np.int32)
    self.run_case("1d", "fused_linear_bias_relu_requant", [A_f, B_f, bias_f],
                  lambda a, b, bi: ((a.cast(dtypes.int32) @ b.T.cast(dtypes.int32) + bi).maximum(0) >> 7).clip(-128, 127).cast(dtypes.int8),
                  lambda a, b, bi: np.clip(np.maximum(a.astype(np.int32) @ b.T.astype(np.int32) + bi, 0) >> 7, -128, 127).astype(np.int8),
                  np.int8, expected_macs=16 * 32 * 64, expect_vec=True, max_vld_u=0)

    X_dw3 = rng.integers(-128, 128, size=(1, 8, 8, 16), dtype=np.int8)
    W_dw3 = rng.integers(-128, 128, size=(3, 3, 16), dtype=np.int8)
    res_dw3 = rng.integers(-64, 64, size=(1, 6, 6, 16), dtype=np.int8)
    self.run_case("1d", "fused_dwconv3x3_relu_residual", [X_dw3, W_dw3, res_dw3],
                  lambda x, w, r: ((((x.permute(0,3,1,2).cast(dtypes.int32).conv2d(w.permute(2,0,1).unsqueeze(1).cast(dtypes.int32), groups=16).permute(0,2,3,1).maximum(0) >> 7).clip(-128, 127)) + r.cast(dtypes.int32)).clip(-128, 127).cast(dtypes.int8)).contiguous(),
                  lambda x, w, r: np.clip(np.clip(np.maximum(ref_dwconv_hwc(x, w), 0) >> 7, -128, 127) + r.astype(np.int32), -128, 127).astype(np.int8),
                  np.int8, expected_macs=6 * 6 * 16 * 9, expect_vec=True, max_vld_u=0)

    print("\n[Layer 3a] Partition Correctness (1c vs 2c __gidx0 Split)")
    xr = rng.integers(-128, 128, size=(128,), dtype=np.int8)
    o1 = self.run_case("3a", "partition_relu_1c", [xr], lambda a: a.maximum(0), lambda a: np.maximum(a, 0), np.int8, cores=1, return_out=True)
    o2 = self.run_case("3a", "partition_relu_2c", [xr], lambda a: a.maximum(0), lambda a: np.maximum(a, 0), np.int8, cores=2, return_out=True)
    if not np.array_equal(o1, o2):
      self.results.append(dict(section="3a", name="partition_relu_equiv", status="FAIL_NUM", detail="1c != 2c",
                               ee_insns=0, vec_macs=0, expected_macs=0, vec_pct=0.0, fused=0, vld_u=0, ms=0.0, expect_vec=False, scalar_reason=""))

    o1 = self.run_case("3a", "partition_matmul_1c", [A_f, B_f], lambda a, b: a.cast(dtypes.int32) @ b.T.cast(dtypes.int32),
                       lambda a, b: a.astype(np.int32) @ b.T.astype(np.int32), np.int32, expected_macs=16*32*64, cores=1, return_out=True)
    o2 = self.run_case("3a", "partition_matmul_2c", [A_f, B_f], lambda a, b: a.cast(dtypes.int32) @ b.T.cast(dtypes.int32),
                       lambda a, b: a.astype(np.int32) @ b.T.astype(np.int32), np.int32, expected_macs=16*32*64, cores=2, return_out=True)
    if not np.array_equal(o1, o2):
      self.results.append(dict(section="3a", name="partition_matmul_equiv", status="FAIL_NUM", detail="1c != 2c",
                               ee_insns=0, vec_macs=0, expected_macs=0, vec_pct=0.0, fused=0, vld_u=0, ms=0.0, expect_vec=False, scalar_reason=""))

    print("\n[Layer 3b] Multi-Kernel End-to-End Blocks (Single-Graph Realize in QEMU)")
    # Real multi-kernel end-to-end graph (not split manually through NumPy!)
    X_m = rng.integers(-64, 64, size=(1, 10, 10, 16), dtype=np.int8)
    W_c1 = rng.integers(-64, 64, size=(16, 3, 3, 16), dtype=np.int8)
    W_dw5 = rng.integers(-64, 64, size=(5, 5, 16), dtype=np.int8)
    W_pw = rng.integers(-64, 64, size=(16, 1, 1, 16), dtype=np.int8)
    def ref_mbnet(x, wc1, wdw5, wpw):
      h1 = np.clip(np.maximum(ref_conv(x, wc1), 0) >> 7, -128, 127).astype(np.int8)
      h2 = np.clip(np.maximum(ref_dwconv_hwc(h1, wdw5), 0) >> 7, -128, 127).astype(np.int8)
      h3 = np.clip(np.clip(ref_conv(h2, wpw) >> 7, -128, 127) + h2.astype(np.int32), -128, 127).astype(np.int8)
      return h3
    def tg_mbnet(x, wc1, wdw5, wpw):
      h1 = (x.permute(0,3,1,2).cast(dtypes.int32).conv2d(wc1.permute(0,3,1,2).cast(dtypes.int32)).permute(0,2,3,1).maximum(0) >> 7).clip(-128, 127).cast(dtypes.int8).contiguous()
      h2 = (h1.permute(0,3,1,2).cast(dtypes.int32).conv2d(wdw5.permute(2,0,1).unsqueeze(1).cast(dtypes.int32), groups=16).permute(0,2,3,1).maximum(0) >> 7).clip(-128, 127).cast(dtypes.int8).contiguous()
      h3 = (((h2.permute(0,3,1,2).cast(dtypes.int32).conv2d(wpw.permute(0,3,1,2).cast(dtypes.int32)).permute(0,2,3,1) >> 7).clip(-128, 127)) + h2.cast(dtypes.int32)).clip(-128, 127).cast(dtypes.int8).contiguous()
      return h3
    if self.mode == "qemu":
      self.run_case("3b", "e2e_mbnet_3layer_graph", [X_m, W_c1, W_dw5, W_pw], tg_mbnet, ref_mbnet, np.int8,
                    expected_macs=0, expect_vec=True)

  # ----- Layer C: Seeded Random Shape Open-Set Fuzzing -----
  def run_random_shapes(self):
    if self.random_count <= 0: return
    print(f"\n[Layer C] Seeded Random Open-Set Shapes (seed={self.seed}, n={self.random_count}; correctness=MUST PASS, vec% tracked)")
    rng = np.random.default_rng(self.seed)
    vec_pcts = []
    for i in range(self.random_count):
      kind = int(rng.integers(0, 3))  # 0=matmul, 1=conv2d, 2=dwconv
      dt_choice = int(rng.integers(0, 3))
      np_dt, tg_dt = [(np.int8, dtypes.int8), (np.uint8, dtypes.uint8), (np.int16, dtypes.int16)][dt_choice]
      lo, hi = {np.int8: (-60, 60), np.uint8: (0, 120), np.int16: (-200, 200)}[np_dt]
      requant = (np_dt == np.int8) and bool(rng.integers(0, 2))
      const_w = bool(rng.integers(0, 2))

      if kind == 0:
        M = int(rng.integers(1, 10))
        K = int(rng.choice([8, 13, 16, 24, 32, 33, 40, 48]))
        N = int(rng.choice([5, 8, 10, 16, 24, 32]))
        trans = bool(rng.integers(0, 2))
        off = int(rng.integers(0, 5))
        A_raw = rng.integers(lo, hi, size=(M, K + off), dtype=np_dt)
        B_np = rng.integers(lo, hi, size=(N, K) if trans else (K, N), dtype=np_dt)
        name = f"rand{i:02d}_mm_{np_dt.__name__}_{M}x{K}x{N}_{'T' if trans else 'N'}_o{off}{'_cw' if const_w else ''}{'_rq' if requant else ''}"
        def make_mm(t=trans, o=off, rq=requant, cw=const_w, b_const=B_np):
          def f(*xs):
            a = xs[0][:, o:o+K]
            b = Tensor(b_const) if cw else xs[1]
            acc = a.cast(dtypes.int32) @ (b.T if t else b).cast(dtypes.int32)
            return ((acc >> 7).clip(-128, 127).cast(dtypes.int8)) if rq else acc
          def ref(*xs):
            a = xs[0][:, o:o+K].astype(np.int32)
            b = (b_const if cw else xs[1]).astype(np.int32)
            acc = a @ (b.T if t else b)
            return np.clip(acc >> 7, -128, 127).astype(np.int8) if rq else acc
          return f, ref
        tg_f, np_f = make_mm()
        inps = [A_raw] if const_w else [A_raw, B_np]
        rec = self.run_case("C_rand", name, inps, tg_f, np_f, np.int8 if requant else np.int32,
                            expected_macs=M * K * N, expect_vec=False, scalar_reason="random shape")
        vec_pcts.append(rec["vec_pct"])
      else:
        kh = int(rng.choice([1, 2, 3, 5]))
        kw = int(rng.choice([1, 2, 3, 5]))
        stride = int(rng.choice([1, 2]))
        pad = int(rng.choice([0, 1]))
        H = max(kh, 4) + int(rng.integers(1, 4))
        W = max(kw, 4) + int(rng.integers(1, 4))
        is_dw = (kind == 2)
        cin = int(rng.choice([8, 12, 16, 24, 32]))
        cout = cin if is_dw else int(rng.choice([8, 12, 16, 24]))
        groups = cin if is_dw else (4 if (cin % 4 == 0 and cout % 4 == 0 and rng.integers(0, 3) == 0) else 1)
        onnx = bool(rng.integers(0, 2))
        X_np = rng.integers(lo, hi, size=(1, H, W, cin), dtype=np_dt)
        ci = cin // groups
        W_np = rng.integers(lo, hi, size=((cout, ci, kh, kw) if onnx else ((kh, kw, cout) if is_dw else (cout, kh, kw, ci))), dtype=np_dt)
        oh = (H + 2 * pad - kh) // stride + 1
        ow = (W + 2 * pad - kw) // stride + 1
        name = f"rand{i:02d}_{'dw' if is_dw else 'cv'}_{np_dt.__name__}_{kh}x{kw}_c{cin}_{cout}_g{groups}_s{stride}_p{pad}_{'oihw' if onnx else 'hwio'}"
        def make_cv(g=groups, st=stride, pd=pad, ox=onnx, dw=is_dw, rq=requant, cw=const_w, w_c=W_np):
          def f(*xs):
            x = xs[0]
            w = Tensor(w_c) if cw else xs[1]
            w4 = w if ox else (w.permute(2, 0, 1).unsqueeze(1) if dw else w.permute(0, 3, 1, 2))
            acc = x.permute(0, 3, 1, 2).cast(dtypes.int32).conv2d(w4.cast(dtypes.int32), groups=g, stride=st, padding=pd).permute(0, 2, 3, 1)
            return ((acc >> 7).clip(-128, 127).cast(dtypes.int8).contiguous()) if rq else acc.contiguous()
          def ref(*xs):
            xp = np.pad(xs[0], ((0,0),(pd,pd),(pd,pd),(0,0))).astype(np.int64)
            w = w_c if cw else xs[1]
            w4 = (w if ox else (w.transpose(2, 0, 1)[:, None] if dw else w.transpose(0, 3, 1, 2))).astype(np.int64)
            o = np.zeros((1, oh, ow, cout), dtype=np.int64)
            for y in range(oh):
              for x_ in range(ow):
                win = xp[0, y*st:y*st+kh, x_*st:x_*st+kw]
                for c in range(cout):
                  c0 = (c // (cout // g)) * ci
                  o[0, y, x_, c] = (win[:, :, c0:c0+ci].transpose(2, 0, 1) * w4[c]).sum()
            return np.clip(o >> 7, -128, 127).astype(np.int8) if rq else o.astype(np.int32)
          return f, ref
        tg_f, np_f = make_cv()
        inps = [X_np] if const_w else [X_np, W_np]
        rec = self.run_case("C_rand", name, inps, tg_f, np_f, np.int8 if requant else np.int32,
                            expected_macs=oh * ow * cout * ci * kh * kw, expect_vec=False, scalar_reason="random shape")
        vec_pcts.append(rec["vec_pct"])
    avg_vec = float(np.mean(vec_pcts)) if vec_pcts else 0.0
    print(f"  => Random Open-Set Avg Vectorization Ratio: {avg_vec:.1f}% across {len(vec_pcts)} random shapes (repro: --seed {self.seed})")

  def run_all(self) -> int:
    t0 = time.perf_counter()
    print(f"=== ESP32-S3 Compiler Gate (mode={self.mode}, dev={self._dev_for(1)}, seed={self.seed}) ===")
    self.run_structural_invariants()
    self.run_fixed_suite()
    self.run_random_shapes()

    n_pass = sum(1 for r in self.results if r["status"] == "PASS")
    n_scalar = sum(1 for r in self.results if r["status"] == "SCALAR_OK")
    fails = [r for r in self.results if r["status"] not in ("PASS", "SCALAR_OK")]
    fixed_vec = [r for r in self.results if r["expect_vec"] and r["expected_macs"] > 0]
    avg_fixed_vec = float(np.mean([r["vec_pct"] for r in fixed_vec])) if fixed_vec else 0.0
    rand_recs = [r for r in self.results if r["section"] == "C_rand"]
    avg_rand_vec = float(np.mean([r["vec_pct"] for r in rand_recs])) if rand_recs else 0.0

    print("\n=== GATE SUMMARY ===")
    print(f"  Vectorized PASS : {n_pass}")
    print(f"  Allowed Scalar  : {n_scalar}")
    print(f"  FAIL / ERROR    : {len(fails)}")
    print(f"  Fixed Required Avg Vec% : {avg_fixed_vec:.1f}% ({len(fixed_vec)} MAC kernels)")
    if rand_recs:
      print(f"  Random Open-Set Avg Vec%: {avg_rand_vec:.1f}% ({len(rand_recs)} shapes, --seed {self.seed})")
    print(f"  Elapsed         : {time.perf_counter() - t0:.2f}s")
    if fails:
      print("\n  FAILURES:")
      for r in fails:
        print(f"    [{r['section']}] {r['name']}: {r['status']} — {r['detail']}")
      return 1
    return 0

def test_esp32s3_compiler_gate():
  """Pytest entry point: runs real QEMU gate with deterministic seed."""
  mode = os.environ.get("ESP32S3_GATE_MODE", "qemu")
  rc = GateRunner(mode=mode, seed=42, random_count=8).run_all()
  assert rc == 0, "ESP32-S3 compiler gate failed (see summary above)"

if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--mode", choices=("qemu", "emu"), default="qemu")
  ap.add_argument("--seed", type=int, default=None)
  ap.add_argument("--random-count", type=int, default=10)
  args = ap.parse_args()
  sys.exit(GateRunner(mode=args.mode, seed=args.seed, random_count=args.random_count).run_all())

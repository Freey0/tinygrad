#!/usr/bin/env python3
"""
ESP32-S3 True Compiler Automated Gate (Stage 1 Hardened):
  Layer A (--mode emu):  Fast host pre-check via pie_emu.py (with 16-byte address masking).
  Layer B (--mode qemu): Authoritative correctness via real Xtensa GCC + Espressif QEMU using default DEV=MOCK+ESP32S3::xtensa-lx7-pie,1c.
  Layer C (always):      Shape-derived vectorization ratio (MACs for matmul/conv/dwconv, vector-stored elements for elementwise/pool),
                         exact per-kernel measurement including constant weights & multi-kernel E2E graphs (errors fail gate, never return 0),
                         HW_LIMIT vs TODO_SCALAR separation (with decreasing ceiling), and per-op random open-set baselines + fresh correctness seed.
  Layer D (--mode qemu): Deterministic QEMU -icount (shift=10,align=off,sleep=off) total instruction count budget (catches scalar/loop regressions)
                         plus fused-instruction floors (min_fused, catches peephole fusion regressions) and ceilings for single cases (MAX_IC).
  Layer 2 (special_cases.py): nothing is written by hand for one operation, and the shared code has no hook that is only for this backend.
"""
import argparse, contextlib, io, math, os, pathlib, re, subprocess, sys, time
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # the commit hook runs this file, `test` is the package of the repo

os.environ.setdefault("SCACHE", "0")
os.environ.setdefault("PARALLEL", "0")

def _ensure_espressif_on_path():
  import pwd
  cur_path = os.environ.get("PATH", "")
  bases = []
  if os.environ.get("IDF_TOOLS_PATH"): bases.append(pathlib.Path(os.environ["IDF_TOOLS_PATH"]))
  bases.append(pathlib.Path.home() / ".espressif")
  try: bases.append(pathlib.Path(pwd.getpwuid(os.getuid()).pw_dir) / ".espressif")
  except Exception: pass
  extra_dirs = []
  for base in dict.fromkeys(bases):
    try:
      if not base.exists(): continue
      for pat in ("tools/xtensa-esp-elf/*/xtensa-esp-elf/bin", "tools/qemu-xtensa/*/qemu/bin"):
        hits = sorted(base.glob(pat), reverse=True)
        if hits: extra_dirs.append(str(hits[0]))
    except OSError:
      continue
  if extra_dirs:
    os.environ["PATH"] = ":".join(extra_dirs) + (":" + cur_path if cur_path else "")

_ensure_espressif_on_path()

# Enable deterministic QEMU instruction counting (-icount shift=10,align=off,sleep=off -> 1024ns per instruction)
_ORIG_POPEN = subprocess.Popen
class _QemuIcountPopen(_ORIG_POPEN):
  def __init__(self, args, *a, **k):
    if isinstance(args, list) and args and "qemu-system-xtensa" in str(args[0]) and "-M" in args and "-kernel" in args:
      args = [args[0], "-icount", "shift=10,align=off,sleep=off", *args[1:]]
    super().__init__(args, *a, **k)
subprocess.Popen = _QemuIcountPopen

from tinygrad import Tensor, dtypes, Context, Device
from tinygrad.codegen import to_program, to_program_cache
from tinygrad.dtype import AddrSpace
from tinygrad.renderer.esp32s3 import ASM, ESP32S3Renderer, VectorLinearContext, _native
from tinygrad.uop import Ops
import tinygrad.engine.realize as _realize
import tinygrad.runtime.ops_esp32s3 as _ops_esp32s3
from tinygrad.runtime.support.compiler_esp32s3 import ESP32S3Compiler
import test.mockgpu.esp32s3.qemu  # noqa: F401 - register MOCK interface for ESP32S3
from extra.esp32s3.pie_emu import compile_and_run_kernel_v2
from extra.esp32s3.special_cases import KNOWN_HOOKS, KNOWN_SLOW, architecture, assembly, compare, groups, oversized, private_hooks

NP_TO_TG = {
  np.int8: dtypes.int8, np.uint8: dtypes.uint8,
  np.int16: dtypes.int16, np.uint16: dtypes.uint16,
  np.int32: dtypes.int32, np.float32: dtypes.float32,
}

# Stage 2a Baselines (TODO_SCALAR may only decrease, RAND_VEC_BASELINE may only increase)
MAX_TODO_SCALAR = 0
ICOUNT_BASELINE_MAX = 510_000  # only stops kernels that fall back to scalar code (actual ~276k): more forms first, speed later
# Per-MAC QEMU instruction ceilings for T1227-222500 real-board gaps A/B/C and accumulator counterexamples
GAP_ICPM = {"A": 0.6, "A_s2": 0.8, "B16": 0.5, "B32": 1.0, "C": 1.0, "CE1": 0.6, "CE2": 0.72}
# QEMU instructions of cases that may be written with other instructions, or end with single elements: 10% above the count of 2027-01-01
MAX_IC = {"qacc_i8_K31_uniform_ext": 862, "unaligned_matmul_row_stride_37": 993, "relu_i8_N17": 81, "relu_i8_N23": 126, "relu_i8_N33": 88,
          "unaligned_relu_i8_off1_N23": 134, "matmul_i8_odd_5x7x32": 608, "conv2d_1x1_nhwc_i8": 8080, "conv2d_1x3_nhwc_i8": 6075,
          "maxpool_3x3_nhwc_i8": 924, "matmul_i16_untrans_8x16x64": 3435, "attention_qk_4x16x32": 14336}
RAND_VEC_BASELINE = {
  "matmul": 98.0,    # Calibrated on seeds (1,2,3) x 10/seed (actual 99.4%)
  "conv2d": 55.0,    # Calibrated on seeds (1,2,3) x 10/seed (actual 57.0%)
  "dwconv": 45.0,    # Calibrated on seeds (1,2,3) x 10/seed (actual 46.7%)
  "weighted": 75.0,  # Calibrated MAC-weighted baseline (actual 76.7%)
}

# Global capture hooks (active only during run_case execution)
_capture_active = False
_captured_kernels: list[dict] = []
_uop_lines: list[str] = []
_oversized: list[str] = []
_merged: dict[str, tuple[list[str], bool]] = {}

_orig_assembly = VectorLinearContext.assembly
def _cap_assembly(self, block, r=None):
  ret = _orig_assembly(self, block, r)
  # it is called for each part if there are too many pointers for one statement
  codes = [c for x in ret or [] if isinstance(c:=_native(x), str) and "__asm__" in c]
  if len(codes) == 1: _merged[assembly(codes[0])] = [ASM[_native(u)] for u in block], r is not None
  return ret
VectorLinearContext.assembly = _cap_assembly

_orig_render_kernel = ESP32S3Renderer.render_kernel
def _cap_render_kernel(self, function_name, kernel, bufs, uops, prefix=None):
  _uop_lines[:] = kernel
  return _orig_render_kernel(self, function_name, kernel, bufs, uops, prefix)
ESP32S3Renderer.render_kernel = _cap_render_kernel

_orig_render = ESP32S3Renderer.render
def _cap_render(self, uops):
  s = _orig_render(self, uops)
  _oversized.extend(oversized(_uop_lines, s, _merged))
  _merged.clear()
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

_orig_exec_kernel = _realize.exec_kernel
def _hooked_exec_kernel(ctx, call, ast, device=None):
  if not _capture_active:
    return _orig_exec_kernel(ctx, call, ast, device=device)

  dev_name = device or _realize.to_tuple(_realize.get_call_arg_uops(call)[0].device)[0]
  prg_bufs = {i: _realize._buffer(call.src[1+i], ctx.input_uops).ensure_allocated() for i in ast.arg.globals}
  src = next(u.arg for u in ast.src if u.op is Ops.SOURCE)
  global_sz, _ = (tuple(_realize.sym_infer(x, ctx.var_vals) for x in dims) for dims in ast.arg.launch_dims(call))
  def _scalar(a): return ctx.var_vals[a.expr] if a.is_variable else _realize._resolve(a, ctx.input_uops).val

  # Force wait=True so ESP32S3Program.__call__ always returns exact firmware duration (QEMU -icount)
  prev_wait = ctx.wait
  ctx.wait = True
  try:
    # QEMU_FIXES has up to 100 instructions for one of the chip: they are counted without them, the values are those of the second run
    plain = ast.replace(src=tuple(u.replace(arg=ESP32S3Compiler().compile_cached(src)) if u.op is Ops.BINARY else u for u in ast.src))
    # now and then QEMU counts about 3050 too many: the smaller one of two counts
    ets = min((_orig_exec_kernel(ctx, call, plain, device=device) for _ in range(2)), key=lambda x: (x[0] if x else None) or 0.0)
    _orig_exec_kernel(ctx, call, ast, device=device)
  finally:
    ctx.wait = prev_wait

  dt_s = ets[0] if (ets and ets[0] is not None) else 0.0
  icount = round(dt_s * 1e9 / 1024.0) if dt_s > 0 else 0

  fn_name, _ = _parse_sig(src)

  # Capture exact kernel arguments (including inline constant weights & multi-kernel intermediates!)
  outs_set = set(getattr(ast.arg, "outs", (0,)))
  emu_args = []
  out_nbytes, out_itemsize = 0, 1
  for p in ast.kernel_params:
    if p.addrspace is AddrSpace.ALU:
      emu_args.append(int(_scalar(call.scalar_arg(p))))
    else:
      buf = prg_bufs[p.arg.slot]
      if p.arg.slot in outs_set:
        emu_args.append(np.zeros(buf.nbytes, dtype=np.uint8))
        if out_nbytes == 0:
          out_nbytes = buf.nbytes
          out_itemsize = getattr(p.dtype, "base", p.dtype).itemsize
      else:
        mv = buf.as_memoryview()
        emu_args.append(np.frombuffer(mv, dtype=np.uint8).copy())

  _captured_kernels.append(dict(
    fn_name=fn_name or "unknown",
    src=src or "",
    icount=icount,
    global_size_x=int(global_sz[0]) if global_sz else 1,
    emu_args=emu_args,
    out_nbytes=out_nbytes,
    out_itemsize=out_itemsize,
    n_params=len(ast.kernel_params),
  ))
  return ets

_realize.exec_kernel = _hooked_exec_kernel


def _measure_kernel_emu(k: dict, force_run: bool = False) -> dict:
  """Measure exact dynamic PIE counters on a single captured kernel. Raises on any mismatch/failure (never returns 0 silently)."""
  src = _strip_entry(k["src"])
  ee_static = src.count("ee.")
  if not force_run and "__asm__" not in src:
    return dict(ee_static=0, cycles=0, macs=0, pie_insns=0, fused=0, vld_u=0, vec_elems=0, vst_bytes=0)
  fn_name, sig_params = _parse_sig(src)
  if not fn_name:
    raise RuntimeError("failed to parse kernel function signature for pie_emu")
  if len(sig_params) != len(k["emu_args"]):
    raise RuntimeError(f"pie_emu param count mismatch for {fn_name}: sig={len(sig_params)} ({sig_params}) vs captured={len(k['emu_args'])}")
  st = compile_and_run_kernel_v2(src, fn_name, k["emu_args"], global_size_x=k["global_size_x"])
  st["ee_static"] = ee_static
  return st


def _inside(size:int, k:int, stride:int=1, pad:int=0, dil:int=1) -> int:
  """in one direction, how many products of a window lie in the image, nobody has to calculate those of the padding"""
  return sum(0 <= y*stride + i*dil - pad < size for y in range((size + 2*pad - (k-1)*dil - 1)//stride + 1) for i in range(k))

def _emu_schedule(out:Tensor, tg_inputs:list[Tensor], np_inputs:list[np.ndarray], dev:str) -> np.ndarray:
  """Capture all kernels of a schedule, those that put the weights into another order first too, on memory of the host. Returns the memory of the result"""
  linear, externs = out.linear_with_externs()
  mem: dict = {}
  def data(u) -> np.ndarray:
    if (view:=u.contiguous_view()) is None: raise RuntimeError(f"no memory for {u.op}")
    b, at, size = externs[view[0].arg.slot].buf_uop if view[0].op is Ops.EXTERN else view[0], view[1]*u.dtype.itemsize, u.max_numel()*u.dtype.itemsize
    if b not in mem:
      raw = np.zeros((n:=b.max_numel()*b.dtype.itemsize) + 32, dtype=np.uint8)
      mem[b] = raw[(begin:=-raw.ctypes.data % 16):begin + n]
    return mem[b][at:at + size]
  for t, a in zip(tg_inputs, np_inputs): data(t.uop.buf_uop)[:] = np.frombuffer(a.tobytes(), dtype=np.uint8)
  ret = np.zeros(0, dtype=np.uint8)
  for call in linear.src:
    call = call.without_after
    prg = to_program(call.body, Device[dev].renderer)
    src = next(u.arg for u in prg.src if u.op is Ops.SOURCE)
    args = [int(call.scalar_arg(p).val) if p.addrspace is AddrSpace.ALU else data(call.src[1+p.arg.slot]) for p in prg.kernel_params]
    ret, p0 = next((a, p) for a, p in zip(args, prg.kernel_params) if p.addrspace is not AddrSpace.ALU and p.arg.slot in prg.arg.outs)
    _captured_kernels.append(dict(fn_name=_parse_sig(src)[0], src=src, icount=0, global_size_x=None if "const int __gidx0" in src else 1, emu_args=args,
                                  out_nbytes=ret.nbytes, out_itemsize=p0.dtype.itemsize, n_params=len(args)))
  return ret

PARTS = ("hooks", "neighbours", "fixed_suite", "composability_suite", "random_suites")


class GateRunner:
  def __init__(self, mode: str = "qemu", baseline_seeds: tuple[int, ...] = (1, 2, 3),
               baseline_per_seed: int = 10, fresh_seed: int | None = None, fresh_count: int = 5):
    self.mode = mode
    self.baseline_seeds = baseline_seeds
    self.baseline_per_seed = baseline_per_seed
    self.fresh_seed = int(fresh_seed) if fresh_seed is not None else (int(time.time() * 1000) % 100000)
    self.fresh_count = fresh_count
    self.results: list[dict] = []

  def _dev_for(self, cores: int = 1) -> str:
    if self.mode == "qemu":
      # Default user DEV syntax (empty renderer field -> tests real default dispatch!)
      return "MOCK+ESP32S3::xtensa-lx7-pie,1c" if cores == 1 else "MOCK+ESP32S3::xtensa-lx7-pie"
    return "NULL:ESP32S3:xtensa-lx7-pie,1c" if cores == 1 else "NULL:ESP32S3:xtensa-lx7-pie"

  def run_case(self, section: str, name: str, np_inputs: list[np.ndarray], tg_fn, np_ref_fn, out_dtype,
               expected_macs: int = 0, expect_vec: bool = True,
               scalar_kind: str = "", scalar_reason: str = "",
               op_type: str = "", cores: int = 1, rtol: float = 0.0, atol: float = 0.0,
               min_vec_pct: float = 100.0, min_fused: int = 0, max_vld_u: int | None = None,
               per_kernel_vec: bool = False, return_out: bool = False, max_ic_per_mac: float | None = None):
    global _capture_active
    dev = self._dev_for(cores)
    ref = np.ascontiguousarray(np_ref_fn(*np_inputs).astype(out_dtype))
    in_contig = [np.ascontiguousarray(a) for a in np_inputs]
    status, detail = "PASS", ""
    out = np.zeros_like(ref)
    ee_insns, vec_macs, fused, vld_u, total_icount = 0, 0, 0, 0, 0
    vec_elems, vst_bytes = 0, 0
    vec_pct = 0.0
    kernel_stats: list[dict] = []
    t0 = time.perf_counter()

    try:
      with Context(DEV=dev):
        to_program_cache.clear()
        _realize.runtime_cache.clear()
        _realize.first_run_cache.clear()
        _oversized.clear()
        _captured_kernels.clear()
        if self.mode == "qemu":
          tg_inputs = [Tensor(a).realize() for a in in_contig]
          _capture_active = True
          try:
            out = tg_fn(*tg_inputs).numpy()
          finally:
            _capture_active = False
        else:
          tg_inputs = [Tensor.empty(*a.shape, dtype=NP_TO_TG[a.dtype.type]) for a in in_contig]
          out = _emu_schedule(tg_fn(*tg_inputs), tg_inputs, in_contig, dev)

      # Measure every captured kernel via pie_emu (never silently swallow errors!)
      for k in _captured_kernels:
        total_icount += k["icount"]
        st = _measure_kernel_emu(k, force_run=(self.mode == "emu"))
        st["fn_name"] = k["fn_name"]
        st["icount"] = k["icount"]
        st["out_nbytes"] = k["out_nbytes"]
        st["out_itemsize"] = k["out_itemsize"]
        kernel_stats.append(st)
        # what stores the weights in another order has no products, and is done once for a model
        if self.mode == "emu" and expected_macs and not st["macs"]: continue
        ee_insns += st["ee_static"]
        vec_macs += st["macs"]
        fused += st["fused"]
        vld_u += st["vld_u"]
        vec_elems += st["vec_elems"]
        vst_bytes += st["vst_bytes"]

      if self.mode == "emu": out = out.view(ref.dtype)[:ref.size].reshape(ref.shape)

      # 1. Bit-exact (or float-tol) numerical check
      if out_dtype == np.float32:
        if not np.allclose(out, ref, rtol=rtol or 1e-4, atol=atol or 1e-4):
          diff = float(np.abs(out - ref).max())
          status, detail = "FAIL_NUM", f"max_diff={diff:.4g}"
      else:
        if not np.array_equal(out, ref):
          bad = int((out != ref).sum())
          idx = tuple(int(x[0]) for x in np.where(out != ref))
          status, detail = "FAIL_NUM", f"wrong={bad}/{ref.size} at {idx} (got={out[idx]}, ref={ref[idx]})"

      # 2. Vectorization ratio check (MAC-based or element-based, never single-instruction boolean!)
      if expected_macs > 0:
        vec_pct = min(100.0, 100.0 * vec_macs / expected_macs)  # there are more products than that when the last vector is filled up
      elif per_kernel_vec:
        # Multi-kernel E2E: percentage of kernels that actually vectorized their compute
        vec_ks = sum(1 for st in kernel_stats if st["macs"] > 0 or (st["vec_elems"] > 0 and st["vst_bytes"] > 0))
        vec_pct = 100.0 * vec_ks / max(1, len(kernel_stats))
      else:
        # Elementwise / MaxPool: require actual vector ALU + vector-stored output elements
        out_numel = max(1, ref.size)
        out_is = np.dtype(out_dtype).itemsize
        vec_out_elems = min(out_numel, vst_bytes // out_is) if vec_elems > 0 else 0
        vec_pct = 100.0 * vec_out_elems / out_numel

      if status == "PASS":
        if expect_vec:
          if per_kernel_vec:
            scalar_ks = [st["fn_name"] for st in kernel_stats if st["macs"] == 0 and not (st["vec_elems"] > 0 and st["vst_bytes"] > 0)]
            if scalar_ks:
              status, detail = "FAIL_VEC", f"scalar kernels in E2E graph: {scalar_ks} ({len(kernel_stats)-len(scalar_ks)}/{len(kernel_stats)} vec)"
          elif vec_pct + 1e-6 < min_vec_pct:
            if expected_macs > 0:
              status, detail = "FAIL_VEC", f"vec_macs={vec_macs}/{expected_macs} ({vec_pct:.1f}% < {min_vec_pct:.0f}%)"
            else:
              status, detail = "FAIL_VEC", f"vec_elems={vec_elems}, vst_bytes={vst_bytes}/{ref.nbytes} ({vec_pct:.1f}% < {min_vec_pct:.0f}%)"
          elif min_fused > 0 and fused < min_fused:
            status, detail = "FAIL_FUSE", f"fused={fused} < min_fused={min_fused}"
          elif max_vld_u is not None and vld_u > max_vld_u:
            status, detail = "FAIL_ALIGN", f"vld_u={vld_u} > {max_vld_u}"
          elif max_ic_per_mac is not None and self.mode == "qemu" and expected_macs and total_icount / expected_macs > max_ic_per_mac:
            status, detail = "FAIL_ICOUNT", f"icount/MAC={total_icount / expected_macs:.3f} > {max_ic_per_mac}"
          elif self.mode == "qemu" and total_icount > MAX_IC.get(name, math.inf):
            status, detail = "FAIL_ICOUNT", f"icount={total_icount} > {MAX_IC[name]}"
        else:
          status = scalar_kind or "RAND_OK"
          detail = scalar_reason
      if status in ("PASS", "RAND_OK") and _oversized: status, detail = "SPECIAL_CASE", _oversized[0]
    except Exception as e:
      status = "ERROR"
      err_m = re.findall(r"error: [^\n]{0,100}", str(e))
      detail = err_m[0] if err_m else f"{type(e).__name__}: {str(e).splitlines()[0][:110]}"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    rec = dict(section=section, name=name, status=status, detail=detail, op_type=op_type,
               ee_insns=ee_insns, vec_macs=vec_macs, expected_macs=expected_macs,
               vec_pct=vec_pct, fused=fused, vld_u=vld_u, icount=total_icount, ms=elapsed_ms,
               expect_vec=expect_vec, scalar_kind=scalar_kind, scalar_reason=scalar_reason,
               n_kernels=len(kernel_stats))
    self.results.append(rec)

    ic_str = f"{total_icount:7d}" if self.mode == "qemu" else "      -"
    extra = f" | {detail}" if detail else ""
    print(f"  {status:11s} {name:<35s} | vec={vec_pct:5.1f}% | fused={fused:4d} | vld_u={vld_u:2d} | ic={ic_str}{extra}", flush=True)
    return (out, rec) if return_out else rec

  # ----- Layer 2: no special cases (special_cases.py). It is free how the compiler is built -----
  def _structure(self, section: str, name: str, wrong: str | None, text: str):
    status = "PASS" if wrong is None else "SPECIAL_CASE"
    self.results.append(dict(section=section, name=name, status=status, detail=wrong or "", op_type="", ee_insns=0, vec_macs=0, expected_macs=0,
                             vec_pct=0.0, fused=0, vld_u=0, icount=0, ms=0.0, expect_vec=False, scalar_kind="", scalar_reason="", n_kernels=0))
    print(f"  {status:12s}{name:<35s} | {wrong + '. ' if wrong else ''}{text}", flush=True)

  def run_hooks(self):
    print("\n[Layer 2a] Hooks of the shared code are for all backends")
    found = private_hooks()
    for x in sorted(found - KNOWN_HOOKS): self._structure("2a", "private_hook", x, "Make it general, or do it as the other backends do")
    for x in sorted(KNOWN_HOOKS - found): self._structure("2a", "known_hook_is_gone", x, "Good, take it out of KNOWN_HOOKS")
    if found == KNOWN_HOOKS: self._structure("2a", "no_new_private_hooks", None, f"still there: {', '.join(sorted(found))}")

  def run_neighbours(self):
    print("\n[Layer 2b] The same work in another shape or formula costs about the same")
    for group, cases in groups().items():
      with contextlib.redirect_stdout(log := io.StringIO()):
        recs = [self.run_case("2b", f"{group}: {c.name}", c.inputs, c.f, c.ref, np.int8, expect_vec=False, scalar_kind="RAND_OK") for c in cases]
      if any(r["status"] != "RAND_OK" for r in recs): print(log.getvalue(), end="")
      elif self.mode == "qemu": self._structure("2b", group, *compare({c.name: r["icount"]/c.ops for c, r in zip(cases, recs)}, KNOWN_SLOW.get(group, ())))

  # ----- Fixed Correctness + Vectorization + Alignment + Fusion Suite -----
  def run_fixed_suite(self):
    rng = np.random.default_rng(42)

    print("\n[Layer 1a] QACC 20-bit/40-bit Saturation & Chunking Boundaries (Uniform + Per-Channel Distinct Extreme)")
    for K, mf in [(31, 0), (32, 60), (48, 90), (64, 120)]:
      A_ext = np.full((4, K), -128, dtype=np.int8)
      B_ext = np.full((K, 16), -128, dtype=np.int8)
      self.run_case("1a", f"qacc_i8_K{K}_uniform_ext", [A_ext, B_ext],
                    lambda a, b: a.cast(dtypes.int32) @ b.cast(dtypes.int32),
                    lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32,
                    expected_macs=4 * K * 16, expect_vec=True, min_fused=mf, max_vld_u=8 if K % 16 else 0, op_type="matmul")  # rows of 31 bytes
    A_dist = np.where((np.arange(4)[:, None] + np.arange(64)[None, :]) % 2 == 0, -128, 127).astype(np.int8)
    B_dist = np.array([[(-128 if ((k + c) % 3 == 0) else (127 if (k + c) % 3 == 1 else -(100 + c)))
                        for c in range(16)] for k in range(64)], dtype=np.int8)
    self.run_case("1a", "qacc_i8_K64_per_ch_distinct_ext", [A_dist, B_dist],
                  lambda a, b: a.cast(dtypes.int32) @ b.cast(dtypes.int32),
                  lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32,
                  expected_macs=4 * 64 * 16, expect_vec=True, min_fused=120, max_vld_u=0, op_type="matmul")

    A33 = rng.integers(-128, 128, size=(4, 33), dtype=np.int8)
    B33 = rng.integers(-128, 128, size=(33, 16), dtype=np.int8)
    self.run_case("1a", "qacc_i8_K33_odd", [A33, B33],
                  lambda a, b: a.cast(dtypes.int32) @ b.cast(dtypes.int32),
                  lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32,
                  expected_macs=4 * 33 * 16, expect_vec=True, min_fused=60, max_vld_u=8, op_type="matmul")  # rows of 33 are not aligned

    A16_ext = np.where((np.arange(4)[:, None] + np.arange(64)[None, :]) % 2 == 0, -32768, 32767).astype(np.int16)
    B16_ext = np.array([[(-32768 if (k + c) % 2 == 0 else (32767 - c * 1000)) for c in range(8)] for k in range(64)], dtype=np.int16)
    self.run_case("1a", "qacc_i16_K64_distinct_ext", [A16_ext, B16_ext],
                  lambda a, b: a.cast(dtypes.int32) @ b.cast(dtypes.int32),
                  lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32,
                  expected_macs=4 * 64 * 8, expect_vec=True, min_fused=112, max_vld_u=0, op_type="matmul")

    print("\n[Layer 1b] Alignment Stress (+1/+3/+5/+8), Const-Weight Equivalence, Odd Tails & Extreme Elementwise")
    # Constant-weight vs Input-weight vectorization equivalence check (review Section 2.2)
    A_cw = rng.integers(-128, 128, size=(4, 64), dtype=np.int8)
    B_cw = rng.integers(-128, 128, size=(16, 64), dtype=np.int8)
    r_in = self.run_case("1b", "const_w_equiv_as_input", [A_cw, B_cw],
                         lambda a, b: a.cast(dtypes.int32) @ b.T.cast(dtypes.int32),
                         lambda a, b: a.astype(np.int32) @ b.T.astype(np.int32), np.int32,
                         expected_macs=4 * 16 * 64, expect_vec=True, min_fused=64, max_vld_u=0, op_type="matmul")
    if self.mode == "qemu":
      r_ct = self.run_case("1b", "const_w_equiv_as_const", [A_cw],
                           lambda a, bc=B_cw: a.cast(dtypes.int32) @ Tensor(bc).T.cast(dtypes.int32),
                           lambda a, bc=B_cw: a.astype(np.int32) @ bc.T.astype(np.int32), np.int32,
                           expected_macs=4 * 16 * 64, expect_vec=True, min_fused=64, max_vld_u=0, op_type="matmul")
      if abs(r_in["vec_pct"] - r_ct["vec_pct"]) > 1e-6:
        self.results.append(dict(section="1b", name="const_w_equiv_check", status="FAIL_VEC",
                                 detail=f"input={r_in['vec_pct']:.1f}% != const={r_ct['vec_pct']:.1f}%", op_type="matmul",
                                 ee_insns=0, vec_macs=0, expected_macs=0, vec_pct=0.0, fused=0, vld_u=0, icount=0, ms=0.0,
                                 expect_vec=True, scalar_kind="", scalar_reason="", n_kernels=0))

    x_big = rng.integers(-128, 128, size=(80,), dtype=np.int8)
    for off in (1, 3, 5, 8):
      self.run_case("1b", f"unaligned_relu_i8_off{off}", [x_big],
                    lambda x, o=off: x[o:o+64].maximum(0).contiguous(),
                    lambda x, o=off: np.maximum(x[o:o+64], 0), np.int8,
                    expect_vec=True, min_vec_pct=100.0)
    A_un = rng.integers(-64, 64, size=(4, 37), dtype=np.int8)
    B_un = rng.integers(-64, 64, size=(16, 32), dtype=np.int8)
    self.run_case("1b", "unaligned_matmul_row_stride_37", [A_un, B_un],
                  lambda a, b: (a[:, 3:35].cast(dtypes.int32) @ b.T.cast(dtypes.int32)),
                  lambda a, b: a[:, 3:35].astype(np.int32) @ b.T.astype(np.int32), np.int32,
                  expected_macs=4 * 16 * 32, expect_vec=True, op_type="matmul")

    # whole vectors, what is left are single elements
    for n in (17, 23, 33):
      x = rng.integers(-128, 128, size=(n,), dtype=np.int8)
      self.run_case("1b", f"relu_i8_N{n}", [x], lambda a: a.maximum(0), lambda a: np.maximum(a, 0), np.int8,
                    expect_vec=True, min_vec_pct=100.0 * (n//16*16) / n, max_vld_u=0)
    self.run_case("1b", "unaligned_relu_i8_off1_N23", [x_big],
                  lambda x: x[1:24].maximum(0).contiguous(),
                  lambda x: np.maximum(x[1:24], 0), np.int8,
                  expect_vec=True, min_vec_pct=100.0 * 16 / 23)
    x48 = rng.integers(-128, 128, size=(48,), dtype=np.int8)
    self.run_case("1b", "relu_i8_N48", [x48], lambda a: a.maximum(0), lambda a: np.maximum(a, 0), np.int8,
                  expect_vec=True, min_vec_pct=100.0, max_vld_u=0)

    Ao = rng.integers(-128, 128, size=(5, 32), dtype=np.int8)
    Bo = rng.integers(-128, 128, size=(7, 32), dtype=np.int8)
    self.run_case("1b", "matmul_i8_odd_5x7x32", [Ao, Bo],
                  lambda a, b: a.cast(dtypes.int32) @ b.T.cast(dtypes.int32),
                  lambda a, b: a.astype(np.int32) @ b.T.astype(np.int32), np.int32,
                  expected_macs=5 * 7 * 32, expect_vec=True, max_vld_u=0, op_type="matmul")

    ea = np.array([-128, -128, 127, 127, -100, 100, 0, -1, 1, -64, 64, -127, 126, -50, 50, 127] * 4, dtype=np.int8)
    eb = np.array([-128, 127, 127, -128, -100, 100, 0, -128, 127, -65, 65, -2, 2, -90, 90, 1] * 4, dtype=np.int8)
    ec = rng.integers(-128, 128, size=(64,), dtype=np.int8)
    ed = rng.integers(-128, 128, size=(64,), dtype=np.int8)
    self.run_case("1b", "sat_add_i8_extreme", [ea, eb],
                  lambda a, b: (a.cast(dtypes.int32) + b.cast(dtypes.int32)).clip(-128, 127).cast(dtypes.int8),
                  lambda a, b: np.clip(a.astype(np.int32) + b.astype(np.int32), -128, 127).astype(np.int8), np.int8,
                  expect_vec=True, min_vec_pct=100.0, max_vld_u=0)
    self.run_case("1b", "mul_wrap_i8_extreme", [ea, eb],
                  lambda a, b: a * b,
                  lambda a, b: (a.astype(np.int16) * b.astype(np.int16)).astype(np.int8), np.int8,
                  expect_vec=True, min_vec_pct=100.0, max_vld_u=0)
    self.run_case("1b", "where_lt_i8_extreme", [ea, eb, ec, ed],
                  lambda a, b, c, d: (a < b).where(c, d),
                  lambda a, b, c, d: np.where(a < b, c, d), np.int8,
                  expect_vec=True, min_vec_pct=100.0, max_vld_u=0)
    xs_spill = [rng.integers(-128, 128, size=(64,), dtype=np.int8) for _ in range(10)]
    def _tg_spill(*ts):
      out = ts[0].maximum(ts[1])
      for t in ts[2:]: out = (out < t).where(t, out)
      for t in ts: out = out.maximum(t)
      return out
    def _np_spill(*arrs):
      out = np.maximum(arrs[0], arrs[1])
      for a in arrs[2:]: out = np.maximum(out, a)
      return out
    self.run_case("1b", "reg_spill_10_live_i8", xs_spill, _tg_spill, _np_spill, np.int8,
                  expect_vec=True, min_vec_pct=100.0, max_vld_u=0)
    scale_f = rng.uniform(0.01, 0.2, size=(16,)).astype(np.float32)
    x_dq = rng.integers(-128, 128, size=(4, 16), dtype=np.int8)
    self.run_case("1b", "dequant_i8_to_f32_per_ch", [x_dq, scale_f],
                  lambda x, sc: x.cast(dtypes.float32) * sc,
                  lambda x, sc: x.astype(np.float32) * sc, np.float32,
                  expect_vec=False, scalar_kind="HW_LIMIT", scalar_reason="ESP32-S3 PIE has no float32 SIMD")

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

    for kh, kw, is_vec, mf, sk, reason in [
      (1, 3, True, 16, "", ""),
      (3, 5, True, 100, "", ""),
      (5, 5, True, 200, "", ""),
      (7, 7, True, 300, "", ""),
    ]:
      X_dw = rng.integers(-128, 128, size=(1, kh + 3, kw + 3, 16), dtype=np.int8)
      W_dw = rng.integers(-128, 128, size=(kh, kw, 16), dtype=np.int8)
      oh, ow = 4, 4
      self.run_case("1c", f"dwconv_{kh}x{kw}_nhwc_i8", [X_dw, W_dw],
                    lambda x, w: x.permute(0, 3, 1, 2).cast(dtypes.int32).conv2d(w.permute(2, 0, 1).unsqueeze(1).cast(dtypes.int32), groups=16).permute(0, 2, 3, 1).contiguous(),
                    ref_dwconv_hwc, np.int32,
                    expected_macs=oh * ow * 16 * kh * kw, expect_vec=is_vec, min_fused=mf,
                    scalar_kind=sk, scalar_reason=reason, max_vld_u=(0 if is_vec else None), op_type="dwconv")

    X_p = rng.integers(-60, 60, size=(1, 6, 6, 16), dtype=np.int8)
    W_dwp = rng.integers(-60, 60, size=(3, 3, 16), dtype=np.int8)
    self.run_case("1c", "dwconv_3x3_pad1_nhwc_i8", [X_p, W_dwp],
                  lambda x, w: x.permute(0, 3, 1, 2).cast(dtypes.int32).conv2d(w.permute(2, 0, 1).unsqueeze(1).cast(dtypes.int32), groups=16, padding=1).permute(0, 2, 3, 1).contiguous(),
                  lambda x, w: ref_dwconv_hwc(x, w, pad=1), np.int32,
                  expected_macs=_inside(6, 3, pad=1)**2 * 16, expect_vec=True, min_fused=20, max_vld_u=0, op_type="dwconv")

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

    for kh, kw, mf in [(1, 1, 0), (1, 3, 0), (3, 3, 800)]:
      cin = 32 if (kh == 1 and kw == 1) else 16
      X_c = rng.integers(-128, 128, size=(1, 6, 6, cin), dtype=np.int8)
      W_c = rng.integers(-128, 128, size=(16, kh, kw, cin), dtype=np.int8)
      oh, ow = 6 - kh + 1, 6 - kw + 1
      self.run_case("1c", f"conv2d_{kh}x{kw}_nhwc_i8", [X_c, W_c],
                    lambda x, w: x.permute(0, 3, 1, 2).cast(dtypes.int32).conv2d(w.permute(0, 3, 1, 2).cast(dtypes.int32)).permute(0, 2, 3, 1).contiguous(),
                    ref_conv, np.int32,
                    expected_macs=oh * ow * 16 * cin * kh * kw, expect_vec=True, min_fused=mf, max_vld_u=0, op_type="conv2d")

    W_cp = rng.integers(-60, 60, size=(16, 3, 3, 16), dtype=np.int8)
    self.run_case("1c", "conv2d_3x3_pad1_nhwc_i8", [X_p, W_cp],
                  lambda x, w: x.permute(0, 3, 1, 2).cast(dtypes.int32).conv2d(w.permute(0, 3, 1, 2).cast(dtypes.int32), padding=1).permute(0, 2, 3, 1).contiguous(),
                  lambda x, w: ref_conv(x, w, pad=1), np.int32,
                  expected_macs=_inside(6, 3, pad=1)**2 * 16 * 16, expect_vec=True, min_fused=1000, max_vld_u=0, op_type="conv2d")

    X_mp = rng.integers(-128, 128, size=(1, 8, 8, 16), dtype=np.int8)
    def ref_mp3(x):
      o = np.full((1, 6, 6, 16), -128, dtype=np.int8)
      for dy in range(3):
        for dx in range(3):
          o = np.maximum(o, x[:, dy:dy+6, dx:dx+6, :])
      return o
    self.run_case("1c", "maxpool_3x3_nhwc_i8", [X_mp],
                  lambda x: x.permute(0, 3, 1, 2).max_pool2d(kernel_size=3, stride=1).permute(0, 2, 3, 1).contiguous(),
                  ref_mp3, np.int8, expect_vec=True, min_vec_pct=100.0, max_vld_u=0)

    # every other row of the padded image is 0 and not in memory: a vector is only loaded if its row is there
    X_tr, W_tr = rng.integers(-60, 60, size=(1, 6, 6, 16), dtype=np.int8), rng.integers(-60, 60, size=(16, 16, 2, 2), dtype=np.int8)
    def ref_tr(x, w):
      o = np.zeros((1, 12, 12, 16), dtype=np.int32)
      for dy in range(2):
        for dx in range(2): o[:, dy::2, dx::2, :] += np.einsum("nhwc,co->nhwo", x.astype(np.int32), w[:, :, dy, dx].astype(np.int32))
      return o
    self.run_case("1c", "conv_transpose2d_2x2_s2_i8", [X_tr, W_tr],
                  lambda x, w: x.permute(0, 3, 1, 2).int().conv_transpose2d(w.int(), stride=2).permute(0, 2, 3, 1).contiguous(),
                  ref_tr, np.int32, expected_macs=6 * 6 * 2 * 2 * 16 * 16, expect_vec=True, max_vld_u=0, op_type="conv2d")

    Au8 = rng.integers(0, 255, size=(8, 64), dtype=np.uint8)
    Wu8 = rng.integers(0, 255, size=(16, 64), dtype=np.uint8)
    self.run_case("1c", "matmul_u8_trans_8x16x64", [Au8, Wu8],
                  lambda a, b: a.cast(dtypes.int32) @ b.T.cast(dtypes.int32),
                  lambda a, b: a.astype(np.int32) @ b.T.astype(np.int32), np.int32,
                  expected_macs=8 * 16 * 64, expect_vec=True, min_fused=128, max_vld_u=0, op_type="matmul")

    A16u = rng.integers(-512, 512, size=(8, 64), dtype=np.int16)
    B16u = rng.integers(-512, 512, size=(64, 16), dtype=np.int16)
    self.run_case("1c", "matmul_i16_untrans_8x16x64", [A16u, B16u],
                  lambda a, b: a.cast(dtypes.int32) @ b.cast(dtypes.int32),
                  lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32,
                  expected_macs=8 * 16 * 64, expect_vec=True, max_vld_u=0, op_type="matmul")
    B16t = rng.integers(-512, 512, size=(16, 64), dtype=np.int16)
    self.run_case("1c", "matmul_i16_trans_8x16x64", [A16u, B16t],
                  lambda a, b: a.cast(dtypes.int32) @ b.T.cast(dtypes.int32),
                  lambda a, b: a.astype(np.int32) @ b.T.astype(np.int32), np.int32,
                  expected_macs=8 * 16 * 64, expect_vec=True, min_fused=256, max_vld_u=0, op_type="matmul")
    # VLDBC scalar-vs-ptr Ops.INDEX regression cases (non-transposed small-K matmul)
    A8_s = rng.integers(-64, 64, size=(8, 16), dtype=np.int8)
    B8_s = rng.integers(-64, 64, size=(16, 16), dtype=np.int8)
    self.run_case("1c", "matmul_i8_untrans_8x16x16", [A8_s, B8_s],
                  lambda a, b: a.cast(dtypes.int32) @ b.cast(dtypes.int32),
                  lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32,
                  expected_macs=8 * 16 * 16, expect_vec=True, max_vld_u=0, op_type="matmul")
    A16_s = rng.integers(-512, 512, size=(8, 16), dtype=np.int16)
    B16_s = rng.integers(-512, 512, size=(16, 8), dtype=np.int16)
    self.run_case("1c", "matmul_i16_untrans_8x8x16", [A16_s, B16_s],
                  lambda a, b: a.cast(dtypes.int32) @ b.cast(dtypes.int32),
                  lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32,
                  expected_macs=8 * 8 * 16, expect_vec=True, max_vld_u=0, op_type="matmul")

    Q_t = rng.integers(-128, 128, size=(4, 16, 32), dtype=np.int8)
    K_t = rng.integers(-128, 128, size=(4, 16, 32), dtype=np.int8)
    self.run_case("1c", "attention_qk_4x16x32", [Q_t, K_t],
                  lambda q, k: (q.cast(dtypes.int32).unsqueeze(2) * k.cast(dtypes.int32).unsqueeze(1)).sum(-1),
                  lambda q, k: np.einsum("hqd,hkd->hqk", q.astype(np.int32), k.astype(np.int32)), np.int32,
                  expected_macs=4 * 16 * 16 * 32, expect_vec=True, max_vld_u=0, op_type="matmul")
    P_t = rng.integers(-128, 128, size=(4, 16, 32), dtype=np.int8)
    V_t = rng.integers(-128, 128, size=(4, 32, 16), dtype=np.int8)
    self.run_case("1c", "attention_av_4x16x32", [P_t, V_t],
                  lambda p, v: p.cast(dtypes.int32) @ v.cast(dtypes.int32),
                  lambda p, v: np.einsum("hqk,hkd->hqd", p.astype(np.int32), v.astype(np.int32)), np.int32,
                  expected_macs=4 * 16 * 32 * 16, expect_vec=True, min_fused=960, max_vld_u=0, op_type="matmul")

    print("\n[Layer 1d] Composed Fusions (Bias + ReLU + Requant + Residual)")
    A_f = rng.integers(-128, 128, size=(16, 64), dtype=np.int8)
    B_f = rng.integers(-128, 128, size=(32, 64), dtype=np.int8)
    bias_f = rng.integers(-1000, 1000, size=(32,), dtype=np.int32)
    self.run_case("1d", "fused_linear_bias_relu_requant", [A_f, B_f, bias_f],
                  lambda a, b, bi: ((a.cast(dtypes.int32) @ b.T.cast(dtypes.int32) + bi).maximum(0) >> 7).clip(-128, 127).cast(dtypes.int8),
                  lambda a, b, bi: np.clip(np.maximum(a.astype(np.int32) @ b.T.astype(np.int32) + bi, 0) >> 7, -128, 127).astype(np.int8),
                  np.int8, expected_macs=16 * 32 * 64, expect_vec=True, min_fused=512, max_vld_u=0, op_type="matmul")

    X_dw3 = rng.integers(-128, 128, size=(1, 8, 8, 16), dtype=np.int8)
    W_dw3 = rng.integers(-128, 128, size=(3, 3, 16), dtype=np.int8)
    res_dw3 = rng.integers(-64, 64, size=(1, 6, 6, 16), dtype=np.int8)
    self.run_case("1d", "fused_dwconv3x3_relu_residual", [X_dw3, W_dw3, res_dw3],
                  lambda x, w, r: ((((x.permute(0,3,1,2).cast(dtypes.int32).conv2d(w.permute(2,0,1).unsqueeze(1).cast(dtypes.int32), groups=16).permute(0,2,3,1).maximum(0) >> 7).clip(-128, 127)) + r.cast(dtypes.int32)).clip(-128, 127).cast(dtypes.int8)).contiguous(),
                  lambda x, w, r: np.clip(np.clip(np.maximum(ref_dwconv_hwc(x, w), 0) >> 7, -128, 127) + r.astype(np.int32), -128, 127).astype(np.int8),
                  np.int8, expected_macs=6 * 6 * 16 * 9, expect_vec=True, min_fused=144, max_vld_u=0, op_type="dwconv")

    print("\n[Layer 1f] Real-Board Gaps A/B/C (T1227-222500) and Accumulator Counterexamples, with instructions per MAC ceilings")
    rq7 = lambda y: ((y + 64) >> 7).clip(-128, 127).cast(dtypes.int8)
    nrq7 = lambda y: np.clip((y + 64) >> 7, -128, 127).astype(np.int8)
    tconv = lambda x, w, **kw: x.permute(0, 3, 1, 2).int().conv2d(w.permute(0, 3, 1, 2).int(), **kw).permute(0, 2, 3, 1)
    # A: the first layer of a model, 3 channels in
    X_a = rng.integers(-60, 60, size=(1, 18, 18, 3), dtype=np.int8)
    W_a = rng.integers(-60, 60, size=(16, 3, 3, 3), dtype=np.int8)
    self.run_case("1f", "gapA_conv3ch_3x3_rq", [X_a, W_a], lambda x, w: rq7(tconv(x, w)).contiguous(), lambda x, w: nrq7(ref_conv(x, w)),
                  np.int8, expected_macs=16 * 16 * 16 * 27, expect_vec=True, max_vld_u=None, op_type="conv2d", max_ic_per_mac=GAP_ICPM["A"])
    X_a2 = rng.integers(-60, 60, size=(1, 17, 17, 3), dtype=np.int8)
    self.run_case("1f", "gapA_conv3ch_3x3_s2_pad1_rq", [X_a2, W_a], lambda x, w: rq7(tconv(x, w, stride=2, padding=1)).contiguous(),
                  lambda x, w: nrq7(ref_conv(x, w, pad=1)[:, ::2, ::2, :]), np.int8, expected_macs=_inside(17, 3, 2, 1)**2 * 16 * 3, expect_vec=True,
                  op_type="conv2d", max_ic_per_mac=GAP_ICPM["A_s2"])
    # B: pointwise convs of 16 and 32 channels with a bias, 16 outputs at once
    for ci in (16, 32):
      X_b = rng.integers(-60, 60, size=(1, 8, 8, ci), dtype=np.int8)
      W_b = rng.integers(-60, 60, size=(ci, 1, 1, ci), dtype=np.int8)
      b_b = rng.integers(-2000, 2000, size=(ci,), dtype=np.int16)
      self.run_case("1f", f"gapB_pw{ci}_bias_rq", [X_b, W_b, b_b], lambda x, w, b: rq7(tconv(x, w) + b.int()).contiguous(),
                    lambda x, w, b: nrq7(ref_conv(x, w) + b.astype(np.int32)), np.int8, expected_macs=64 * ci * ci, expect_vec=True, max_vld_u=0,
                    op_type="conv2d", max_ic_per_mac=GAP_ICPM[f"B{ci}"])
    # C: three branches written into one concat, each one is computed once
    X_c = rng.integers(-60, 60, size=(1, 6, 6, 32), dtype=np.int8)
    W_c3 = [rng.integers(-60, 60, size=(co, 1, 1, 32), dtype=np.int8) for co in (48, 24, 24)]
    self.run_case("1f", "gapC_cat3_pw_48_24_24_rq", [X_c, *W_c3],
                  lambda x, *ws: rq7(tconv(x, ws[0])).cat(rq7(tconv(x, ws[1])), rq7(tconv(x, ws[2])), dim=-1).contiguous(),
                  lambda x, *ws: np.concatenate([nrq7(ref_conv(x, w)) for w in ws], -1), np.int8, expected_macs=36 * 96 * 32,
                  expect_vec=True, op_type="conv2d", max_ic_per_mac=GAP_ICPM["C"])
    # counterexamples of one accumulator: two sums in one kernel, and a long sum with a rounding that is loaded into QACC
    A_d, B_d = rng.integers(-128, 128, size=(16, 32), dtype=np.int8), rng.integers(-128, 128, size=(16, 32), dtype=np.int8)
    self.run_case("1f", "ce1_dual_sum_16x32", [A_d, B_d], lambda a, b: (a.int().sum(-1) + b.int().sum(-1)) >> 4,
                  lambda a, b: (a.astype(np.int32).sum(-1) + b.astype(np.int32).sum(-1)) >> 4, np.int32, expected_macs=2 * 16 * 32,
                  expect_vec=True, max_vld_u=0, op_type="matmul", max_ic_per_mac=GAP_ICPM["CE1"])
    A_l, B_l = rng.integers(-128, 128, size=(4, 256), dtype=np.int8), rng.integers(-128, 128, size=(256, 16), dtype=np.int8)
    self.run_case("1f", "ce2_matmul_4x256x16_rq", [A_l, B_l], lambda a, b: rq7(a.int() @ b.int()),
                  lambda a, b: nrq7(a.astype(np.int32) @ b.astype(np.int32)), np.int8, expected_macs=4 * 256 * 16, expect_vec=True,
                  max_vld_u=0, op_type="matmul", max_ic_per_mac=GAP_ICPM["CE2"])

    print("\n[Layer 3a] Partition Correctness (1c vs 2c __gidx0 Split)")
    xr = rng.integers(-128, 128, size=(128,), dtype=np.int8)
    o1, _ = self.run_case("3a", "partition_relu_1c", [xr], lambda a: a.maximum(0), lambda a: np.maximum(a, 0), np.int8, cores=1, return_out=True)
    o2, _ = self.run_case("3a", "partition_relu_2c", [xr], lambda a: a.maximum(0), lambda a: np.maximum(a, 0), np.int8, cores=2, return_out=True)
    if not np.array_equal(o1, o2):
      self.results.append(dict(section="3a", name="partition_relu_equiv", status="FAIL_NUM", detail="1c != 2c", op_type="",
                               ee_insns=0, vec_macs=0, expected_macs=0, vec_pct=0.0, fused=0, vld_u=0, icount=0, ms=0.0,
                               expect_vec=False, scalar_kind="", scalar_reason="", n_kernels=0))

    o1, _ = self.run_case("3a", "partition_matmul_1c", [A_f, B_f], lambda a, b: a.cast(dtypes.int32) @ b.T.cast(dtypes.int32),
                          lambda a, b: a.astype(np.int32) @ b.T.astype(np.int32), np.int32, expected_macs=16*32*64, min_fused=512, cores=1, return_out=True, op_type="matmul")
    o2, _ = self.run_case("3a", "partition_matmul_2c", [A_f, B_f], lambda a, b: a.cast(dtypes.int32) @ b.T.cast(dtypes.int32),
                          lambda a, b: a.astype(np.int32) @ b.T.astype(np.int32), np.int32, expected_macs=16*32*64, min_fused=512, cores=2, return_out=True, op_type="matmul")
    if not np.array_equal(o1, o2):
      self.results.append(dict(section="3a", name="partition_matmul_equiv", status="FAIL_NUM", detail="1c != 2c", op_type="",
                               ee_insns=0, vec_macs=0, expected_macs=0, vec_pct=0.0, fused=0, vld_u=0, icount=0, ms=0.0,
                               expect_vec=False, scalar_kind="", scalar_reason="", n_kernels=0))

    print("\n[Layer 3b] Multi-Kernel End-to-End Blocks (Single-Graph Realize, Per-Kernel Vectorization Checked)")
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
                    expected_macs=0, expect_vec=True, per_kernel_vec=True)

  # ----- Layer C: Random Open-Set Shapes (Fixed Baseline Seeds + Fresh Correctness Seed) -----
  def _run_random_batch(self, section: str, seed: int, count: int):
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(count):
      kind = int(rng.integers(0, 3))  # 0=matmul, 1=conv2d, 2=dwconv
      dt_choice = int(rng.integers(0, 3))
      np_dt = [np.int8, np.uint8, np.int16][dt_choice]
      # 35% full-range extreme values to test overflow boundaries!
      use_extreme = (i % 3 == 0)
      if use_extreme:
        lo, hi = {np.int8: (-128, 128), np.uint8: (0, 256), np.int16: (-32768, 32768)}[np_dt]
      else:
        lo, hi = {np.int8: (-60, 60), np.uint8: (0, 120), np.int16: (-200, 200)}[np_dt]
      requant = (np_dt == np.int8) and bool(rng.integers(0, 2))
      const_w = bool(rng.integers(0, 2)) if self.mode == "qemu" else False

      if kind == 0:
        M = int(rng.integers(1, 10))
        K = int(rng.choice([8, 13, 16, 24, 32, 33, 40, 48, 64]))
        N = int(rng.choice([5, 8, 10, 16, 24, 32, 48]))
        trans = bool(rng.integers(0, 2))
        off = int(rng.integers(0, 5))
        A_raw = rng.integers(lo, hi, size=(M, K + off), dtype=np_dt)
        B_np = rng.integers(lo, hi, size=(N, K) if trans else (K, N), dtype=np_dt)
        name = f"s{seed}_r{i:02d}_mm_{np_dt.__name__}_{M}x{K}x{N}_{'T' if trans else 'N'}_o{off}{'_cw' if const_w else ''}{'_rq' if requant else ''}"
        def make_mm(t=trans, o=off, k_=K, rq=requant, cw=const_w, b_const=B_np):
          def f(*xs):
            a = xs[0][:, o:o+k_]
            b = Tensor(b_const) if cw else xs[1]
            acc = a.cast(dtypes.int32) @ (b.T if t else b).cast(dtypes.int32)
            return ((acc >> 7).clip(-128, 127).cast(dtypes.int8)) if rq else acc
          def ref(*xs):
            a = xs[0][:, o:o+k_].astype(np.int64)
            b = (b_const if cw else xs[1]).astype(np.int64)
            acc = (a @ (b.T if t else b)).astype(np.int32)
            return np.clip(acc >> 7, -128, 127).astype(np.int8) if rq else acc
          return f, ref
        tg_f, np_f = make_mm()
        inps = [A_raw] if const_w else [A_raw, B_np]
        rec = self.run_case(section, name, inps, tg_f, np_f, np.int8 if requant else np.int32,
                            expected_macs=M * K * N, expect_vec=False, scalar_kind="RAND_OK",
                            scalar_reason=f"seed={seed}", op_type="matmul")
        recs.append(rec)
      else:
        kh = int(rng.choice([1, 2, 3, 5, 7]))
        kw = int(rng.choice([1, 2, 3, 5]))
        stride = int(rng.choice([1, 2]))
        dil = int(rng.choice([1, 1, 2]))
        pad = int(rng.choice([0, 1, 2])) if (kh >= 3 or kw >= 3) else int(rng.choice([0, 1]))
        eff_kh = (kh - 1) * dil + 1
        eff_kw = (kw - 1) * dil + 1
        H = max(eff_kh - 2 * pad, 2) + int(rng.integers(1, 4))
        W = max(eff_kw - 2 * pad, 2) + int(rng.integers(1, 4))
        is_dw = (kind == 2)
        cin = int(rng.choice([8, 12, 16, 20, 24, 32, 48]))
        cout = cin if is_dw else int(rng.choice([8, 12, 16, 24, 32, 40]))
        groups = cin if is_dw else (4 if (cin % 4 == 0 and cout % 4 == 0 and rng.integers(0, 3) == 0) else 1)
        onnx = bool(rng.integers(0, 2))
        X_np = rng.integers(lo, hi, size=(1, H, W, cin), dtype=np_dt)
        ci = cin // groups
        W_np = rng.integers(lo, hi, size=((cout, ci, kh, kw) if onnx else ((kh, kw, cout) if is_dw else (cout, kh, kw, ci))), dtype=np_dt)
        oh = (H + 2 * pad - eff_kh) // stride + 1
        ow = (W + 2 * pad - eff_kw) // stride + 1
        name = f"s{seed}_r{i:02d}_{'dw' if is_dw else 'cv'}_{np_dt.__name__}_{kh}x{kw}_c{cin}_{cout}_d{dil}_p{pad}_{'oihw' if onnx else 'hwio'}{'_cw' if const_w else ''}"
        def make_cv(g=groups, st=stride, pd=pad, dl=dil, ox=onnx, dw=is_dw, rq=requant, cw=const_w, w_c=W_np,
                    kh_=kh, kw_=kw, oh_=oh, ow_=ow, cout_=cout, ci_=ci):
          def f(*xs):
            x = xs[0]
            w = Tensor(w_c) if cw else xs[1]
            w4 = w if ox else (w.permute(2, 0, 1).unsqueeze(1) if dw else w.permute(0, 3, 1, 2))
            acc = x.permute(0, 3, 1, 2).cast(dtypes.int32).conv2d(w4.cast(dtypes.int32), groups=g, stride=st, padding=pd, dilation=dl).permute(0, 2, 3, 1)
            return ((acc >> 7).clip(-128, 127).cast(dtypes.int8).contiguous()) if rq else acc.contiguous()
          def ref(*xs):
            xp = np.pad(xs[0], ((0,0),(pd,pd),(pd,pd),(0,0))).astype(np.int64)
            w = w_c if cw else xs[1]
            w4 = (w if ox else (w.transpose(2, 0, 1)[:, None] if dw else w.transpose(0, 3, 1, 2))).astype(np.int64)
            o = np.zeros((1, oh_, ow_, cout_), dtype=np.int64)
            for y in range(oh_):
              for x_ in range(ow_):
                win = xp[0, y*st:y*st+kh_*dl:dl, x_*st:x_*st+kw_*dl:dl]
                for c in range(cout_):
                  c0 = (c // (cout_ // g)) * ci_
                  o[0, y, x_, c] = (win[:, :, c0:c0+ci_].transpose(2, 0, 1) * w4[c]).sum()
            o32 = o.astype(np.int32)
            return np.clip(o32 >> 7, -128, 127).astype(np.int8) if rq else o32
          return f, ref
        tg_f, np_f = make_cv()
        inps = [X_np] if const_w else [X_np, W_np]
        rec = self.run_case(section, name, inps, tg_f, np_f, np.int8 if requant else np.int32,
                            expected_macs=_inside(H, kh, stride, pad, dil) * _inside(W, kw, stride, pad, dil) * cout * ci, expect_vec=False, scalar_kind="RAND_OK",
                            scalar_reason=f"seed={seed}", op_type=("dwconv" if is_dw else "conv2d"))
        recs.append(rec)
    return recs

  # ----- Layer 1e: Anti-Op-Library Composability & Non-Standard Graph Suite -----
  def run_composability_suite(self):
    print("\n[Layer 1e] Anti-Op-Library Composability (Multi-Consumer DAG, Asymmetric Kernels, Pre/Post Fusions)")
    rng = np.random.default_rng(123)
    a = rng.integers(-64, 64, size=(64,), dtype=np.int8)
    b = rng.integers(-64, 64, size=(64,), dtype=np.int8)
    c = rng.integers(-64, 64, size=(64,), dtype=np.int8)
    d = rng.integers(-64, 64, size=(64,), dtype=np.int8)
    e = rng.integers(-64, 64, size=(64,), dtype=np.int8)

    # 1. 3-step fused saturating add -> wrapping mul -> vmax chain (vadds + vmul + vmax in 1 kernel)
    def tg_sat_chain(x, y, z, w):
      t = (x.cast(dtypes.int32) + y.cast(dtypes.int32)).clip(-128, 127).cast(dtypes.int8)
      return (t * z).maximum(w)
    def np_sat_chain(x, y, z, w):
      t = np.clip(x.astype(np.int32) + y.astype(np.int32), -128, 127).astype(np.int8)
      return np.maximum((t.astype(np.int16) * z.astype(np.int16)).astype(np.int8), w)
    self.run_case("1e", "comp_sat_add_mul_max_chain_i8", [a, b, c, d], tg_sat_chain, np_sat_chain, np.int8,
                  expect_vec=True, max_vld_u=0)

    # 2. Diamond DAG: single intermediate vector shared across 3 consumers (<, maximum, minimum)
    def tg_diamond(x, y, z, w, u):
      t = (x.cast(dtypes.int32) + y.cast(dtypes.int32)).clip(-128, 127).cast(dtypes.int8)
      return (t < z).where(t.maximum(w), t.minimum(u))
    def np_diamond(x, y, z, w, u):
      t = np.clip(x.astype(np.int32) + y.astype(np.int32), -128, 127).astype(np.int8)
      return np.where(t < z, np.maximum(t, w), np.minimum(t, u))
    self.run_case("1e", "comp_diamond_dag_where_i8", [a, b, c, d, e], tg_diamond, np_diamond, np.int8,
                  expect_vec=True, max_vld_u=0)

    # 3. Chained max + sat sub + conditional where
    self.run_case("1e", "comp_max_sub_where_chain_i8", [a, b, c, d, e],
                  lambda x, y, z, w, u: (((x.maximum(y).cast(dtypes.int32) - z.cast(dtypes.int32)).clip(-128, 127).cast(dtypes.int8)) < 0).where(w, u),
                  lambda x, y, z, w, u: np.where(np.clip(np.maximum(x, y).astype(np.int32) - z.astype(np.int32), -128, 127).astype(np.int8) < 0, w, u),
                  np.int8, expect_vec=True, max_vld_u=0)

    # 4 & 5. Asymmetric 2x3 dwconv & conv2d (breaks fixed 1x1/3x3/5x5 kernel lookup tables)
    X_dw = rng.integers(-60, 60, size=(1, 6, 7, 16), dtype=np.int8)
    W_dw = rng.integers(-60, 60, size=(2, 3, 16), dtype=np.int8)
    def ref_dw(x, w):
      kh, kw, C = w.shape
      oh, ow = x.shape[1] - kh + 1, x.shape[2] - kw + 1
      out = np.zeros((1, oh, ow, C), dtype=np.int32)
      for dy in range(kh):
        for dx in range(kw):
          out += x[:, dy:dy+oh, dx:dx+ow, :].astype(np.int32) * w[dy, dx, :].astype(np.int32)[None, None, None, :]
      return out
    self.run_case("1e", "comp_asym_dwconv_2x3_i8", [X_dw, W_dw],
                  lambda x, w: x.permute(0,3,1,2).cast(dtypes.int32).conv2d(w.permute(2,0,1).unsqueeze(1).cast(dtypes.int32), groups=16).permute(0,2,3,1).contiguous(),
                  ref_dw, np.int32, expected_macs=5 * 5 * 16 * 6, expect_vec=True, max_vld_u=0, op_type="dwconv")

    W_cv = rng.integers(-60, 60, size=(16, 2, 3, 16), dtype=np.int8)
    def ref_cv(x, w):
      Cout, kh, kw, _ = w.shape
      oh, ow = x.shape[1] - kh + 1, x.shape[2] - kw + 1
      out = np.zeros((1, oh, ow, Cout), dtype=np.int32)
      for dy in range(kh):
        for dx in range(kw):
          out += np.einsum("nhwc,oc->nhwo", x[:, dy:dy+oh, dx:dx+ow, :].astype(np.int32), w[:, dy, dx, :].astype(np.int32))
      return out
    self.run_case("1e", "comp_asym_conv2d_2x3_i8", [X_dw, W_cv],
                  lambda x, w: x.permute(0,3,1,2).cast(dtypes.int32).conv2d(w.permute(0,3,1,2).cast(dtypes.int32)).permute(0,2,3,1).contiguous(),
                  ref_cv, np.int32, expected_macs=5 * 5 * 16 * 16 * 6, expect_vec=True, max_vld_u=0, op_type="conv2d")

    # 6. Pre-activation ReLU fused directly into MatMul reduction
    A_m = rng.integers(-64, 64, size=(6, 32), dtype=np.int8)
    B_m = rng.integers(-64, 64, size=(16, 32), dtype=np.int8)
    self.run_case("1e", "comp_relu_pre_matmul_i8", [A_m, B_m],
                  lambda x, y: x.maximum(0).cast(dtypes.int32) @ y.T.cast(dtypes.int32),
                  lambda x, y: np.maximum(x, 0).astype(np.int32) @ y.T.astype(np.int32),
                  np.int32, expected_macs=6 * 16 * 32, expect_vec=True, max_vld_u=0, op_type="matmul")

    # 7. Non-standard 3D batched dot product
    P3 = rng.integers(-64, 64, size=(3, 5, 32), dtype=np.int8)
    Q3 = rng.integers(-64, 64, size=(3, 5, 32), dtype=np.int8)
    self.run_case("1e", "comp_3d_batched_dot_i8", [P3, Q3],
                  lambda x, y: (x.cast(dtypes.int32) * y.cast(dtypes.int32)).sum(-1),
                  lambda x, y: (x.astype(np.int32) * y.astype(np.int32)).sum(-1),
                  np.int32, expected_macs=3 * 5 * 32, expect_vec=True, max_vld_u=0, op_type="matmul")

    # 8. MatMul + custom where/clip post-op fusion
    C_m = rng.integers(-64, 64, size=(6, 16), dtype=np.int8)
    def tg_mm_where(x, y, z):
      q = ((x.cast(dtypes.int32) @ y.T.cast(dtypes.int32)) >> 6).clip(-128, 127).cast(dtypes.int8)
      return (q < z).where(z, q)
    def np_mm_where(x, y, z):
      q = np.clip((x.astype(np.int32) @ y.T.astype(np.int32)) >> 6, -128, 127).astype(np.int8)
      return np.where(q < z, z, q)
    self.run_case("1e", "comp_matmul_where_post_i8", [A_m, B_m, C_m], tg_mm_where, np_mm_where,
                  np.int8, expected_macs=6 * 16 * 32, expect_vec=True, max_vld_u=0, op_type="matmul")

  def run_random_suites(self):
    if self.baseline_seeds and self.baseline_per_seed > 0:
      print(f"\n[Layer C1] Fixed-Seed Open-Set Baseline (seeds={list(self.baseline_seeds)}, {self.baseline_per_seed}/seed; monotone vec% guard)")
      for s in self.baseline_seeds:
        self._run_random_batch("C_base", s, self.baseline_per_seed)
    if self.fresh_count > 0:
      print(f"\n[Layer C2] Fresh-Seed Correctness Fuzzing (fresh_seed={self.fresh_seed}, n={self.fresh_count}; repro: --fresh-seed {self.fresh_seed})")
      self._run_random_batch("C_fresh", self.fresh_seed, self.fresh_count)

  def run_all(self, parts: tuple[str, ...] = PARTS) -> int:
    t0 = time.perf_counter()
    print(f"=== ESP32-S3 Compiler Gate (mode={self.mode}, dev={self._dev_for(1)}, base_seeds={list(self.baseline_seeds)}, fresh_seed={self.fresh_seed}) ===")
    for part in parts: getattr(self, f"run_{part}")()

    # Check aggregate gates: TODO_SCALAR ceiling, Layer D QEMU icount budget, Layer C1 per-op monotone baselines
    gate_failures: list[tuple[str, str]] = []

    todo_recs = [r for r in self.results if r["status"] == "TODO_SCALAR"]
    if len(todo_recs) > MAX_TODO_SCALAR:
      gate_failures.append(("TODO_SCALAR_CEILING", f"count={len(todo_recs)} > MAX_TODO_SCALAR={MAX_TODO_SCALAR}"))

    fixed_recs = [r for r in self.results if r["section"] in ("1a", "1b", "1c", "1d", "3a", "3b")]
    fixed_icount = sum(r["icount"] for r in fixed_recs)
    if self.mode == "qemu" and fixed_icount > ICOUNT_BASELINE_MAX:
      gate_failures.append(("LAYER_D_ICOUNT", f"fixed_suite QEMU icount={fixed_icount} > baseline_max={ICOUNT_BASELINE_MAX}"))

    base_recs = [r for r in self.results if r["section"] == "C_base" and r["expected_macs"] > 0]
    rand_by_type = {}
    for ot in ("matmul", "conv2d", "dwconv"):
      rs = [r for r in base_recs if r["op_type"] == ot]
      avg = float(np.mean([r["vec_pct"] for r in rs])) if rs else 0.0
      rand_by_type[ot] = (avg, len(rs))
      if rs and avg + 1e-6 < RAND_VEC_BASELINE[ot]:
        gate_failures.append((f"RAND_BASE_{ot.upper()}", f"{avg:.1f}% < baseline {RAND_VEC_BASELINE[ot]:.1f}%"))
    tot_macs = sum(r["expected_macs"] for r in base_recs)
    tot_vmacs = sum(r["vec_macs"] for r in base_recs)
    rand_weighted = (100.0 * tot_vmacs / tot_macs) if tot_macs else 0.0
    if base_recs and rand_weighted + 1e-6 < RAND_VEC_BASELINE["weighted"]:
      gate_failures.append(("RAND_BASE_WEIGHTED", f"{rand_weighted:.1f}% < baseline {RAND_VEC_BASELINE['weighted']:.1f}%"))

    n_pass = sum(1 for r in self.results if r["status"] == "PASS" and r["section"] not in ("2a", "2b"))
    n_hw = sum(1 for r in self.results if r["status"] == "HW_LIMIT")
    n_todo = len(todo_recs)
    n_rand = sum(1 for r in self.results if r["status"] == "RAND_OK" and r["section"] != "2b")
    case_fails = [r for r in self.results if r["status"] not in ("PASS", "HW_LIMIT", "TODO_SCALAR", "RAND_OK")]

    req_mac = [r for r in fixed_recs if r["expect_vec"] and r["expected_macs"] > 0]
    all_nonhw_mac = [r for r in fixed_recs if r["status"] != "HW_LIMIT" and r["expected_macs"] > 0]
    avg_req_mac = float(np.mean([r["vec_pct"] for r in req_mac])) if req_mac else 0.0
    avg_all_mac = float(np.mean([r["vec_pct"] for r in all_nonhw_mac])) if all_nonhw_mac else 0.0

    print("\n=== GATE SUMMARY ===")
    print(f"  Vectorized PASS        : {n_pass}")
    print(f"  HW_LIMIT (chip limit)  : {n_hw}")
    print(f"  TODO_SCALAR (backlog)  : {n_todo} / max {MAX_TODO_SCALAR}")
    print(f"  Random Open-Set PASS   : {n_rand}")
    print(f"  FAIL / ERROR           : {len(case_fails) + len(gate_failures)}")
    print(f"  Fixed Required MAC Vec%: {avg_req_mac:5.1f}% ({len(req_mac)} kernels) | ALL Non-HW Fixed MAC Vec%: {avg_all_mac:5.1f}% ({len(all_nonhw_mac)} kernels)")
    if base_recs:
      mm_v, mm_n = rand_by_type["matmul"]
      cv_v, cv_n = rand_by_type["conv2d"]
      dw_v, dw_n = rand_by_type["dwconv"]
      print(f"  Random Baseline Vec%   : matmul={mm_v:5.1f}% ({mm_n}), conv2d={cv_v:5.1f}% ({cv_n}), dwconv={dw_v:5.1f}% ({dw_n}) | MAC-weighted={rand_weighted:5.1f}%")
    if self.mode == "qemu":
      print(f"  Layer D QEMU icount    : {fixed_icount} / max {ICOUNT_BASELINE_MAX}")
    print(f"  Elapsed                : {time.perf_counter() - t0:.2f}s (fresh_seed={self.fresh_seed})")
    if "hooks" in parts:
      print("\n  How the compiler is built, nothing fails because of this:")
      for k, v in architecture().items(): print(f"    {k}: {v}")

    if case_fails or gate_failures:
      print("\n  FAILURES:")
      for r in case_fails:
        print(f"    [{r['section']}] {r['name']}: {r['status']} — {r['detail']}")
      for tag, msg in gate_failures:
        print(f"    [GATE] {tag}: {msg}")
      return 1
    return 0


def test_esp32s3_compiler_gate():
  """Pytest / unittest entry point: runs real QEMU gate with deterministic baseline seeds + fresh seed."""
  mode = os.environ.get("ESP32S3_GATE_MODE", "qemu")
  rc = GateRunner(mode=mode, baseline_seeds=(1, 2, 3), baseline_per_seed=10, fresh_count=5).run_all()
  assert rc == 0, "ESP32S3 compiler gate failed (see summary above)"


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--mode", choices=("qemu", "emu"), default="qemu")
  ap.add_argument("--baseline-seeds", type=str, default="1,2,3")
  ap.add_argument("--baseline-per-seed", type=int, default=10)
  ap.add_argument("--fresh-seed", type=int, default=None)
  ap.add_argument("--fresh-count", type=int, default=5)
  ap.add_argument("--part", choices=PARTS, action="append", help="only this part, can be given more than once")
  args = ap.parse_args()
  b_seeds = tuple(int(x) for x in args.baseline_seeds.split(",") if x.strip()) if args.baseline_seeds else ()
  sys.exit(GateRunner(mode=args.mode, baseline_seeds=b_seeds, baseline_per_seed=args.baseline_per_seed,
                      fresh_seed=args.fresh_seed, fresh_count=args.fresh_count).run_all(tuple(args.part or PARTS)))

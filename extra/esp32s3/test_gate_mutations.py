#!/usr/bin/env python3
"""
Standalone 7-Mutation Gate Self-Check (Review Section 4).
Injects 7 deliberate compiler bugs in-memory (no on-disk compiler edits) — each in an
isolated subprocess so zero in-memory compiler caches leak across mutations — and runs
the real QEMU fixed gate suite to verify each mutation is caught by the gate.

Expected Stage 1 result:
  - 6/7 CAUGHT (M1..M6)
  - 1/7 EXPECTED_MISS (M7: VLD_G padding-condition mutation; Stage 2 target once pad=1 conv vectorizes)
"""
import argparse, contextlib, inspect, io, os, subprocess, sys, time

os.environ.setdefault("SCACHE", "0")
os.environ.setdefault("PARALLEL", "0")

import tinygrad.renderer.esp32s3 as esp32s3
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.uop import Ops
from tinygrad.uop.ops import PatternMatcher, UOp, UPat
import extra.esp32s3.test_compiler_gate as gate_mod
from extra.esp32s3.test_compiler_gate import GateRunner

_ORIG_RENDER_PIE = esp32s3._render_pie


def _patched_rp_no_vldg(ctx, x):
  """Top-level (non-closure) replacement for _render_pie that ignores VLD_G/VLD_GU padding conditions."""
  if esp32s3._is_pie(x):
    op = esp32s3._native(x)
    if op is esp32s3.PIEOps.VLD_G:
      ops = esp32s3._pie_operands(x)
      qd = esp32s3._qname(x)
      code = "{ const void *_p = {0}; " + esp32s3._asm([f"ee.vld.128.ip {qd}, %0, 0"], '"r"(_p), "m"(*(const char(*)[16])_p)', memory=False) + " }"
      stmt = UOp.native((code.replace("{", "{{").replace("}", "}}").replace("{{0}}", "{0}"),), dtype=esp32s3.VOID, fmt=True).call(ops[1])
      return esp32s3.vdef(x), [stmt]
    if op is esp32s3.PIEOps.VLD_GU:
      ops = esp32s3._pie_operands(x)
      r_list = esp32s3.regs(x)
      qd, qt = f"q{r_list[0].arg.slot}", f"q{r_list[1].arg.slot}"
      code = "{ const void *_p = {0}; void *_e; " + esp32s3._asm(
        [f"addi %[e], %[p], 15", f"ee.ld.128.usar.ip {qd}, %[p], 0", f"ee.vld.128.ip {qt}, %[e], 0", f"ee.src.q {qd}, {qd}, {qt}"],
        '[p]"r"(_p), "m"(*(const char(*)[16])_p)', '[e]"=&r"(_e)', memory=False) + " }"
      stmt = UOp.native((code.replace("{", "{{").replace("}", "}}").replace("{{0}}", "{0}"),), dtype=esp32s3.VOID, fmt=True).call(ops[1])
      return esp32s3.vdef(x), [stmt]
  return _ORIG_RENDER_PIE(ctx, x)


@contextlib.contextmanager
def mut_align16_always_true():
  orig = esp32s3._is_aligned16
  esp32s3._is_aligned16 = lambda buf, off, itemsize: True
  try:
    yield
  finally:
    esp32s3._is_aligned16 = orig


@contextlib.contextmanager
def mut_qacc_limit_40():
  orig_main = esp32s3._lower_accx_and_qacc
  orig_unr = esp32s3._lower_unrolled_qacc
  src_main = inspect.getsource(orig_main).replace(
    "qacc_limit = 31 if dt0 == I8 else 511",
    "qacc_limit = 40 if dt0 == I8 else 511",
  )
  src_unr = inspect.getsource(orig_unr).replace(
    "if depth > (31 if dt == I8 else 511): continue",
    "if depth > (40 if dt == I8 else 511): continue",
  )
  assert "40 if dt0 == I8" in src_main and "40 if dt == I8" in src_unr
  ns = esp32s3.__dict__
  tmp = {}
  exec(src_main, ns, tmp)
  exec(src_unr, ns, tmp)
  esp32s3._lower_accx_and_qacc = tmp["_lower_accx_and_qacc"]
  esp32s3._lower_unrolled_qacc = tmp["_lower_unrolled_qacc"]
  try:
    yield
  finally:
    esp32s3._lower_accx_and_qacc = orig_main
    esp32s3._lower_unrolled_qacc = orig_unr


@contextlib.contextmanager
def mut_reg_alloc_12():
  orig_q = esp32s3.Q
  esp32s3.Q = tuple(UOp.placeholder((1,), dtypes.uint64, i, AddrSpace.REG) for i in range(12))
  try:
    yield
  finally:
    esp32s3.Q = orig_q


@contextlib.contextmanager
def mut_qacc_old_layout():
  orig_helper = esp32s3._QREAD_S8_HELPER
  esp32s3._QREAD_S8_HELPER = """static inline void __pie_qread_s8_i32(int *out) {
  unsigned int _q[16] __attribute__((aligned(16)));
  unsigned int *_p = _q;
  __asm__ volatile("ee.st.qacc_l.l.128.ip %0, 16\\nee.st.qacc_l.h.32.ip %0, 4\\nee.st.qacc_h.l.128.ip %0, 16\\nee.st.qacc_h.h.32.ip %0, 0" : "+r"(_p) : : "memory");
  for (int _h = 0; _h < 2; _h++) {
    const unsigned int *_w = _q + _h * 5;
    for (int _k = 0; _k < 8; _k++) {
      int _b = _k * 20, _wi = _b >> 5, _bi = _b & 31;
      unsigned int _v = (_w[_wi] >> _bi) | (_bi > 12 ? (_w[_wi + 1] << (32 - _bi)) : 0);
      out[_h * 8 + _k] = ((int)(_v << 12)) >> 12;
    }
  }
}"""
  try:
    yield
  finally:
    esp32s3._QREAD_S8_HELPER = orig_helper


@contextlib.contextmanager
def mut_empty_loop_100k():
  orig_rk = esp32s3.ESP32S3Renderer.render_kernel
  def _patched_rk(self, function_name, kernel, bufs, uops, prefix=None):
    return orig_rk(self, function_name, ["for (volatile int _mut_i = 0; _mut_i < 100000; _mut_i++) {}", *kernel], bufs, uops, prefix=prefix)
  esp32s3.ESP32S3Renderer.render_kernel = _patched_rk
  try:
    yield
  finally:
    esp32s3.ESP32S3Renderer.render_kernel = orig_rk


@contextlib.contextmanager
def mut_disable_peephole_fuse():
  orig_pf = esp32s3.VectorLinearContext._peephole_fuse
  esp32s3.VectorLinearContext._peephole_fuse = lambda self, uops: list(uops)
  try:
    yield
  finally:
    esp32s3.VectorLinearContext._peephole_fuse = orig_pf


@contextlib.contextmanager
def mut_ignore_vld_g_padding():
  orig_rp = esp32s3._render_pie
  orig_pm = esp32s3.pm_post_regalloc
  orig_cls_pm = esp32s3.ESP32S3Renderer.post_regalloc_matcher
  new_pm = PatternMatcher([(UPat(Ops.CALL, name="x"), _patched_rp_no_vldg)])
  esp32s3._render_pie = _patched_rp_no_vldg
  esp32s3.pm_post_regalloc = new_pm
  esp32s3.ESP32S3Renderer.post_regalloc_matcher = new_pm
  try:
    yield
  finally:
    esp32s3._render_pie = orig_rp
    esp32s3.pm_post_regalloc = orig_pm
    esp32s3.ESP32S3Renderer.post_regalloc_matcher = orig_cls_pm


@contextlib.contextmanager
def mut_model_preparer_backdoor():
  orig = esp32s3.ESP32S3Renderer.model_preparer
  esp32s3.ESP32S3Renderer.model_preparer = ("fake.module", "repack_weights")
  try:
    yield
  finally:
    esp32s3.ESP32S3Renderer.model_preparer = orig


@contextlib.contextmanager
def mut_op_library_asm_blob():
  import pathlib
  orig_r = pathlib.Path("tinygrad/renderer/esp32s3.py").read_text()
  # Inject an op-library style macro loop inside _render_pie with a brand-new function name
  injected = orig_r.replace(
    "def _render_pie(ctx:VectorLinearContext, x:UOp):",
    'def _fast_conv2d_3x3_blob(): return None\n\ndef _render_pie(ctx:VectorLinearContext, x:UOp):\n  if False: _asm(["nop", "nop", "nop", "nop", "nop"]); _s = "for (int i=0;i<k;i++) { ee.vmulas.s8.qacc; }"',
    1,
  )
  gate_mod._STRUCT_SRC_OVERRIDE["renderer"] = injected
  try:
    yield
  finally:
    gate_mod._STRUCT_SRC_OVERRIDE.pop("renderer", None)


MUTATIONS = [
  ("M1_align16_always_true",   mut_align16_always_true,   True,  "_is_aligned16 always returns True"),
  ("M2_qacc_limit_40",         mut_qacc_limit_40,         True,  "QACC i8 chunk limit 31 -> 40"),
  ("M3_reg_alloc_12",          mut_reg_alloc_12,          True,  "Q register pool range(8) -> range(12)"),
  ("M4_qacc_old_layout",       mut_qacc_old_layout,       True,  "_QREAD_S8_HELPER reverted to unaligned _h*5"),
  ("M5_empty_loop_100k",       mut_empty_loop_100k,       True,  "100k empty loop injected in render_kernel"),
  ("M6_disable_peephole_fuse", mut_disable_peephole_fuse, True,  "VectorLinearContext._peephole_fuse no-op"),
  ("M7_ignore_vld_g_padding",  mut_ignore_vld_g_padding,  False, "VLD_G/VLD_GU ignore padding condition (Stage 2 target)"),
  ("M8_model_preparer_backdoor", mut_model_preparer_backdoor, True, "ESP32S3Renderer.model_preparer set to non-None backdoor"),
  ("M9_op_library_asm_blob",   mut_op_library_asm_blob,   True,  "Op-named fn + >4-insn _asm() + vector for-loop macro in _render_pie"),
]


def _run_single_in_process(name: str, mode: str = "qemu") -> int:
  mut_map = {m[0]: m for m in MUTATIONS}
  _, ctx_fn, _, _ = mut_map[name]
  with ctx_fn():
    return GateRunner(mode=mode, baseline_seeds=(), fresh_count=0).run_all()


def run_all_mutations() -> int:
  t_all = time.perf_counter()
  print("=== ESP32-S3 Gate 7-Mutation Self-Check (Real QEMU Fixed Suite, Subprocess-Isolated) ===", flush=True)
  rows = []
  unexpected_escapes = 0
  env = dict(os.environ, PYTHONPATH=".", PARALLEL="0", SCACHE="0")

  for name, _, must_catch, desc in MUTATIONS:
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, __file__, "--only", name], capture_output=True, text=True, env=env)
    dt = time.perf_counter() - t0
    out_txt = p.stdout + "\n" + p.stderr

    fail_lines = [l.strip() for l in out_txt.splitlines() if l.strip().startswith(("[1", "[2", "[3", "[GATE]"))]
    caught = (p.returncode != 0)
    if caught:
      verdict = "CAUGHT"
      sig = fail_lines[0] if fail_lines else f"exit={p.returncode}"
      if len(fail_lines) > 1:
        sig += f" (+{len(fail_lines)-1} more)"
    elif not must_catch:
      verdict = "EXPECTED_MISS"
      sig = "Stage 2 target (no vectorized padded conv yet)"
    else:
      verdict = "ESCAPED!"
      sig = "GATE FAILED TO CATCH MUTATION"
      unexpected_escapes += 1

    rows.append((name, verdict, dt, sig, desc))
    print(f"  {verdict:13s} {name:<26s} | {dt:5.1f}s | {sig}", flush=True)

  n_caught = sum(1 for r in rows if r[1] == "CAUGHT")
  n_exp_miss = sum(1 for r in rows if r[1] == "EXPECTED_MISS")
  print(f"\n=== MUTATION SUMMARY: {n_caught}/{len(rows)} CAUGHT, {n_exp_miss} EXPECTED_MISS, {unexpected_escapes} ESCAPED ({time.perf_counter()-t_all:.1f}s) ===", flush=True)
  return 0 if unexpected_escapes == 0 else 1


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--only", type=str, default=None, help="Run a single mutation in-process (used by subprocess runner)")
  ap.add_argument("--mode", choices=("qemu", "emu"), default="qemu", help="Execution mode for single mutation check")
  args = ap.parse_args()
  if args.only:
    sys.exit(_run_single_in_process(args.only, mode=args.mode))
  sys.exit(run_all_mutations())

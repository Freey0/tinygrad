#!/usr/bin/env python3
"""
Does the gate see what it is for? Every mutation puts an error into the compiler, in memory and in a process of its own, and the fixed suite has to fail.
M1 to M7 are wrong or slow code, M8 to M11 special cases: a hook only for this backend, a kernel in assembly, one shape that is faster than the others.
"""
import argparse, contextlib, inspect, io, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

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
  ops = {esp32s3.PIEOps.VLD_G: esp32s3.PIEOps.VLD, esp32s3.PIEOps.VLD_GU: esp32s3.PIEOps.VLD_U}
  if (op:=esp32s3._native(x)) in ops:  # the operands are the condition, the bytes without it and the pointer
    x = esp32s3._pie_operands(x)[-1].ins(ops[op], esp32s3.NOTHING, dtype=x.dtype, regs=esp32s3.regs(x))
  return _ORIG_RENDER_PIE(ctx, x)


@contextlib.contextmanager
def mut_align16_always_true():
  orig = esp32s3._is_aligned16
  esp32s3._is_aligned16 = lambda off, itemsize, nbytes=16: True
  try:
    yield
  finally:
    esp32s3._is_aligned16 = orig


@contextlib.contextmanager
def mut_qacc_limit_40():
  # 40 products of int8 values in a lane, 31 fit
  orig = esp32s3._qacc_bound
  esp32s3._qacc_bound = lambda dt: 40 << 14 if dt == dtypes.int8 else orig(dt)
  try:
    yield
  finally:
    esp32s3._qacc_bound = orig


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
  # the high half is stored right after the low one, at an address that is not aligned
  orig = esp32s3._qread_helper
  def old(bits):
    ret = orig(bits)
    for a, b in (("qacc_l.h.32.ip %0, 16", "qacc_l.h.32.ip %0, 4"), ("_h * 8;", "_h * 5;")):
      assert a in ret, f"{a} is not in the helper, the mutation would do nothing"
      ret = ret.replace(a, b)
    return ret
  esp32s3._qread_helper = old
  try:
    yield
  finally:
    esp32s3._qread_helper = orig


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


def _patch_render_kernel(change):
  """change: gets the name of the kernel and its lines, one for each UOp, and what is in front of it"""
  @contextlib.contextmanager
  def mut():
    orig = esp32s3.ESP32S3Renderer.render_kernel
    def patched(self, function_name, kernel, bufs, uops, prefix=None):
      kernel, prefix = change(function_name, kernel, prefix)
      return orig(self, function_name, kernel, bufs, uops, prefix)
    esp32s3.ESP32S3Renderer.render_kernel = patched
    try: yield
    finally: esp32s3.ESP32S3Renderer.render_kernel = orig
  return mut


def _only_3x3_is_fast(name, kernel, prefix):
  # as if somebody had written the kernel of one shape by hand: all others need three times as long, their values are right
  if re.search(r"_3_(\d+_)?3$", name): return kernel, prefix
  return ["for (int _again = 0; _again < 3; _again++) {", *kernel, "}"], prefix


# in front of all others, so the values stay right
BLOB = ["__asm__ volatile(\"ee.zero.q q0\" :  : );"] * 6


def _blob_in_a_uop(name, kernel, prefix): return [" ".join(BLOB), *kernel], prefix


def _blob_in_a_function(name, kernel, prefix):
  return kernel, [*(prefix or []), "\n".join(["static __attribute__((unused)) void _general_helper(void) {", *BLOB, "}"])]


@contextlib.contextmanager
def mut_private_hook():
  import pathlib
  base, path = "tinygrad/renderer/__init__.py", "tinygrad/renderer/esp32s3.py"
  a, b = "  has_local: bool = True\n", "class ESP32S3Renderer(ClangRenderer, ISARenderer):\n"
  sources = {base: (s:=pathlib.Path(base).read_text()).replace(a, a + "  weights_first: object = None\n"),
             path: (r:=pathlib.Path(path).read_text()).replace(b, b + "  weights_first = 1\n")}
  assert a in s and b in r, "the mutation would do nothing"
  orig = gate_mod.private_hooks
  gate_mod.private_hooks = lambda: orig(sources)
  try:
    yield
  finally:
    gate_mod.private_hooks = orig


# the part of the gate that has to say that something is a special case, the sections it has, all other mutations are for the fixed suite
SEEN_BY = {"M8_private_hook": ("hooks", "2a"), "M9_blob_in_a_uop": ("fixed_suite", "1a"), "M10_blob_in_a_function": ("fixed_suite", "1a"),
           "M11_only_3x3_is_fast": ("neighbours", "2b")}

MUTATIONS = [
  ("M1_align16_always_true",   mut_align16_always_true,   True,  "_is_aligned16 always returns True"),
  ("M2_qacc_limit_40",         mut_qacc_limit_40,         True,  "QACC i8 chunk limit 31 -> 40"),
  ("M3_reg_alloc_12",          mut_reg_alloc_12,          True,  "Q register pool range(8) -> range(12)"),
  ("M4_qacc_old_layout",       mut_qacc_old_layout,       True,  "_qread_helper reverted to unaligned _h*5"),
  ("M5_empty_loop_100k",       mut_empty_loop_100k,       True,  "100k empty loop injected in render_kernel"),
  ("M6_disable_peephole_fuse", mut_disable_peephole_fuse, True,  "VectorLinearContext._peephole_fuse no-op"),
  ("M7_ignore_vld_g_padding",  mut_ignore_vld_g_padding,  True,  "VLD_G/VLD_GU ignore padding condition"),
  ("M8_private_hook",          mut_private_hook,          True,  "a new attribute of Renderer that only ESP32S3Renderer sets"),
  ("M9_blob_in_a_uop",         _patch_render_kernel(_blob_in_a_uop), True, "one UOp becomes 6 vector instructions, no name says so"),
  ("M10_blob_in_a_function",   _patch_render_kernel(_blob_in_a_function), True, "a C function with 6 vector instructions"),
  ("M11_only_3x3_is_fast",     _patch_render_kernel(_only_3x3_is_fast), True, "one shape is 3 times as fast as its neighbours"),
]


def _run_single_in_process(name: str, mode: str = "qemu") -> int:
  mut_map = {m[0]: m for m in MUTATIONS}
  _, ctx_fn, _, _ = mut_map[name]
  with ctx_fn():
    runner = GateRunner(mode=mode, baseline_seeds=(), fresh_count=0)
    ret = runner.run_all((SEEN_BY[name][0],) if name in SEEN_BY else ("fixed_suite", "composability_suite"))
  # another check can fail too, it does not count: this one has to see it
  if name in SEEN_BY and not any(r["status"] == "SPECIAL_CASE" and r["section"] == SEEN_BY[name][1] for r in runner.results):
    print(f"  {name} was not seen by {SEEN_BY[name][0]}")
    return 0
  return ret


def run_all_mutations() -> int:
  t_all = time.perf_counter()
  print("=== ESP32-S3 gate, does it see the mutations ===", flush=True)
  rows = []
  unexpected_escapes = 0
  env = dict(os.environ, PYTHONPATH=".", PARALLEL="0", SCACHE="0")

  def run(name: str):
    t0 = time.perf_counter()
    return subprocess.run([sys.executable, __file__, "--only", name], capture_output=True, text=True, env=env), time.perf_counter() - t0

  with ThreadPoolExecutor(3) as pool: ran = list(pool.map(run, [m[0] for m in MUTATIONS]))
  for (name, _, must_catch, desc), (p, dt) in zip(MUTATIONS, ran):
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

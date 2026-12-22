"""Export a tinygrad model as a standalone ESP32-S3 C/H component (ESP-IDF / Arduino / PlatformIO)."""
from __future__ import annotations
import pathlib, sys
from dataclasses import replace
from typing import Any
import numpy as np
from tinygrad import Context, Tensor, dtypes
from tinygrad.codegen import create_linear, to_program
from tinygrad.dtype import DType, _to_np_dtype
from tinygrad.engine.realize import link_linear
from tinygrad.helpers import Target, dedup, round_up, unwrap
from tinygrad.renderer.esp32s3 import ESP32S3Renderer
from tinygrad.uop.ops import Ops, PatternMatcher, UOp, graph_rewrite
from tinygrad.uop.symbolic import invalid_gate
from extra.export_model import compile_net, iter_kernel_calls

def ctype(dt:DType) -> str: return "float" if dt == dtypes.float32 else f"{'' if dt in dtypes.sints else 'u'}int{8*dt.itemsize}_t"

def _hexdump(b:bytes) -> str:
  return ",\n".join("  " + ", ".join(f"0x{x:02x}" for x in b[i:i+16]) for i in range(0, len(b), 16)) or "  0x00"

def _pack_tier(items:list[tuple[str, int, int, int]], budget:int) -> tuple[dict[str, tuple[str, int]], int, int]:
  """First-fit 16B-aligned lifetime packer: hot/small intermediates in internal SRAM (up to budget), overflow in PSRAM."""
  def place(pool:list[tuple[int, int, int, int]], sz:int, lo:int, hi:int, limit:int) -> int|None:
    off = 0
    while off + sz <= limit:
      nxt = max((b for a, b, s, e in pool if s <= hi and lo <= e and a < off + sz and off < b), default=off)
      if nxt == off:
        pool.append((off, off + sz, lo, hi))
        return off
      off = nxt
    return None
  sram_pool: list[tuple[int, int, int, int]] = []
  psram_pool: list[tuple[int, int, int, int]] = []
  placed: dict[str, tuple[str, int]] = {}
  for name, sz, lo, hi in sorted(items, key=lambda x: (x[1], x[2])):
    if (off:=place(sram_pool, sz, lo, hi, budget)) is not None: placed[name] = ("sram", off)
    else: placed[name] = ("psram", unwrap(place(psram_pool, sz, lo, hi, sys.maxsize)))
  return placed, max((b for _, b, _, _ in sram_pool), default=0), max((b for _, b, _, _ in psram_pool), default=0)

pm_ungate = PatternMatcher([(invalid_gate, lambda cond,x,i: x)])

def _stride(idx:UOp, r:UOp) -> int:
  at = {x: x.const_like(0) for x in idx.ranges}
  return int(idx.substitute(at | {r: r.const_like(1)}).ssimplify()) - int(idx.substitute(at).ssimplify())

def _reading_order(body:UOp, slot:int) -> tuple[UOp, list[UOp], list[UOp]]|None:
  """If PARAM slot is one factor of a sum: its INDEX, the axes that it has in memory, outermost first, and the order in which it should have them.
  That is the order of the other factor, so both are read consecutively. Axes that the other one does not have (the output channels) are outermost."""
  if len(loads:=[u for u in body.toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM and u.src[0].arg.slot == slot]) != 1: return None
  load, idx = loads[0], loads[0].src[1].get_idx()
  def is_load(u:UOp) -> bool: return u is load or (u.op is Ops.CAST and is_load(u.src[0]))
  sums = [u for u in body.toposort() if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD]
  muls = dedup(m for r in sums for m in r.src[0].toposort() if m.op is Ops.MUL and any(map(is_load, m.src)))
  if len(muls) != 1 or not all(r.src[0].op is Ops.CONST for r in idx.ranges): return None
  # every element is read by exactly one step of the loops
  axes, size = sorted(idx.ranges, key=lambda r: -_stride(idx, r)), 1
  if {t.pop_const(Ops.MUL)[0] for t in idx.split_uop(Ops.ADD)} != set(axes): return None
  for r in reversed(axes):
    if _stride(idx, r) != size: return None
    size *= int(r.vmax) + 1
  if size != load.src[0].max_numel(): return None
  other = [graph_rewrite(u.src[1], pm_ungate) for f in muls[0].src if not is_load(f) for u in f.toposort() if u.op is Ops.INDEX]
  step = {r: max((abs(_stride(i, r)) for i in other if r in i.ranges), default=0) for r in axes}
  return load, axes, sorted(axes, key=lambda r: (step[r] != 0, -step[r]))

def reorder_weights(linear:UOp, ren:ESP32S3Renderer) -> UOp:
  """Constant factors of a sum, like the weights of a convolution, get the memory layout that their kernel reads consecutively, if that lets it
  use the vector multiply-add."""
  calls = list(iter_kernel_calls(linear))
  written = {id(c.src[1].buffer.base) for c in calls if c.src[1].op is not Ops.PARAM}
  new: dict[UOp, UOp] = {}
  for c in calls:
    body, args = c.body, list(c.src[1:])
    for slot, a in enumerate(args):
      if a.op is not Ops.BUFFER or id(a.buffer.base) in written or (found:=_reading_order(body, slot)) is None: continue
      load, axes, order = found
      flat = UOp.const(0, dtypes.weakint)
      for r in order: flat = flat * r.src[0] + r
      moved = body.substitute({load: load.src[0].index(flat.ssimplify().valid(load.src[1].get_valid()))})
      if order == axes or "ee.vmulas" not in to_program(moved, ren).src[2].arg: continue
      data = np.frombuffer(a.buffer.as_memoryview(), _to_np_dtype(a.dtype)).reshape([int(r.vmax) + 1 for r in axes])
      args[slot] = Tensor(np.ascontiguousarray(data.transpose([axes.index(r) for r in order])).reshape(-1), device=a.device).realize().uop.base
      body = moved
    if body is not c.body: new[c] = c.replace(src=(body, *args))
  return linear.substitute(new)

_SMP_HELPER = (pathlib.Path(__file__).with_name("esp32s3_smp.h")).read_text().strip()

def export_esp32s3(model:Any, *inputs:Tensor, model_name:str="model", sram_budget:int=196608) -> tuple[str, str, dict[str, int]]:
  """The model as C (header, source, stats): Flash weights, 16B-aligned SRAM/PSRAM arenas (sram_budget=0 spills all to PSRAM, <0 unlimited),
  and zero-malloc dual-core dispatch."""
  in_ts = [x.contiguous().realize() for x in inputs]
  out = model.forward(*in_ts) if hasattr(model, "forward") else model(*in_ts)
  outs = [o.contiguous() for o in ([out] if isinstance(out, Tensor) else out)]
  fn, externs = Tensor.export(*outs)
  in_uops = [x.uop.base for x in in_ts]
  repl = [UOp.param(in_uops.index(e), e.dtype, e.max_numel(), "NULL") if e in in_uops else e for e in externs]
  # Retarget graph to NULL:ESP32S3 so create_linear/pm_contiguous_views enforce ESP32S3Renderer.view_align (16B) while weights stay readable on host
  fn_esp = fn.substitute({u: u.replace(arg=replace(u.arg, device="NULL")) for u in fn.toposort()
                          if hasattr(u.arg, "device") and u.arg.device is not None})
  with Context(DEV="NULL:ESP32S3", NO_MEMORY_PLANNER=1):
    linear = create_linear(fn_esp)
    linear = linear.substitute({u: u.replace(arg=replace(u.arg, device=repl[u.arg.slot].device))
                                for u in linear.toposort() if u.op is Ops.EXTERN and u.arg.name is None})
    linked = link_linear(linear, repl)
  ren, out_bufs = ESP32S3Renderer(Target("NULL", "ESP32S3", "xtensa-lx7-pie", props="aot=1")), [o.uop.base.buffer for o in outs]
  linked = reorder_weights(linked, ren)
  functions, statements, bufs, weights = compile_net(linked, out_bufs, renderer=ren)
  ins, outs_n, syms = [f"input{i}" for i in range(len(inputs))], [f"output{i}" for i in range(len(out_bufs))], {}
  io_info = {**{f"input{i}": (t.nbytes(), t.dtype) for i, t in enumerate(in_ts)},
             **{f"output{i}": (o.nbytes(), o.dtype) for i, o in enumerate(outs)}}
  for _, args, _, _ in statements:  # a symbolic Variable is a scalar arg of the forward function
    for j, v in enumerate(args):
      if isinstance(v, UOp): syms[v.expr], args[j] = v.dtype, v.expr
  inter = {k for k in bufs if k not in {*weights, *ins, *outs_n}}
  life: dict[str, list[int]] = {}
  for step, (_, args, _, _) in enumerate(statements):
    for a in args:
      if a in inter: life[a] = [life.get(a, [step, step])[0], step]
  placed, sram_bytes, psram_bytes = _pack_tier([(k, round_up(bufs[k][0], 16), *life[k]) for k in inter if k in life],
                                               sram_budget if sram_budget >= 0 else sys.maxsize)
  flash_bytes, pfx = sum(b.nbytes for b in weights.values()), model_name.upper()

  fwd_args = [*(f"const {ctype(io_info[n][1])}* {n}" for n in ins), *(f"{ctype(dt)} {n}" for n, dt in syms.items()),
              *(f"{ctype(io_info[n][1])}* {n}" for n in outs_n)]
  fwd = f"void {model_name}_forward({', '.join(fwd_args)})"
  # the SIMD unit ignores an address's low 4 bits: it would read an unaligned int8/int16 buffer from the 16-byte boundary below it, without a fault
  simd = [n for n in ins + outs_n if io_info[n][1].itemsize < 4]
  note = f"/* {', '.join(simd)}: must be 16-byte aligned (e.g. __attribute__((aligned(16)))), {model_name}_forward traps if not */\n" if simd else ""
  check = f"  if (({' | '.join(f'(uintptr_t){n}' for n in simd)}) & 15u) __builtin_trap();\n" if simd else ""
  io = "".join(f"#define {pfx}_{k.upper()}_BYTES {io_info[k][0]}u\n#define {pfx}_{k.upper()}_NUMEL {io_info[k][0] // io_info[k][1].itemsize}u\n"
               for k in ins + outs_n)
  def arg(a:str) -> str:
    if a in weights: return f"(void*)(uintptr_t){a}_flash"
    if a in placed:
      tier, off = placed[a]
      return f"(void*)({model_name}_{'psram_' if tier == 'psram' else ''}arena + {off}u)"
    return f"(void*)(uintptr_t){a}" if a in ins else f"(void*){a}" if a in outs_n else a
  wrappers: dict[str, str] = {}
  calls: list[str] = []
  written_outs: set[str] = set()
  for kfn, kargs, gs, _ in statements:
    if kargs and kargs[0] in outs_n: written_outs.add(kargs[0])
    if gs[0] > 1:
      if kfn not in wrappers:
        uargs = ", ".join(f"(void*)a[{i}]" if a in bufs else f"({ctype(syms[a]) if a in syms else 'int'})a[{i}]" for i, a in enumerate(kargs))
        wrappers[kfn] = f"static void _tg_w_{kfn}(const uintptr_t *a, int g) {{ {kfn}({uargs}, g); }}"
      vals = ", ".join(f"(uintptr_t)({arg(a)})" for a in kargs)
      calls.append(f"  _tg_run2(_tg_w_{kfn}, (const uintptr_t[]){{{vals}}});\n")
    else:
      calls.append(f"  {kfn}({', '.join(map(arg, kargs))});\n")
  for i, o in enumerate(outs):
    if (on:=f"output{i}") not in written_outs and o.uop.base in in_uops:
      src_in = f"input{in_uops.index(o.uop.base)}"
      calls.append(f"  for (size_t _i = 0; _i < {o.nbytes()}u; _i++) ((unsigned char*){on})[_i] = ((const unsigned char*){src_in})[_i];\n")
  for n in ins:
    if n not in bufs and all(n not in c for c in calls): calls.insert(0, f"  (void){n};\n")
  smp_note = "/* Not thread-safe / non-reentrant (uses static dual-core worker state) */\n" if wrappers else ""
  header = (f"#ifndef {pfx}_ESP32S3_H\n#define {pfx}_ESP32S3_H\n#include <stdint.h>\n#include <stddef.h>\n"
            f"#define {pfx}_FLASH_WEIGHT_BYTES {flash_bytes}u\n#define {pfx}_SRAM_ARENA_BYTES {sram_bytes}u\n"
            f"#define {pfx}_PSRAM_ARENA_BYTES {psram_bytes}u\n{io}#ifdef __cplusplus\nextern \"C\" {{\n#endif\n{note}{smp_note}{fwd};\n"
            f"#ifdef __cplusplus\n}}\n#endif\n#endif\n")
  arenas = [
    *([f"static unsigned char {model_name}_arena[{sram_bytes}] {pfx}_ARENA_ATTR __attribute__((aligned(16)));"] if sram_bytes else []),
    *([f"static unsigned char {model_name}_psram_arena[{psram_bytes}] {pfx}_PSRAM_ATTR __attribute__((aligned(16)));"] if psram_bytes else []),
  ]
  source = "\n\n".join([
    f'#include "{model_name}.h"\n#ifndef {pfx}_ARENA_ATTR\n#define {pfx}_ARENA_ATTR\n#endif\n'
    f'#ifndef {pfx}_PSRAM_ATTR\n#ifdef ESP_PLATFORM\n#include "esp_attr.h"\n#define {pfx}_PSRAM_ATTR EXT_RAM_BSS_ATTR\n#else\n'
    f'#define {pfx}_PSRAM_ATTR\n#endif\n#endif',
    *([_SMP_HELPER] if wrappers else []),
    *functions.values(),
    *(f"static const unsigned char {k}_flash[{b.nbytes}] __attribute__((aligned(16))) = {{\n{_hexdump(bytes(b.as_memoryview()))}\n}};"
      for k, b in weights.items()),
    *arenas, *wrappers.values(), f"{fwd} {{\n{check}" + "".join(calls) + "}\n"])
  return header, source, {"flash_weight_bytes": flash_bytes, "sram_arena_bytes": sram_bytes, "psram_arena_bytes": psram_bytes,
                          "num_kernels": len(statements)}

def export_esp32s3_component(model:Any, *inputs:Tensor, out_dir:str|pathlib.Path, model_name:str="model", sram_budget:int=196608) -> dict[str, Any]:
  header, source, stats = export_esp32s3(model, *inputs, model_name=model_name, sram_budget=sram_budget)
  (out:=pathlib.Path(out_dir)).mkdir(parents=True, exist_ok=True)
  (h:=out / f"{model_name}.h").write_text(header)
  (c:=out / f"{model_name}.c").write_text(source)
  (cm:=out / "CMakeLists.txt").write_text(f'idf_component_register(SRCS "{model_name}.c" INCLUDE_DIRS ".")\n'
                                          'target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wno-unused-variable)\n')
  return {"header": h, "source": c, "cmake": cm, **stats}

if __name__ == "__main__":
  import argparse
  p = argparse.ArgumentParser()
  p.add_argument("--out", default="esp32s3_demo_model")
  p.add_argument("--name", default="tiny_mlp")
  p.add_argument("--int8", action="store_true")
  args = p.parse_args()
  with Context(DEV="CPU"):
    if args.int8:
      w, x = Tensor.randint(32, 16, low=-64, high=64, dtype=dtypes.int8).realize(), Tensor.zeros(4, 32, dtype=dtypes.int8)
      def demo_fn(x:Tensor) -> Tensor: return x.matmul(w, dtype=dtypes.int32)
    else:
      w1, b1, w2, b2 = Tensor.randn(16, 32).realize(), Tensor.zeros(32).realize(), Tensor.randn(32, 4).realize(), Tensor.zeros(4).realize()
      x = Tensor.zeros(1, 16)
      def demo_fn(x:Tensor) -> Tensor: return (x @ w1 + b1).relu() @ w2 + b2
    info = export_esp32s3_component(demo_fn, x, out_dir=args.out, model_name=args.name)
    print(f"Exported to {args.out}: flash={info['flash_weight_bytes']} B, sram_arena={info['sram_arena_bytes']} B, kernels={info['num_kernels']}")

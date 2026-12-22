"""Export a tinygrad model as a standalone ESP32-S3 C/H component (ESP-IDF / Arduino / PlatformIO)."""
from __future__ import annotations
import itertools, pathlib
from typing import Any
from tinygrad import Context, Tensor, dtypes
from tinygrad.codegen import create_linear
from tinygrad.codegen.memory import memory_plan_rewrite
from tinygrad.dtype import DType
from tinygrad.engine.realize import link_linear
from tinygrad.helpers import Target, round_up
from tinygrad.renderer.esp32s3 import ESP32S3Renderer
from tinygrad.uop.ops import UOp
from extra.export_model import compile_net

def ctype(dt:DType) -> str: return "float" if dt == dtypes.float32 else f"{'' if dt in dtypes.sints else 'u'}int{8*dt.itemsize}_t"

def _pack_tier(items:list[tuple[str, int, int, int]], budget:int) -> tuple[dict[str, tuple[str, int]], int, int]:
  """First-fit lifetime packer: small hot intermediates into internal SRAM (up to budget), larger overflow into PSRAM."""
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
    else: placed[name] = ("psram", place(psram_pool, sz, lo, hi, 1 << 30) or 0)
  return placed, max((b for _, b, _, _ in sram_pool), default=0), max((b for _, b, _, _ in psram_pool), default=0)

_SMP_HELPER = """#if defined(ESP_PLATFORM) && !defined(CONFIG_FREERTOS_UNICORE)
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
typedef struct { void (*fn)(const void *, int); const void *ctx; TaskHandle_t parent; } _tg_job_t;
static void _tg_c1(void *p) { _tg_job_t *j = (_tg_job_t *)p; j->fn(j->ctx, 1); xTaskNotifyGive(j->parent); vTaskDelete(NULL); }
static inline void _tg_run2(void (*fn)(const void *, int), const void *ctx) {
  _tg_job_t j = { fn, ctx, xTaskGetCurrentTaskHandle() };
  if (xTaskCreatePinnedToCore(_tg_c1, "tg1", 8192, &j, uxTaskPriorityGet(NULL), NULL, 1) == pdPASS) {
    fn(ctx, 0); ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
  } else { fn(ctx, 0); fn(ctx, 1); }
}
#else
static inline void _tg_run2(void (*fn)(const void *, int), const void *ctx) { fn(ctx, 0); fn(ctx, 1); }
#endif"""

def export_esp32s3(model:Any, *inputs:Tensor, model_name:str="model", sram_budget:int=196608) -> tuple[str, str, dict[str, int]]:
  """The model as C (header, source, stats): Flash weights, SRAM/PSRAM activation arenas, and optional dual-core dispatch."""
  in_ts = [x.contiguous().realize() for x in inputs]
  out = model.forward(*in_ts) if hasattr(model, "forward") else model(*in_ts)
  outs = [o.contiguous() for o in ([out] if isinstance(out, Tensor) else out)]
  fn, externs = Tensor.export(*outs)
  in_uops = [x.uop.base for x in in_ts]
  repl = [UOp.param(in_uops.index(e), e.dtype, e.max_numel(), e.device) if e in in_uops else e for e in externs]
  linked = link_linear(memory_plan_rewrite(create_linear(fn)), repl)
  ren, out_bufs = ESP32S3Renderer(Target("NULL", "ESP32S3", "xtensa-lx7-pie")), [o.uop.base.buffer for o in outs]
  functions, statements, bufs, weights = compile_net(linked, out_bufs, renderer=ren)
  ins, outs_n, syms = [f"input{i}" for i in range(len(inputs))], [f"output{i}" for i in range(len(out_bufs))], {}
  for _, args, _, _ in statements:  # a symbolic Variable is a scalar arg of the forward function
    for j, v in enumerate(args):
      if isinstance(v, UOp): syms[v.expr], args[j] = v.dtype, v.expr
  # Intermediates stay in tinygrad's memory planner layout when they fit SRAM; otherwise pack hot/small buffers in SRAM and spill large ones to PSRAM
  inter, ends = {k: key for k, (_, _, key) in bufs.items() if k not in {*weights, *ins, *outs_n}}, {}
  for base, off, nbytes, _ in inter.values(): ends[base] = max(ends.get(base, 0), round_up(off + nbytes, 16))
  start = dict(zip(ends, itertools.accumulate(ends.values(), initial=0)))
  total_arena = sum(ends.values())
  if sram_budget > 0 and total_arena > sram_budget:
    life: dict[str, list[int]] = {}
    for step, (_, args, _, _) in enumerate(statements):
      for a in args:
        if a in inter: life[a] = [life.get(a, [step, step])[0], step]
    placed, sram_bytes, psram_bytes = _pack_tier([(k, round_up(bufs[k][0], 16), *life[k]) for k in inter if k in life], sram_budget)
  else:
    placed, sram_bytes, psram_bytes = {k: ("sram", start[key[0]] + key[1]) for k, key in inter.items()}, total_arena, 0
  flash_bytes, pfx = sum(b.nbytes for b in weights.values()), model_name.upper()

  fwd_args = [*(f"const {ctype(bufs[n][1])}* {n}" for n in ins), *(f"{ctype(dt)} {n}" for n, dt in syms.items()),
              *(f"{ctype(bufs[n][1])}* {n}" for n in outs_n)]
  fwd = f"void {model_name}_forward({', '.join(fwd_args)})"
  # the SIMD unit ignores an address's low 4 bits: it would read an unaligned int8/int16 buffer from the 16-byte boundary below it, without a fault
  simd = [n for n in ins + outs_n if bufs[n][1].itemsize < 4]
  note = f"/* {', '.join(simd)}: must be 16-byte aligned (e.g. __attribute__((aligned(16)))), {model_name}_forward traps if not */\n" if simd else ""
  check = f"  if (({' | '.join(f'(uintptr_t){n}' for n in simd)}) & 15u) __builtin_trap();\n" if simd else ""
  io = "".join(f"#define {pfx}_{k.upper()}_BYTES {bufs[k][0]}u\n#define {pfx}_{k.upper()}_NUMEL {bufs[k][0] // bufs[k][1].itemsize}u\n"
               for k in ins + outs_n)
  header = (f"#ifndef {pfx}_ESP32S3_H\n#define {pfx}_ESP32S3_H\n#include <stdint.h>\n#include <stddef.h>\n"
            f"#define {pfx}_FLASH_WEIGHT_BYTES {flash_bytes}u\n#define {pfx}_SRAM_ARENA_BYTES {sram_bytes}u\n"
            f"#define {pfx}_PSRAM_ARENA_BYTES {psram_bytes}u\n{io}#ifdef __cplusplus\nextern \"C\" {{\n#endif\n{note}{fwd};\n"
            f"#ifdef __cplusplus\n}}\n#endif\n#endif\n")
  def arg(a:str) -> str:
    if a in weights: return f"(void*)(uintptr_t){a}_flash"
    if a in placed:
      tier, off = placed[a]
      return f"(void*)({model_name}_{'psram_' if tier == 'psram' else ''}arena + {off}u)"
    return f"(void*)(uintptr_t){a}" if a in ins else f"(void*){a}" if a in outs_n else a
  hexdump = lambda b: ",\n".join("  " + ", ".join(f"0x{x:02x}" for x in b[i:i+16]) for i in range(0, len(b), 16)) or "  0x00"
  has_smp = any(gs[0] > 1 for _, _, gs, _ in statements)
  trampolines, calls = [], []
  for idx, (kfn, kargs, gs, _) in enumerate(statements):
    if gs[0] > 1:
      flds = " ".join(f"{ctype(syms[a]) if a in syms else 'void*'} a{i};" for i, a in enumerate(kargs))
      cargs = ", ".join(f"c->a{i}" for i in range(len(kargs)))
      trampolines.append(f"typedef struct {{ {flds} }} _tg_c{idx}_t;\n"
                         f"static void _tg_w{idx}(const void *p, int g) {{ const _tg_c{idx}_t *c = (const _tg_c{idx}_t *)p; {kfn}({cargs}, g); }}")
      calls.append(f"  _tg_c{idx}_t _c{idx} = {{ {', '.join(map(arg, kargs))} }}; _tg_run2(_tg_w{idx}, &_c{idx});\n")
    else:
      calls.append(f"  {kfn}({', '.join(map(arg, kargs))});\n")
  arenas = [
    *([f"static unsigned char {model_name}_arena[{sram_bytes}] {pfx}_ARENA_ATTR __attribute__((aligned(16)));"] if sram_bytes else []),
    *([f"static unsigned char {model_name}_psram_arena[{psram_bytes}] {pfx}_PSRAM_ATTR __attribute__((aligned(16)));"] if psram_bytes else []),
  ]
  source = "\n\n".join([
    f'#include "{model_name}.h"\n#ifndef {pfx}_ARENA_ATTR\n#define {pfx}_ARENA_ATTR\n#endif\n'
    f'#ifndef {pfx}_PSRAM_ATTR\n#ifdef ESP_PLATFORM\n#include "esp_attr.h"\n#define {pfx}_PSRAM_ATTR EXT_RAM_BSS_ATTR\n#else\n'
    f'#define {pfx}_PSRAM_ATTR\n#endif\n#endif',
    *([_SMP_HELPER] if has_smp else []),
    *(src.replace(f"void {kfn}(", f"static __attribute__((noinline)) void {kfn}(", 1) for kfn, src in functions.items()),
    *(f"static const unsigned char {k}_flash[{b.nbytes}] __attribute__((aligned(16))) = {{\n{hexdump(bytes(b.as_memoryview()))}\n}};"
      for k, b in weights.items()),
    *arenas, *trampolines, f"{fwd} {{\n{check}" + "".join(calls) + "}\n"])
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
      fn = lambda x: x.matmul(w, dtype=dtypes.int32)
    else:
      w1, b1, w2, b2 = Tensor.randn(16, 32).realize(), Tensor.zeros(32).realize(), Tensor.randn(32, 4).realize(), Tensor.zeros(4).realize()
      x, fn = Tensor.zeros(1, 16), (lambda x: (x @ w1 + b1).relu() @ w2 + b2)
    info = export_esp32s3_component(fn, x, out_dir=args.out, model_name=args.name)
    print(f"Exported to {args.out}: flash={info['flash_weight_bytes']} B, sram_arena={info['sram_arena_bytes']} B, kernels={info['num_kernels']}")

"""Export a tinygrad model as a standalone ESP32-S3 C/H component (ESP-IDF / Arduino / PlatformIO)."""
from __future__ import annotations
import itertools, pathlib
from typing import Any
from tinygrad import Context, Tensor, dtypes
from tinygrad.dtype import DType
from tinygrad.helpers import round_up
from tinygrad.uop.ops import UOp
from extra.export_model import compile_net, jit_model

def ctype(dt:DType) -> str: return "float" if dt == dtypes.float32 else f"{'' if dt in dtypes.sints else 'u'}int{8*dt.itemsize}_t"

def export_esp32s3(model:Any, *inputs:Tensor, model_name:str="model") -> tuple[str, str, dict[str, int]]:
  """The model as C (header, source, stats): its weights are const arrays in flash, its intermediates live in one static SRAM arena."""
  with Context(DEV="ESP32S3", JIT=2):
    linear, out_bufs = jit_model(model, *(x.to("ESP32S3").realize() for x in inputs))
    functions, statements, bufs, weights = compile_net(linear, out_bufs)
  ins, outs, syms = [f"input{i}" for i in range(len(inputs))], [f"output{i}" for i in range(len(out_bufs))], {}
  for _, args, _, _ in statements:  # a symbolic Variable is a scalar arg of the forward function
    for j, v in enumerate(args):
      if isinstance(v, UOp): syms[v.expr], args[j] = v.dtype, v.expr
  # the intermediates stay where tinygrad's memory planner put them, in its arena buffers, laid out one after another in the SRAM arena
  inter, ends = {k: key for k, (_, _, key) in bufs.items() if k not in {*weights, *ins, *outs}}, {}
  for base, off, nbytes, _ in inter.values(): ends[base] = max(ends.get(base, 0), round_up(off + nbytes, 16))
  start = dict(zip(ends, itertools.accumulate(ends.values(), initial=0)))
  offsets, arena_bytes, flash_bytes, pfx = {k: start[key[0]] + key[1] for k, key in inter.items()}, sum(ends.values()), \
    sum(b.nbytes for b in weights.values()), model_name.upper()

  fwd = f"void {model_name}_forward({', '.join([*(f'const {ctype(bufs[n][1])}* {n}' for n in ins), *(f'{ctype(dt)} {n}' for n, dt in syms.items()),
                                                *(f'{ctype(bufs[n][1])}* {n}' for n in outs)])})"
  # the SIMD unit ignores an address's low 4 bits: it would read an unaligned int8/int16 buffer from the 16-byte boundary below it, without a fault
  simd = [n for n in ins + outs if bufs[n][1].itemsize < 4]
  note = f"/* {', '.join(simd)}: must be 16-byte aligned (e.g. __attribute__((aligned(16)))), {model_name}_forward traps if not */\n" if simd else ""
  check = f"  if (({' | '.join(f'(uintptr_t){n}' for n in simd)}) & 15u) __builtin_trap();\n" if simd else ""
  io = "".join(f"#define {pfx}_{k.upper()}_BYTES {bufs[k][0]}u\n#define {pfx}_{k.upper()}_NUMEL {bufs[k][0] // bufs[k][1].itemsize}u\n" for k in ins + outs)
  header = (f"#ifndef {pfx}_ESP32S3_H\n#define {pfx}_ESP32S3_H\n#include <stdint.h>\n#include <stddef.h>\n#define {pfx}_FLASH_WEIGHT_BYTES {flash_bytes}u\n"
            f'#define {pfx}_SRAM_ARENA_BYTES {arena_bytes}u\n{io}#ifdef __cplusplus\nextern "C" {{\n#endif\n{note}{fwd};\n#ifdef __cplusplus\n}}\n#endif\n#endif\n')
  def arg(a:str) -> str:
    if a in weights: return f"(void*)(uintptr_t){a}_flash"
    if a in offsets: return f"(void*)({model_name}_arena + {offsets[a]}u)"
    return f"(void*)(uintptr_t){a}" if a in ins else f"(void*){a}" if a in outs else a
  hexdump = lambda b: ",\n".join("  " + ", ".join(f"0x{x:02x}" for x in b[i:i+16]) for i in range(0, len(b), 16)) or "  0x00"
  source = "\n\n".join([f'#include "{model_name}.h"\n#ifndef {pfx}_ARENA_ATTR\n#define {pfx}_ARENA_ATTR\n#endif',
    *(src.replace(f"void {fn}(", f"static __attribute__((noinline)) void {fn}(", 1) for fn, src in functions.items()),
    *(f"static const unsigned char {k}_flash[{b.nbytes}] __attribute__((aligned(16))) = {{\n{hexdump(bytes(b.as_memoryview()))}\n}};"
      for k, b in weights.items()),
    *([f"static unsigned char {model_name}_arena[{arena_bytes}] {pfx}_ARENA_ATTR __attribute__((aligned(16)));"] if arena_bytes else []),
    f"{fwd} {{\n{check}" + "".join(f"  {fn}({', '.join(map(arg, args))});\n" for fn, args, _, _ in statements) + "}\n"])
  return header, source, {"flash_weight_bytes": flash_bytes, "sram_arena_bytes": arena_bytes, "num_kernels": len(statements)}

def export_esp32s3_component(model:Any, *inputs:Tensor, out_dir:str|pathlib.Path, model_name:str="model") -> dict[str, Any]:
  header, source, stats = export_esp32s3(model, *inputs, model_name=model_name)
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
  with Context(DEV="ESP32S3"):
    if args.int8:
      w, x = Tensor.randint(32, 16, low=-64, high=64, dtype=dtypes.int8).realize(), Tensor.zeros(4, 32, dtype=dtypes.int8)
      fn = lambda x: x.matmul(w, dtype=dtypes.int32)
    else:
      w1, b1, w2, b2 = Tensor.randn(16, 32).realize(), Tensor.zeros(32).realize(), Tensor.randn(32, 4).realize(), Tensor.zeros(4).realize()
      x, fn = Tensor.zeros(1, 16), (lambda x: (x @ w1 + b1).relu() @ w2 + b2)
    info = export_esp32s3_component(fn, x, out_dir=args.out, model_name=args.name)
    print(f"Exported to {args.out}: flash={info['flash_weight_bytes']} B, sram_arena={info['sram_arena_bytes']} B, kernels={info['num_kernels']}")

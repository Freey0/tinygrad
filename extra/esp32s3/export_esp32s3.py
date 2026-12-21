"""Export a tinygrad model as a standalone ESP32-S3 C/H component (ESP-IDF / Arduino / PlatformIO)."""
from __future__ import annotations
import pathlib
from collections import OrderedDict
from typing import Any
from tinygrad import Context, Tensor, dtypes
from tinygrad.uop.ops import UOp
from extra.export_model import compile_net, export_model_esp32s3, jit_model

def export_esp32s3_component(model:Any, *inputs:Tensor, out_dir:str|pathlib.Path, model_name:str="model") -> dict[str, Any]:
  out = pathlib.Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  with Context(DEV="ESP32S3", JIT=2):
    esp_in = tuple(x.to("ESP32S3").realize() for x in inputs)
    linear, out_bufs = jit_model(model, *esp_in)
    functions, statements, bufs, bufs_to_save = compile_net(linear, out_bufs)
  sym: OrderedDict = OrderedDict()
  for _, args, _, _ in statements:
    for j, v in enumerate(args):
      if isinstance(v, UOp): sym[v], args[j], bufs[v.expr] = v.expr, v.expr, (v.dtype.itemsize, v.dtype, v.expr)
  hdr, src, stats = export_model_esp32s3(functions, statements, bufs, bufs_to_save, [f"input{i}" for i in range(len(esp_in))],
                                         [f"output{i}" for i in range(len(out_bufs))], model_name=model_name, symbolic_vars=sym)
  (h := out / f"{model_name}.h").write_text(hdr, encoding="utf-8")
  (c := out / f"{model_name}.c").write_text(src, encoding="utf-8")
  (cm := out / "CMakeLists.txt").write_text(f'idf_component_register(SRCS "{model_name}.c" INCLUDE_DIRS ".")\n'
                                            'target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wno-unused-variable)\n', encoding="utf-8")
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

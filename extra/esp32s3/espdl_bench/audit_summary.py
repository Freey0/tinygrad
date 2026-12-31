#!/usr/bin/env python3
"""Summarize QACC / ACCX / spill metrics from exported ESP32-S3 model.c files as a Markdown table."""
from __future__ import annotations
import argparse, pathlib, re, sys
from typing import NamedTuple
if (ROOT := str(pathlib.Path(__file__).resolve().parents[3])) not in sys.path: sys.path.insert(0, ROOT)
from extra.esp32s3.espdl_bench.audit import PROFILES
from extra.esp32s3.espdl_bench.bench import L1, MODELS, OUT, Setup

R_FUNC_RE = re.compile(r"^static __attribute__\(\(noinline\)\) void (r_\w+)\([^\n]*\n.*?\n\}", re.M | re.S)
QACC_RE = re.compile(r"ee\.vs?mulas\.[^;]*\.qacc")
ACCX_RE = re.compile(r"ee\.vs?mulas\.[^;]*\.accx")
POINTER_RE = re.compile(r"(static const )?.*const char \*(_p\d+) = (.*);$")
MOVE_QACC_RE = re.compile(r"ee\.(ld|st)\.qacc_l\.l\.128\.ip %\[(_p\d+)\]")
QREAD_CALL_RE = re.compile(r"__pie_qread_\d+\(")

class ModelMetrics(NamedTuple):
  r_kernels: int
  qacc_kernels: int
  accx_kernels: int
  qacc_spills: int
  const_inits: int
  dyn_inits: int
  spill_reloads: int
  qread_calls: int

def parse_model_c(src:str) -> ModelMetrics:
  """Analyze only r_* kernel bodies, completely excluding __pie_qread_* and other helper functions."""
  r_kernels = qacc_kernels = accx_kernels = qacc_spills = const_inits = dyn_inits = spill_reloads = qread_calls = 0
  for m in R_FUNC_RE.finditer(src):
    body = m.group(0)
    r_kernels += 1
    qacc_kernels += int(QACC_RE.search(body) is not None)
    accx_kernels += int(ACCX_RE.search(body) is not None)
    pointers: dict[str, str] = {}
    for line in body.split("\n"):
      if (p:=POINTER_RE.match(line.strip())) is not None: pointers[p[2]] = "const" if p[1] else p[3]
      if (q:=MOVE_QACC_RE.search(line)) is None: continue
      if q[1] == "st": qacc_spills += 1
      elif pointers[q[2]] == "const": const_inits += 1
      elif "_spilled" in pointers[q[2]]: spill_reloads += 1
      else: dyn_inits += 1
    qread_calls += len(QREAD_CALL_RE.findall(body))
  return ModelMetrics(r_kernels, qacc_kernels, accx_kernels, qacc_spills, const_inits, dyn_inits, spill_reloads, qread_calls)

def format_markdown(names:list[str], s:Setup, sub:str, title:str) -> str:
  lines = [
    f"### {title}",
    "",
    "| target | r_* kernels | QACC | ACCX | QACC spills | const-init | dyn-init | spill-reload | __pie_qread |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
  ]
  totals = [0] * 8
  missing: list[str] = []
  for n in names:
    model_c = s.folder(n) / sub / "model.c"
    if not model_c.is_file():
      missing.append(n)
      lines.append(f"| `{n}` | missing (`{sub}/model.c`) | - | - | - | - | - | - | - |")
      continue
    metrics = parse_model_c(model_c.read_text())
    for i, val in enumerate(metrics): totals[i] += val
    lines.append(f"| `{n}` | {' | '.join(str(v) for v in metrics)} |")
  found = len(names) - len(missing)
  lines.append(f"| **TOTAL ({found}/{len(names)})** | {' | '.join(f'**{v}**' for v in totals)} |")
  if missing:
    lines.extend(["", f"> Missing `{sub}/model.c` ({len(missing)}): " + ", ".join(f"`{n}`" for n in missing)])
  return "\n".join(lines)

def main() -> int:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("targets", nargs="*", metavar="TARGET")
  p.add_argument("--out", type=pathlib.Path, default=OUT, help="bench output root directory")
  p.add_argument("--sub", choices=("check", "model"), default="check", help="subdirectory containing model.c")
  p.add_argument("--cores", type=int, choices=(1, 2), default=1, help="number of cores")
  p.add_argument("--profile", choices=tuple(PROFILES), default="psram_only", help="memory profile")
  p.add_argument("--title", default="", help="Markdown section heading")
  args = p.parse_args()
  names = [n for n in (*L1, *MODELS) if any(re.search(x, n) for x in args.targets)] if args.targets else list(MODELS)
  if not names: sys.exit("no such target")
  title = args.title or f"ESP32-S3 Codegen Audit ({args.sub}, {args.cores} core, {args.profile})"
  print(format_markdown(names, Setup(args.out, args.cores, args.profile), args.sub, title))
  return 0

if __name__ == "__main__": sys.exit(main())

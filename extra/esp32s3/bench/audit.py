"""What is in the machine code of a model, without a board: the size of its sections, the stack, and which kernels use the vector multiply-add"""
from __future__ import annotations
import contextlib, hashlib, io, re
from typing import Any
from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler, ESP32S3Program
from extra.esp32s3.bench.profiles import BudgetProfile

def parse_objdump(out:str) -> dict[str, dict[str, Any]]:
  """Every function: its instructions and its stack frame, and with all that it calls: if it uses PIE or alloca, and its stack"""
  funcs: dict[str, dict[str, Any]] = {}
  for line in out.splitlines():
    if (m:=re.match(r"[0-9a-f]+ <([^>]+)>:$", line)) is not None:
      f = funcs[m[1]] = {"insns": 0, "frame_bytes": 0, "uses_pie": False, "uses_alloca": False, "callees": set()}
    elif funcs and re.match(r"\s*[0-9a-f]+:\s", line):
      f["insns"] += 1
      if (m:=re.search(r"\sentry\s+a1, (\w+)", line)) is not None: f["frame_bytes"] = int(m[1], 0)  # a large one is in hex
      f["uses_pie"] |= re.search(r"\see\.vs?mulas\.", line) is not None  # vector by vector, vector by one value
      f["uses_alloca"] |= re.search(r"\smovsp\s", line) is not None
      if (m:=re.search(r"\scall\d+\s+[0-9a-f]+ <([^>+]+)>", line)) is not None: f["callees"].add(m[1])
  done: set[str] = set()
  def close(fn:str) -> dict[str, Any]:
    f = funcs[fn]
    if fn not in done:
      done.add(fn)  # before the callees: a recursion ends
      calls = [close(c) for c in f["callees"] if c in funcs]
      for k in ("uses_pie", "uses_alloca"): f[k] |= any(c[k] for c in calls)
      f["depth_bytes"] = f["frame_bytes"] + max((c.get("depth_bytes", 0) for c in calls), default=0)
    return f
  for fn in funcs: close(fn)
  return funcs

def disassemble_functions(elf:bytes) -> dict[str, dict[str, Any]]:
  with contextlib.redirect_stdout(out:=io.StringIO()): ESP32S3Compiler().disassemble(elf)
  return parse_objdump(out.getvalue())

def find_kernel(funcs:dict[str, dict[str, Any]], name:str) -> list[dict[str, Any]]:
  """GCC changes a function for the constants that it is called with, and its name: r_4_8$constprop$0. .part and .cold are only pieces"""
  return [f for fn, f in funcs.items() if re.split(r"[.$]", fn)[0] == name and not re.search(r"[.$](part|cold)\b", fn)]

def by_memory(where:dict[str, int], weights_tier:str, copied:int=0) -> dict[str, int]:
  """The bytes that a kernel uses, by the memory that they are in. copied: weights that go from flash to PSRAM first"""
  ret = {"sram": where.get("sram", 0), "psram": where.get("psram", 0) + where.get("io", 0) + where.get("copied", 0), "flash": 0}
  ret[weights_tier] += where.get("weights", 0)
  if weights_tier == "flash": ret = {**ret, "psram": ret["psram"] + copied, "flash": ret["flash"] + copied}
  return ret

def audit(prg:ESP32S3Program, funcs:dict[str, dict[str, Any]], stats:dict[str, Any], weights_tier:str, profile:BudgetProfile,
          gcc_ms:float) -> dict[str, Any]:
  """funcs: of the disassembler. stats: of export_esp32s3"""
  size, kernels = {n: prg.sizes[f".{n}"] for n in ("text", "data", "flash", "psram", "arena")}, []
  for k in stats["kernels"]:
    found, used = find_kernel(funcs, k["name"]), by_memory(k["bytes"], weights_tier)
    # a kernel that is not there is an error of this file: no guess
    kernels.append({**k, "bytes": used, "uses_copy": "copied" in k["bytes"], "ai": round(k["ops"] / max(1, sum(used.values())), 3),
                    "insns": sum(f["insns"] for f in found),
                    "uses_pie": all(f["uses_pie"] for f in found) if found else None, "uses_alloca": any(f["uses_alloca"] for f in found),
                    "frame_bytes": max((f["frame_bytes"] for f in found), default=0)})
  sums = {k["name"]: k["uses_pie"] for k in kernels if k["name"].startswith("r_")}
  # a wrapper for two cores is only called through a pointer
  depth = sum(max((f["depth_bytes"] for fn, f in funcs.items() if fn.startswith(start)), default=0) for start in ("__tiny_entry", "_tg_w_"))
  copied = by_memory({}, weights_tier, stats["copied_bytes"])
  internal = profile.sram_budget != 0  # as in run.py: without intermediates in the internal memory, nothing else of the model is there
  return {
    "compile_ms": {**{k: round(v, 1) for k, v in stats["compile_ms"].items()}, "gcc": round(gcc_ms, 1),
                   "total": round(sum(stats["compile_ms"].values()) + gcc_ms, 1)},
    "elf_sha256": hashlib.sha256(prg.lib).hexdigest(), "elf_bytes": {**size, "sram_arena": stats["sram_arena_bytes"], "io": stats["io_bytes"]},
    "memory": {"sram": size["data"] * internal + depth,
               "psram": size["data"] * (not internal) + size["psram"] + size["arena"] + stats["io_bytes"]},
    "pie": {"kernels": sum(x is True for x in sums.values()), "of": len(sums), "ratio": sum(x is True for x in sums.values()) / max(1, len(sums)),
            "without": [n for n, x in sums.items() if x is False], "not_found": [k["name"] for k in kernels if k["uses_pie"] is None]},
    # alloca comes on top of the frames, only a run says how much
    "stack": {"max_frame_bytes": max((f["frame_bytes"] for f in funcs.values()), default=0), "depth_bytes": depth,
              "alloca_kernels": sorted({k["name"] for k in kernels if k["uses_alloca"]})},
    "total_ops": sum(k["ops"] for k in kernels), "total_macs": sum(k["macs"] for k in kernels),
    "bytes": {m: copied[m] + sum(k["bytes"][m] for k in kernels) for m in copied}, "kernels": kernels,
  }

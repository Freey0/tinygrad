"""What a program needs and uses, read from its machine code: memory, stack, the kernels with the vector multiply-add. And how much it may need"""
from __future__ import annotations
import contextlib, io, re
from typing import Any, NamedTuple
from tinygrad.helpers import dedup
from tinygrad.renderer import TinyELF
from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler
from tinygrad.runtime.support.elf import elf_loader

class Profile(NamedTuple):
  sram_budget: int  # for the intermediates, both engines get it
  sram: int         # internal memory of the model: .data with the intermediates, and the stack
  psram: int        # the weights if they are there, the other intermediates, inputs and outputs
  text: int         # code
  def over(self, **used:int) -> str: return ", ".join(f"{k} {n} B > {m} B" for k, n in used.items() if n > (m:=getattr(self, k)))

# there are 8.39 MB of PSRAM, but the heap finds no place for a block that fits only just
PROFILES = {"psram_only": Profile(0, 32768, 8_340_000, 1_048_576), "coexist": Profile(65536, 98304, 4_194_304, 524_288),
            "standalone": Profile(196608, 262144, 8_340_000, 2_097_152)}

def parse_objdump(out:str) -> dict[str, dict[str, Any]]:
  """Every function: its stack frame, and with all that it calls: if it uses PIE or alloca, and its stack"""
  funcs: dict[str, dict[str, Any]] = {}
  for line in out.splitlines():
    # <__tiny_entry-0xbfc> are the constants in front of the first function, some of them look like instructions
    if (m:=re.match(r"[0-9a-f]+ <([^>]+)>:$", line)) is not None and "-0x" not in m[1]:
      f = funcs[m[1]] = {"frame_bytes": 0, "uses_pie": False, "uses_alloca": False, "callees": set()}
    elif funcs and re.match(r"\s*[0-9a-f]+:\s", line):
      # only the first instruction: the bytes that fill up the end can look like another one. A large frame is in hex
      if not f["frame_bytes"] and (m:=re.search(r"\sentry\s+a1, (\w+)", line)) is not None: f["frame_bytes"] = int(m[1], 0)
      # vector by vector, vector by one value. Constants between the functions can look like the forms that no kernel uses
      f["uses_pie"] |= re.search(r"\see\.vs?mulas\.[su]\d+\.(accx|qacc)(\.ld\.(ip|incp))?\s", line) is not None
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

class Audit(NamedTuple):
  text: int
  sram: int
  psram: int
  stack: int
  alloca: bool  # it comes on top of the frames, only a run says how much
  pie: int      # kernels with a sum (tinygrad calls them r_..) that use the vector multiply-add
  sums: int     # all kernels with a sum

def audit(prg:TinyELF, stats:dict[str, Any], profile:Profile) -> Audit:
  """stats: of export_esp32s3"""
  size = {**dict.fromkeys((".text", ".data", ".psram", ".arena"), 0),
          **{s.name: s.header.sh_size for s in elf_loader(prg.lib, link_syms={"": 1})[1]}}
  funcs = disassemble_functions(prg.lib)
  kernels = {n: find_kernel(funcs, n) for n in dedup(k["name"] for k in stats["kernels"])}
  # that is an error of this file: no guess
  if lost:=[n for n, found in kernels.items() if not found]: raise RuntimeError(f"not found in the machine code: {', '.join(lost)}")
  sums = [all(f["uses_pie"] for f in found) for n, found in kernels.items() if n.startswith("r_")]
  # a wrapper for two cores is only called through a pointer
  stack = sum(max((f["depth_bytes"] for fn, f in funcs.items() if fn.startswith(start)), default=0) for start in ("__tiny_entry", "_tg_w_"))
  internal = profile.sram_budget != 0  # as bench.py runs it: without intermediates in the internal memory, nothing else of the model is there
  return Audit(size[".text"], size[".data"] * internal + stack,
               size[".data"] * (not internal) + size[".psram"] + size[".arena"] + stats["io_bytes"],
               stack, any(f["uses_alloca"] for found in kernels.values() for f in found), sum(sums), len(sums))

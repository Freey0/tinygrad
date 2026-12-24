"""How much memory a model may use, and the manifest: what one check or run found out about a target, and if that is worse than a baseline"""
from __future__ import annotations
import functools, hashlib, math, pathlib, statistics, subprocess, time
from dataclasses import asdict, dataclass
from typing import Any
import numpy as np
from tinygrad.helpers import dedup
from tinygrad.runtime.ops_esp32s3 import _xtensa_gcc

SCHEMA = "esp32s3.bench.v2"

@dataclass(frozen=True)
class BudgetProfile:
  name: str
  sram_budget: int      # for the intermediates, both engines get it
  max_sram_bytes: int   # internal memory of the model: .data with the intermediates, and the stack
  max_psram_bytes: int  # the weights if they are there, the other intermediates, inputs and outputs
  max_text_bytes: int   # code

PROFILES = {p.name: p for p in (
  BudgetProfile("psram_only", sram_budget=0, max_sram_bytes=32768, max_psram_bytes=8_340_000, max_text_bytes=1_048_576),
  BudgetProfile("coexist", sram_budget=65536, max_sram_bytes=98304, max_psram_bytes=4_194_304, max_text_bytes=524_288),
  BudgetProfile("standalone", sram_budget=196608, max_sram_bytes=262144, max_psram_bytes=8_340_000, max_text_bytes=2_097_152))}

def _first_line(*cmd:str) -> str:
  p = subprocess.run(cmd, capture_output=True, text=True)
  return p.stdout.splitlines()[0] if p.returncode == 0 and p.stdout else "unknown"

@functools.cache
def code_hash() -> str:
  """Of all that changes the results. git does not know what changed after the last commit"""
  root = pathlib.Path(__file__).parents[3]
  files = [f for p in ("tinygrad/**/*.py", "extra/export_model.py", "extra/esp32s3/**/*.py", "extra/esp32s3/*.h") for f in root.glob(p)]
  h = hashlib.sha256()
  for f in sorted(files):
    if not {"build", "managed_components"} & set(f.relative_to(root).parts): h.update(f.read_bytes())
  return h.hexdigest()[:16]

def env_fingerprint() -> dict[str, Any]:
  return {"time": time.time(), "code": code_hash(),
          "git": _first_line("git", "-C", str(pathlib.Path(__file__).parent), "describe", "--always", "--dirty", "--exclude=*"),
          "gcc": _first_line(gcc, "--version") if (gcc:=_xtensa_gcc()) else "not found"}

def latency(us:list[int]) -> dict[str, float]:
  """The first run is the cold one"""
  warm = sorted(us[1:] or us)
  return {"cold": us[0], "min": warm[0], "median": statistics.median(warm), "p95": warm[math.ceil(0.95 * len(warm)) - 1],
          "stddev": round(statistics.stdev(warm), 1) if len(warm) > 1 else 0.0}

def accuracy(got:list[np.ndarray], ref:list[np.ndarray], tol:float) -> dict[str, Any]:
  """tol: a tensor may be off by this part of its largest value, 0 if it has to be the same"""
  assert len(got) == len(ref) and all(g.shape == r.shape for g, r in zip(got, ref)), "other outputs than the reference"
  diff = [np.abs(g.astype(np.int64) - r.astype(np.int64)) for g, r in zip(got, ref)]
  rel = max(d.max() / max(1, np.abs(r.astype(np.int64)).max()) for d, r in zip(diff, ref))
  mean = sum(d.sum() for d in diff) / sum(d.size for d in diff)
  return {"ref": "tinygrad_cpu", "max_abs_err": int(max(d.max() for d in diff)), "mean_abs_err": round(float(mean), 6),
          "max_rel_err": round(float(rel), 6), "tol": tol, "ok": bool(rel <= tol)}

def evaluate_budget(profile:BudgetProfile, static:dict[str, Any], runtime:dict[str, Any]|None, error:str|None) -> dict[str, Any]:
  bad, memory = [error] if error else [], (runtime or static).get("memory", {})  # what was measured counts more than what was calculated
  for what, used, limit in ((".text", static.get("elf_bytes", {}).get("text", 0), profile.max_text_bytes),
                            ("SRAM", memory.get("sram", 0), profile.max_sram_bytes), ("PSRAM", memory.get("psram", 0), profile.max_psram_bytes)):
    if used > limit: bad.append(f"{what} {used} B > {limit} B")
  if lost:=static.get("pie", {}).get("not_found"): bad.append(f"not found in the machine code: {', '.join(lost)}")
  if runtime and not (acc:=runtime["accuracy"])["ok"]:
    bad.append(f"wrong by up to {acc['max_abs_err']}, {acc['max_rel_err']:.2%} of the largest value, allowed is {acc['tol']:.0%}")
  return {"status": "FAIL" if bad else "PASS", "violations": bad}

def build_manifest(*, name:str, level:str, engine:str, cores:int, profile:BudgetProfile, weights_tier:str, jobs:int=1,
                   static:dict[str, Any]|None=None, runtime:dict[str, Any]|None=None, error:str|None=None) -> dict[str, Any]:
  static = static or {}
  return {"schema": SCHEMA, "env": {**env_fingerprint(), "jobs": jobs},
          "target": {"model": name, "level": level, "engine": engine, "cores": cores, "profile": profile.name, "weights_tier": weights_tier,
                     "quant_semantics": "int8_exact" if level == "L1" else "espdl_quant"},
          "budget": asdict(profile), "static": static, "runtime": runtime, "verdict": evaluate_budget(profile, static, runtime, error)}

def check_gate(base:dict[str, Any]|None, cur:dict[str, Any]|None) -> tuple[str, list[str]]:
  """PASS, WARN, NEW or FAIL, and why. None: there is no such manifest"""
  if cur is None: return "FAIL", ["the baseline has it, now it is missing"]
  fails, warns = list(cur["verdict"]["violations"]), []
  if base is None: return "FAIL" if fails else "NEW", fails
  if base["target"] != cur["target"]: fails.append(f"not the same target: {base['target']} -> {cur['target']}")
  bs, cs, br, cr = base["static"], cur["static"], base["runtime"], cur["runtime"]
  if bs and not cs: fails.append("the baseline has its machine code, now there is none")
  if bs and cs:
    bp, cp = bs["pie"], cs["pie"]
    lost = dedup(k["name"] for k in bs["kernels"] if k["uses_pie"] and k["name"] in cp["without"])  # also if another one has PIE now
    if not cp["not_found"] and (lost or cp["ratio"] < bp["ratio"]):
      fails.append(f"kernels with PIE {bp['kernels']}/{bp['of']} -> {cp['kernels']}/{cp['of']}, without: {', '.join(lost or cp['without'])}")
    grew = [(".text", bs["elf_bytes"]["text"], cs["elf_bytes"]["text"], 15), ("stack", bs["stack"]["depth_bytes"], cs["stack"]["depth_bytes"], 25)]
    # more exports at the same time are slower, and those of a small kernel take only 0.1 s, never the same
    if base["env"]["jobs"] == cur["env"]["jobs"] and cs["compile_ms"]["total"] - bs["compile_ms"]["total"] > 500:
      grew.append(("compile ms", bs["compile_ms"]["total"], cs["compile_ms"]["total"], 25))
    warns += [f"{what} {b:.0f} -> {c:.0f}, +{(c/b - 1)*100:.1f}%" for what, b, c, most in grew if b and c > b * (1 + most/100)]
  if br and not cr: fails.append("the baseline was measured on the board, this was not")
  if br and cr:
    b, c = br["latency_us"]["median"], cr["latency_us"]["median"]
    if br["cpu_mhz"] != cr["cpu_mhz"]: fails.append(f"times at {br['cpu_mhz']} and {cr['cpu_mhz']} MHz can not be compared")
    elif (br["firmware"] == "qemu") != (cr["firmware"] == "qemu"): fails.append("only one of them is from QEMU")
    elif br["firmware"] != "qemu":
      if b and c > b * 1.05: warns.append(f"median {b/1e3:.2f} -> {c/1e3:.2f} ms, +{(c/b - 1)*100:.1f}%")
      if br["firmware"] != cr["firmware"]: warns.append(f"other firmware, {br['firmware']} -> {cr['firmware']}, also a reason for other times")
  return "FAIL" if fails else "WARN" if warns else "PASS", fails + warns

#!/usr/bin/env python3
"""Benchmark of the ESP32-S3 backend: small kernels (L1) and the whole models of espdl_bench (L2), with a budget of memory

  run.py check [TARGET..]                       no board: exports, compiles and looks at the machine code
  run.py gate --baseline DIR [--current DIR]    ends with 1 if something is worse than in DIR, over its budget, or missing
  run.py calibrate --port PORT                  L0: what the board can do at most
  run.py run --port PORT [TARGET..]             on the board: cold and warm times, memory, and if the outputs are right
  run.py run --engine espdl --port PORT ..      the same with ESP-DL. FLASHES its firmware if the board has another one
  run.py diff DIR DIR, run.py report [DIR]      tables

TARGET is a regex over the names, without one: all L1 targets, for ESP-DL all models. PORT is /dev/cu.usbmodemXXXX, or qemu to try all of it without a
board: the times mean nothing there."""
from __future__ import annotations
import argparse, concurrent.futures, contextlib, functools, json, multiprocessing, pathlib, re, sys, time
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple
import numpy as np
from tinygrad import Context, Tensor, dtypes
from tinygrad.helpers import pluralize
from tinygrad.renderer import CompileError, TinyELF
from tinygrad.runtime.ops_esp32s3 import ESP32S3Device, ESP32S3Program, MOCKIface, RPCIface, _open_serial
from extra.esp32s3.bench.audit import audit, disassemble_functions
from extra.esp32s3.bench.calibrate import calibrate_board, firmware, roofline
from extra.esp32s3.bench.engines import run_espdl
from extra.esp32s3.bench.profiles import PROFILES, SCHEMA, BudgetProfile, accuracy, build_manifest, check_gate, code_hash, latency
from extra.esp32s3.espdl_bench.bench import MODELS, board, connect, log, run_program, timed, weights_in, whole_model
from extra.esp32s3.export_esp32s3 import esp32s3_program, export_esp32s3

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "build"
# the part of its largest value that a tensor may be off. A large part of DOANet is float, the last bit of a softmax already changes the output:
# it was up to 1.9% in QEMU, after 1 to 30 runs. With the states of one run less it is 8% or more
TOLERANCE = {"doanet_int16_no_stft_streaming_mf1536": 0.04}

# *** targets ***

# as whole_model: a function that gives the outputs and then the states for the next run, its inputs and then the states, how many states
Workload = tuple[Callable[..., Tensor|tuple[Tensor, ...]], list[np.ndarray], int]

def _i8(seed:int, *shape:int) -> np.ndarray: return np.random.default_rng(seed).integers(-64, 64, shape, np.int8)

def _conv(w:tuple[int, ...], **kwargs) -> Workload:
  weight = Tensor(_i8(1, *w)).contiguous().realize()
  return lambda x: x.int().conv2d(weight.int(), **kwargs), [_i8(0, 1, 32, 16, 16)], 0

def _matmul() -> Workload:
  weight = Tensor(_i8(1, 64, 64)).contiguous().realize()
  return lambda x: x.matmul(weight, dtype=dtypes.int32), [_i8(0, 16, 64)], 0

L1: dict[str, Callable[[], Workload]] = {
  "l1_matmul_64x64": _matmul,
  "l1_conv1x1_32x64": functools.partial(_conv, (64, 32, 1, 1)),
  "l1_conv3x3_32x32": functools.partial(_conv, (32, 32, 3, 3), padding=1),
  "l1_dwconv3x3_32": functools.partial(_conv, (32, 1, 3, 3), padding=1, groups=32),
}

def resolve_targets(patterns:list[str], engine:str="tinygrad") -> list[str]:
  names = [n for n in [*(L1 if engine == "tinygrad" else ()), *MODELS] if any(re.search(p, n) for p in patterns)]
  if not patterns: names = list(L1 if engine == "tinygrad" else MODELS)
  if not names: sys.exit(f"no such target for {engine}")
  return names

def reference(fn:Callable[..., Tensor|tuple[Tensor, ...]], xs:list[np.ndarray], n_states:int, runs:int) -> list[np.ndarray]:
  """The outputs after so many runs, on the CPU of this computer"""
  for _ in range(runs if n_states else 1):
    ret = fn(*map(Tensor, xs))
    outs = (ret,) if isinstance(ret, Tensor) else ret
    Tensor.realize(*outs)  # one by one, each would calculate again what they share
    ys = [y.numpy() for y in outs]
    xs = xs[:len(xs) - n_states] + ys[len(ys) - n_states:]
  return ys

# *** compile ***

class Built(NamedTuple):
  static: dict[str, Any]
  inputs: list[np.ndarray]
  n_states: int
  prg: TinyELF|None = None
  timed: TinyELF|None = None  # the same with the time of each kernel
  ref: list[np.ndarray]|None = None

def compile_target(name:str, cores:int, profile:BudgetProfile, engine:str="tinygrad", runs:int=0, kernels:bool=False, qemu:bool=False) -> Built:
  """runs: also calculates what the outputs are after so many. This is a process of its own for each target, and nothing comes from the disk cache:
  or compile_ms would say what else was compiled before"""
  static, prg, timed = {}, None, None
  with Context(DEV="CPU", BEAM=0):
    fn, inputs, n_states = L1[name]() if name in L1 else whole_model(name)
    def program(**kwargs) -> tuple[TinyELF, dict[str, Any], float]:
      header, source, stats = export_esp32s3(fn, *map(Tensor, inputs), sram_budget=profile.sram_budget, cores=cores, **kwargs)
      if qemu:
        from test.mockgpu.esp32s3.qemu import qemu_code
        source = qemu_code(source)
      start = time.perf_counter()
      prg = esp32s3_program(header, source, stats["signature"], weights=weights_in(name))
      return prg, stats, (time.perf_counter() - start) * 1e3
    if engine == "tinygrad":
      with Context(CCACHE=0, SCACHE=0):
        prg, stats, gcc_ms = program()
        if kernels: timed = program(profile_kernels=True)[0]
      elf = ESP32S3Program(None, prg, {})  # type: ignore[arg-type]  # it is not loaded, it only says how large it is
      static = audit(elf, disassemble_functions(prg.lib), stats, weights_in(name), profile, gcc_ms)
    # after the export, that takes the same time with and without it
    return Built(static, inputs, n_states, prg, timed, reference(fn, inputs, n_states, runs) if runs else None)

def compile_all(names:list[str], jobs:int, *args, **kwargs) -> Iterator[tuple[str, Built|None, str|None]]:
  """In the order of names, with the error if there is one"""
  with concurrent.futures.ProcessPoolExecutor(jobs, multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
    for n, f in [(n, pool.submit(compile_target, n, *args, **kwargs)) for n in names]:
      e = f.exception()
      if e is None: yield n, f.result(), None
      else: yield n, None, f"{'does not compile' if isinstance(e, CompileError) else type(e).__name__}: {e}"[:2000]

# *** manifests ***

def manifest_path(out:pathlib.Path, name:str, engine:str, cores:int, profile:BudgetProfile) -> pathlib.Path:
  return out / f"{name}.{engine}.{profile.name}.{cores}c.json"

def read_all(folder:pathlib.Path) -> dict[str, dict[str, Any]]:
  if not folder.is_dir(): sys.exit(f"{folder} is no directory")
  ret = {f.name: json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))}
  if old:=[n for n, m in ret.items() if m.get("schema") != SCHEMA]: sys.exit(f"{folder}: {', '.join(old)} are not from this version of the benchmark")
  return ret

def start(names:list[str], engine:str, cores:int, profile:BudgetProfile, out:pathlib.Path, measured:bool) -> dict[str, pathlib.Path]:
  """An old manifest goes first: if this fails, nobody takes it for a new one"""
  files = {n: manifest_path(out, n, engine, cores, profile) for n in names}
  out.mkdir(parents=True, exist_ok=True)
  if not measured and any(f.exists() and json.loads(f.read_text()).get("runtime") for f in files.values()):
    sys.exit(f"{out} has times of the board, that a check would delete: use another --out")
  for f in files.values(): f.unlink(missing_ok=True)
  return files

def finish(file:pathlib.Path, name:str, engine:str, cores:int, profile:BudgetProfile, jobs:int, b:Built|None, runtime:dict[str, Any]|None,
           error:str|None) -> dict[str, Any]:
  m = build_manifest(name=name, level="L1" if name in L1 else "L2", engine=engine, cores=cores, profile=profile, jobs=jobs, static=b and b.static,
                     weights_tier=weights_in(name), runtime=runtime, error=error)
  file.write_text(json.dumps(m, indent=2) + "\n")
  return m

def row(*cells:Any) -> None: print(f"| {' | '.join(str(c).replace('|', '/').replace(chr(10), ' ')[:160] for c in cells)} |", flush=True)
def header(*cells:str) -> None: print(f"| {' | '.join(cells)} |\n{'|---' * len(cells)}|")
def kb(n:int) -> str: return f"{n/1024:.1f}"
def pie(s:dict[str, Any]) -> str: return f"{s['pie']['kernels']}/{s['pie']['of']}" if s else "-"
def why(m:dict[str, Any]) -> str: return "; ".join([m["verdict"]["status"], *m["verdict"]["violations"]])

def cmd_check(names:list[str], cores:int, profile:BudgetProfile, out:pathlib.Path, jobs:int) -> int:
  files, failed = start(names, "tinygrad", cores, profile, out, False), 0
  print(f"{profile.name}: at most {kb(profile.max_sram_bytes)} KB of SRAM, {kb(profile.max_psram_bytes)} KB of PSRAM, "
        f"{kb(profile.max_text_bytes)} KB of code. {pluralize('core', cores)}. *: and what alloca takes\n")
  header("target", "status", "code KB", "SRAM / PSRAM KB", "kernels with PIE", "stack B", "compile ms")
  for n, b, error in compile_all(names, jobs, cores, profile):
    m = finish(files[n], n, "tinygrad", cores, profile, jobs, b, None, error)
    failed += m["verdict"]["status"] == "FAIL"
    if (s:=m["static"]): row(n, why(m), kb(s["elf_bytes"]["text"]), f"{kb(s['memory']['sram'])} / {kb(s['memory']['psram'])}", pie(s),
                             f"{s['stack']['depth_bytes']}{'*' * bool(s['stack']['alloca_kernels'])}", f"{s['compile_ms']['total']:.0f}")
    else: row(n, why(m), *"-----")
  return 1 if failed else 0

# *** board ***

@contextlib.contextmanager
def open_board(port:str, image:pathlib.Path|None, espdl:bool=False) -> Iterator[RPCIface]:
  """Nobody else has the board until this ends. image: is flashed if the board has another firmware, without it the board has to have the right one"""
  if port == "qemu": lock, connected = contextlib.nullcontext(), lambda: MOCKIface(None, 0)  # type: ignore[arg-type]
  else: lock, connected = board(port), lambda: connect(port, image) if image else RPCIface(*_open_serial(port, 921600))
  with lock:
    iface = connected()
    close, iface.device_fini = iface.device_fini, lambda: None  # who fails on the way closes it too, and that would hide the error
    try:
      try: iface.telemetry()
      except RuntimeError as e:
        raise RuntimeError("this firmware can not measure memory: build it again with espdl_bench/bench.py build --only "
                           + ("espdl" if espdl else "tinygrad, and use --fw")) from e
      # ESP-DL's firmware answers too, but it has no place for a program
      if not espdl and not iface.ping()[4]: raise RuntimeError("the firmware has no flash for code, it is probably ESP-DL's: use --fw")
      yield iface
    finally: close()

def measure(iface:RPCIface, b:Built, profile:BudgetProfile, iters:int, tol:float=0) -> dict[str, Any]:
  assert b.prg is not None and b.ref is not None
  def run(prg:TinyELF, iters:int):
    # .data with the intermediates is in the internal memory, or nothing of the model. Code is in flash, as in a firmware of its own, so the
    # intermediates can have its place too
    with Context(DEV="ESP32S3:::flash=1" + ",sram_max=0" * (profile.sram_budget == 0)): dev = ESP32S3Device("ESP32S3", iface)
    iface.free(dev.sram.base)
    before, model = iface.ping(), dev.runtime(prg)
    with contextlib.nullcontext() if isinstance(iface, MOCKIface) else timed("board_weights"): model._load()
    if dev.sram_max and (at:=dev.loaded[model][2][-1]) < 0x3F000000:
      raise RuntimeError(f"no {model.sizes['.data']} B of internal memory in one piece, .data went to PSRAM at 0x{at:x}")
    return before, *run_program(model, prg.signature, b.inputs, b.n_states, iters, iface.telemetry)
  before, us, outs = run(b.prg, iters)
  stack, left, sram, psram = iface.telemetry()
  got = [np.frombuffer(iface.read(*x), r.dtype).reshape(r.shape) for x, r in zip(outs, b.ref)]
  runtime = {"cache_mode": "cold_then_warm", "iters": iters, "cpu_mhz": before[5], "total_us": sum(us), "latency_us": latency(us),
             "memory": {"sram": before[1] - sram + stack, "psram": before[2] - psram, "stack_used": stack, "stack_left": left},
             "accuracy": accuracy(got, b.ref, tol)}
  if b.timed is not None:
    cycles = np.frombuffer(iface.read(*run(b.timed, 2)[2][-1]), np.uint32)
    runtime["kernels_us"] = [round(int(c) / before[5], 1) for c in cycles]
  return runtime

def print_kernels(name:str, static:dict[str, Any], us:list[float], cores:int, cal:dict[str, Any]) -> None:
  print(f"\n{name}, {pluralize('core', cores)}\n")
  header("kernel", "us", "%", "calls", "GMAC/s", "PIE", "bound")
  for t, k in sorted(zip(us, static["kernels"]), key=lambda x: -x[0]):
    r = roofline(k["macs"], k["bytes"], t, cores, cal)
    row(k["name"], f"{t:.1f}", f"{t/max(sum(us), 1e-9)*100:.1f}", k["calls"], f"{k['macs']/max(t, 1e-9)/1e3:.2f}",
        {True: "yes", False: "no", None: "?"}[k["uses_pie"]], f"{r['bound']} {r['percent'][r['bound']]:.0f}%")

def cmd_run(names:list[str], engine:str, port:str, image:pathlib.Path|None, cores:int, profile:BudgetProfile, iters:int, out:pathlib.Path,
            jobs:int, kernels:bool) -> int:
  files, failed, tables = start(names, engine, cores, profile, out, True), 0, list[Callable[[], None]]()
  cal: dict[str, Any] = {}
  # all of them before the first run: others can use the board while this compiles. One run more than iters, the cold one
  built = list(compile_all(names, jobs, cores, profile, engine=engine, runs=iters + 1, kernels=kernels, qemu=port == "qemu"))
  header("target", "status", "cold ms", "median / p95 ms", "SRAM / PSRAM KB", "wrong by", "bound")
  for n, b, error in built:
    runtime: dict[str, Any]|None = None
    if b is not None:
      try:
        with open_board(port, image, engine == "espdl") as iface:
          if engine == "espdl":
            ref = (b.ref or [])[:len(b.ref or []) - b.n_states]  # ESP-DL does not give the states
            runtime = run_espdl(iface, n, cores, profile, iters + 1, ref, TOLERANCE.get(n, 0))
          else:
            # what this board can do at most takes a second. Somebody else can flash it between two targets
            if cal.get("firmware") != firmware(iface): cal = calibrate_board(iface)
            runtime = {**measure(iface, b, profile, iters + 1, TOLERANCE.get(n, 0)), "ceilings": cal}
          runtime["firmware"] = firmware(iface)
      except (OSError, RuntimeError, MemoryError) as e: error = f"{type(e).__name__}: {e}"
    if b is not None and runtime is not None:
      runtime["roofline"] = roofline(b.static["total_macs"], b.static["bytes"], runtime["latency_us"]["median"], cores, cal) if b.static else None
      if "kernels_us" in runtime: tables.append(functools.partial(print_kernels, n, b.static, runtime["kernels_us"], cores, cal))
      if port != "qemu":
        log("board_model", runtime["total_us"] / 1e6)  # as in espdl_bench
        log(f"esp32s3_{n}_{engine}", runtime["latency_us"]["median"] / 1e6)
    m = finish(files[n], n, engine, cores, profile, jobs, b, runtime, error)
    failed += m["verdict"]["status"] == "FAIL"
    row(n, why(m), *_times(runtime))
  for table in tables: table()
  return 1 if failed else 0

def _times(r:dict[str, Any]|None) -> list[str]:
  if r is None: return ["-"] * 5
  t, mem = r["latency_us"], r["memory"]
  return [f"{t['cold']/1e3:.2f}", f"{t['median']/1e3:.2f} / {t['p95']/1e3:.2f}", f"{kb(mem['sram'])} / {kb(mem['psram'])}",
          str(r["accuracy"]["max_abs_err"]), r["roofline"]["bound"] if r["roofline"] else "-"]

# *** compare ***

def compare(baseline:pathlib.Path, current:pathlib.Path) -> Iterator[tuple[str, dict|None, dict|None, str, list[str]]]:
  if baseline.resolve() == current.resolve(): sys.exit(f"{baseline} is compared with itself")
  base, cur = read_all(baseline), read_all(current)
  if not base or not cur: sys.exit(f"there is nothing in {current if base else baseline}")
  newest = max(cur.values(), key=lambda m: m["env"]["time"])["env"]["code"]
  if newest != code_hash(): print(f"{current} is not from the code of this checkout as it is now", file=sys.stderr)
  for n in sorted({*base, *cur}):
    status, reasons = check_gate(base.get(n), cur.get(n))
    # what was not checked again after a change of the code says nothing about it
    if n in cur and cur[n]["env"]["code"] != newest: status, reasons = "FAIL", [*reasons, "older code than the others, check it again"]
    yield n.removesuffix(".json"), base.get(n), cur.get(n), status, reasons

def cmd_gate(baseline:pathlib.Path, current:pathlib.Path) -> int:
  results = [(n, status, reasons) for n, _, _, status, reasons in compare(baseline, current)]
  for n, status, reasons in results: print(f"[{status}] {n}{': ' * bool(reasons)}{'; '.join(reasons)}")
  return 1 if any(status == "FAIL" for _, status, _ in results) else 0

def cmd_diff(baseline:pathlib.Path, current:pathlib.Path) -> None:
  header("target", "status", "code KB", "kernels with PIE", "stack B", "compile ms", "median ms")
  def both(b:dict|None, c:dict|None, part:str, show:Callable[[dict], str]) -> str:
    x, y = [show(m[part]) if m and m[part] else "-" for m in (b, c)]
    return x if x == y else f"{x} -> {y}"
  for n, b, c, status, _ in compare(baseline, current):
    row(n, status, both(b, c, "static", lambda s: kb(s["elf_bytes"]["text"])), both(b, c, "static", pie),
        both(b, c, "static", lambda s: str(s["stack"]["depth_bytes"])), both(b, c, "static", lambda s: f"{s['compile_ms']['total']:.0f}"),
        both(b, c, "runtime", lambda r: f"{r['latency_us']['median']/1e3:.2f}"))

def cmd_report(folder:pathlib.Path) -> None:
  header("target", "engine", "profile", "cores", "status", "code KB", "kernels with PIE", "cold ms", "median / p95 ms", "SRAM / PSRAM KB", "wrong by",
         "bound")
  for m in read_all(folder).values():
    t, s, times = m["target"], m["static"], _times(m["runtime"])
    if s and not m["runtime"]: times[2] = f"{kb(s['memory']['sram'])} / {kb(s['memory']['psram'])}"
    row(t["model"], t["engine"], t["profile"], t["cores"], why(m), kb(s["elf_bytes"]["text"]) if s else "-", pie(s), *times)

def main() -> int:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = p.add_subparsers(dest="cmd", required=True)
  cmds = {n: sub.add_parser(n) for n in ("check", "gate", "calibrate", "run", "diff", "report")}
  for n in ("check", "run"):
    cmds[n].add_argument("targets", nargs="*")
    cmds[n].add_argument("--profile", choices=tuple(PROFILES), default="coexist")
    cmds[n].add_argument("--cores", type=int, choices=(1, 2), default=1)
    cmds[n].add_argument("--out", type=pathlib.Path, default=OUT / n)
    cmds[n].add_argument("--jobs", type=int, default=1, help="exports at the same time. gate compares compile_ms only if it is the same number")
  for n in ("calibrate", "run"):
    cmds[n].add_argument("--port", required=True)
    cmds[n].add_argument("--fw", type=pathlib.Path, help="image, FLASHED if another one runs. Without it only ESP-DL's is, from espdl_bench/build")
  cmds["run"].add_argument("--iters", type=int, default=9, help="warm runs, after a cold one")
  cmds["run"].add_argument("--kernels", action="store_true", help="also the time of each kernel")
  cmds["run"].add_argument("--engine", choices=("tinygrad", "espdl"), default="tinygrad")
  cmds["gate"].add_argument("--baseline", type=pathlib.Path, required=True)
  cmds["gate"].add_argument("--current", type=pathlib.Path, default=OUT / "check")
  cmds["diff"].add_argument("baseline", type=pathlib.Path)
  cmds["diff"].add_argument("current", type=pathlib.Path)
  cmds["report"].add_argument("dir", nargs="?", type=pathlib.Path, default=OUT / "run")
  args = p.parse_args()

  if args.cmd == "check": return cmd_check(resolve_targets(args.targets), args.cores, PROFILES[args.profile], args.out, args.jobs)
  if args.cmd == "gate": return cmd_gate(args.baseline, args.current)
  if args.cmd == "run":
    if args.iters < 1: sys.exit("--iters has to be at least 1")
    if args.engine == "espdl" and args.port == "qemu": sys.exit("there is no ESP-DL in QEMU")
    if args.engine == "espdl" and args.kernels: sys.exit("--kernels is only for tinygrad")
    image = args.fw or (HERE.parent / "espdl_bench/build/espdl.bin" if args.engine == "espdl" else None)
    if image and not image.exists(): sys.exit(f"no {image}: espdl_bench/bench.py build --only {args.engine}")
    return cmd_run(resolve_targets(args.targets, args.engine), args.engine, args.port, image, args.cores, PROFILES[args.profile], args.iters,
                   args.out, args.jobs, args.kernels)
  if args.cmd == "calibrate":
    with open_board(args.port, args.fw) as iface: print(json.dumps(calibrate_board(iface), indent=2))
  if args.cmd == "diff": cmd_diff(args.baseline, args.current)
  if args.cmd == "report": cmd_report(args.dir)
  return 0

if __name__ == "__main__": sys.exit(main())

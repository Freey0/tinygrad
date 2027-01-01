#!/usr/bin/env python3
"""Whole models and small kernels on an ESP32-S3 N8R8: the C that export_esp32s3.py writes, against Espressif's ESP-DL for the .espdl models that it ships.

  bench.py check [TARGET..]            no board: exports and compiles, says what is different to the last run and if it fits in the memory of --profile
  bench.py build                       the firmwares, for ESP-DL and for tinygrad. Flashes nothing
  bench.py run --port PORT [TARGET..]  FLASHES one firmware after the other and measures, this overwrites what is on the board
  bench.py report [TARGET..]           the table of what was measured, both engines
  bench.py calibrate --port PORT       what the board can do at most. FLASHES tinygrad's firmware
  bench.py usage                       how much the board was in use, by hour, and for what

TARGET is a regex over the names, without one: all models. l1 are the small kernels, only for tinygrad. PORT is /dev/cu.usbmodemXXXX, or qemu to try
tinygrad's side without a board: the times mean nothing there. Both sides get the same model, input, board settings and memory, and run the whole model in
one call that the chip times. build and a flash need the environment of ESP-IDF >= 5.4 (export.sh)."""
from __future__ import annotations
import argparse, collections, concurrent.futures, contextlib, fcntl, functools, json, multiprocessing, os, pathlib, pickle, re, shutil, statistics, struct
import subprocess, sys, time, zlib
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple
import numpy as np
from tinygrad import Context, Tensor
from tinygrad.dtype import AddrSpace, _to_np_dtype, dtypes
from tinygrad.helpers import DEV, PARALLEL, Target, cache_dir, fetch, prod, temp, unwrap
from tinygrad.renderer import TinyELF
from tinygrad.runtime.ops_esp32s3 import CMD_PING, ESP32S3Compiler, ESP32S3Device, ESP32S3Program, RPCIface, _open_serial, lock_name
from extra.bench_log import bench_log
from extra.esp32s3.espdl_bench.audit import PROFILES, Audit, audit
from extra.esp32s3.espdl_bench.calibrate import calibrate_board, roofline, traffic
from extra.esp32s3.espdl_bench.espdl_to_tinygrad import INT8, NP_DTYPE, Graph, Model
from extra.esp32s3.export_esp32s3 import esp32s3_program, export_esp32s3_component

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "build"
LOG = pathlib.Path(cache_dir) / "esp32s3_board.jsonl"  # what the board did, for usage. One for all checkouts
TIMES = HERE / "times.jsonl"  # of tinygrad, one line for each time that was saved, the last one of a model is what a run is compared with
SLOWER = 1.1  # a run fails if a model takes more than this of its saved time. The same program differs by about 0.1%
# the part of its largest value that a tensor may be off. A large part of DOANet is float, the last bit of a softmax already changes the output:
# it was up to 1.9% in QEMU, after 1 to 30 runs. With the states of one run less it is 8% or more
TOLERANCE = {"doanet_int16_no_stft_streaming_mf1536": 0.04}
CMD_LOAD, CMD_RUN, CMD_SET, CMD_GET, CMD_FLASH_CRC, CMD_FLASH_WRITE = range(0x50, 0x56)  # firmware_espdl
CHUNK = 4096

VERSION = "3.3.17"  # of ESP-DL, also in firmware_espdl/main/idf_component.yml
URL = "https://raw.githubusercontent.com/espressif/esp-dl"
NEWER = {"doanet_int16_no_stft_streaming_mf1536": "d2dcf39c32233a2cbadcb0c1980af7d85e4d979c"}  # not in the release yet
# the ms are what Espressif publishes for one core (models/*/README.md, for doanet examples/doanet/RESULTS.md)
MODELS = {path.rsplit("/", 1)[1]: (path, ms) for path, ms in {
  "human_face_detect/models/s3/human_face_detect_msr_s8_v1": 32.5,
  "human_face_detect/models/s3/human_face_detect_mnp_s8_v1": 5.9,
  "person_reid/models/s3/person_reid_feat_osn_s8_v1": 102.5,
  "pedestrian_detect/models/s3/pedestrian_detect_pico_s8_v1": 113.3,
  "human_face_detect/models/s3/espdet_pico_224_224_face": 129.4,
  "human_face_detect/models/s3/espdet_pico_416_416_face": 422.1,
  "cat_detect/models/s3/espdet_pico_224_224_cat": 120.3,
  "cat_detect/models/s3/espdet_pico_416_416_cat": 418.4,
  "dog_detect/models/s3/espdet_pico_224_224_dog": 121.0,
  "dog_detect/models/s3/espdet_pico_416_416_dog": 422.7,
  "hand_detect/models/s3/espdet_pico_224_224_hand": 120.1,
  "hand_gesture_recognition/models/s3/mobilenetv2_0_5_128_128_gesture": 69.2,
  "human_face_recognition/models/s3/human_face_feat_mfn_s8_v1": 252.1,
  "human_face_recognition/models/s3/human_face_feat_mbf_s8_v1": 464.7,
  "imagenet_cls/models/s3/imagenet_cls_mobilenetv2_s8_v1": 437.9,
  "coco_detect/models/s3/coco_detect_yolo11n_320_s8_v1": 961.5,
  "coco_detect/models/s3/coco_detect_yolo11n_s8_v1": 3906.3,
  "coco_pose/models/s3/coco_pose_yolo11n_pose_s8_v1": 4422.9,
  "coco_pose/models/s3/coco_pose_yolo11n_pose_s8_v2": 4371.2,
  "coco_seg/models/s3/coco_seg_yolo11n_seg_s8_v1": 4993.4,
  "yolo26/models/s3/yolo26n_512_s8_s3": 2348.2,
  "yolo26/models/s3/yolo26n_640_s8_s3": 3792.9,
  "doanet/models/esp32s3/doanet_int16_no_stft_streaming_mf1536": 343.5,
}.items()}

def model_file(name:str) -> pathlib.Path:
  return fetch(f"{URL}/{NEWER.get(name, f'v{VERSION}')}/models/{MODELS[name][0]}.espdl", name=f"{name}.espdl", subdir=f"esp-dl-{VERSION}")
# as in ESP-DL's own components with less than 9 MB of PSRAM: the YOLO11n read their weights from flash, the others copy them to PSRAM first
def weights_in(name:str) -> str: return "flash" if name.startswith("coco_") else "psram"

def make_inputs(m:Model) -> list[np.ndarray]:
  rng = np.random.default_rng(0)
  return [rng.integers(-128, 128, x.dims, np.int8) if x.dt == INT8 else rng.integers(-2000, 2000, x.dims, np.int16)
          for x in sorted(m.inputs, key=lambda x: x.name)]

# a function that gives the outputs and then the states for the next run, its inputs and then the states, and how many states: what a streaming model
# keeps for its next run goes in and out
Workload = tuple[Callable[..., Tensor|tuple[Tensor, ...]], list[np.ndarray], int]

def whole_model(name:str) -> Workload:
  graph = Graph(m:=Model(model_file(name)))
  ins, outs = sorted(x.name for x in m.inputs), sorted(x.name for x in m.outputs)
  states = [np.zeros(x.dims, NP_DTYPE[x.dt]) for x in graph.states.values()]
  def forward(*xs:Tensor) -> tuple[Tensor, ...]:
    ret = graph(dict(zip([*ins, *graph.states], xs)))
    return tuple(ret[k] for k in [*outs, *graph.states])
  return forward, make_inputs(m) + states, len(states)

def paper_network(name:str) -> Workload:
  from extra.esp32s3.memory_wall.memory_wall import workload  # that is another command, it uses this one
  return workload(name)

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

# *** compile ***

class Setup(NamedTuple):
  out: pathlib.Path = OUT
  cores: int = 1
  profile: str = "psram_only"
  qemu: bool = False
  def folder(self, name:str) -> pathlib.Path:  # one for each setup: their results are never compared
    return self.out / (f"{name}_{self.cores}core" + f"_{self.profile}" * (self.profile != "psram_only") + "_qemu" * self.qemu)

def on_cpu() -> Context:
  """The model is on the CPU, but the renderer that DEV names for the ESP32-S3 stays. BEAM has no chip here on which it could time anything"""
  return Context(DEV=[Target("CPU"), *DEV.value], BEAM=0)

def compile_target(name:str, s:Setup, sub:str, **kwargs) -> tuple[Workload, TinyELF, dict[str, Any]]:
  """Writes the C and the program to a folder of the target"""
  fn, inputs, n_states = work = L1[name]() if name in L1 else whole_model(name) if name in MODELS else paper_network(name)
  dst = s.folder(name) / sub
  stats = export_esp32s3_component(fn, *map(Tensor, inputs), out_dir=dst, sram_budget=PROFILES[s.profile].sram_budget, cores=s.cores, **kwargs)
  compiler = None
  if s.qemu:
    from test.mockgpu.esp32s3.qemu import QEMUCompiler
    compiler = QEMUCompiler()
  prg = esp32s3_program(stats["header"].read_text(), stats["source"].read_text(), stats["signature"], weights=weights_in(name), compiler=compiler)
  (dst / "program.pkl").write_bytes(pickle.dumps((prg, stats)))
  return work, prg, stats

def _share_cpus(jobs:int) -> None: PARALLEL.value = share if (share:=PARALLEL.value // jobs) > 1 else 0

def in_pool(fn:Callable, names:list[str], jobs:int, *args) -> Iterator[tuple[str, Any]]:
  """fn(name, *args) for some names at the same time, in their order, with the error instead if there is one. PARALLEL=0: one by one in this process"""
  if not PARALLEL:
    for n in names:
      try: ret = fn(n, *args)
      except Exception as e: ret = e
      yield n, ret
    return
  jobs = max(1, min(jobs, len(names)))
  # each of them compiles its kernels in processes too
  with concurrent.futures.ProcessPoolExecutor(jobs, multiprocessing.get_context("spawn"), _share_cpus, (jobs,)) as pool:
    for n, f in [(n, pool.submit(fn, n, *args)) for n in names]: yield n, f.exception() or f.result()

def table_row(*cells:Any) -> None: print(f"| {' | '.join(str(c).replace('|', '/') for c in cells)} |", flush=True)
def table_head(*cells:str) -> None: print(f"| {' | '.join(cells)} |\n{'|---' * len(cells)}|")
def kb(n:int) -> str: return f"{n/1024:.1f}"

# *** build ***

def idf_python(*args) -> subprocess.CompletedProcess:  # ESP-IDF has a Python environment of its own
  python = pathlib.Path(os.environ["IDF_PYTHON_ENV_PATH"]) / "bin/python" if "IDF_PYTHON_ENV_PATH" in os.environ else "python3"
  return subprocess.run([python, *args], env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"}, capture_output=True, text=True)

def idf(project:str, build:pathlib.Path, dst:pathlib.Path, *defaults:str) -> None:
  """Builds a project and writes its whole flash image to dst. defaults: files with its settings, if it does not name them itself"""
  # ESP-IDF reads the defaults only if there is no sdkconfig: one from before a change of them would stay
  if (config:=build / "sdkconfig").exists() and \
     any(f.stat().st_mtime > config.stat().st_mtime for f in (*(HERE / project).glob("sdkconfig.*"), *HERE.glob("sdkconfig.*"))): config.unlink()
  r = idf_python(f"{os.environ['IDF_PATH']}/tools/idf.py", "-C", HERE / project, "-B", build, f"-DSDKCONFIG={build}/sdkconfig",
                 *([f"-DSDKCONFIG_DEFAULTS={';'.join(str(HERE / x) for x in defaults)}"] if defaults else []), "build", "merge-bin")
  if r.returncode:
    (build / "failed.txt").write_text(r.stdout + r.stderr)
    errors = [x for x in (r.stdout + r.stderr).splitlines() if re.search(r"error( at .*)?:|overflow|too small", x, re.I)]
    raise RuntimeError(f"{errors[0] if errors else 'idf.py failed'} ({build}/failed.txt)")
  shutil.copyfile(build / "merged-binary.bin", dst)

def build(engines:list[str]) -> None:
  if "IDF_PATH" not in os.environ: sys.exit("set up ESP-IDF first (its export.sh)")
  for engine in engines:
    if engine == "espdl": idf("firmware_espdl", OUT / "firmware_espdl", OUT / "espdl.bin")
    else: idf("../rpc_firmware", OUT / "rpc_firmware", OUT / "tinygrad.bin", "../rpc_firmware/sdkconfig.defaults", "sdkconfig.board", "sdkconfig.tinygrad")
    print(f"the firmware for {engine}: ok", flush=True)

# *** check ***

def check_target(name:str, s:Setup) -> tuple[bool, Audit, Audit|None]:
  """If the C is the same as in the last run, and what is in the machine code now and was then"""
  with on_cpu(): _, prg, stats = compile_target(name, s, "check")
  now = audit(prg, stats, PROFILES[s.profile])
  if not (last:=s.folder(name) / "model/program.pkl").exists(): return False, now, None
  return all(stats[x].read_text() == (last.parent / stats[x].name).read_text() for x in ("header", "source")), now, \
         audit(*pickle.loads(last.read_bytes()), PROFILES[s.profile])

def check(names:list[str], s:Setup, jobs:int) -> int:
  p, changed, bad = PROFILES[s.profile], [], 0
  print(f"{s.profile}: at most {kb(p.sram)} KB of SRAM, {kb(p.psram)} KB of PSRAM, {kb(p.text)} KB of code. *: and what alloca takes\n")
  table_head("target", "C", "code KB", "SRAM / PSRAM KB", "vector kernels", "stack B", "last measured ms")
  for n, ret in in_pool(check_target, names, jobs, s):
    ms = f"{best(np.load(f)['us'])/1e3:.1f}" if (f:=s.folder(n) / "tinygrad.npz").exists() else "-"
    if isinstance(ret, BaseException):
      table_row(n, f"FAILED: {one_line(ret)}", *"----", ms)
      bad += 1
      continue
    same, now, was = ret
    over = p.over(text=now.text, sram=now.sram, psram=now.psram)
    def both(show:Callable[[Audit], str]) -> str: return new if (old:=show(was or now)) == (new:=show(now)) else f"{old} -> {new}"
    table_row(n, ("same" if same else "new" if was is None else "changed") + f", OVER THE BUDGET: {over}" * bool(over), both(lambda x: kb(x.text)),
              both(lambda x: f"{kb(x.sram)} / {kb(x.psram)}"), both(lambda x: f"{x.pie} of {x.sums}"), both(lambda x: f"{x.stack}{'*' * x.alloca}"), ms)
    if over: bad += 1
    elif not same: changed.append(n)
  setup = f" --profile {s.profile}" * (s.profile != "psram_only") + f" --cores {s.cores}" * (s.cores != 1)
  print("\nto measure: " + (f"run --only tinygrad{setup} {' '.join(changed)}" if changed else "nothing"))
  return 1 if bad else 0

# *** run ***

def log(field:str, seconds:float) -> None:  # one line per event, of all processes. It is there at once, also if this one is killed later
  with LOG.open("a") as f:
    f.write(json.dumps({"time": time.time(), "field": field, "value": seconds, "pid": os.getpid(), "cwd": os.getcwd()}) + "\n")

@contextlib.contextmanager
def timed(field:str) -> Iterator[None]:
  start = time.perf_counter()
  try: yield
  finally: log(field, time.perf_counter() - start)

@contextlib.contextmanager
def board(port:str, limit:float=1800) -> Iterator[None]:
  """The board, from the flash to the last answer: nothing would notice that somebody else has flashed it in between. This waits for its turn. A
  program that opens the port itself (DEV=SERIAL+ESP32S3) does not wait, it fails, also inside of this"""
  with timed("board_wait"):
    end, said, path = time.time() + limit, False, temp(lock_name(port))
    while True:
      # the lock of flock_acquire, but that leaves the file open if it does not get it, and this asks ten times a second
      fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o666)
      try: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
      except OSError:
        os.close(fd)
        if time.time() > end: raise RuntimeError(f"Failed to acquire lock file {path}, `lsof {path}` says who has it") from None
        if not said: print(f"waiting for the board, `lsof {path}` says who has it", file=sys.stderr, flush=True)
        said = True
        time.sleep(0.1)
      else: break
  try:
    with timed("board"): yield
  finally:
    os.close(fd)
    time.sleep(0.3)  # who waits looks every 0.1 s: without this, a run of many models would never let anybody in

def flash(port:str, image:pathlib.Path) -> None:
  with timed("board_flash"):
    r = idf_python("-m", "esptool", "--chip", "esp32s3", "-p", port, "-b", "921600", "write_flash", "0", image)
  if r.returncode: raise RuntimeError(f"esptool: {(r.stdout + r.stderr).strip().splitlines()[-1]}")

def connect(port:str, image:pathlib.Path) -> RPCIface:
  """The port, with the firmware of image behind it: flashed if something else answers, or nothing"""
  with image.open("rb") as f:  # the app is at 0x10000. The sha256 of its ELF is 144 bytes into its description, that comes after two headers
    f.seek(0x10000 + 32 + 144)
    sha = f.read(32)
  for flashed in (False, True):
    if flashed: flash(port, image)
    end = time.time() + (30 if flashed else 2)
    while time.time() < end:
      if flashed: time.sleep(1)  # the port is gone while the chip starts
      try: read, write, close = _open_serial(port, 921600, 1.0)
      except OSError:
        if not flashed: break
        continue
      def brief_read(n:int) -> bytes:  # a chip that restarts again and again never stops printing
        if time.time() > end: raise TimeoutError
        return read(n)
      def patient_read(n:int) -> bytes:  # a large model runs for 5 s. A chip that has crashed says nothing, and keeps the board from the others
        return next((b for _ in range(30) if (b:=read(n))), b"")
      with contextlib.suppress(OSError, RuntimeError):
        if RPCIface(brief_read, write, close).call(CMD_PING, b"sha") == sha: return RPCIface(patient_read, write, close)
        if not flashed: end = 0
      close()
  raise RuntimeError("the firmware does not answer")

def u32(b:bytes) -> int: return struct.unpack("<I", b)[0]

@contextlib.contextmanager
def open_board(port:str, engine:str) -> Iterator[RPCIface]:
  """The board with the firmware for this engine. Nobody else has it until this ends"""
  with contextlib.nullcontext() if port == "qemu" else board(port):
    if port == "qemu":
      from test.mockgpu.esp32s3.qemu import MOCKIface
      iface: RPCIface = MOCKIface()
    else: iface = connect(port, OUT / f"{engine}.bin")
    close, iface.device_fini = iface.device_fini, lambda: None  # who fails on the way closes it too, and that would hide the error
    try:
      try: iface.telemetry()
      except RuntimeError as e: raise RuntimeError(f"this firmware can not measure memory, build it again: bench.py build --only {engine}") from e
      yield iface
    finally: close()

class Measured(NamedTuple):
  us: list[int]            # of each run
  sram: int                # the most that was in use at once, with the stack
  psram: int
  outs: list[np.ndarray]   # of the last run, flat

def measure_espdl(iface:RPCIface, name:str, s:Setup, iters:int) -> Measured:
  m, data = Model(f:=model_file(name)), f.read_bytes()
  if u32(iface.call(CMD_FLASH_CRC, struct.pack("<I", len(data)))) != zlib.crc32(data):
    for o in range(0, len(data), CHUNK): iface.call(CMD_FLASH_WRITE, struct.pack("<I", o) + data[o:o+CHUNK])
  # it wants its intermediates in one piece, all of the budget even if it needs less. What the model itself takes of the internal memory comes before
  for sram_budget in range(PROFILES[s.profile].sram_budget, -1, -16384):
    iface.reset()
    iface.telemetry()
    try: iface.call(CMD_LOAD, struct.pack("<3I", len(data), sram_budget, weights_in(name) == "psram"))
    except RuntimeError as e:
      if not sram_budget or "the model does not fit" not in str(e): raise
    else: break
  us = []
  for _ in range(iters):
    for i, a in enumerate(make_inputs(m)):  # ESP-DL uses the memory of its inputs again
      raw = a.tobytes()
      for o in range(0, len(raw), CHUNK): iface.call(CMD_SET, struct.pack("<2I", i, o) + raw[o:o+CHUNK])
    us.append(u32(iface.call(CMD_RUN, struct.pack("<I", s.cores))))
  outs = [np.frombuffer(b"".join(iface.call(CMD_GET, struct.pack("<3I", i, o, min(CHUNK, x.nbytes - o))) for o in range(0, x.nbytes, CHUNK)),
                        NP_DTYPE[x.dt]) for i, x in enumerate(sorted(m.outputs, key=lambda x: x.name))]
  # ESP-DL also allocates while it runs. What is free without the model comes after it: the first one leaves something behind, like the list of layers
  stack, _, sram, psram = iface.telemetry()
  iface.reset()
  _, free_sram, free_psram, *_ = iface.ping()
  return Measured(us, free_sram - sram + stack, free_psram - psram, outs)

# reads a buffer: the inputs are sent once, but each run finds them in the cache like new ones, as far as they fit. ESP-DL gets them before each run
TOUCH = """__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int g) {
  (void)g;
  for (unsigned int o = 0; o < a[1]; o += 64) (void)*((volatile unsigned char *)a[0] + o);
}"""

def measure_tinygrad(iface:RPCIface, prg:TinyELF, inputs:list[np.ndarray], n_states:int, s:Setup, iters:int) -> Measured:
  """inputs: the last ones are the states. The outputs are those of the model, then the states, then the cycles of the kernels if they are counted"""
  # .data with the intermediates is in the internal memory, or nothing of the model. Code is in flash, as in a firmware of its own, so the
  # intermediates can have its place too
  with Context(DEV="ESP32S3:::flash=1" + ",sram_max=0" * (PROFILES[s.profile].sram_budget == 0)): dev = ESP32S3Device("ESP32S3", iface)
  iface.free(dev.sram.base)
  (_, free_sram, free_psram, *_), model = iface.ping(), ESP32S3Program(dev, prg, {})
  # the weights and intermediates are one large block, a heap that is almost full has no place for it after the others: first of all
  with contextlib.nullcontext() if s.qemu else timed("board_weights"): model._load()
  if dev.sram_max and (at:=dev.loaded[model][2][-1]) < 0x3F000000:
    raise RuntimeError(f"no {model.sizes['.data']} B of internal memory in one piece, .data went to PSRAM at 0x{at:x}")
  touch = dev.runtime(TinyELF(ESP32S3Compiler().compile_cached(TOUCH), "touch", Target("ESP32S3"), (
    ("data", AddrSpace.GLOBAL, dtypes.uint8, (1,)), ("size", AddrSpace.ALU, dtypes.uint32, ()))))
  bufs = [(iface.alloc(sz:=dt.itemsize * prod(shape), psram=True), sz) for _, _, dt, shape in prg.signature]
  for (at, _), x in zip(bufs, inputs): iface.write(at, np.ascontiguousarray(x).tobytes())
  n, end, us = len(inputs), len(bufs) - (prg.signature[-1][0] == "kernel_cycles"), list[int]()
  old, new = slice(n - n_states, n), slice(end - n_states, end)
  for i in range(iters):
    for at, sz in bufs[:n-n_states]: touch(at, sz, wait=True)
    if i == 0: iface.telemetry()  # empties the caches
    us.append(round(unwrap(model(*[at for at, _ in bufs], wait=True)) * 1e6))
    bufs[old], bufs[new] = bufs[new], bufs[old]
  stack, _, sram, psram = iface.telemetry()
  bufs[new] = bufs[old]
  return Measured(us, free_sram - sram + stack, free_psram - psram,
                  [np.frombuffer(iface.read(at, sz), _to_np_dtype(dt)) for (at, sz), (_, _, dt, _) in zip(bufs[n:], prg.signature[n:])])

def best(us) -> int: return int(min(us[1:] if len(us) > 1 else us))  # the first run fills the caches
def one_line(e:BaseException) -> str: return " ".join(f"{type(e).__name__}: {e}".split())[:160]

def saved_time(name:str, s:Setup) -> float|None:
  """The ms that were saved last. Only one setup has them: the board, one core, nothing in the internal memory"""
  if s != Setup(s.out): return None
  return {x["model"]: x["ms"] for x in map(json.loads, TIMES.read_text().splitlines())}.get(name)

def wrong_by(got:list[np.ndarray], ref:list[np.ndarray]) -> tuple[int, float]:
  """The largest difference, and the largest one as a part of the largest value of its tensor"""
  assert [g.size for g in got] == [r.size for r in ref], "other outputs than the reference"
  diff = [int(np.abs(g.astype(np.int64) - r.flatten().astype(np.int64)).max()) for g, r in zip(got, ref)]
  return max(diff), max(d / max(1, int(np.abs(r.astype(np.int64)).max())) for d, r in zip(diff, ref))

def reference(work:Workload, iters:int) -> list[np.ndarray]:
  """The outputs after so many runs, on the CPU of this computer"""
  fn, xs, n_states = work
  for _ in range(iters if n_states else 1):
    ret = fn(*map(Tensor, xs))
    outs = (ret,) if isinstance(ret, Tensor) else ret
    Tensor.realize(*outs)  # one by one, each would calculate again what they share
    ys = [y.numpy() for y in outs]
    xs = xs[:len(xs) - n_states] + ys[len(ys) - n_states:]
  return ys

class Built(NamedTuple):
  prg: TinyELF
  stats: dict[str, Any]
  inputs: list[np.ndarray]
  n_states: int
  ref: list[np.ndarray]  # what the outputs have to be
  timed: TinyELF|None    # the same with the cycles of each kernel

def build_target(name:str, s:Setup, iters:int, kernels:bool) -> Built:
  with on_cpu():
    work, prg, stats = compile_target(name, s, "model")
    return Built(prg, stats, *work[1:], reference(work, iters), compile_target(name, s, "timed", profile_kernels=True)[1] if kernels else None)

def print_kernels(name:str, kernels:list[dict[str, Any]], moved:list[dict[str, int]], cycles:np.ndarray, cores:int, cal:dict[str, Any]) -> None:
  print(f"\n{name}\n")
  table_head("kernel", "us", "%", "calls", "GMAC/s", "bound")
  us = cycles / cal["cpu_mhz"]
  for t, k, m in sorted(zip(us, kernels, moved), key=lambda x: -x[0]):
    bound, percent = roofline([k], [m], t, cores, cal)
    table_row(k["name"], f"{t:.1f}", f"{t/us.sum()*100:.1f}", k["calls"], f"{sum(k['macs'].values())/t/1e3:.2f}", f"{bound} {percent:.0f}%")

def run(names:list[str], s:Setup, engines:list[str], port:str, iters:int, jobs:int, kernels:bool, save:bool=False) -> int:
  # the commit that is measured, as it is before the first line is saved
  commit = subprocess.check_output(["git", "describe", "--always", "--dirty", "--abbrev=9", "--exclude=*"], cwd=HERE, text=True).strip() if save else ""
  p, built, tables, cal, bad = PROFILES[s.profile], dict[str, Built](), list[Callable[[], None]](), dict[str, Any](), 0
  for engine in engines:
    if not s.qemu and not (OUT / f"{engine}.bin").exists(): sys.exit(f"no firmware for {engine}: bench.py build --only {engine}")
  def clear(engine:str, name:str) -> None:  # not all of them at the start: what is not measured again stays
    s.folder(name).mkdir(parents=True, exist_ok=True)
    for old in ("npz", "txt"): (s.folder(name) / f"{engine}.{old}").unlink(missing_ok=True)
  def failed(engine:str, name:str, e:BaseException) -> int:
    (s.folder(name) / f"{engine}.txt").write_text(one_line(e))
    table_row(name, engine, f"FAILED: {one_line(e)}", *"------")
    return 1
  table_head("target", "engine", "status", "cold ms", "fastest / median ms", "/ saved", "SRAM / PSRAM KB", "wrong by", "bound")
  # all of them before the first run: others can use the board while this compiles
  if "tinygrad" in engines:
    for n in names: clear("tinygrad", n)  # check compares with the program that comes now
    for n, ret in in_pool(build_target, names, jobs, s, iters, kernels):
      if isinstance(ret, BaseException): bad += failed("tinygrad", n, ret)
      else: built[n] = ret
  for engine, n in [(e, n) for e in engines for n in (built if e == "tinygrad" else [x for x in names if x in MODELS])]:
    clear(engine, n)
    try:
      with open_board(port, engine) as iface:  # others can use the board between two models
        if engine == "espdl": m = measure_espdl(iface, n, s, iters)
        else:
          b = built[n]
          cal = cal or calibrate_board(iface)
          m = measure_tinygrad(iface, b.prg, b.inputs, b.n_states, s, iters)
          moved = traffic(b.stats["kernels"], weights_in(n), b.stats["signature"])
          if b.timed: tables.append(functools.partial(print_kernels, n, b.stats["kernels"], moved,
                                                      measure_tinygrad(iface, b.timed, b.inputs, b.n_states, s, 2).outs[-1], s.cores, cal))
    except (OSError, RuntimeError, MemoryError) as e:
      bad += failed(engine, n, e)
      continue
    if not s.qemu:
      log("board_model", sum(m.us) / 1e6)
      bench_log(f"esp32s3_{n}_{engine}", best(m.us) / 1e6)
    status, wrong, bound, ratio = p.over(sram=m.sram, psram=m.psram), "-", "-", "-"  # ESP-DL is compared in the report
    if engine == "tinygrad":
      most, part = wrong_by(m.outs, b.ref)
      wrong, (bound, percent) = str(most), roofline(b.stats["kernels"], moved, best(m.us), s.cores, cal)
      if part > TOLERANCE.get(n, 0): status = f"WRONG, by {part:.2%} of the largest value. {status}"
      bound += f" {percent:.0f}%"
      if (old:=saved_time(n, s)) is not None:
        ratio = f"{(x:=best(m.us)/1e3/old):.3f}x"
        if x > SLOWER and not save: status = f"SLOWER than the {old} ms in {TIMES.name}. {status}"
      if save and not status:
        line = {"date": time.strftime("%Y-%m-%d"), "commit": commit, "model": n, "ms": round(best(m.us)/1e3, 2), "bound": bound}
        with TIMES.open("a") as f: f.write(json.dumps(line) + "\n")
      bad += bool(status)
    np.savez(s.folder(n) / f"{engine}.npz", us=m.us, sram=m.sram, psram=m.psram,
             out=np.concatenate(m.outs[:len(m.outs) - b.n_states] if engine == "tinygrad" else m.outs))
    table_row(n, engine, status or "ok", f"{m.us[0]/1e3:.2f}", f"{best(m.us)/1e3:.2f} / {statistics.median(m.us[1:] or m.us)/1e3:.2f}",
              ratio, f"{kb(m.sram)} / {kb(m.psram)}", wrong, bound)
  for table in tables: table()
  return 1 if bad else 0

# *** report ***

def report(names:list[str], s:Setup) -> None:
  print(f"ESP-DL {VERSION}, {s.cores} core{'s' if s.cores > 1 else ''} and {s.profile} for both, ESP32-S3 N8R8 at 240 MHz\n")
  table_head("target", "published ms", "ESP-DL ms", "tinygrad ms", "/ saved", "tinygrad / ESP-DL", "SRAM KB, both", "PSRAM MB, both", "outputs")
  for n in names:
    res = [dict(np.load(f)) if (f:=s.folder(n) / f"{e}.npz").exists() else None for e in ("espdl", "tinygrad")]
    ms = [f"{best(r['us'])/1e3:.1f}" if r else f.read_text() if (f:=s.folder(n) / f"{e}.txt").exists() else "not run"
          for r, e in zip(res, ("espdl", "tinygrad"))]
    def both(key:str, unit:float) -> str: return " / ".join(f"{r[key]/unit:.2f}" if r and key in r else "-" for r in res)
    ratio, outputs = "-", "-"
    since = f"{best(b['us'])/1e3/old:.3f}x" if (b:=res[1]) and (old:=saved_time(n, s)) is not None else "-"
    if (a:=res[0]) and (b:=res[1]):
      ratio, diff = f"{best(b['us'])/best(a['us']):.2f}x", np.abs(a["out"].astype(int) - b["out"])
      outputs = f"{np.count_nonzero(diff)} of {diff.size} differ, by at most {diff.max()}" if diff.any() else "same"
    table_row(n, MODELS[n][1] if n in MODELS and s.cores == 1 else "-", *ms, since, ratio, both("sram", 1024), both("psram", 1e6), outputs)

def usage() -> None:
  hours:dict[str, dict[str, float]] = collections.defaultdict(lambda: collections.defaultdict(float))
  for x in map(json.loads, LOG.read_text().splitlines() if LOG.exists() else []):
    end, left = x["time"], x["value"]
    while left > 0:  # a long use counts for each hour that it was in
      part = min(left, end % 3600 or 3600)
      hours[time.strftime("%m-%d %H:00", time.localtime(end - part))][x["field"]] += part
      end, left = end - part, left - part
  print("| hour | board in use | flash | weights by USB | model runs | programs waited, min |\n|---|---|---|---|---|---|")
  for h, t in sorted(hours.items()):
    print(f"| {h} | {' | '.join(f'{t[k]/36:.0f}%' for k in ('board', 'board_flash', 'board_weights', 'board_model'))} | {t['board_wait']/60:.1f} |")

def main() -> int:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = p.add_subparsers(dest="cmd", required=True)
  cmds = {n: sub.add_parser(n) for n in ("check", "build", "run", "report", "calibrate", "usage")}
  for n in ("check", "run", "report"):
    cmds[n].add_argument("targets", nargs="*", metavar="TARGET")
    cmds[n].add_argument("--profile", choices=tuple(PROFILES), default="psram_only", help="how much memory a model may use")
    cmds[n].add_argument("--cores", type=int, choices=(1, 2), default=1, help="for both engines")
    cmds[n].add_argument("--out", type=pathlib.Path, default=OUT, help="where the results are")
  for n in ("check", "run"): cmds[n].add_argument("--jobs", type=int, default=3, help="exports at the same time")
  for n in ("build", "run"): cmds[n].add_argument("--only", choices=("espdl", "tinygrad"), help="one engine. The results of the other one stay")
  for n in ("run", "calibrate"): cmds[n].add_argument("--port", required=True)
  cmds["run"].add_argument("--iters", type=int, default=5, help="the first one is the cold one, the others are warm")
  cmds["run"].add_argument("--kernels", action="store_true", help="also the time of each kernel, for tinygrad")
  cmds["run"].add_argument("--save", action="store_true", help="the times of tinygrad are what the next runs are compared with, also if they are slower")
  args = p.parse_args()
  engines = [args.only] if getattr(args, "only", None) else ["espdl", "tinygrad"]
  if args.cmd == "build": build(engines)
  elif args.cmd == "usage": usage()
  elif args.cmd == "calibrate":
    if args.port != "qemu" and not (OUT / "tinygrad.bin").exists(): sys.exit("no firmware for tinygrad: bench.py build --only tinygrad")
    with open_board(args.port, "tinygrad") as iface: print(json.dumps(calibrate_board(iface), indent=2))
  else:
    if not (names:=[n for n in (*L1, *MODELS) if any(re.search(x, n) for x in args.targets)] if args.targets else list(MODELS)): sys.exit("no such target")
    s = Setup(args.out, args.cores, args.profile, getattr(args, "port", None) == "qemu")
    if args.cmd == "check": return check(names, s, args.jobs)
    if args.cmd == "report": report(names, s)
    if args.cmd == "run":
      if args.save and s != Setup(s.out): sys.exit("--save is only for the board, one core and psram_only")
      return run(names, s, ["tinygrad"] if s.qemu else engines, args.port, args.iters, args.jobs, args.kernels, args.save)
  return 0

if __name__ == "__main__": sys.exit(main())

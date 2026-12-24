#!/usr/bin/env python3
"""Whole models on an ESP32-S3 N8R8: the C that export_esp32s3.py writes against Espressif's ESP-DL, for the .espdl models that ESP-DL ships.

  bench.py check [MODEL..]             after a change of the compiler, no board needed: exports the models, says what is different to the last build
  bench.py build [MODEL..]             ESP-DL's firmware, tinygrad's, and a program for each model, flashes nothing
  bench.py run --port PORT [MODEL..]   FLASHES one firmware after the other and measures, this overwrites what is on the board
  bench.py report [MODEL..]            the table of what was measured
  bench.py usage                       how much the board was in use, by hour, and for what

MODEL is a regex over the names. Both sides get the same model, input, board settings and memory (no tensor in internal SRAM), and run the whole
model in one call that the chip times. build and run need the environment of ESP-IDF >= 5.4 (export.sh)."""
import argparse, collections, concurrent.futures, contextlib, json, multiprocessing, os, pathlib, pickle, re, shutil, struct, subprocess, sys, time
import zlib
from collections.abc import Callable, Iterator
from typing import Any
import numpy as np
from tinygrad import Context, Tensor
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import Target, cache_dir, fetch, prod
from tinygrad.renderer import TinyELF
from tinygrad.runtime import ops_esp32s3
from tinygrad.runtime.ops_esp32s3 import CMD_PING, ESP32S3Compiler, RPCIface, _open_serial, lock_name
from tinygrad.runtime.support.system import System
from extra.esp32s3.espdl_bench.espdl_to_tinygrad import INT8, NP_DTYPE, Graph, Model
from extra.esp32s3.export_esp32s3 import esp32s3_program, export_esp32s3_component

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "build"
LOG = pathlib.Path(cache_dir) / "esp32s3_board.jsonl"  # what the board did, for usage. One for all checkouts
PSRAM_MB = 8.34  # there are 8.39 MB, but the heap finds no place for a block that fits only just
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
def folder(name:str, cores:int) -> pathlib.Path: return OUT / f"{name}_{cores}core"
# as in ESP-DL's own components with less than 9 MB of PSRAM: the YOLO11n read their weights from flash, the others copy them to PSRAM first
def weights_in(name:str) -> str: return "flash" if name.startswith("coco_") else "psram"

def make_inputs(m:Model) -> list[np.ndarray]:
  rng = np.random.default_rng(0)
  return [rng.integers(-128, 128, x.dims, np.int8) if x.dt == INT8 else rng.integers(-2000, 2000, x.dims, np.int16)
          for x in sorted(m.inputs, key=lambda x: x.name)]

def whole_model(name:str) -> tuple[Callable[..., tuple[Tensor, ...]], list[np.ndarray], int]:
  """The model as a function, its inputs, and how many of these are states: what a streaming model keeps for its next run goes in and out"""
  graph = Graph(m:=Model(model_file(name)))
  ins, outs = sorted(x.name for x in m.inputs), sorted(x.name for x in m.outputs)
  states = [np.zeros(x.dims, NP_DTYPE[x.dt]) for x in graph.states.values()]
  def forward(*xs:Tensor) -> tuple[Tensor, ...]:
    ret = graph(dict(zip([*ins, *graph.states], xs)))
    return tuple(ret[k] for k in [*outs, *graph.states])
  return forward, make_inputs(m) + states, len(states)

# *** build ***

def export(name:str, cores:int, sub:str) -> None:
  (forward, inputs, _), dst = whole_model(name), folder(name, cores) / sub
  with Context(DEV="CPU", BEAM=0):  # there is no chip here on which BEAM could time anything
    stats = export_esp32s3_component(forward, *map(Tensor, inputs), out_dir=dst, sram_budget=0, cores=cores)
  if sub == "check": return
  prg = esp32s3_program((dst / "model.h").read_text(), (dst / "model.c").read_text(), stats["signature"], weights=weights_in(name))
  (folder(name, cores) / "program.pkl").write_bytes(pickle.dumps(prg))

def exports(names:list[str], cores:int, sub:str, jobs:int) -> Iterator[tuple[str, BaseException|None]]:
  """Exports the models at the same time, gives each one when it is ready, with its error"""
  with concurrent.futures.ProcessPoolExecutor(jobs, multiprocessing.get_context("spawn")) as pool:
    fs = {pool.submit(export, n, cores, sub): n for n in names}
    for f in concurrent.futures.as_completed(fs): yield fs[f], f.exception()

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
    errors = [x for x in (r.stdout + r.stderr).splitlines() if re.search("error|overflow|too small", x, re.I)]
    raise RuntimeError(f"{errors[0] if errors else 'idf.py failed'} ({build}/failed.txt)")
  shutil.copyfile(build / "merged-binary.bin", dst)

def build(names:list[str], cores:int, engines:list[str], jobs:int) -> None:
  if "espdl" in engines:
    idf("firmware_espdl", OUT / "firmware_espdl", OUT / "espdl.bin")
    print("ESP-DL's firmware: ok", flush=True)
  if "tinygrad" not in engines: return
  idf("../rpc_firmware", OUT / "rpc_firmware", OUT / "tinygrad.bin", "../rpc_firmware/sdkconfig.defaults", "sdkconfig.board", "sdkconfig.tinygrad")
  print("tinygrad's firmware: ok", flush=True)
  for n in names:  # what was measured with ESP-DL stays
    shutil.rmtree(folder(n, cores) / "model", ignore_errors=True)
    for old in ("program.pkl", "tinygrad.npz", "tinygrad.txt"): (folder(n, cores) / old).unlink(missing_ok=True)
  for name, error in exports(names, cores, "model", jobs):
    if error is not None: failed(name, cores, "tinygrad", error)
    else: print(f"{name}: ok", flush=True)

def failed(name:str, cores:int, engine:str, e:BaseException) -> None:
  msg = f"{type(e).__name__}: {e}".splitlines()[0]
  folder(name, cores).mkdir(parents=True, exist_ok=True)
  (folder(name, cores) / f"{engine}.txt").write_text(msg)
  print(f"{name}: {engine} FAILED: {msg}", flush=True)

# *** check ***

def vector_kernels(c:str) -> tuple[int, int]:
  """How many kernels with a sum (tinygrad calls them r_..) use the vector multiply-add, in their own code or in a function that they call, and all"""
  fxns = {m[1]: x for x in re.split(r"^(?=static )", c, flags=re.M) if (m:=re.search(r"\b(\w+)\([^()]*\) *\{", x))}
  mac = r"ee\.vs?mulas"  # vector by vector, vector by one value
  asm = re.compile("|".join([mac, *(rf"\b{n}\(" for n, x in fxns.items() if not n.startswith("r_") and re.search(mac, x))]))
  kernels = [x for n, x in fxns.items() if n.startswith("r_")]
  return sum(asm.search(x) is not None for x in kernels), len(kernels)

def psram(name:str, h:str) -> float:
  """MB that the model needs: the intermediates, inputs, states and outputs, and the weights if they are copied there"""
  size = {k: int(v) for k, v in re.findall(r"#define MODEL_(\w+)_BYTES (\d+)", h)}
  return sum(v for k, v in size.items() if k != "SRAM_ARENA" and (k != "FLASH_WEIGHT" or weights_in(name) == "psram")) / 1e6

def check(names:list[str], cores:int, jobs:int) -> None:
  errors = dict(exports(names, cores, "check", jobs))
  print("| model | C | vector kernels | PSRAM MB | last measured ms |\n|---|---|---|---|---|")
  changed = []
  for n in names:
    ms = f"{best(np.load(f)['us'])/1e3:.1f}" if (f:=folder(n, cores) / "tinygrad.npz").exists() else "-"
    if (e:=errors[n]) is not None:
      print(f"| {n} | FAILED: {type(e).__name__}: {str(e)[:120]} | - | - | {ms} |")
      continue
    was, now = [[(folder(n, cores) / f"{sub}/model.{x}").read_text() if (folder(n, cores) / sub).exists() else "" for x in "ch"]
                for sub in ("model", "check")]
    (v, k), mb = vector_kernels(now[0]), psram(n, now[1])
    vec, mem = f"{v} of {k}", f"{mb:.2f}" + (", does not fit" if (big:=mb > PSRAM_MB) else "")
    if was != now:
      if was[0]: vec, mem = "{} of {} -> ".format(*vector_kernels(was[0])) + vec, f"{psram(n, was[1]):.2f} -> {mem}"
      if not big: changed.append(n)
    print(f"| {n} | {'same' if was == now else 'changed' if was[0] else 'new'} | {vec} | {mem} | {ms} |")
  print("\nto measure: " + (f"build --only tinygrad {' '.join(changed)}" if changed else "nothing"))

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
    end, said = time.time() + limit, False
    while True:
      try: fd = System.flock_acquire(lock_name(port))
      except RuntimeError as e:
        if time.time() > end: raise
        if not said: print(f"waiting for the board. {e}", file=sys.stderr, flush=True)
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

def measure_espdl(rpc:RPCIface, name:str, m:Model, cores:int, iters:int, sram:int=0) -> tuple[list[int], int, list[bytes]]:
  data = model_file(name).read_bytes()
  try:
    if u32(rpc.call(CMD_FLASH_CRC, struct.pack("<I", len(data)))) != zlib.crc32(data):
      for o in range(0, len(data), CHUNK): rpc.call(CMD_FLASH_WRITE, struct.pack("<I", o) + data[o:o+CHUNK])
    psram, us = u32(rpc.call(CMD_LOAD, struct.pack("<3I", len(data), sram, weights_in(name) == "psram"))), []
    for _ in range(iters):
      for i, a in enumerate(make_inputs(m)):  # ESP-DL uses the memory of its inputs again
        raw = a.tobytes()
        for o in range(0, len(raw), CHUNK): rpc.call(CMD_SET, struct.pack("<2I", i, o) + raw[o:o+CHUNK])
      us.append(u32(rpc.call(CMD_RUN, struct.pack("<I", cores))))
    return us, psram, [b"".join(rpc.call(CMD_GET, struct.pack("<3I", i, o, min(CHUNK, x.nbytes - o))) for o in range(0, x.nbytes, CHUNK))
                       for i, x in enumerate(sorted(m.outputs, key=lambda x: x.name))]
  finally: rpc.device_fini()

# reads a buffer: the inputs are sent once, but each run finds them in the cache like new ones, as far as they fit. ESP-DL gets them before each run
TOUCH = """__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int g) {
  (void)g;
  for (unsigned int o = 0; o < a[1]; o += 64) (void)*((volatile unsigned char *)a[0] + o);
}"""

def run_program(model:ops_esp32s3.ESP32S3Program, signature:tuple, inputs:list[np.ndarray], n_states:int, iters:int,
                start:Callable[[], Any]=lambda: None) -> tuple[list[int], list[tuple[int, int]]]:
  """The microseconds of each run, and where the outputs of the last one are, with their size: then the states, and the cycles of the kernels.
  model: it is loaded. Its weights and intermediates are one large block: a heap that is almost full has no place for it after the others.
  inputs: the last ones are the states. start: before the first run"""
  iface, touch = model.dev.iface, model.dev.runtime(TinyELF(ESP32S3Compiler().compile_cached(TOUCH), "touch", Target("ESP32S3"), (
    ("data", AddrSpace.GLOBAL, dtypes.uint8, (1,)), ("size", AddrSpace.ALU, dtypes.uint32, ()))))
  bufs = [(iface.alloc(sz:=dt.itemsize * prod(shape), psram=True), sz) for _, _, dt, shape in signature]
  for (buf, _), x in zip(bufs, inputs): iface.write(buf, np.ascontiguousarray(x).tobytes())
  n, end, us = len(inputs), len(bufs) - (signature[-1][0] == "kernel_cycles"), list[int]()
  old, new = slice(n - n_states, n), slice(end - n_states, end)
  for i in range(iters):
    for x in bufs[:n-n_states]: touch(*x, wait=True)
    if i == 0: start()
    us.append(round(model(*[buf for buf, _ in bufs], wait=True) * 1e6))
    bufs[old], bufs[new] = bufs[new], bufs[old]
  return us, [*bufs[n:new.start], *bufs[old], *bufs[end:]]

def measure_tinygrad(rpc:RPCIface, name:str, m:Model, cores:int, iters:int) -> tuple[list[int], int, list[bytes]]:
  # the port that is open already, and locked since before the flash. As in a firmware of its own: the code of a model runs from flash, and no tensor
  # is in internal SRAM
  with Context(DEV="ESP32S3:::flash=1,sram_max=0"): dev = ops_esp32s3.ESP32S3Device("ESP32S3", rpc)
  try:
    states = [np.zeros(x.dims, NP_DTYPE[x.dt]) for x in Graph(m).states.values()]
    model = dev.runtime(prg:=pickle.loads((folder(name, cores) / "program.pkl").read_bytes()))
    with timed("board_weights"): model._load()
    us, outs = run_program(model, prg.signature, make_inputs(m) + states, len(states), iters)
    return us, (8 << 20) - rpc.ping()[2], [rpc.read(*x) for x in outs[:len(m.outputs)]]
  finally: dev.finalize()  # closes the port

def best(us) -> int: return int(min(us[1:] if len(us) > 1 else us))  # the first run fills the caches

def run_model(name:str, cores:int, engine:str, port:str, iters:int) -> None:
  for old in ("npz", "txt"): (folder(name, cores) / f"{engine}.{old}").unlink(missing_ok=True)
  m = Model(model_file(name))
  try: us, psram, outs = (measure_espdl if engine == "espdl" else measure_tinygrad)(connect(port, OUT / f"{engine}.bin"), name, m, cores, iters)
  except (OSError, RuntimeError, MemoryError) as e: return failed(name, cores, engine, e)
  log("board_model", sum(us) / 1e6)
  folder(name, cores).mkdir(parents=True, exist_ok=True)
  np.savez(folder(name, cores) / f"{engine}.npz", us=us, psram=psram,
           out=np.concatenate([np.frombuffer(o, NP_DTYPE[x.dt]) for o, x in zip(outs, sorted(m.outputs, key=lambda x: x.name))]))
  print(f"{name}: {engine} {best(us)/1e3:.1f} ms", flush=True)

def run(names:list[str], cores:int, engines:list[str], port:str, iters:int) -> None:
  for engine in engines:
    for n in names:
      if engine == "tinygrad" and not (folder(n, cores) / "program.pkl").exists(): continue  # report says why
      with board(port): run_model(n, cores, engine, port, iters)  # others can use the board between two models

# *** report ***

def report(names:list[str], cores:int) -> None:
  print(f"ESP-DL {VERSION}, {cores} core{'s' if cores > 1 else ''} for both, ESP32-S3 N8R8 at 240 MHz\n\n"
        "| model | published ms | ESP-DL ms | tinygrad ms | tinygrad / ESP-DL | PSRAM MB, both | outputs |\n|---|---|---|---|---|---|---|")
  for n in names:
    res = {e: np.load(f) for e in ("espdl", "tinygrad") if (f:=folder(n, cores) / f"{e}.npz").exists()}
    why = {e: f.read_text().replace("|", "/")[:120] if (f:=folder(n, cores) / f"{e}.txt").exists() else "not run" for e in ("espdl", "tinygrad")}
    ms = {e: best(r["us"]) / 1e3 for e, r in res.items()}
    row = [n, f"{MODELS[n][1]}" if cores == 1 else "-", *(f"{ms[e]:.1f}" if e in ms else why[e] for e in ("espdl", "tinygrad"))]
    if len(res) == 2:
      diff = np.abs(res["espdl"]["out"].astype(int) - res["tinygrad"]["out"])
      row += [f"{ms['tinygrad']/ms['espdl']:.2f}x", f"{res['espdl']['psram']/1e6:.2f} / {res['tinygrad']['psram']/1e6:.2f}",
              f"{np.count_nonzero(diff)} of {diff.size} differ, by at most {diff.max()}" if diff.any() else "same"]
    else: row += ["-"]*3
    print(f"| {' | '.join(row)} |")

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

if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("what", choices=("check", "build", "run", "report", "usage"))
  p.add_argument("models", nargs="*", metavar="MODEL")
  p.add_argument("--cores", type=int, choices=(1, 2), default=1, help="for both sides, each has its own firmwares and results")
  p.add_argument("--only", choices=("espdl", "tinygrad"), help="build and run: one side. The results of the other side stay")
  p.add_argument("--port", help="run: the board, /dev/cu.usbmodemXXXX")
  p.add_argument("--iters", type=int, default=5, help="run: the time is the fastest after the first")
  p.add_argument("--jobs", type=int, default=3, help="check and build: exports at the same time")
  args = p.parse_args()
  if not (names:=[n for n in MODELS if not args.models or any(re.search(x, n) for x in args.models)]): sys.exit("no such model")
  if args.what in ("build", "run") and "IDF_PATH" not in os.environ: sys.exit("set up ESP-IDF first (its export.sh)")
  engines = [args.only] if args.only else ["espdl", "tinygrad"]
  if args.what == "check": check(names, args.cores, args.jobs)
  elif args.what == "build": build(names, args.cores, engines, args.jobs)
  elif args.what == "report": report(names, args.cores)
  elif args.what == "usage": usage()
  elif not args.port: sys.exit("run needs --port")
  else: run(names, args.cores, engines, args.port, args.iters)

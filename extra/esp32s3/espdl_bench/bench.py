#!/usr/bin/env python3
"""Whole models on an ESP32-S3 N8R8: the C that export_esp32s3.py writes against Espressif's ESP-DL, for the .espdl models that ESP-DL ships.

  bench.py check [MODEL..]             after a change of the compiler, no board needed: exports the models, says what is different to the last build
  bench.py build [MODEL..]             ESP-DL's firmware and one firmware for each model, flashes nothing
  bench.py run --port PORT [MODEL..]   FLASHES them one after another and measures, this overwrites what is on the board
  bench.py report [MODEL..]            the table of what was measured
  bench.py usage                       how much the board was in use, by hour, and for what

MODEL is a regex over the names. Both sides get the same model, input, board settings and memory (no tensor in internal SRAM), and run the whole
model in one call that the chip times. build and run need the environment of ESP-IDF >= 5.4 (export.sh)."""
import argparse, collections, concurrent.futures, contextlib, json, multiprocessing, os, pathlib, re, shutil, struct, subprocess, sys, time, zlib
from collections.abc import Iterator
import numpy as np
from tinygrad import Context, Tensor
from tinygrad.helpers import cache_dir, fetch
from tinygrad.runtime.ops_esp32s3 import ESP32S3RPCClient, _open_serial, lock_name
from tinygrad.runtime.support.system import System
from extra.bench_log import WallTimeEvent, bench_log
from extra.esp32s3.espdl_bench.espdl_to_tinygrad import INT8, NP_DTYPE, Graph, Model
from extra.esp32s3.export_esp32s3 import export_esp32s3_component

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "build"
os.environ.setdefault("BENCHMARK_LOG_FILE", f"{cache_dir}/esp32s3_board.jsonl")  # one for all checkouts, usage reads it
PSRAM_MB = 8.34  # there are 8.39 MB, the firmware itself takes 0.04
CMD_LOAD, CMD_RUN, CMD_SET, CMD_GET, CMD_FLASH_CRC, CMD_FLASH_WRITE = range(0x50, 0x56)
CMD_WEIGHTS = 0x54  # tinygrad's firmware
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

# *** build ***

def export(name:str, cores:int, sub:str) -> None:
  os.environ["ESP32S3_CORES"] = str(cores)
  m, dst = Model(model_file(name)), folder(name, cores) / sub
  graph, ins, outs = Graph(m), sorted(x.name for x in m.inputs), sorted(x.name for x in m.outputs)
  states = [np.zeros(x.dims, NP_DTYPE[x.dt]) for x in graph.states.values()]
  def forward(*xs:Tensor) -> tuple[Tensor, ...]:
    ret = graph(dict(zip([*ins, *graph.states], xs)))
    return tuple(ret[k] for k in [*outs, *graph.states])
  with Context(DEV="CPU", BEAM=0):  # there is no chip here on which BEAM could time anything
    export_esp32s3_component(forward, *map(Tensor, make_inputs(m) + states), out_dir=dst, sram_budget=0)
  sizes = [f"MODEL_{kind}{i}_BYTES" for kind, k in (("INPUT", len(ins)), ("OUTPUT", len(outs))) for i in range(k + len(states))]
  (dst / "model_tensors.h").write_text(
    f'#include "model.h"\n#define N_INPUTS {len(ins)}\n#define N_STATES {len(states)}\n#define N_OUTPUTS {len(outs)}\n'
    f'#define TENSOR_BYTES {{{", ".join(sizes)}}}\n'
    f"#define FORWARD(t) model_forward({', '.join(f't[{i}]' for i in range(len(sizes)))})\n")

def exports(names:list[str], cores:int, sub:str, jobs:int) -> Iterator[tuple[str, BaseException|None]]:
  """Exports the models at the same time, gives each one when it is ready, with its error"""
  with concurrent.futures.ProcessPoolExecutor(jobs, multiprocessing.get_context("spawn")) as pool:
    fs = {pool.submit(export, n, cores, sub): n for n in names}
    for f in concurrent.futures.as_completed(fs): yield fs[f], f.exception()

def idf_python(*args, **env:str) -> subprocess.CompletedProcess:  # ESP-IDF has a Python environment of its own
  python = pathlib.Path(os.environ["IDF_PYTHON_ENV_PATH"]) / "bin/python" if "IDF_PYTHON_ENV_PATH" in os.environ else "python3"
  return subprocess.run([python, *args], env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | env, capture_output=True, text=True)

def idf(project:str, build:pathlib.Path, dst:pathlib.Path, **env:str) -> None:
  """Builds a project and writes its whole flash image to dst"""
  # ESP-IDF reads the defaults only if there is no sdkconfig: one from before a change of them would stay
  if (config:=build / "sdkconfig").exists() and \
     any(f.stat().st_mtime > config.stat().st_mtime for f in (*(HERE / project).glob("sdkconfig.*"), *HERE.glob("sdkconfig.*"))): config.unlink()
  r = idf_python(f"{os.environ['IDF_PATH']}/tools/idf.py", "-C", HERE / project, "-B", build, f"-DSDKCONFIG={build}/sdkconfig",
                 "build", "merge-bin", **env)
  if r.returncode:
    (build / "failed.txt").write_text(r.stdout + r.stderr)
    errors = [x for x in (r.stdout + r.stderr).splitlines() if re.search("error|overflow|too small", x, re.I)]
    raise RuntimeError(f"{errors[0] if errors else 'idf.py failed'} ({build}/failed.txt)")
  shutil.copyfile(build / "merged-binary.bin", dst)

def build_export(name:str, cores:int) -> None:
  # one build directory for all models, so that ESP-IDF itself is compiled once
  build, component = OUT / f"firmware_tinygrad_{weights_in(name)}", OUT / f"firmware_tinygrad_{weights_in(name)}_component/model"
  component.mkdir(parents=True, exist_ok=True)
  # copyfile gives them a new time: with the older one of the export, ninja would keep the previous model
  for f in (folder(name, cores) / "model").iterdir(): shutil.copyfile(f, component / f.name)
  idf("firmware_tinygrad", build, folder(name, cores) / "flash.bin", MODEL_DIR=str(component), WEIGHTS=weights_in(name))
  # the weights that are not in the image, as they are in memory: nothing else puts data in this section. It is empty if they are in flash
  subprocess.run(["xtensa-esp32s3-elf-objcopy", "-O", "binary", "-j", ".ext_ram_noinit", build / "esp-idf/model/CMakeFiles/__idf_model.dir/model.c.obj",
                  folder(name, cores) / "weights.bin"], check=True)

def build(names:list[str], cores:int, engines:list[str], jobs:int) -> None:
  if "espdl" in engines:
    idf("firmware_espdl", OUT / "firmware_espdl", OUT / "espdl.bin")
    print("ESP-DL's firmware: ok", flush=True)
  if "tinygrad" not in engines: return
  for n in names:  # what was measured with ESP-DL stays
    shutil.rmtree(folder(n, cores) / "model", ignore_errors=True)
    for old in ("flash.bin", "weights.bin", "tinygrad.npz", "tinygrad.txt"): (folder(n, cores) / old).unlink(missing_ok=True)
  for name, error in exports(names, cores, "model", jobs):
    try:
      if error is not None: raise error
      build_export(name, cores)
      print(f"{name}: ok", flush=True)
    except Exception as e: failed(name, cores, "tinygrad", e)

def failed(name:str, cores:int, engine:str, e:Exception) -> None:
  msg = f"{type(e).__name__}: {e}".splitlines()[0]
  folder(name, cores).mkdir(parents=True, exist_ok=True)
  (folder(name, cores) / f"{engine}.txt").write_text(msg)
  print(f"{name}: {engine} FAILED: {msg}", flush=True)

# *** check ***

def vector_kernels(c:str) -> tuple[int, int]:
  """How many kernels with a sum (tinygrad calls them r_..) use the vector multiply-add, in their own code or in a function that they call, and all"""
  fxns = {m[1]: x for x in re.split(r"^(?=static )", c, flags=re.M) if (m:=re.search(r"\b(\w+)\([^()]*\) *\{", x))}
  asm = re.compile("|".join([r"ee\.vmulas", *(rf"\b{n}\(" for n, x in fxns.items() if not n.startswith("r_") and "ee.vmulas" in x)]))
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

@contextlib.contextmanager
def board(port:str, limit:float=1800) -> Iterator[None]:
  """The board, from the flash to the last answer: nothing would notice that somebody else has flashed it in between. This waits for its turn. A
  program that opens the port itself (DEV=SERIAL+ESP32S3) does not wait, it fails, also inside of this"""
  with WallTimeEvent("board_wait"):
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
    with WallTimeEvent("board"): yield
  finally:
    os.close(fd)
    time.sleep(0.3)  # who waits looks every 0.1 s: without this, a run of many models would never let anybody in

def flash(port:str, image:pathlib.Path) -> None:
  with WallTimeEvent("board_flash"):
    r = idf_python("-m", "esptool", "--chip", "esp32s3", "-p", port, "-b", "921600", "write_flash", "0", image)
  if r.returncode: raise RuntimeError(f"esptool: {(r.stdout + r.stderr).strip().splitlines()[-1]}")

def connect(port:str) -> ESP32S3RPCClient:
  end = time.time() + 30
  while time.time() < end:  # the port is gone while the chip starts
    time.sleep(1)
    try: read, write, close = _open_serial(port, 921600, 1.0)
    except OSError: continue
    def brief_read(n:int) -> bytes:  # a chip that restarts again and again never stops printing
      if time.time() > end: raise TimeoutError
      return read(n)
    def patient_read(n:int) -> bytes:  # a large model runs for longer than the timeout
      for _ in range(600):
        if (b:=read(n)): return b
      return b""
    try:
      ESP32S3RPCClient(brief_read, write).ping()
      return ESP32S3RPCClient(patient_read, write, close)
    except (OSError, RuntimeError): close()
  raise RuntimeError("the firmware does not answer")

def u32(b:bytes) -> int: return struct.unpack("<I", b)[0]

def measure(rpc:ESP32S3RPCClient, name:str, cores:int, engine:str, iters:int) -> None:
  file = model_file(name)
  m, load = Model(file), b""
  if engine == "espdl":
    data = file.read_bytes()
    if u32(rpc.call(CMD_FLASH_CRC, struct.pack("<I", len(data)))) != zlib.crc32(data):
      for o in range(0, len(data), CHUNK): rpc.call(CMD_FLASH_WRITE, struct.pack("<I", o) + data[o:o+CHUNK])
    load = struct.pack("<3I", len(data), 0, weights_in(name) == "psram")
  else:
    data = (folder(name, cores) / "weights.bin").read_bytes()
    data += bytes(-len(data) % 4)  # like the linker
    with WallTimeEvent("board_weights"):
      for o in range(0, len(data), CHUNK): rpc.call(CMD_WEIGHTS, struct.pack("<I", o) + data[o:o+CHUNK])
    load = struct.pack("<2I", len(data), zlib.crc32(data))
  psram, us = u32(rpc.call(CMD_LOAD, load)), []
  for _ in range(iters):
    for i, a in enumerate(make_inputs(m) if engine == "espdl" or not us else []):  # only ESP-DL uses the memory of its inputs again
      raw = a.tobytes()
      for o in range(0, len(raw), CHUNK): rpc.call(CMD_SET, struct.pack("<2I", i, o) + raw[o:o+CHUNK])
    us.append(u32(rpc.call(CMD_RUN, struct.pack("<I", cores))))
  bench_log("board_model", sum(us) / 1e6)
  outs = [np.frombuffer(b"".join(rpc.call(CMD_GET, struct.pack("<3I", i, o, min(CHUNK, x.nbytes - o))) for o in range(0, x.nbytes, CHUNK)),
                        NP_DTYPE[x.dt]) for i, x in enumerate(sorted(m.outputs, key=lambda x: x.name))]
  folder(name, cores).mkdir(parents=True, exist_ok=True)
  np.savez(folder(name, cores) / f"{engine}.npz", us=us, psram=psram, out=np.concatenate(outs))
  print(f"{name}: {engine} {best(us)/1e3:.1f} ms", flush=True)

def best(us) -> int: return int(min(us[1:] if len(us) > 1 else us))  # the first run fills the caches

def run_model(name:str, cores:int, engine:str, port:str, iters:int, image:pathlib.Path|None=None) -> None:
  for old in ("npz", "txt"): (folder(name, cores) / f"{engine}.{old}").unlink(missing_ok=True)
  rpc = None
  try:
    if image is not None: flash(port, image)
    measure(rpc:=connect(port), name, cores, engine, iters)
  except (OSError, RuntimeError) as e: failed(name, cores, engine, e)
  finally:
    if rpc is not None: rpc.close()

def run(names:list[str], cores:int, engines:list[str], port:str, iters:int) -> None:
  if "espdl" in engines:
    with board(port):  # one firmware for all models
      flash(port, OUT / "espdl.bin")
      for n in names: run_model(n, cores, "espdl", port, iters)
  if "tinygrad" in engines:
    for n in names:
      if not (image:=folder(n, cores) / "flash.bin").exists(): continue  # report says why
      with board(port): run_model(n, cores, "tinygrad", port, iters, image)  # others can use the board between two models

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
  log = pathlib.Path(os.environ["BENCHMARK_LOG_FILE"])
  for x in map(json.loads, log.read_text().splitlines() if log.exists() else []):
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

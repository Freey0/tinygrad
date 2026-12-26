#!/usr/bin/env python3
"""MLPerf Tiny (https://github.com/mlcommons/tiny) on the ESP32-S3: its reference models in int8, as firmwares that its official runner can test.

  mlperf_tiny.py accuracy [MODEL..]          no board: the accuracy on this computer, of the reference and of the int8 model
  mlperf_tiny.py build [MODEL..]             a firmware for each model. Flashes nothing
  mlperf_tiny.py run --port PORT [MODEL..]   builds them, FLASHES one after the other, this overwrites what is on the board, and starts the official
                                             runner

MODEL is kws, vww, ic, ic2, ad or sww, without one: all. PORT is /dev/cu.usbmodemXXXX, or qemu to try it without a board: the times mean nothing
there. sww is the streaming wakeword, there is only its accuracy: how many of 50 words it misses + its false alarms in 20 minutes, at most 8 of each.
Its official test plays the sound to the chip through another board and measures the energy.
build and run need the environment of ESP-IDF, as espdl_bench does: see its README (tested with 5.5). The runner needs libusb, and uv for its Python
packages: without uv they have to be there (pyserial, pyusb, pyyaml, scikit-learn, matplotlib).

run writes its results to build/*/results, * is the version of the official files: a log.txt, results.txt and results.json for each test.
submission.py makes a submission from them. The runner sends 31 bytes at a time: on a board all files of ad take more than half an hour, those of vww
10 minutes, and in QEMU both take hours. --files 2 is enough to try it, and sessions/*/log.txt shows how far it is. As long as a result was not in an
official round, say "Result not verified by MLCommons Association" wherever you show it.

models.py says how the models are quantized, data.py where the test sets come from."""
from __future__ import annotations
import argparse, contextlib, json, math, os, pathlib, re, shutil, signal, subprocess, sys, tempfile, time
from collections.abc import Callable, Iterator
from typing import NamedTuple
import numpy as np
from tinygrad import Context, Tensor
from tinygrad.helpers import unwrap
from extra.esp32s3.espdl_bench.bench import board, flash, idf, in_pool, kb, table_head, table_row
from extra.esp32s3.export_esp32s3 import export_esp32s3_component
from extra.esp32s3.mlperf_tiny.data import OUT, calibration_set, detections, labels, official, recording, test_set, windows
from extra.esp32s3.mlperf_tiny.models import Int8Model, Model, load, load_sww, quantize, run_float

HERE = pathlib.Path(__file__).resolve().parent

class Benchmark(NamedTuple):
  id:str        # as the runner calls it
  data:str      # its test set
  model:str     # the official file
  raw:type      # of a value in the test files
  zero:int      # the reference model reads (raw - zero) * unit
  unit:float
  step:float    # the int8 model reads (raw - zero) / step
  target:str    # what the closed division wants: top-1, for ad the AUC, for sww the most missed words and false alarms

BENCHMARKS = {
  "kws": Benchmark("kws01", "kws01", "keyword_spotting/trained_models/kws_ref_model", np.int8, 83, 0.5847029089927673, 2, "0.90"),
  "vww": Benchmark("vww01", "vww01", "visual_wake_words/trained_models/vww_96_float", np.uint8, 0, 1/255, 2, "0.80"),
  "ic": Benchmark("ic01", "ic01", "image_classification/trained_models/pretrainedResnet", np.uint8, 0, 1, 2, "0.85"),
  "ic2": Benchmark("ic02", "ic01", "image_classification/trained_models/pretrainedResnet_large_float", np.uint8, 0, 1, 2, "0.91"),
  "ad": Benchmark("ad01", "ad01", "anomaly_detection/trained_models/ad01_fp32", np.float32, 0, 1, 0.61, "0.85"),  # its samples go up to 127 * 0.61 dB
  "sww": Benchmark("sww01", "sww01", "streaming_wakeword/trained_models/str_ww_ref_model", np.float32, 0, 1, 1/127, "8 + 8")}
C_TYPE:dict[type, str] = {np.int8: "int8_t", np.uint8: "uint8_t", np.float32: "float"}
SRAM = 280 << 10  # for a model in the internal memory. The linker has 334 KB, the rest is what ESP-IDF needs
API = ("internally_implemented.cpp", "internally_implemented.h", "submitter_implemented.h")  # the official part of the firmware
SDKCONFIG = [HERE.parent / "rpc_firmware/sdkconfig.defaults", HERE.parent / "espdl_bench/sdkconfig.board", HERE / "firmware/sdkconfig.defaults"]

def reference(name:str) -> Model:
  if name == "sww": return load_sww(official(f"training/{BENCHMARKS[name].model}.h5"))
  tflite = official(f"training/{BENCHMARKS[name].model}.tflite")
  if name != "kws": return load(tflite)
  for f in ("index", "data-00000-of-00001"): official(f"training/{BENCHMARKS[name].model}/variables/variables.{f}")
  # the rules: the reference is the float weights, an int8 file is "purely informational". The float weights of kws are only in the folder beside the
  # file, and the int8 weights in the file are from another training: it only gives the graph
  return load(tflite, tflite.with_suffix(""))

def to_int8(b:Benchmark, raw:np.ndarray) -> np.ndarray:  # the firmware does the same
  return np.clip(np.floor((raw.astype(np.float32) - b.zero) / b.step + 0.5), -128, 127).astype(np.int8)

def int8_model(name:str) -> Model:
  b, m, samples = BENCHMARKS[name], reference(name), calibration_set(BENCHMARKS[name].data)
  return quantize(m, b.step * b.unit, None if samples is None else to_int8(b, samples).reshape(-1, *m.shape[1:]))

def accuracy(name:str) -> tuple[str, str]:
  """of the reference, and of the int8 model"""
  b, m = BENCHMARKS[name], reference(name)
  if name == "sww": x, words = recording()
  else:
    folder, y = test_set(b.data), np.array([int(row[2]) for row in labels(b.data)])
    x = np.stack([np.fromfile(folder / row[0], b.raw) for row in labels(b.data)])
    if name == "ad": x = np.stack([windows(sound) for sound in x])
  def score(run:Callable[[np.ndarray], np.ndarray]) -> str:
    out = np.concatenate([run(part) for part in np.array_split(x.reshape(-1, *m.shape[1:]), 8)])  # of the same size, so it compiles once
    if name == "sww": return "{} + {}".format(*detections(out[:, 0], words))
    if name != "ad": return f"{(out.argmax(1) == y).mean():.3f}"
    far = np.square(out.reshape(x.shape) - x).mean((1, 2))
    return f"{(far[y == 1][:, None] > far[y == 0]).mean():.3f}"  # the AUC: how often a broken car is farther off than a good one
  with Context(DEV="CPU", BEAM=0):
    net, scale = Int8Model(q:=int8_model(name)), q.scale[q.dst] if name == "ad" else 1
    return score(lambda a: run_float(m, (a.astype(np.float32) - b.zero) * b.unit)[m.dst]), score(lambda a: net(Tensor(to_int8(b, a))).numpy() * scale)

def image(name:str) -> pathlib.Path: return OUT / name / f"{name}.bin"  # for the whole flash

def build(name:str) -> None:
  if "IDF_PATH" not in os.environ: sys.exit("set up ESP-IDF first (its export.sh)")
  for f in API: official(f"api/{f}")
  b = BENCHMARKS[name]
  # each model has its own folder, so two builds at the same time do not mix them. It is empty: ESP-IDF does not notice all changes of the settings
  shutil.rmtree(tmp:=OUT / name, ignore_errors=True)
  with Context(DEV="CPU", BEAM=0):
    m = int8_model(name)
    st = export_esp32s3_component(Int8Model(m), Tensor(np.zeros((1, *m.shape[1:]), np.int8)), out_dir=tmp / "model", cores=1)
  io = {"TH_MODEL_VERSION": f'"{b.id}"', "RAW_T": C_TYPE[b.raw], "ZERO": b.zero, "STEP": f"{b.step:.12f}f", "OUTPUT_T": "float"}
  if name == "ad": io |= {"OUTPUT_T": "int8_t", "OUTPUT_SCALE": f"{m.scale[m.dst]:.9g}f"}
  in_sram = (need:=st["sram_arena_bytes"] + st["flash_weight_bytes"]) <= SRAM
  with st["cmake"].open("a") as f:
    f.write(f"target_compile_definitions(${{COMPONENT_LIB}} INTERFACE {' '.join(f'{k}={v}' for k, v in io.items())})\n" +
            "target_compile_definitions(${COMPONENT_LIB} PRIVATE MODEL_WEIGHT_ATTR=DRAM_ATTR)\n" * in_sram)
  idf(str(HERE / "firmware"), tmp / "build", image(name), *map(str, SDKCONFIG))
  shutil.rmtree(tmp / "build")  # after an error it stays, with the log
  print(f"{name}: ok, {kb(need)} KB for the weights and the values, the weights are in {'the internal memory' if in_sram else 'PSRAM'}", flush=True)

# *** the official runner ***

@contextlib.contextmanager
def chip(name:str, port:str) -> Iterator[str]:
  """The port behind which the firmware runs"""
  if port != "qemu":
    with board(port):
      flash(port, image(name))
      time.sleep(3)  # the port is gone while the chip starts
      yield port
    return
  from test.mockgpu.esp32s3.qemu import qemu
  with tempfile.NamedTemporaryFile() as f:
    f.write(image(name).read_bytes().ljust(16 << 20, b"\xff"))  # QEMU's chip of 8 MB has no QIO mode, that of 16 MB has it
    f.flush()
    proc = subprocess.Popen([unwrap(qemu()), "-M", "esp32s3", "-m", "8M", "-display", "none", "-monitor", "none", "-serial", "pty",
                             "-drive", f"file={f.name},if=mtd,format=raw", "-global", "driver=timer.esp32s3.timg,property=wdt_disable,value=true",
                             "-global", "driver=ssi_psram,property=is_octal,value=true"],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try: yield unwrap(re.search(r"/dev/\S+", next(line for line in unwrap(proc.stdout) if "redirected" in line)))[0]
    finally:
      proc.kill()
      proc.wait()

RUNNER = ["main", "datasets", "device_manager", "device_under_test", "interface_device", "io_manager", "io_manager_enhanced", "runner_utils",
          "script", "serial_device", "streaming_ww_utils", "power_manager/power_manager"]

def python_with(packages:str) -> list[str]:
  return ["uv", "run", "--no-project", "--python", "3.12", "--with", packages, "python"] if shutil.which("uv") else [sys.executable]

def official_test(dst:pathlib.Path, port:str, b:Benchmark, mode:str, loop:str, infer:str, truth:str="y_labels.csv") -> tuple[str, list[dict]]:
  """One run of the runner, mode is a or p. Gives its summary and what it stored of each file"""
  shutil.rmtree(dst, ignore_errors=True)
  dst.mkdir(parents=True)
  (dst / "devices.yaml").write_text("- name: esp32s3\n  type: dut\n  baud: 115200\n  usb:\n    0x303A: 0x1001\n")
  (dst / "tests.yaml").write_text(f"{b.id}:\n  name: {b.id}\n  model: {b.data}\n  truth_file: {truth}\n  script:\n"
                                  f"    - {loop}:\n      - download\n      - {infer}\n")
  main, *_ = [official(f"runner/{f}.py") for f in RUNNER]
  with subprocess.Popen([*python_with("pyserial,pyusb,pyyaml,scikit-learn,matplotlib"), HERE / "start_runner.py", port, main,
                         "-d", "devices.yaml", "-t", "tests.yaml", "-s", OUT / "datasets", "-m", mode],
                        cwd=dst, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as r:
    try: said = r.communicate()[0]
    finally: r.terminate()  # if this ends early. uv passes it on, after a kill of uv the runner would stay at the port
  for f in (dst / "sessions").glob("*/*"): f.rename(dst / f.name)
  shutil.rmtree(dst / "sessions", ignore_errors=True)
  if r.returncode or not (dst / "results.json").exists(): raise RuntimeError(f"the runner failed, see {dst}/log.txt: {said[-600:]}")
  return (dst / "results.txt").read_text(), json.loads((dst / "results.json").read_text())

def number(text:str, what:str) -> float: return float(unwrap(re.search(rf"{what}\s+([\d.]+)", text))[1])  # in a results.txt

def run(name:str, port:str, files:int|None) -> tuple[float, float]:
  """The accuracy, and the ms of one inference"""
  b, folder, truth = BENCHMARKS[name], test_set(BENCHMARKS[name].data), "y_labels.csv"
  dst = OUT / "results" / ("qemu" if port == "qemu" else "esp32s3") / name
  if files is not None:  # of each class: the runner fails without one of them
    rows, dst = labels(b.data), dst.with_name(f"{name}_{files}")  # not over the result with all files
    few = [row for c in sorted({row[2] for row in rows}) for row in [row for row in rows if row[2] == c][:files]]
    (folder / (truth:=f"y_labels_{files}.csv")).write_text("".join(",".join(row) + "\n" for row in few))
  with chip(name, port) as at:
    # one window has to be 10 s at least: how many are that?
    _, first = official_test(dst / "first", at, b, "p", "loop 1", "infer 10 5")
    n = math.ceil(11e6 / (first[0]["infer"]["elapsed_time"] / 10))
    speed, _ = official_test(dst / "performance", at, b, "p", "loop 5", f"infer {n} 5")
    right, _ = official_test(dst / "accuracy", at, b, "a", "loop", "infer 1 0", truth)
  return number(right, "AUC =") if name == "ad" else number(right, "Top 1% =") / 100, 1e3 / number(speed, "Median throughput is")

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("cmd", choices=["accuracy", "build", "run"])
  parser.add_argument("model", nargs="*", help=f"{', '.join(BENCHMARKS)}, without one: all")
  parser.add_argument("--port")
  parser.add_argument("--files", type=int, help="run: only so many test files of each class, to try it. A submission needs all")
  args = parser.parse_args()
  if unknown:=set(args.model) - set(BENCHMARKS): parser.error(f"no such model: {', '.join(sorted(unknown))}")
  names = args.model or [n for n in BENCHMARKS if n != "sww" or args.cmd == "accuracy"]
  if args.cmd != "accuracy" and "sww" in names: parser.error("there is only the accuracy of sww")
  if args.cmd == "accuracy":
    for data in {BENCHMARKS[n].data for n in names if n != "sww"}:  # not in the processes: ic and ic2 have the same
      test_set(data)
      calibration_set(data)
    table_head("model", "reference", "int8", "needed")
    for n, ret in in_pool(accuracy, names, os.cpu_count() or 1):
      if isinstance(ret, BaseException): raise ret
      table_row(n, *ret, BENCHMARKS[n].target)
  else:
    if args.cmd == "run" and args.port is None: parser.error("run needs --port")
    for n in names: build(n)  # also for run: nothing would say that a firmware is older than the code
    if args.cmd == "run":
      signal.signal(signal.SIGTERM, signal.default_int_handler)  # a kill is like Ctrl-C, else QEMU and the runner would go on alone
      table_head("model", "accuracy", "needed", "ms")
      for n in names: table_row(n, f"{(ret:=run(n, args.port, args.files))[0]:.3f}", BENCHMARKS[n].target, f"{ret[1]:.3f}")

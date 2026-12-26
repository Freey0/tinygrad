#!/usr/bin/env python3
"""A submission to MLPerf Tiny, made from what mlperf_tiny.py run has measured on a board. It sends nothing.

  submission.py NAME [--status available]   NAME: the submitter, as the name of a folder

It writes build/*/submission, and the official checker looks at it. closed/NAME has the results, the code, a README.md and the description of the
system. checklist.md has the answers for the official form: the submitter checks them, fills in the form and signs it. A model is only in it if all of
its test files ran with the firmware that is there now."""
from __future__ import annotations
import argparse, json, pathlib, re, shutil, subprocess, sys
from tinygrad.helpers import fetch, unwrap
from extra.esp32s3.mlperf_tiny import models
from extra.esp32s3.mlperf_tiny.data import COMMIT, OUT, official
from extra.esp32s3.mlperf_tiny.mlperf_tiny import API, BENCHMARKS, HERE, SDKCONFIG, image, number, python_with

README = """# MLPerf Tiny on the ESP32-S3 with tinygrad

| benchmark | ms | inferences per second | accuracy | AUC | needed |
|---|---|---|---|---|---|
{table}

One of the two cores of an ESP32-S3 runs the model at 240 MHz, there is no accelerator. tinygrad turns the quantized model into C with the vector
instructions of the chip, no library for neural networks is used. The computer is at the USB port of the chip, the official runner is used as it is.

## What is here

- `results`: what the official runner wrote
- `code/*/*.bin`: the firmware that was measured, for the whole flash. `code/*/model`: its model as C, with the weights
- `code/firmware`: the rest of the firmware. `main/submitter_implemented.cpp` is between the runner and the model
- `code/tiny`: the official part of the firmware, unchanged, from commit {commit} of mlcommons/tiny
- `code/mlperf_tiny`: the scripts that quantize the models, make the test sets, build the firmware and start the runner
- `code/*/performance.yaml`, `code/*/accuracy.yaml` and `code/devices.yaml`: what the runner was started with

## How to repeat it

This needs an ESP32-S3 with 8 MB of flash and 8 MB of octal PSRAM. The firmware that was measured:

    esptool --chip esp32s3 write_flash 0 code/kws/kws.bin

The same firmware from its C, with ESP-IDF {idf}. It is in code/kws/build/merged-binary.bin then:

    idf.py -C code/firmware -B code/kws/build build merge-bin

Everything from the reference models on, with tinygrad {version}. This quantizes, exports, builds, flashes and tests:

    PYTHONPATH=. python3 extra/esp32s3/mlperf_tiny/mlperf_tiny.py run --port PORT kws

## The data

- Test sets: `code/mlperf_tiny/data.py` makes them. kws has the files of EEMBC's runner. For ic and ic2 they are made from CIFAR-10, for vww from the
  photos of COCO and for ad from the recordings of ToyADMOS, as the official scripts do it.
- Calibration samples, from the official lists only: all 11 photos for vww, the first 100 of the 500 images for ic and ic2, 20 of the 1400 recordings
  for ad. None for kws, there the batchnorms of the reference say how large the values are.

## How the models are quantized

{method}
"""

CHECKLIST = """# Answers for the submission checklist, in the order of the form of v1.4

Check them, fill in the form of the round and sign it. It belongs into closed/{name}/systems as a PDF.

- Certifying engineer, email: (you)
- System under test: esp32s3
- Division: Closed
- Category: {category}
- Benchmarks, with accuracy/AUC:
{scores}
- Accuracy targets met: Yes
- Whole validation set in accuracy mode: Yes
- EEMBC runner: No, the one of mlcommons/tiny
- Same code in accuracy and performance mode: Yes, the same firmware
- Calibrated with data outside of the official calibration set: No
- Numerics: INT8, and FP32 for the softmax at the end
- Backend: Other: tinygrad
- Caching techniques: None of the above
- Other techniques (quantization aware training, replaced weights, pruning, ..): None of the above
- Congruent with all relevant MLPerf rules: (you)
- JSON system description filled out: Yes
- Reflects the real-world performance: Yes
- Included: all of the list but the scripts that train the models, those are for the open division
"""

def system_json(name:str, status:str, version:str, idf:str) -> dict[str, str]:
  return {
    "Submitter": name, "Division": "closed", "Status": status,
    "Board Name": "ESP32-S3 development board (N8R8)", "Board storage capacity": "8 MB", "Board storage type": "NOR flash (quad SPI)",
    "SoC Name": "ESP32-S3", "SoC Memory capacity (not including processor or accelerator)": "512 KB + 8 MB in the package",
    "SoC Memory type": "SRAM + PSRAM (octal SPI)",
    "Processor(s) Name": "Xtensa LX7 with vector instructions, one of two cores is used", "Processor(s) Frequencies": "240 MHz",
    "Processor memory type and capacity": "512 KB SRAM (32 KB of it I-cache, 64 KB D-cache), 8 MB PSRAM",
    "Accelerator": "", "Accelerator(s) Frequencies": "", "Accelerator memory type and capacity": "",
    "Hardware Notes": "The weights of ic2 are in PSRAM, those of the other models in SRAM",
    "Inference Framework": f"tinygrad {version}", "Software Libraries": f"ESP-IDF {idf}", "Operating System": f"FreeRTOS (ESP-IDF {idf})",
    "Software Notes": "tinygrad generates C with vector instructions, no library for neural networks is used",
    "Quantization Method": "int8 after the training, symmetric, one scale for each value, see README.md",
    "ML Model Compiler(s)": f"tinygrad {version}", "General Compiler(s)": f"GCC of ESP-IDF {idf}"}

def app(firmware:bytes) -> tuple[str, str]:
  """The versions of tinygrad and of ESP-IDF, from the description of the app: the app is at 0x10000, its description comes after two headers"""
  version, idf = [firmware[0x10000 + 32 + at:][:32].split(b"\0")[0].decode() for at in (16, 112)]
  return version, idf

def submission(name:str, status:str) -> pathlib.Path:
  shutil.rmtree(dst:=OUT / "submission", ignore_errors=True)
  root, results, scores, apps = dst / "closed" / name, OUT / "results/esp32s3", dict[str, tuple[float, float, float]](), set[tuple[str, str]]()
  def put(src:pathlib.Path, to:str) -> None:
    (root / to).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, root / to)
  for n in [n for n in BENCHMARKS if n != "sww"]:
    files = [results / n / mode / f for mode in ("performance", "accuracy") for f in ("log.txt", "results.txt", "results.json")]
    if not image(n).exists() or not all(f.exists() and f.stat().st_mtime > image(n).stat().st_mtime for f in files):
      print(f"{n}: not in it. It needs results with all files, of the firmware that is there: mlperf_tiny.py run --port PORT {n}")
      continue
    for f in files: put(f, str(f.relative_to(OUT)))
    shutil.copytree(OUT / n, root / "code" / n)
    for mode in ("performance", "accuracy"): put(results / n / mode / "tests.yaml", f"code/{n}/{mode}.yaml")
    put(results / n / "accuracy/devices.yaml", "code/devices.yaml")
    speed, right = [(results / n / mode / "results.txt").read_text() for mode in ("performance", "accuracy")]
    scores[n] = number(speed, "Median throughput is"), number(right, "Top 1% ="), number(right, "AUC =")
    apps.add(app(image(n).read_bytes()))
  if len(apps) != 1: sys.exit(f"the firmwares are of different versions: {sorted(apps)}" if apps else "there is no model in it")
  version, idf = apps.pop()
  if not re.search(r"-g[0-9a-f]+$", version): print(f"only a draft: the firmwares are not from a commit of tinygrad, their version is {version}")
  shutil.copytree(HERE / "firmware", root / "code/firmware")
  (root / "code/firmware/sdkconfig.defaults").write_text("".join(f.read_text() for f in SDKCONFIG))
  for f in API: put(official(f"api/{f}"), f"code/tiny/api/{f}")
  for script in HERE.glob("*.py"): put(script, f"code/mlperf_tiny/{script.name}")
  (root / "systems").mkdir()
  (root / "systems/esp32s3.json").write_text(json.dumps(system_json(name, status, version, idf), indent=2) + "\n")
  table = [f"| {n} | {1e3/speed:.3f} | {speed:.2f} | {top1:.1f}% | {auc:.3f} | {BENCHMARKS[n].target} |" for n, (speed, top1, auc) in scores.items()]
  (root / "README.md").write_text(README.format(table="\n".join(table), commit=COMMIT, idf=idf, version=version, method=unwrap(models.__doc__)))
  (dst / "checklist.md").write_text(CHECKLIST.format(
    name=name, category={"rdi": "Research, Development, and Internal (RDI)", "available": "Available"}[status],
    scores="\n".join(f"  - {n}: {top1:.1f}%/{auc:.3f}" for n, (_, top1, auc) in scores.items())))
  return dst

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("name")
  parser.add_argument("--status", choices=["rdi", "available"], default="rdi", help="available: everybody can get the hardware and the software")
  args = parser.parse_args()
  dst = submission(args.name, args.status)
  checker = fetch(f"https://raw.githubusercontent.com/mlcommons/tiny/{COMMIT}/tools/submission/submission_checker.py",
                  name=OUT / "submission_checker.py")
  r = subprocess.run([*python_with("pandas,numpy,xlsxwriter"), checker, "--input", dst, "--version", "v1.4", "--csv", dst / "summary.csv"],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
  # its exit code is always 0
  if "submission looks OK" not in r.stdout: sys.exit(f"the official checker does not accept {dst}:\n{r.stdout}")
  print(f"the official checker accepts {dst}")

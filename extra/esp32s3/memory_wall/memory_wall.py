#!/usr/bin/env python3
"""The benchmark of "TinyML Hits the Memory Wall: A Benchmark of Ten Sub-Watt Edge Devices" (https://arxiv.org/abs/2611.03392): four CNNs for images
of 64x64, that the paper has measured on nine chips. The ESP32-S3 is one of them, here it runs the C that tinygrad writes.

  memory_wall.py models                      no board: our networks and those of the paper, by what its Table 2 says about them
  memory_wall.py train [MODEL..]             no board: from the public ImageNet weights to EuroSAT, on the GPU of this computer
  memory_wall.py accuracy [MODEL..]          no board: of the float and of the int8 network
  memory_wall.py check [MODEL..]             no board: exports and compiles, says how much memory it needs
  memory_wall.py run --port PORT [MODEL..]   FLASHES tinygrad's firmware and measures, this overwrites what is on the board
  memory_wall.py report                      what was measured, beside the numbers of the paper

MODEL is mobilenetv3, mcunet, efficientnet or squeezenet, without one: all. PORT is /dev/cu.usbmodemXXXX, or qemu to try it without a board: the times
mean nothing there. check and run are those of espdl_bench/bench.py: its README says what their tables mean, and what the firmware needs.

As in the paper: int8, 240 MHz, the whole network in one call, the mean of ten runs after the first. What the paper does not say about its ESP32-S3:
the library, the number of cores, and which memory has the weights. Here it is one core, the weights are in PSRAM, and up to 192 KB of the
intermediates in the internal memory (--profile). Its weights were probably in PSRAM too: the 1.5 MB of mobilenetv3 in 34.8 ms are more than the
40 MB/s of QIO flash at 80 MHz. It also does not publish its weights, nor how accurate they are: ours are trained here.
Its energy was measured with a Nordic PPK2 in the supply of the board, that is not here."""
from __future__ import annotations
import argparse, io, math, pathlib, sys, time, zipfile
from typing import NamedTuple
import numpy as np
from tinygrad import Context, Tensor, TinyJit, nn
from tinygrad.helpers import fetch, unwrap
from tinygrad.nn.state import get_parameters, get_state_dict, load_state_dict, safe_load, safe_save, torch_load
from extra.esp32s3.espdl_bench import bench
from extra.esp32s3.memory_wall.int8 import PIXEL, Int8Network, quantize
from extra.esp32s3.memory_wall.networks import NETWORKS, Network, Structure, structure

OUT = pathlib.Path(__file__).resolve().parent / "build"
EUROSAT = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
CLOCK = 240  # MHz, of the ESP32-S3

class Paper(NamedTuple):
  weights:str           # the public checkpoint for ImageNet
  table2:Structure
  ms:dict[str, float]   # Table 3. Not there: the model does not run on this chip

PAPER = {
  "mobilenetv3": Paper("https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth",
    Structure(1.52, 36, 1.51, 0.25, 6.1, 52, (8, 70, 11, 11)),
    {"STM32U5": 140.7, "ESP32-S3": 34.8, "STM32V8": 15.6, "Apollo510B": 22.8, "STM32N6": 4.8, "GAP9": 3.3, "Alif E7": 4.4, "IMX500": 0.99}),
  "mcunet": Paper("https://hanlab18.mit.edu/projects/tinyml/mcunet/release/mcunet-512kb-2mb_imagenet.pth",
    Structure(1.72, 96, 1.71, 0.91, 20.4, 51, (4, 76, 18, 2)),
    {"STM32U5": 357.3, "ESP32-S3": 75.9, "STM32V8": 21.5, "Apollo510B": 66.4, "RA8M2": 7.4, "STM32N6": 6.8, "GAP9": 6.8, "Alif E7": 5.1,
     "IMX500": 1.67}),
  "efficientnet": Paper("https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth",
    Structure(4.00, 288, 3.97, 1.13, 32.2, 81, (3, 88, 9, 0)),
    {"ESP32-S3": 252.5, "Apollo510B": 211.2, "RA8M2": 22.3, "STM32N6": 12.8, "GAP9": 20.3, "Alif E7": 14.2, "IMX500": 3.28}),
  "squeezenet": Paper("https://download.pytorch.org/models/squeezenet1_0-b66bff10.pth", Structure(0.74, 158, 0.74, 0.48, 51.6, 26, (83, 17, 0, 0)),
    {"STM32U5": 629.2, "ESP32-S3": 130.0, "STM32V8": 22.2, "Apollo510B": 59.2, "RA8M2": 20.8, "STM32N6": 3.3, "GAP9": 2.8, "Alif E7": 2.5,
     "IMX500": 0.70})}
# Table 1: MHz, and what does the work
CHIPS = {"STM32U5": (160, "Cortex-M33"), "ESP32-S3": (CLOCK, "Xtensa LX7"), "STM32V8": (800, "Cortex-M85"), "Apollo510B": (250, "Cortex-M55"),
         "RA8M2": (1000, "Cortex-M85"), "STM32N6": (1000, "NPU"), "GAP9": (370, "NPU"), "Alif E7": (400, "NPU"),
         "IMX500": (262.5, "DSP in the sensor")}

# *** the images ***

def eurosat(test:bool, count:int|None=None) -> tuple[np.ndarray, np.ndarray]:
  """The images as the int8 networks read them (NHWC, pixel - 128), and their classes. A fifth is the test set: the paper does not say which"""
  import cv2
  with zipfile.ZipFile(io.BytesIO(fetch(EUROSAT, name="EuroSAT_RGB.zip", subdir="memory_wall").read_bytes())) as z:
    files = sorted(f for f in z.namelist() if f.endswith(".jpg"))
    order = np.random.default_rng(0).permutation(len(files))
    use = [files[i] for i in (order[:len(files)//5] if test else order[len(files)//5:])[:count]]
    bgr = np.stack([unwrap(cv2.imdecode(np.frombuffer(z.read(f), np.uint8), cv2.IMREAD_COLOR)) for f in use]).astype(np.uint8)
  classes = sorted({f.split("/")[-2] for f in files})
  return np.ascontiguousarray(bgr[:, :, :, ::-1] ^ np.uint8(128)).view(np.int8), np.array([classes.index(f.split("/")[-2]) for f in use], np.int32)

def _float(x:Tensor) -> Tensor: return x.float().mul(PIXEL).permute(0, 3, 1, 2)

# *** float ***

def train(name:str, epochs:int, batch:int=128) -> None:
  net, (x, y), (test_x, test_y) = NETWORKS[name](), eurosat(False), eurosat(True)
  state = torch_load(fetch(url:=PAPER[name].weights, name=url.rsplit("/", 1)[1], subdir="memory_wall"))
  mine, public = get_state_dict(net.layers), state.get("state_dict", state)
  assert isinstance(public, dict)
  # the last layer of three of them is new: it has 10 classes
  same = {k: v.to(mine[k].device) for k, v in public.items() if v.shape == mine[k].shape}
  load_state_dict(net.layers, same, strict=False, verbose=False)
  opt = nn.optim.AdamW(get_parameters(net.layers), lr=0.0, weight_decay=0.02)
  @TinyJit
  @Context(TRAINING=1)
  def step(x:Tensor, y:Tensor, lr:Tensor) -> Tensor:
    opt.lr.assign(lr)
    opt.zero_grad()
    loss = net(_float(x))[-1].flatten(1).sparse_categorical_crossentropy(y, label_smoothing=0.1).backward()
    return loss.realize(*opt.schedule_step())
  rng, steps, start = np.random.default_rng(0), len(x)//batch, time.perf_counter()
  for epoch in range(epochs):
    order, total = rng.permutation(len(x)), 0.0
    for i in range(steps):
      at = (epoch*steps + i) / (epochs*steps)
      lr = 3e-4 * min(1, at*20) * (1 + math.cos(math.pi*at))/2
      some = order[i*batch:(i+1)*batch]
      images = np.rot90(x[some], rng.integers(4), (1, 2))  # seen from above, every direction is as good
      if rng.integers(2): images = images[:, :, ::-1]
      loss = step(Tensor(images.copy()), Tensor(y[some]), Tensor([lr], dtype="float32"))
      if i % 20 == 0: total += loss.item()
    print(f"{name}: epoch {epoch + 1} of {epochs}, loss {total/len(range(0, steps, 20)):.3f}, {time.perf_counter() - start:.0f} s", flush=True)
  OUT.mkdir(exist_ok=True)
  safe_save(mine, str(OUT / f"{name}.safetensors"))
  print(f"{name}: {score(lambda a: net(_float(a))[-1].flatten(1), test_x, test_y):.4f} of the test images are right", flush=True)

def score(fn, x:np.ndarray, y:np.ndarray, batch:int=100) -> float:
  jit = TinyJit(lambda a: fn(a).argmax(1).realize())
  return float(np.mean([jit(Tensor(x[i:i+batch])).numpy() == y[i:i+batch] for i in range(0, len(x), batch)]))

def trained(name:str) -> Network:
  if not (f:=OUT / f"{name}.safetensors").exists(): raise RuntimeError(f"no weights for {name}: memory_wall.py train {name}")
  net = NETWORKS[name]()
  load_state_dict(net.layers, safe_load(f), verbose=False)
  return net

# *** int8 ***

def int8_network(name:str) -> Int8Network: return quantize(trained(name), eurosat(False, 100)[0])

def accuracy(name:str) -> tuple[float, float]:
  """of the float and of the int8 network"""
  net, (x, y) = trained(name), eurosat(True)
  was = score(lambda a: net(_float(a))[-1].flatten(1), x, y)
  # on the CPU, where bench.py makes it for the board: the float sums of a GPU have other last bits, and some weights would be rounded to another int8
  with Context(DEV="CPU"): return was, score(int8_network(name), x, y)

def workload(name:str) -> bench.Workload:
  """For bench.py: the network, and an image of the test set"""
  return int8_network(name), [eurosat(True, 1)[0]], 0

# *** the tables ***

def models() -> None:
  bench.table_head("model", "", "weights M", "peak KB", "moves MB: weights + values", "MMAC", "convs", "% of the MACs in k x k, 1x1, depthwise, fc",
                   "MAC/byte")
  for n, define in NETWORKS.items():
    for who, s in (("paper", PAPER[n].table2), ("ours", structure(define()))):
      bench.table_row(n, who, f"{s.params:.2f}", f"{s.peak:.0f}", f"{s.weights:.2f} + {s.acts:.2f} = {s.traffic:.2f}", f"{s.mmac:.1f}", s.convs,
                      " ".join(map(str, s.shares)), f"{s.mmac/s.traffic:.1f}")

def growth(ms:dict[str, float], of:dict[str, float]) -> tuple[float, float]:
  """ms ~ of**b over the models that ran: b, and the correlation of the logarithms. b = 1 and r = 1: the time is only that"""
  x, y = np.log([of[n] for n in ms]), np.log(list(ms.values()))
  return float(np.polyfit(x, y, 1)[0]), float(np.corrcoef(x, y)[0, 1])

def measured(s:bench.Setup) -> dict[str, float]:
  """ms: the mean of the runs after the first, as in the paper"""
  return {n: float(np.load(f)["us"][1:].mean())/1e3 for n in NETWORKS if (f:=s.folder(n) / "tinygrad.npz").exists()}

def report(s:bench.Setup) -> None:
  # our count of the MACs for both sides. That of Table 2 is up to 11% higher, but Table 4 is made with ours, for the chips without an NPU
  of = {n: structure(define()) for n, define in NETWORKS.items()}
  mmac, traffic, ours = {n: x.mmac for n, x in of.items()}, {n: x.traffic for n, x in of.items()}, measured(s)
  def per_cycle(amount:float, ms:float, mhz:float=CLOCK) -> float: return amount * 1e3 / (ms * mhz)
  print(f"ESP32-S3 at {CLOCK} MHz, tinygrad with {s.cores} core{'s' if s.cores > 1 else ''} and --profile {s.profile}\n")
  bench.table_head("model", "paper ms", "tinygrad ms", "paper / tinygrad", "MAC/cycle, both", "byte/cycle, both")
  for n, p in PAPER.items():
    was, now = p.ms["ESP32-S3"], ours.get(n)
    def both(amount:float, digits:int) -> str:
      return f"{per_cycle(amount, was):.{digits}f} / " + (f"{per_cycle(amount, now):.{digits}f}" if now else "-")
    bench.table_row(n, was, f"{now:.1f}" if now else "not measured", f"{was/now:.2f}x" if now else "-", both(mmac[n], 1), both(traffic[n], 2))
  rows = {chip: {n: p.ms[chip] for n, p in PAPER.items() if chip in p.ms} for chip in CHIPS}
  if ours: rows = {"tinygrad": ours, **rows}
  print("\nms of all chips. b, r: how the time grows with the MACs and with the bytes that a model moves (time ~ x**b, r: the correlation). "
        "Near 1 and 1 for the bytes: the chip waits for its memory\n")
  bench.table_head("chip", "MHz", *NETWORKS, "b, r for MACs", "b, r for bytes")
  for chip, ms in rows.items():
    fits = [" ".join(f"{x:.2f}" for x in growth(ms, x)) if len(ms) > 2 else "-" for x in (mmac, traffic)]
    mhz, core = CHIPS.get(chip, CHIPS["ESP32-S3"])
    bench.table_row(f"{chip} ({core})", mhz, *[f"{ms[n]:.1f}" if n in ms else "-" for n in NETWORKS], *fits)

def main() -> int:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = p.add_subparsers(dest="cmd", required=True)
  cmds = {n: sub.add_parser(n) for n in ("models", "train", "accuracy", "check", "run", "report")}
  for n in ("train", "accuracy", "check", "run"): cmds[n].add_argument("models", nargs="*", metavar="MODEL", help="without one: all")
  cmds["train"].add_argument("--epochs", type=int, default=6)
  for n in ("check", "run", "report"):
    cmds[n].add_argument("--profile", choices=tuple(bench.PROFILES), default="standalone", help="how much memory a model may use")
    cmds[n].add_argument("--cores", type=int, choices=(1, 2), default=1)
  for n in ("check", "run"): cmds[n].add_argument("--jobs", type=int, default=2, help="exports at the same time")
  cmds["run"].add_argument("--port", required=True)
  cmds["run"].add_argument("--iters", type=int, default=11, help="the first one is not in the mean")
  cmds["run"].add_argument("--kernels", action="store_true", help="also the time of each kernel")
  args = p.parse_args()
  if unknown:=set(names:=getattr(args, "models", None) or list(NETWORKS)) - set(NETWORKS): p.error(f"no such model: {', '.join(sorted(unknown))}")
  if args.cmd == "models": models()
  elif args.cmd == "train":
    for n in names: train(n, args.epochs)
  elif args.cmd == "accuracy":
    bench.table_head("model", "float", "int8")
    for n in names: bench.table_row(n, *[f"{x:.4f}" for x in accuracy(n)])
  else:
    s = bench.Setup(OUT, args.cores, args.profile, getattr(args, "port", None) == "qemu")
    if args.cmd == "check": return bench.check(names, s, args.jobs)
    if args.cmd == "run": return bench.run(names, s, ["tinygrad"], args.port, args.iters, args.jobs, args.kernels)
    report(s)
  return 0

if __name__ == "__main__": sys.exit(main())

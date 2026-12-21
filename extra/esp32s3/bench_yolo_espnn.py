#!/usr/bin/env python3
"""YOLOv8 int8 convolutions on a real ESP32-S3: tinygrad kernels vs esp-nn (esp_nn_conv_s8).

Every conv layer of YOLOv8 (examples/yolov8.py) runs as a TFLite-style int8 conv: NHWC input, OHWI filter, int32 bias,
per-channel requantization to int8. Each layer runs twice on the board: as the tinygrad kernel, then as esp_nn_conv_s8.
Both read the same input and filter buffers and write the same output buffer, and both are timed on-chip with esp_timer
around the call only. Each output is checked against a numpy reference of the TFLite int8 conv.

  1. flash the RPC firmware with esp-nn linked in:
       cd extra/esp32s3/espnn_bench && idf.py set-target esp32s3 && idf.py build flash
  2. PYTHONPATH=. DEV=SERIAL+ESP32S3 ESP32S3_PORT=/dev/cu.usbmodem101 python3 extra/esp32s3/bench_yolo_espnn.py --imgsz 320
"""
from __future__ import annotations
import argparse, gc, json, pathlib, re, struct, sys, time
from collections import Counter
from dataclasses import asdict, dataclass
import numpy as np
from tinygrad import Context, Device, GlobalCounters, Tensor, dtypes
from tinygrad.engine.realize import run_linear, runtime_cache
from tinygrad.nn import Conv2d
from tinygrad.runtime.ops_esp32s3 import CAP_DATA, CAP_PSRAM

CMD_NN_INFO, CMD_NN_CONV = 0x40, 0x41
NN_FLAG_DUAL_CORE = 1
NN_CONV_REQ, NN_CONV_RESP = struct.Struct("<6I16i2I"), struct.Struct("<4I")

@dataclass(frozen=True)
class ConvLayer:
  ci: int
  h: int
  w: int
  co: int
  k: int
  stride: int
  pad: int
  @property
  def oh(self) -> int: return (self.h + 2*self.pad - self.k) // self.stride + 1
  @property
  def ow(self) -> int: return (self.w + 2*self.pad - self.k) // self.stride + 1
  @property
  def macs(self) -> int: return self.oh * self.ow * self.co * self.ci * self.k * self.k
  def __str__(self) -> str: return f"{self.h}x{self.w}x{self.ci:<3d} -> {self.oh}x{self.ow}x{self.co:<3d} k{self.k} s{self.stride}"

def yolov8_conv_layers(variant:str, imgsz:int) -> list[ConvLayer]:
  """The conv layers of examples/yolov8.py in execution order (the fixed-weight DFL decode conv is left out)."""
  from examples.yolov8 import YOLOv8, get_variant_multiples
  d, w, r = get_variant_multiples(variant)
  layers: list[ConvLayer] = []
  orig = Conv2d.__call__
  def record(self:Conv2d, x:Tensor) -> Tensor:
    if self is not model.head.dfl.conv:
      assert self.groups == 1 and all(v == 1 for v in (self.dilation if isinstance(self.dilation, (tuple, list)) else (self.dilation,)))
      stride, pad = (v if isinstance(v, int) else v[0] for v in (self.stride, self.padding))
      layers.append(ConvLayer(x.shape[1], x.shape[2], x.shape[3], self.weight.shape[0], self.weight.shape[2], stride, pad))
    return orig(self, x)
  Conv2d.__call__ = record
  try:
    with Context(DEV="NULL"):
      model = YOLOv8(w=w, r=r, d=d, num_classes=80)
      model.head(model.fpn(*model.net(Tensor.empty(1, 3, imgsz, imgsz))))  # lazy: only shapes, nothing runs
  finally: Conv2d.__call__ = orig
  return layers

# ***** TFLite int8 reference *****

def quantize_multiplier(m:np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """TFLite QuantizeMultiplier: m = mult * 2^(shift-31) with mult in [2^30, 2^31)."""
  mant, exp = np.frexp(m.astype(np.float64))
  q = np.round(mant * (1 << 31)).astype(np.int64)
  exp, q = np.where(q == (1 << 31), exp + 1, exp), np.where(q == (1 << 31), q // 2, q)
  return q.astype(np.int32), exp.astype(np.int32)

def multiply_by_quantized_multiplier(x:np.ndarray, mult:np.ndarray, shift:np.ndarray) -> np.ndarray:
  """TFLite MultiplyByQuantizedMultiplier: SaturatingRoundingDoublingHighMul then RoundingDivideByPOT (int64 math)."""
  assert (shift <= 0).all(), "only down-scaling requantization is used here"
  ab = x.astype(np.int64) * mult.astype(np.int64)
  t = ab + np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
  hi = np.where(t >= 0, t >> 31, -((-t) >> 31))  # C division: truncate toward zero
  right = (-shift).astype(np.int64)
  mask = (np.int64(1) << right) - 1
  return (hi >> right) + ((hi & mask) > ((mask >> 1) + (hi < 0))).astype(np.int64)

def conv_acc_ref(x:np.ndarray, w:np.ndarray, L:ConvLayer, in_offset:int) -> np.ndarray:
  """int64 sum((x + in_offset) * w) over the window; padded cells hold the zero point, so they add nothing."""
  p, s = L.pad, L.stride
  xp = np.pad(x.astype(np.int64) + in_offset, ((0, 0), (p, p), (p, p), (0, 0)))
  acc = np.zeros((1, L.oh, L.ow, L.co), dtype=np.int64)
  for ky in range(L.k):
    for kx in range(L.k):
      acc += np.einsum("nhwc,oc->nhwo", xp[:, ky:ky + s*L.oh:s, kx:kx + s*L.ow:s, :], w[:, ky, kx, :].astype(np.int64))
  return acc

# ***** board *****

def mem_kind(addr:int) -> str: return "I" if 0x3FC00000 <= addr < 0x3FD00000 else "P"  # internal SRAM / PSRAM

def rpc_upload(rpc, arr:np.ndarray, caps:int) -> int:
  bid, _ = rpc.alloc(max(arr.nbytes, 16), caps)
  rpc.write(bid, 0, arr.tobytes())
  return bid

def device_buf(t:Tensor):
  b = t.uop.buffer._buf
  assert b.offset == 0, "esp-nn needs whole RPC buffers"
  return b

@dataclass
class LayerResult:
  layer: str
  count: int
  macs: int
  kernels: int
  tinygrad_us: float
  espnn_us: float
  tinygrad_maxdiff: int
  espnn_maxdiff: int
  mem: str
  espnn_scratch: int

def bench_layer(L:ConvLayer, count:int, rng:np.random.Generator, iters:int, beam:int, dual:bool) -> LayerResult:
  dev = Device.DEFAULT
  rpc, caps = Device[dev].rpc, Device[dev].data_caps
  in_zp, out_zp = (-128 if L.ci == 3 else -110), -10  # image input / post-SiLU activations, as a TFLite int8 YOLOv8
  in_offset = -in_zp
  x_np = rng.integers(-128, 128, (1, L.h, L.w, L.ci), dtype=np.int8)
  w_np = rng.integers(-127, 128, (L.co, L.k, L.k, L.ci), dtype=np.int8)
  bias_np = rng.integers(-4096, 4096, L.co).astype(np.int32)

  # reference, and per-channel scales that spread the outputs over int8
  acc = conv_acc_ref(x_np, w_np, L, in_offset) + bias_np
  std = acc.reshape(-1, L.co).std(0) + 1.0
  mult, shift = quantize_multiplier(32.0 / std)
  ref = np.clip(multiply_by_quantized_multiplier(acc, mult, shift) + out_zp, -128, 127).astype(np.int8)

  # tinygrad: same math, with the input offset folded into the bias and the requant multiplier as a float scale
  bias_fold = (bias_np.astype(np.int64) + in_offset * w_np.reshape(L.co, -1).astype(np.int64).sum(1)).astype(np.int32)
  scale = (mult.astype(np.float64) * np.exp2(shift.astype(np.float64) - 31)).astype(np.float32)
  x, w = Tensor(x_np, device=dev).realize(), Tensor(w_np, device=dev).realize()
  b_t, s_t = Tensor(bias_fold, device=dev).realize(), Tensor(scale, device=dev).realize()
  xin = x.permute(0, 3, 1, 2)
  if L.pad: xin = xin.pad(((0, 0), (0, 0), (L.pad, L.pad), (L.pad, L.pad)), value=in_zp)
  y = xin.conv2d(w.permute(0, 3, 1, 2), stride=L.stride, dtype=dtypes.int32)
  y = ((y + b_t.reshape(1, -1, 1, 1)).float() * s_t.reshape(1, -1, 1, 1)).round().add(out_zp).clip(-128, 127).cast(dtypes.int8)
  y = y.permute(0, 2, 3, 1).contiguous()
  fn, externs = Tensor.export(y)
  with Context(BEAM=beam): linear = Tensor.compile(fn)
  linked = Tensor.link(linear, externs)
  tg_times = []
  for _ in range(iters):
    GlobalCounters.reset()
    run_linear(linked, input_uops=externs, wait=True)
    tg_times.append(GlobalCounters.time_sum_s * 1e6)
  kernels = GlobalCounters.kernel_count
  tg_out = y.numpy()

  # esp-nn on the same input, filter and output buffers
  xb, wb, yb = device_buf(x), device_buf(w), device_buf(y)
  ids = [rpc_upload(rpc, a, caps) for a in (bias_np, mult, shift)]
  try:
    rpc.write(yb.ref, 0, b"\x5a" * L.oh * L.ow * L.co)  # so an output esp-nn does not write shows as a mismatch
    req = NN_CONV_REQ.pack(xb.ref, wb.ref, *ids, yb.ref, L.h, L.w, L.ci, L.oh, L.ow, L.co, L.k, L.k, L.stride, L.stride, L.pad, L.pad,
                           in_offset, out_zp, -128, 127, iters, NN_FLAG_DUAL_CORE if dual else 0)
    resp = rpc.call(CMD_NN_CONV, req)
    scratch, _, _, n = NN_CONV_RESP.unpack(resp[:NN_CONV_RESP.size])
    nn_times = list(struct.unpack(f"<{n}I", resp[NN_CONV_RESP.size:]))
    nn_out = np.frombuffer(rpc.read(yb.ref, 0, L.oh * L.ow * L.co), dtype=np.int8).reshape(ref.shape)
  finally:
    for bid in ids: rpc.free(bid)

  def best(ts:list) -> float: return float(min(ts[1:] if len(ts) > 1 else ts))  # fastest call after the first, as esp-nn's bench_app
  res = LayerResult(str(L), count, L.macs, kernels, best(tg_times), best(nn_times),
                    int(np.abs(tg_out.astype(np.int32) - ref).max()), int(np.abs(nn_out.astype(np.int32) - ref).max()),
                    "".join(mem_kind(b.addr) for b in (xb, wb, yb)), scratch)
  # free the device buffers (and the allocator's cache of them) and the IRAM of this layer's programs: each layer starts on an empty heap
  del x, w, b_t, s_t, xin, y, fn, externs, linear, linked
  runtime_cache.clear()
  gc.collect()
  Device[dev].allocator.free_cache()
  return res

def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--variant", default="n", help="YOLOv8 variant (n/s/m/l/x)")
  ap.add_argument("--imgsz", type=int, default=320, help="square input size")
  ap.add_argument("--iters", type=int, default=5, help="timed calls per layer and backend; the fastest after the first is kept")
  ap.add_argument("--beam", type=int, default=0, help="tinygrad BEAM width (searches on the board)")
  ap.add_argument("--mem", choices=("psram", "auto"), default="psram",
                  help="where the tensors live: psram (all of them, as a deployed YOLO) or auto (internal SRAM when a buffer fits)")
  ap.add_argument("--dual-core", action="store_true", help="let esp-nn split kernels over both cores (tinygrad runs on one)")
  ap.add_argument("--only", default="", help="regex over the layer description, to run a subset")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--json", default="", help="write the per-layer results here")
  args = ap.parse_args()

  dev = Device.DEFAULT
  if not dev.startswith("ESP32S3") or getattr(Device[dev], "rpc", None) is None:
    sys.exit("run on the board: DEV=SERIAL+ESP32S3 ESP32S3_PORT=/dev/cu.usbmodemXXXX (or ESP32S3_ADDR=host:port)")
  rpc = Device[dev].rpc
  Device[dev].data_caps = CAP_PSRAM if args.mem == "psram" else CAP_DATA
  try: info = rpc.call(CMD_NN_INFO).decode()
  except RuntimeError as e: sys.exit(f"the board does not answer esp-nn commands ({e}): flash extra/esp32s3/espnn_bench first")
  lock = pathlib.Path(__file__).parent / "espnn_bench" / "dependencies.lock"
  ver = m.group(1) if lock.exists() and (m := re.search(r"espressif/esp-nn:.*?version: ([\w.\-]+)", lock.read_text(), re.S)) else "?"
  _, sram, psram, iram, _, mhz = rpc.ping()
  print(f"board: {mhz} MHz, free SRAM {sram//1024} KB, PSRAM {psram//1024} KB, IRAM pool {iram//1024} KB | {info} version={ver}")

  layers = yolov8_conv_layers(args.variant, args.imgsz)
  uniq = Counter(layers)
  todo = [(L, n) for L, n in uniq.items() if re.search(args.only, str(L))]
  print(f"YOLOv8{args.variant} @ {args.imgsz}: {len(layers)} conv layers, {len(uniq)} shapes, "
        f"{sum(L.macs for L in layers)/1e9:.3f} GMAC; running {len(todo)} shapes, BEAM={args.beam}, esp-nn {'2' if args.dual_core else '1'} core, "
        f"tensors in {args.mem}\n")
  hdr = (f"{'layer':42s} {'n':>2s} {'MMAC':>6s} | {'tinygrad ms':>11s} {'GMAC/s':>6s} | {'esp-nn ms':>9s} {'GMAC/s':>6s} | {'nn/tg':>6s} | "
         "mem diff(tg,nn) k")
  print(hdr + "\n" + "-" * len(hdr))
  rng, results, st = np.random.default_rng(args.seed), [], time.perf_counter()
  for L, n in todo:
    r = bench_layer(L, n, rng, args.iters, args.beam, args.dual_core)
    results.append(r)
    print(f"{r.layer:42s} {n:2d} {r.macs/1e6:6.2f} | {r.tinygrad_us/1e3:11.3f} {r.macs/r.tinygrad_us/1e3:6.3f} | "
          f"{r.espnn_us/1e3:9.3f} {r.macs/r.espnn_us/1e3:6.3f} | {r.tinygrad_us/r.espnn_us:5.2f}x | "
          f"{r.mem:3s} {r.tinygrad_maxdiff:>3d},{r.espnn_maxdiff:<3d} {r.kernels}",
          flush=True)
  tg, nn = sum(r.tinygrad_us * r.count for r in results), sum(r.espnn_us * r.count for r in results)
  macs = sum(r.macs * r.count for r in results)
  print("-" * len(hdr))
  print(f"{'total (all layers, weighted by count)':42s} {sum(r.count for r in results):2d} {macs/1e6:6.0f} | {tg/1e3:11.1f} {macs/tg/1e3:6.3f} | "
        f"{nn/1e3:9.1f} {macs/nn/1e3:6.3f} | {tg/nn:5.2f}x")
  print(f"\nnn/tg = tinygrad time / esp-nn time (>1: esp-nn faster). mem = input,filter,output in I (internal SRAM) or P (PSRAM). "
        f"diff = max |out - TFLite reference|. k = tinygrad kernels. ({time.perf_counter()-st:.0f} s)")
  if args.json:
    meta = {"variant": args.variant, "imgsz": args.imgsz, "beam": args.beam, "dual_core": args.dual_core, "iters": args.iters, "mem": args.mem,
            "espnn": f"{info} version={ver}"}
    pathlib.Path(args.json).write_text(json.dumps(meta | {"layers": [asdict(r) for r in results]}, indent=1))

if __name__ == "__main__":
  main()

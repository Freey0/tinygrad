#!/usr/bin/env python3
"""YOLOv8 int8 convolutions on ESP32-S3: tinygrad kernels vs esp-nn (esp_nn_conv_s8)."""
import argparse, gc, json, os, pathlib, re, struct, sys, time
from collections import Counter
import numpy as np
from tinygrad import Context, Device, GlobalCounters, Tensor, dtypes
from tinygrad.engine.realize import run_linear, runtime_cache
from tinygrad.nn import Conv2d
from tinygrad.runtime.ops_esp32s3 import CAP_DATA, CAP_PSRAM

CMD_NN_INFO, CMD_NN_CONV = 0x40, 0x41
NN_CONV_REQ, NN_CONV_RESP = struct.Struct("<6I16i2I"), struct.Struct("<4I")

def layer_info(L:tuple[int, ...]) -> tuple[int, int, int, str]:
  ci, h, w, co, k, st, pd = L
  oh, ow = (h + 2*pd - k) // st + 1, (w + 2*pd - k) // st + 1
  return oh, ow, oh*ow*co*ci*k*k, f"{h}x{w}x{ci:<3d} -> {oh}x{ow}x{co:<3d} k{k} s{st}"

def yolov8_conv_layers(variant:str, imgsz:int) -> list[tuple[int, ...]]:
  from examples.yolov8 import YOLOv8, get_variant_multiples
  layers, orig = [], Conv2d.__call__
  def rec(self:Conv2d, x:Tensor) -> Tensor:
    if self is not m.head.dfl.conv:
      st = self.stride if isinstance(self.stride, int) else self.stride[0]
      pd = self.padding if isinstance(self.padding, int) else self.padding[0]
      layers.append((x.shape[1], x.shape[2], x.shape[3], self.weight.shape[0], self.weight.shape[2], st, pd))
    return orig(self, x)
  Conv2d.__call__ = rec
  try:
    with Context(DEV="NULL"):
      m = YOLOv8(**dict(zip("dwr", get_variant_multiples(variant))), num_classes=80)
      m.head(m.fpn(*m.net(Tensor.empty(1, 3, imgsz, imgsz))))
  finally:
    Conv2d.__call__ = orig
  return layers

def bench_layer(L:tuple[int, ...], count:int, rng:np.random.Generator, iters:int, beam:int, dual:bool) -> dict:
  ci, h, w, co, k, st, pd = L
  oh, ow, macs, desc = layer_info(L)
  dev = Device.DEFAULT
  rpc, caps = Device[dev].rpc, Device[dev].data_caps
  in_zp, out_zp = (-128 if ci == 3 else -110), -10

  x_np = rng.integers(-128, 128, (1, h, w, ci), dtype=np.int8)
  w_np = rng.integers(-127, 128, (co, k, k, ci), dtype=np.int8)
  bias_np = rng.integers(-4096, 4096, co).astype(np.int32)
  xp = np.pad(x_np.astype(np.int64) - in_zp, ((0, 0), (pd, pd), (pd, pd), (0, 0)))
  acc = sum(np.einsum("nhwc,oc->nhwo", xp[:, ky:ky+st*oh:st, kx:kx+st*ow:st, :], w_np[:, ky, kx, :].astype(np.int64))
            for ky in range(k) for kx in range(k)) + bias_np

  # TFLite Micro per-channel fixed-point requantization reference
  mant, exp = np.frexp((32.0 / (acc.reshape(-1, co).std(0) + 1.0)).astype(np.float64))
  q = np.round(mant * (1 << 31)).astype(np.int64)
  mult = np.where(q == 1 << 31, q >> 1, q).astype(np.int32)
  shift = np.where(q == 1 << 31, exp + 1, exp).astype(np.int32)
  ab = acc * mult
  t = ab + np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
  hi, right = np.where(t >= 0, t >> 31, -((-t) >> 31)), -shift.astype(np.int64)
  mask = (np.int64(1) << right) - 1
  ref = np.clip((hi >> right) + ((hi & mask) > ((mask >> 1) + (hi < 0))) + out_zp, -128, 127).astype(np.int8)

  folded_bias = (bias_np.astype(np.int64) - in_zp * w_np.reshape(co, -1).astype(np.int64).sum(1)).astype(np.int32)
  scale_f32 = (mult * np.exp2(shift.astype(np.float64) - 31)).astype(np.float32)
  x, wt, b_t, s_t = (Tensor(a, device=dev).realize() for a in (x_np, w_np, folded_bias, scale_f32))
  xin = x.permute(0, 3, 1, 2).pad(((0, 0), (0, 0), (pd, pd), (pd, pd)), value=in_zp) if pd else x.permute(0, 3, 1, 2)
  y = (((xin.conv2d(wt.permute(0, 3, 1, 2), stride=st, dtype=dtypes.int32) + b_t.reshape(1, -1, 1, 1)).float() *
        s_t.reshape(1, -1, 1, 1)).round().add(out_zp).clip(-128, 127).cast(dtypes.int8)).permute(0, 2, 3, 1).contiguous()
  fn, externs = Tensor.export(y)
  with Context(BEAM=beam): linked = Tensor.link(Tensor.compile(fn), externs)

  tg_times = []
  for _ in range(iters):
    GlobalCounters.reset()
    run_linear(linked, input_uops=externs, wait=True)
    tg_times.append(GlobalCounters.time_sum_s * 1e6)
  kernels, tg_out = GlobalCounters.kernel_count, y.numpy()
  xb, wb, yb = (t.uop.buffer._buf for t in (x, wt, y))
  assert xb.offset == wb.offset == yb.offset == 0 and (shift <= 0).all()

  ids = []
  for a in (bias_np, mult, shift):
    bid, _ = rpc.alloc(max(a.nbytes, 16), caps)
    rpc.write(bid, 0, a.tobytes())
    ids.append(bid)
  try:
    rpc.write(yb.ref, 0, b"\x5a" * oh * ow * co)
    resp = rpc.call(CMD_NN_CONV, NN_CONV_REQ.pack(xb.ref, wb.ref, *ids, yb.ref, h, w, ci, oh, ow, co, k, k, st, st, pd, pd,
                                                  -in_zp, out_zp, -128, 127, iters, int(dual)))
    scratch, scratch_int, _, n = NN_CONV_RESP.unpack(resp[:NN_CONV_RESP.size])
    nn_times = struct.unpack(f"<{n}I", resp[NN_CONV_RESP.size:])
    nn_out = np.frombuffer(rpc.read(yb.ref, 0, oh * ow * co), dtype=np.int8)
  finally:
    for bid in ids: rpc.free(bid)

  return {
    "layer": desc, "count": count, "macs": macs, "kernels": kernels,
    "tinygrad_us": float(min(tg_times[1:] or tg_times)), "espnn_us": float(min(nn_times[1:] or nn_times)),
    "tinygrad_maxdiff": int(np.abs(tg_out.astype(np.int32) - ref).max()),
    "espnn_maxdiff": int(np.abs(nn_out.reshape(ref.shape).astype(np.int32) - ref).max()),
    "mem": "".join("I" if 0x3FC00000 <= b.addr < 0x3FD00000 else "P" for b in (xb, wb, yb)),
    "espnn_scratch": scratch, "espnn_scratch_internal": bool(scratch_int),
  }

def main():
  ap = argparse.ArgumentParser(description=__doc__)
  for k, d in dict(variant="n", imgsz=320, iters=5, beam=0, mem="psram", dual_core=False, only="", seed=0, json="").items():
    choices = {"choices": ("psram", "auto", "hybrid")} if k == "mem" else {}
    kw: dict = {"action": "store_true"} if d is False else {"default": d, "type": type(d)} | choices
    ap.add_argument(f"--{k.replace('_', '-')}", **kw)
  args, dev = ap.parse_args(), Device.DEFAULT
  os.environ["ESP32S3_CORES"] = "2" if args.dual_core else "1"
  if not dev.startswith("ESP32S3") or getattr(Device[dev], "rpc", None) is None: sys.exit("run: DEV=SERIAL+ESP32S3 ESP32S3_PORT=/dev/cu.usbmodemXXXX")
  rpc = Device[dev].rpc
  Device[dev].data_caps = CAP_PSRAM if args.mem == "psram" else CAP_DATA
  Device[dev].sram_max = 131072 if args.mem == "hybrid" else 0
  try: info = rpc.call(CMD_NN_INFO).decode()
  except RuntimeError as e: sys.exit(f"esp-nn unavailable ({e}): flash extra/esp32s3/espnn_bench first")

  lk = pathlib.Path(__file__).parent / "espnn_bench/dependencies.lock"
  ver = m.group(1) if lk.exists() and (m := re.search(r"espressif/esp-nn:.*?version: ([\w.\-]+)", lk.read_text(), re.S)) else "?"
  _, sram, psram, iram, _, mhz = rpc.ping()
  iram = iram or Device[dev].iram_size
  layers = yolov8_conv_layers(args.variant, args.imgsz)
  uniq = Counter(layers)
  todo = [(L, n) for L, n in uniq.items() if re.search(args.only, layer_info(L)[3])]
  hdr = (f"{'layer':42s} {'n':>2s} {'MMAC':>6s} | {'tinygrad ms':>11s} {'GMAC/s':>6s} | "
         f"{'esp-nn ms':>9s} {'GMAC/s':>6s} | {'nn/tg':>6s} | mem/s diff k")
  print(f"board: {mhz} MHz, free SRAM {sram//1024} KB, PSRAM {psram//1024} KB, IRAM pool {iram//1024} KB | {info} version={ver}\n"
        f"YOLOv8{args.variant} @ {args.imgsz}: {len(layers)} conv layers, {len(uniq)} shapes, {sum(layer_info(L)[2] for L in layers)/1e9:.3f} GMAC; "
        f"running {len(todo)} shapes, BEAM={args.beam}, {'2' if args.dual_core else '1'} core (both), tensors in {args.mem}\n\n{hdr}\n{'-'*len(hdr)}")

  def fmt(nm, n, mc, tg, nn, tail="", dp=3):
    return (f"{nm:42s} {n:2d} {mc/1e6:6.{2 if dp>1 else 0}f} | {tg/1e3:11.{dp}f} {mc/tg/1e3:6.3f} | "
            f"{nn/1e3:9.{dp}f} {mc/nn/1e3:6.3f} | {tg/nn:5.2f}x{tail}")

  rng, results, st = np.random.default_rng(args.seed), [], time.perf_counter()
  for L, n in todo:
    r = bench_layer(L, n, rng, args.iters, args.beam, args.dual_core)
    results.append(r)
    runtime_cache.clear()
    gc.collect()
    Device[dev].allocator.free_cache()
    scr = "I" if r["espnn_scratch_internal"] else "P"
    print(fmt(r["layer"], n, r["macs"], r["tinygrad_us"], r["espnn_us"],
              f" | {r['mem']:3s}/{scr} {r['tinygrad_maxdiff']:>3d},{r['espnn_maxdiff']:<3d} {r['kernels']}"), flush=True)

  tg, nn, macs = (sum(r[k]*r["count"] for r in results) for k in ("tinygrad_us", "espnn_us", "macs"))
  tot = fmt("total (all layers, weighted by count)", sum(r["count"] for r in results), macs, tg, nn, dp=1)
  print(f"{'-'*len(hdr)}\n{tot}\n({time.perf_counter()-st:.0f} s)")
  if args.json:
    meta = {k: vars(args)[k] for k in ("variant", "imgsz", "beam", "dual_core", "iters", "mem")}
    pathlib.Path(args.json).write_text(json.dumps(meta | {"espnn": f"{info} version={ver}", "layers": results}, indent=1))

if __name__ == "__main__": main()

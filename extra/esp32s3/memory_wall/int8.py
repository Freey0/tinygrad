"""A network of networks.py as int8, in plain tinygrad: how fast this gets is the compiler's work.

- A value is q * scale: q is int8, there is no zero point. The scale is any positive number, one for each channel.
- A conv is (sum(w * q) + b + half) >> shift, clipped to int8. All of its channels have the same shift, as the chip shifts 16 sums at once. The scales
  are in the weights: w = W * scale_in * 2**shift / scale_out, rounded to int8.
- ReLU, ReLU6 and hard sigmoid are a line and a clip: the line is in the weights too. If int8 goes higher than the clip, each channel has its limit.
- Hard swish and SiLU are x * gate(x), sigmoid is only the gate. The gate reads x with one scale for all channels: that is a factor for each channel.
- scale_out is how large the results of the channel get for the calibration images / 127, or more if a weight would not fit in int8. All channels of
  the result of the network have the same.
- An add has a factor for each channel of what it reads.
- shift is where the two errors, of rounding the result and of rounding the weights, are smallest together. The chip adds up 20 bits for each channel:
  up to a shift of 11 there is room for twice the largest result.
- b also takes away the mean error of its channel for the calibration images."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from tinygrad import Tensor, dtypes
from extra.esp32s3.espdl_bench.espdl_to_tinygrad import _lookup, _round_shift
from extra.esp32s3.memory_wall.networks import Network, Op

PIXEL = 1/58  # the networks read (pixel - 128) * PIXEL, that is close to what their checkpoints were trained with
TYPICAL = 40  # an int8 value that a conv reads
LINES = {"": (1, 0, np.inf), "relu": (1, 0, np.inf), "relu6": (1, 0, 6), "hardsigmoid": (1/6, 1/2, 1)}  # factor, offset, and where the clip is
GATE = 6/127  # the scale of what a gate reads
REACH = {"hardswish": 3, "silu": 6, "sigmoid": 6}  # below -REACH the gate is 0

@dataclass
class Int8Op:
  shift:int = 0
  w:Tensor|None = None      # int8, OIHW
  b:Tensor|None = None      # int32
  limit:Tensor|None = None  # int8, the largest result of each channel
  gain:Tensor|None = None   # int8, for each channel: gain / 2**gain_shift is its scale / GATE, for an add: / the scale of the result
  gain_shift:int = 0
  more:Tensor|None = None   # the same for the second value of an add
  table:Tensor|None = None  # 127 * sigmoid, at the place that the int8 value has as uint8

  def sums(self, o:Op, x:Tensor) -> Tensor:
    assert self.w is not None
    return x.cast(dtypes.int32).permute(0, 3, 1, 2).conv2d(self.w, self.b, o.groups, o.stride, 1, o.pad).permute(0, 2, 3, 1)
  def gate(self, x:Tensor) -> Tensor:
    assert self.gain is not None
    y = x.cast(dtypes.int32) * self.gain
    if self.table is None: return _round_shift(y + (127 << self.gain_shift >> 1), self.gain_shift).relu()  # 127 * (x/6 + 1/2)
    return _lookup(self.table, _round_shift(y, self.gain_shift).bitcast(dtypes.uint8))
  def __call__(self, o:Op, x:Tensor, *more:Tensor) -> Tensor:  # NHWC
    match o.op:
      case "conv" | "fc":  # a fc reads one pixel
        y = _round_shift(self.sums(o, x), self.shift)
        if self.limit is not None: y = (y < self.limit).where(y, self.limit)  # minimum() is ~max(~y, ~limit), there are no vectors for that
        if self.gain is None: return y.relu() if o.act else y
        return self.gate(y) if o.act == "sigmoid" else _round_shift(y.cast(dtypes.int32) * self.gate(y), 7)
      case "pool": return _round_shift(x.cast(dtypes.int32).sum((1, 2), keepdim=True), self.shift)
      case "maxpool":
        y = x.contiguous().permute(0, 3, 1, 2).max_pool2d((o.k, o.k), o.stride, ceil_mode=True)  # or x is stored as the pool reads it: NCHW
        assert isinstance(y, Tensor)
        return y.permute(0, 2, 3, 1).contiguous()
      case "add":
        assert self.gain is not None and self.more is not None
        return _round_shift(x.cast(dtypes.int32) * self.gain + more[0].cast(dtypes.int32) * self.more, self.gain_shift)
      case "mul": return _round_shift(x.cast(dtypes.int32) * more[0], self.shift).contiguous()
      case _: return x.cat(*more, dim=3).contiguous()

class Int8Network:
  """x: int8, NHWC, pixel - 128. Gives an int8 value for each class"""
  def __init__(self, ops:list[Op], int8:list[Int8Op]):
    self.ops, self.int8, self.readers = ops, int8, [s for o in ops for s in o.src]
  def __call__(self, x:Tensor) -> Tensor:
    v = [x]
    for i, (o, q) in enumerate(zip(self.ops, self.int8), 1):
      y = q(o, *[v[s] for s in o.src])
      v.append(y.contiguous() if self.readers.count(i) > 1 else y)
    return v[-1].flatten(1)

def _tops(x:np.ndarray) -> np.ndarray:
  """how large the values of each channel get, without the largest thousandth. x: images, channels, pixels"""
  return np.percentile(x, 99.9, (0, 2))

def _factors(ratio:np.ndarray, most:float) -> tuple[Tensor, int]:
  """ratio as int8 / 2**shift, for each channel. most: the largest of all ratios with this shift"""
  shift = int(np.floor(np.log2(127 / most)))
  return Tensor(np.rint(ratio * 2.0**shift).astype(np.int8)).realize(), shift

def _quantize_conv(o:Op, w:np.ndarray, b:np.ndarray, s_in:np.ndarray, s_out:np.ndarray, want:np.ndarray, x:Tensor,
                   one_scale:bool) -> tuple[Int8Op, np.ndarray]:
  """want: the real sums, for each image, channel and pixel. x: what the conv reads for them. one_scale: for all channels"""
  factor, offset, limit = LINES.get(o.act, LINES[""])
  w, b, want = w*factor, b*factor + offset, want*factor + offset
  w = w * (s_in[:, None, None, None] if o.groups > 1 else s_in[None, :, None, None])
  largest = np.abs(w).reshape(len(w), -1).max(1)
  def out(k:int) -> np.ndarray:  # the scales, if the shift is k
    need = largest * 2.0**k/127
    return np.maximum(s_out, need.max() if one_scale else need)
  def error(k:int) -> float:  # of the result, rounded to s, and of the weights, rounded to s / 2**k, for the largest value
    s = out(k)
    return float(np.mean((s**2 + (s/2.0**k)**2 * w[0].size * TYPICAL**2) / (s_out*127)**2))
  new = Int8Op(min(range(1, 12), key=error))
  step = (s_out:=out(new.shift)) / 2.0**new.shift
  if (s_out*127 > limit).any(): new.limit = Tensor(np.minimum(np.rint(limit / s_out), 127).astype(np.int8)).realize()
  b, want = np.rint(b / step), want / step[:, None]
  new.w, new.b = Tensor(np.rint(w / step[:, None, None, None]).astype(np.int8)).realize(), Tensor(b.astype(np.int32)).realize()
  got = new.sums(o, x).permute(0, 3, 1, 2).numpy().reshape(want.shape)
  # what a ReLU removes, or the clip, has no error
  use = (want < np.minimum(limit/step, 127 * 2**new.shift)[:, None]) & (want > (0 if o.act in LINES and o.act else -128 * 2**new.shift))
  new.b = Tensor((b + np.rint(((want - got) * use).sum((0, 2)) / np.maximum(use.sum((0, 2)), 1))).astype(np.int32)).realize()
  return new, s_out

def quantize(n:Network, samples:np.ndarray) -> Int8Network:
  """samples: the calibration images, as int8 like the input"""
  sums = dict[int, Tensor]()
  vals = n(Tensor(samples.astype(np.float32) * PIXEL).permute(0, 3, 1, 2), sums)
  Tensor.realize(*vals, *sums.values())
  last = {len(n.ops), *(n.ops[-1].src if n.ops[-1].op == "pool" else ())}  # one scale for all of their channels
  tops = list[np.ndarray]()
  for i, v in enumerate(vals):
    top = _tops(v.abs().reshape(len(samples), v.shape[1], -1).numpy().astype(np.float64))
    most = top.max() or 1.0
    # a channel that is almost never used is no better than the others
    tops.append(np.full_like(top, most) if i in last else np.maximum(top, most/64))
  scale, q, ret = [np.full(3, PIXEL)], [Tensor(samples)], list[Int8Op]()
  for i, o in enumerate(n.ops, 1):
    s_in, s_out, new = scale[o.src[0]], tops[i]/127, Int8Op()
    match o.op:
      case "maxpool": s_out = s_in
      case "cat": s_out = np.concatenate([scale[s] for s in o.src])
      case "pool" | "mul":  # the sum of all pixels, or a product. The shift is a part of the scale
        exact = s_in / n.shapes[o.src[0]][1]**2 if o.op == "pool" else s_in * scale[o.src[1]]
        new.shift = max(0, int(np.ceil(np.log2((s_out/exact).max()))))
        s_out = exact * 2.0**new.shift
      case "add":
        ratios = [scale[s]/s_out for s in o.src]
        (new.gain, new.gain_shift), (new.more, _) = [_factors(r, np.max(ratios)) for r in ratios]
      case "conv" | "fc":
        want = sums[i].numpy().reshape(len(samples), o.out, -1).astype(np.float64)
        if (reach:=REACH.get(o.act)) is not None:
          top = np.maximum(_tops(want), np.minimum(_tops(-want), reach))
          s_out = np.maximum(top, top.max()/64) / 127
        new, s_out = _quantize_conv(o, *n.weights(o), s_in, s_out, want, q[o.src[0]], i in last)
        if reach is not None:
          new.gain, new.gain_shift = _factors(s_out/GATE, np.max(s_out/GATE))
          if o.act != "hardswish": new.table = Tensor(np.roll(np.rint(127 / (1 + np.exp(-np.arange(-128, 128)*GATE))), 128).astype(np.int8)).realize()
          s_out = np.full(o.out, 1/127) if o.act == "sigmoid" else s_out * 128/127
    ret.append(new)
    scale.append(s_out)
    q.append(new(o, *[q[s] for s in o.src]).realize())
  return Int8Network(n.ops, ret)

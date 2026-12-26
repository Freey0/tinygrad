"""The reference models of MLPerf Tiny as int8 networks in plain tinygrad.

The closed division allows any number format for the reference weights, if only they and the calibration samples go into its calculation, and wants
the method published. This is the method:
- A value is q * scale: q is int8, the scale is any positive number, and there is no zero point. One scale for all channels is enough for these six
  models, but not for networks like EfficientNet: the channels of their depthwise convs have very different sizes, there each needs its own.
- A layer is (sum(w * q) + b + half) >> shift, clipped to int8. All of its channels have the same shift, as the chip shifts 16 sums at once. The
  scales go into w, so they do not have to be powers of two: w = W * scale_in * 2**shift / scale_out, rounded to int8.
- scale_out is the largest result on the calibration samples / 127. What an ADD reads and writes has the same scale. Without samples the batchnorms of
  the reference say how large the results are: mean + 6 deviations.
- shift is the one with which the largest w of the layer comes closest to 127, as a ratio. If that is more than 127, scale_out is larger. Before an
  ADD scale_out is fixed: there it is the largest shift with which w fits.
- b also takes away the mean error of its channel on the calibration samples."""
from __future__ import annotations
import hashlib, math, pathlib, struct
from dataclasses import dataclass, replace
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.nn.onnx import PBBufferedReader
from extra.esp32s3.espdl_bench.espdl_to_tinygrad import Table

@dataclass
class Layer:
  op:str                                        # conv, fc, add, pool (the mean of each channel) or softmax
  src:list[int]                                 # numbers of the values that it reads
  dst:int
  w:np.ndarray|None = None                      # OIHW or OI
  b:np.ndarray|None = None
  relu:bool = False
  stride:tuple[int, int] = (1, 1)
  pads:tuple[int, int, int, int] = (0, 0, 0, 0) # left, right, top, bottom
  groups:int = 1
  top:float|None = None                         # the largest result that the batchnorm expects
  shift:int = 0
  def __call__(self, x:Tensor, w:Tensor, b:Tensor) -> Tensor:  # NHWC, the sums of a conv or fc
    if self.op == "fc": return x.flatten(1).linear(w.T, b)
    return x.permute(0, 3, 1, 2).conv2d(w, b, self.groups, self.stride, 1, self.pads).permute(0, 2, 3, 1)

@dataclass
class Model:
  shape:tuple[int, ...]                         # of the input
  src:int
  dst:int
  layers:list[Layer]
  scale:dict[int, float]                        # of each value. Only if it is quantized

# *** the files ***

def _reader(b:bytes) -> PBBufferedReader: return PBBufferedReader(Tensor(b, device="CPU"))

def _proto(b:bytes) -> dict[int, list]:  # the values of each field: numbers, 8 or 4 bytes, or bytes after their length
  r, ret = _reader(b), dict[int, list]()
  while r.tell() < len(b):
    tag = r.decode_varint()
    ret.setdefault(tag >> 3, []).append(r.decode_varint() if tag & 7 == 0 else r.read({1: 8, 5: 4}.get(tag & 7) or r.decode_varint()))
  return ret

def variables(path:pathlib.Path) -> dict[str, np.ndarray]:
  """The float variables of a TensorFlow SavedModel. Its index is a table of leveldb: blocks of (key, value), a key only has what is new in it"""
  index, data = path.with_suffix(".index").read_bytes(), path.with_suffix(".data-00000-of-00001").read_bytes()
  def block(r:PBBufferedReader) -> list[tuple[str, bytes]]:  # r is at its handle: where it is, and its size
    at, size, key, ret = r.decode_varint(), r.decode_varint(), b"", []
    end = size - 4 - 4*struct.unpack_from("<I", index, at + size - 4)[0]
    r = _reader(index[at:at+end])
    while r.tell() < end:
      same, new, n = r.decode_varint(), r.decode_varint(), r.decode_varint()
      key = key[:same] + r.read(new)
      ret.append((key.decode(), r.read(n)))
    return ret
  foot, ret = _reader(index[-48:]), {}
  for _ in range(2): foot.decode_varint()  # the handle of the blocks with statistics. The next one is that of the list of blocks
  for key, val in [kv for _, handle in block(foot) for kv in block(_reader(handle))]:
    if key and "OPTIMIZER" not in key and (e:=_proto(val)).get(1) == [1]:  # DT_FLOAT, and not what the training had for it
      dims = [_proto(d).get(1, [0])[0] for d in _proto(e[2][0]).get(2, [])]
      ret[key.split("/.ATTRIBUTES")[0]] = np.frombuffer(data, np.float32, e[5][0]//4, e.get(4, [0])[0]).reshape(dims).astype(np.float64)
  return ret

def _same(n:int, k:int, stride:int) -> tuple[int, int]:  # TensorFlow's padding, more of it at the end
  total = max((-(-n//stride) - 1)*stride + k - n, 0)
  return total//2, total - total//2

def _fold(w:np.ndarray, b:np.ndarray|float, gamma:np.ndarray, beta:np.ndarray, moving_mean:np.ndarray,
          moving_variance:np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """A conv and the batchnorm after it as one conv"""
  gain = gamma / np.sqrt(moving_variance + 1e-3)
  return w * gain[:, None, None, None], (b - moving_mean)*gain + beta

# the operators of TFLite with weights: how to get OIHW from the layout of TFLite, and from that of Keras
CONV, DEPTHWISE, FC = 3, 4, 9
AXES = {CONV: ((0, 3, 1, 2), (3, 2, 0, 1)), DEPTHWISE: ((3, 0, 1, 2), (2, 3, 0, 1)), FC: ((0, 1), (1, 0))}

def load(tflite:pathlib.Path, saved_model:pathlib.Path|None=None) -> Model:
  """The graph is in the .tflite file. The weights are too, or in the SavedModel with a batchnorm after each conv"""
  root = Table(buf:=memoryview(tflite.read_bytes()), struct.unpack_from("<I", buf, 0)[0])
  graph, codes = root.tables(2)[0], [max(c.num(0, "b"), c.num(3, "i")) for c in root.tables(1)]
  tensors, buffers = graph.tables(0), root.tables(4)
  def shape(i:int) -> tuple[int, ...]: return tuple(int(x) for x in tensors[i].nums(0, np.int32))
  def const(i:int) -> np.ndarray: return buffers[tensors[i].num(2, "I")].nums(0, np.uint8).view(np.float32).reshape(shape(i)).astype(np.float64)
  var = variables(saved_model / "variables/variables") if saved_model else {}
  # its layers with weights by number: a conv, its batchnorm, the next conv, ..
  by_number = iter([{k.split("/")[1]: v for k, v in var.items() if k.startswith(f"layer_with_weights-{i}/")} for i in range(len(var))])
  layers, same_as = list[Layer](), dict[int, int]()
  for o in graph.tables(3):
    code, opt = codes[o.num(0, "I")], o.table(4)
    ins, dst = [same_as.get(i, i) for i in o.nums(1, np.int32).tolist()], int(o.nums(2, np.int32)[0])
    match code:
      case 0: layers.append(Layer("add", ins, dst, relu=opt is not None and opt.num(0, "b") == 1))
      case 1: layers.append(Layer("pool", ins, dst, stride=(shape(ins[0])[1], shape(ins[0])[2])))
      case 22: same_as[dst] = ins[0]  # RESHAPE
      case 25: layers.append(Layer("softmax", ins, dst))
      case 3 | 4 | 9:
        assert opt is not None
        if not var: w, b, top = const(ins[1]).transpose(AXES[code][0]), const(ins[2]), None
        else:
          v, top = next(by_number), None
          w, b = v["depthwise_kernel" if code == DEPTHWISE else "kernel"].transpose(AXES[code][1]), v["bias"]
          if code != FC:
            w, b = _fold(w, b, **(bn:=next(by_number)))
            top = float((bn["beta"] + 6*np.abs(bn["gamma"])).max())
        l = Layer("fc" if code == FC else "conv", ins[:1], dst, w, b, opt.num(0 if code == FC else code, "b") == 1, top=top)
        if code != FC:
          (_, h, wd, _), l.stride, l.groups = shape(ins[0]), (opt.num(2, "i"), opt.num(1, "i")), 1 if code == CONV else len(w)
          if opt.num(0, "b") == 0: l.pads = (*_same(wd, w.shape[3], l.stride[1]), *_same(h, w.shape[2], l.stride[0]))
        layers.append(l)
      case _: raise NotImplementedError(f"operator {code} of TFLite")
  src, out = int(graph.nums(1, np.int32)[0]), int(graph.nums(2, np.int32)[0])
  return Model(shape(src), src, same_as.get(out, out), layers, {})

def load_sww(h5:pathlib.Path) -> Model:
  """The streaming wakeword, it reads 30 frames of 40 features. Its float weights are only in this HDF5 file, as plain arrays at these places"""
  raw = h5.read_bytes()
  assert hashlib.sha256(raw).hexdigest().startswith("b0f267a8"), "in another file they are at other places"
  def at(place:int, *shape:int) -> np.ndarray: return np.frombuffer(raw, np.float32, math.prod(shape), place).reshape(shape).astype(np.float64)
  layers = list[Layer]()
  # a depthwise conv over k frames, and one of 1x1 with a batchnorm
  for k, n, out, depthwise, conv, norm in ((3, 40, 128, 51212, 55952, 34056), (5, 128, 128, 239240, 78888, 39384),
                                           (10, 128, 128, 244256, 146880, 44752), (15, 128, 32, 252160, 214872, 50304)):
    w, b = _fold(at(conv, n, out).T[:, :, None, None], 0, *at(norm, 4, out))
    layers.append(Layer("conv", [i:=len(layers)], i+1, at(depthwise, k, n).T[:, None, :, None], np.zeros(n), groups=n))
    layers.append(Layer("conv", [i+1], i+2, w, b, relu=True))
  return Model((1, 30, 1, 40), 0, 10, [*layers, Layer("fc", [8], 9, at(50816, 32, 3).T, at(51200, 3)), Layer("softmax", [9], 10)], {})

# *** float, for the calibration and to compare ***

def run_float(m:Model, x:np.ndarray, sums:dict[int, np.ndarray]|None=None) -> dict[int, np.ndarray]:
  """All values. sums: gets those of the convs and fcs from before the relu"""
  v = {m.src: Tensor(x.astype(np.float32))}
  for l in m.layers:
    a = v[l.src[0]]
    if l.w is not None and l.b is not None:
      y = l(a, Tensor(l.w.astype(np.float32)), Tensor(l.b.astype(np.float32))).realize()
      if sums is not None: sums[l.dst] = y.numpy()
    else: y = a + v[l.src[1]] if l.op == "add" else a.mean((1, 2)) if l.op == "pool" else a.softmax(-1)
    v[l.dst] = (y.relu() if l.relu else y).realize()
  return {k: t.numpy() for k, t in v.items()}

# *** int8 ***

def _narrow(l:Layer, x:Tensor) -> Tensor:
  y = ((x + (1 << l.shift >> 1)) >> l.shift).clamp(-128, 127).cast(dtypes.int8)
  return y.relu() if l.relu else y

def quantize(m:Model, scale:float, samples:np.ndarray|None=None) -> Model:
  """scale: of the input. samples: the calibration set, as int8 with this scale"""
  sums = dict[int, np.ndarray]()
  real = run_float(m, samples.astype(np.float32) * scale, sums) if samples is not None else {}
  top, tied = dict[int, float](), {l.dst: {l.dst} for l in m.layers}  # the largest value, and the values that have the same scale
  for l in m.layers:
    top[l.dst] = float(np.abs(real[l.dst]).max()) if real else l.top if l.top is not None else top[l.src[0]]
    if l.op == "add":
      group = set[int]().union(*(tied[i] for i in (*l.src, l.dst)))
      for i in group: tied[i] = group
  ret, q = Model(m.shape, m.src, m.dst, [], {m.src: scale}), {m.src: samples}
  for l in m.layers:
    s_in, s_out, shift, w, b = ret.scale[l.src[0]], max(top[i] for i in tied[l.dst]) / 127, 0, None, None
    if l.op == "add": assert s_in == ret.scale[l.src[1]] == s_out, "an ADD needs one scale for what it reads and writes"
    elif l.op == "pool":
      n = l.stride[0]*l.stride[1]
      shift = max(0, math.ceil(math.log2(n * s_out / s_in)))
      s_out = s_in * 2**shift / n
    elif l.w is not None and l.b is not None:
      step = float(np.abs(l.w).max()) * s_in / 127  # of the sums: with a smaller one the weights do not fit in int8
      if any(x.op == "softmax" and x.src[0] == l.dst for x in m.layers): s_out = step
      else:
        k = math.log2(s_out / step)  # the shift with which the largest weight is 127
        shift = max(1, math.floor(k) if len(tied[l.dst]) > 1 else round(k))
        if shift > k: s_out = step * 2**shift
        step = s_out / 2**shift
      w, b = np.rint(l.w * s_in / step), np.rint(l.b / step)
      if samples is not None:
        got = l(Tensor(q[l.src[0]]).cast(dtypes.int32), Tensor(w.astype(np.int8)), Tensor(b.astype(np.int32))).numpy()
        b += np.rint((sums[l.dst] / step - got).mean(tuple(range(got.ndim - 1))))
    ret.layers.append(new:=replace(l, w=w, b=b, shift=shift))
    ret.scale[l.dst] = s_out
    if samples is not None:
      at = Int8Model(Model(m.shape, m.src, l.dst, [new], ret.scale))
      q[l.dst] = at.values({i: Tensor(q[i]) for i in l.src})[l.dst].numpy()
  return ret

class Int8Model:
  """x: int8, the input / its scale. Gives the classes as float, or an int8 value that has to be multiplied by its scale"""
  def __init__(self, m:Model):
    self.m = m
    self.w = {l.dst: (Tensor(l.w.astype(np.int8)).realize(), Tensor(l.b.astype(np.int32)).realize()) for l in m.layers
              if l.w is not None and l.b is not None}
  def values(self, v:dict[int, Tensor]) -> dict[int, Tensor]:
    for l in self.m.layers:
      a = v[l.src[0]]
      match l.op:
        case "add": y = _narrow(l, a.cast(dtypes.int32) + v[l.src[1]])
        case "pool": y = _narrow(l, a.cast(dtypes.int32).sum((1, 2)))
        case "softmax": y = (a.float() * self.m.scale[l.src[0]]).softmax(-1)
        case _:
          y = l(a.cast(dtypes.int32), *self.w[l.dst])
          if l.shift: y = _narrow(l, y)  # the sums of the last layer stay as they are, only the softmax reads them
      v[l.dst] = y
    return v
  def __call__(self, x:Tensor) -> Tensor: return self.values({self.m.src: x})[self.m.dst]

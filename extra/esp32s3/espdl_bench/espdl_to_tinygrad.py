"""ESP-DL models (.espdl) in tinygrad: a reader for the file and a plain translation of its operators, with the layers of
tinygrad.nn where it has them.

The translation only says what the operators mean: the same weights and the same integer arithmetic as ESP-DL (power-of-two scales, round half up,
NHWC), so the outputs are equal byte for byte, except where a model calculates in float. `.contiguous()` says which values are stored between the
operators, and in which order. All else about speed is the compiler's work."""
from __future__ import annotations
import math, pathlib, struct
from dataclasses import dataclass, field
from typing import Any
import numpy as np
from collections import Counter
from tinygrad import Tensor, dtypes, nn
from tinygrad.dtype import _from_np_dtype

# *** the file: a flatbuffer, its schema is esp-dl/fbs_loader/espdl.fbs ***

FLOAT, INT8, INT16 = 1, 3, 5
NP_DTYPE:dict[int, Any] = {1: np.float32, 2: np.uint8, 3: np.int8, 4: np.uint16, 5: np.int16, 6: np.int32, 7: np.int64, 9: np.bool_, 11: np.float64,
                           12: np.uint32, 13: np.uint64}

class Table:
  def __init__(self, b:memoryview, p:int): self.b, self.p, self.vtable = b, p, p - struct.unpack_from("<i", b, p)[0]
  def _field(self, i:int) -> int:
    if (o:=4 + 2*i) >= struct.unpack_from("<H", self.b, self.vtable)[0]: return 0
    return struct.unpack_from("<H", self.b, self.vtable + o)[0]
  def _deref(self, p:int) -> int: return p + struct.unpack_from("<I", self.b, p)[0]
  def _vec(self, i:int) -> tuple[int, int]:
    if not (o:=self._field(i)): return 0, 0
    return (r:=self._deref(self.p + o)) + 4, struct.unpack_from("<I", self.b, r)[0]
  def num(self, i:int, fmt:str): return struct.unpack_from("<" + fmt, self.b, self.p + o)[0] if (o:=self._field(i)) else 0
  def table(self, i:int) -> Table|None: return Table(self.b, self._deref(self.p + o)) if (o:=self._field(i)) else None
  def _refs(self, i:int) -> list[int]:
    start, n = self._vec(i)
    return [self._deref(p) for p in range(start, start + 4*n, 4)]
  def tables(self, i:int) -> list[Table]: return [Table(self.b, r) for r in self._refs(i)]
  def nums(self, i:int, dtype) -> np.ndarray: return np.frombuffer(self.b, dtype, v[1], v[0]) if (v:=self._vec(i))[1] else np.zeros(0, dtype)
  def string(self, i:int) -> str: return bytes(self.b[(v:=self._vec(i))[0]:v[0] + v[1]]).decode()
  def strings(self, i:int) -> list[str]:
    return [bytes(self.b[r+4:r+4+struct.unpack_from("<I", self.b, r)[0]]).decode() for r in self._refs(i)]

@dataclass
class Value:  # a tensor: its real value is data * 2**exp
  name:str
  dims:tuple[int, ...]
  dt:int
  exps:list[int]
  data:np.ndarray|None = None
  def const(self) -> np.ndarray:
    assert self.data is not None
    return self.data[:math.prod(self.dims)].reshape(self.dims)
  @property
  def exp(self) -> int: return self.exps[0]
  @property
  def bits(self) -> int: return {INT8: 8, INT16: 16}.get(self.dt, 32)
  @property
  def nbytes(self) -> int: return math.prod(self.dims) * np.dtype(NP_DTYPE[self.dt]).itemsize

@dataclass
class Node:
  op:str
  name:str
  inputs:list[str]
  outputs:list[str]
  attrs:dict[str, Any] = field(default_factory=dict)

def _read_tensor(t:Table) -> Value:
  dims, dt, data = tuple(int(x) for x in t.nums(0, np.int64)), t.num(1, "i"), None
  start, n = t._vec(8)  # 16 byte aligned raw data, or one of the typed lists
  if n: data = np.frombuffer(t.b, NP_DTYPE[dt], n*16 // np.dtype(NP_DTYPE[dt]).itemsize, start)
  else:
    for i, d in ((2, np.float32), (3, np.int32), (5, np.int64), (11, np.float64)):
      if data is None and t._vec(i)[1]: data = t.nums(i, d).astype(NP_DTYPE[dt])
  return Value(t.string(6), dims, dt, [int(x) for x in t.nums(13, np.int64)], data)

def _read_info(v:Table) -> Value:
  dims, dt = (), 0
  if (ty:=v.table(1)) is not None and ty.num(0, "B") == 1 and (tt:=ty.table(1)) is not None:
    dt = tt.num(0, "i")
    if (shape:=tt.table(1)) is not None: dims = tuple(dim.num(1, "q") for d in shape.tables(0) if (dim:=d.table(0)) is not None)
  return Value(v.string(0), dims, dt, [int(x) for x in v.nums(3, np.int64)])

def _read_attr(a:Table) -> Any:
  match a.num(3, "i"):
    case 1: return a.num(4, "f")
    case 2: return a.num(5, "q")
    case 3: return a.string(6)
    case 4: return _read_tensor(t) if (t:=a.table(7)) is not None else None
    case 6: return a.nums(10, np.float32).tolist()
    case 7: return a.nums(11, np.int64).tolist()
    case 8: return a.strings(12)
  return None

class Model:
  def __init__(self, path:pathlib.Path|str):
    raw = pathlib.Path(path).read_bytes()
    if raw[:4] != b"EDL2" or struct.unpack_from("<I", raw, 4)[0] != 0: raise ValueError(f"{path} is not an unencrypted .espdl file")
    body = memoryview(raw)[16:]
    if (g:=Table(body, struct.unpack_from("<I", body, 0)[0]).table(7)) is None: raise ValueError(f"{path} has no graph")
    self.nodes = [Node(n.string(3), n.string(2), n.strings(0), n.strings(1), {a.string(0): _read_attr(a) for a in n.tables(5)}) for n in g.tables(0)]
    self.weights = {x.name: x for x in map(_read_tensor, g.tables(2))}
    self.inputs, self.outputs = [_read_info(x) for x in g.tables(4)], [_read_info(x) for x in g.tables(5)]
    self.values = {x.name: x for x in [*map(_read_info, g.tables(6)), *self.inputs, *self.outputs]} | self.weights

# *** the operators ***

def _round_shift(x:Tensor, shift:int, bits:int=8) -> Tensor:
  """(x + half) >> shift, saturated: how ESP-DL gets from a sum to the scale of the output."""
  out, lim = dtypes.int8 if bits == 8 else dtypes.int16, 1 << (bits-1)
  if shift >= 8*x.dtype.itemsize: return x.zeros_like().cast(out)  # every x is less than half of 2**shift
  return ((x + (1 << (shift-1))) >> shift if shift > 0 else x << -shift).clamp(-lim, lim - 1).cast(out)

def _lookup(table:Tensor, x:Tensor) -> Tensor:
  """table[x] as one load for each value: the kernel that calculates x can do it too. For table[x], x is compared with the position of every entry,
  so it has to be stored first"""
  return Tensor(table.uop.index(x.uop))

def _filters(w:Value, groups:int) -> np.ndarray:
  """The file has HWC filters in groups of 16 (int16: 8) output channels, interleaved. The rest that fills no group is one filter after another."""
  h, wd, c, n = w.dims if len(w.dims) == 4 else (1, 1, *w.dims)
  if groups > 1: c, n = 1, c  # depthwise
  data, lanes, out, off = w.const().reshape(-1), 128 // w.bits, [], 0
  for i in range(0, n, lanes):
    k = min(lanes, n - i)
    part, off = data[off:off + h*wd*c*k], off + h*wd*c*k
    out.append(part.reshape(h, wd, c, k) if k == lanes or groups > 1 else part.reshape(k, h, wd, c).transpose(1, 2, 3, 0))
  return np.concatenate(out, 3).transpose(3, 2, 0, 1)  # OIHW

VIEWS = ("Reshape", "Transpose", "Slice", "Split", "Concat", "Flatten", "Squeeze", "Unsqueeze", "Resize", "StreamingCache")
TABLES = ("Swish", "Sigmoid", "LUT")
class Graph:
  """Call it with the inputs by name, it returns the outputs by name. A streaming model also keeps something for its next run: that is in `states`,
  zeros at first, and comes in with the inputs and leaves with the outputs."""
  def __init__(self, m:Model, device:str="CPU"):
    self.m, self.device, self.params, self.states = m, device, dict[str, Tensor](), dict[str, Value]()
    for n in m.nodes:
      x = m.values[n.inputs[0]] if n.op == "StreamingCache" else m.values[n.outputs[1]] if n.op == "GRU" else None
      if x is None: continue
      dims = tuple(n.attrs["window_size"] - 1 if n.op == "StreamingCache" and i == n.attrs["frame_axis"] else d for i, d in enumerate(x.dims))
      self.states[n.name + ".state"] = Value(n.name + ".state", dims, x.dt, x.exps)

  def __call__(self, inputs:dict[str, Tensor]) -> dict[str, Tensor]:
    # the slices of a value are different parts of it, that is like one reader
    vals, readers = dict(inputs), Counter(i for i, _ in {(i, n.op if n.op == "Slice" else n.name) for n in self.m.nodes for i in n.inputs})
    # what more than one operator reads is stored. So are the parts of a concat that come from tables: one loop can not do them, each has its own table
    parts = {i for n in self.m.nodes if n.op == "Concat" for i in n.inputs}
    stored = {i for i, c in readers.items() if c > 1} | {o for n in self.m.nodes if n.op in TABLES for o in n.outputs if o in parts}
    for n in self.m.nodes:
      if (fxn:=getattr(self, "op_" + n.op, None)) is None: raise NotImplementedError(f"ESP-DL operator {n.op}")
      # an input that is not computed here is a constant, the operator gets its name
      ret = fxn(n, *[vals.get(i, i) for i in n.inputs], *([vals[n.name + ".state"]] if n.name + ".state" in self.states else []))
      vals.update((o, r.contiguous() if o in stored and n.op not in VIEWS else r)
                  for o, r in zip([*n.outputs, n.name + ".state"], ret if isinstance(ret, list) else [ret]))
    for o in [*self.m.outputs, *self.states.values()]: assert vals[o.name].shape == o.dims, f"{o.name}: {vals[o.name].shape} is not {o.dims}"
    return {o.name: vals[o.name] for o in [*self.m.outputs, *self.states.values()]}

  def param(self, name:str, a:np.ndarray) -> Tensor:
    if name not in self.params: self.params[name] = Tensor(np.ascontiguousarray(a), device=self.device).realize()
    return self.params[name]
  def const(self, name:str) -> np.ndarray: return self.m.weights[name].const()
  def tensor(self, x:Tensor|str) -> Tensor: return self.param(x, self.const(x)) if isinstance(x, str) else x
  def ints(self, name:str) -> list[int]: return [int(x) for x in self.const(name).reshape(-1)]
  def exp(self, name:str) -> int: return self.m.values[name].exp
  def rescale(self, n:Node, x:Tensor, exp:int) -> Tensor: return _round_shift(x, self.exp(n.outputs[0]) - exp, self.m.values[n.outputs[0]].bits)
  def moves(self, n:Node, srcs:list[str]) -> None:
    for s in srcs: assert self.exp(s) == self.exp(n.outputs[0]), f"{n.op} {n.name} also changes the scale"

  # *** layers with weights: the ones of tinygrad.nn ***

  def _layer(self, n:Node, layer:nn.Conv2d|nn.Linear, x:Tensor, w:np.ndarray, bias:str|None) -> Tensor:
    # the product of two int8 is an int8 in tinygrad: int32 before the layer. ESP-DL adds in 40 bits: int64 where the largest possible sum needs it
    top = int(np.abs(w.astype(np.int64)).reshape(w.shape[0], -1).sum(1).max()) << (8*x.dtype.itemsize - 1)
    b = None if bias is None else self.const(bias).reshape(-1).astype(np.int64)
    wide = top + (0 if b is None else int(np.abs(b).max())) >= 2**31
    layer.weight = self.param(n.inputs[1], w)
    layer.bias = None if bias is None or b is None else self.param(bias, b.astype(np.int32) if np.abs(b).max() < 2**31 else b)
    x = x.cast(dtypes.int64 if wide else dtypes.int32)
    y = layer(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1) if isinstance(layer, nn.Conv2d) else layer(x)  # ESP-DL has NHWC
    y = self.rescale(n, y, self.exp(n.inputs[0]) + self.exp(n.inputs[1]))
    return y.relu() if n.attrs.get("activation") == "Relu" else y
  def op_Conv(self, n:Node, x:Tensor, w:str, b:str|None=None) -> Tensor:
    a, (top, left, bottom, right), f = n.attrs, n.attrs["pads"] or (0, 0, 0, 0), _filters(self.m.weights[w], n.attrs["group"])
    conv = nn.Conv2d(f.shape[1]*a["group"], f.shape[0], f.shape[2:], a["strides"], (left, right, top, bottom), a["dilations"], a["group"],
                     b is not None)
    return self._layer(n, conv, x, f, b)
  def op_Gemm(self, n:Node, x:Tensor, w:str, b:str|None=None) -> Tensor:
    f = _filters(self.m.weights[w], 1)[:, :, 0, 0]
    return self._layer(n, nn.Linear(f.shape[1], f.shape[0], b is not None), x, f, b)
  def op_LayerNormalization(self, n:Node, x:Tensor, scale:str, bias:str) -> Tensor:
    if not dtypes.is_float(x.dtype): raise NotImplementedError("LayerNormalization of integers")
    norm = nn.LayerNorm(self.m.values[n.outputs[0]].dims[n.attrs["axis"]:], n.attrs["epsilon"])
    norm.weight, norm.bias = self.tensor(scale), self.tensor(bias)
    return norm(x.contiguous())

  # *** products and sums ***

  def op_MatMul(self, n:Node, x:Tensor, y:Tensor|str) -> Tensor:
    if isinstance(y, str): return self.op_Gemm(n, x.contiguous(), y)
    *batch, k, c = y.shape
    lanes = 16 // y.dtype.itemsize
    # ESP-DL multiplies with its convolution: "packed" says that y is laid out like the filters
    if n.attrs.get("input1_layout", "packed") == "packed":
      y, full, parts = y.reshape(-1, k*c), c - c % lanes, []
      if full: parts.append(y[:, :k*full].reshape(-1, full//lanes, k, lanes).permute(0, 2, 1, 3).reshape(-1, k, full))
      if c > full: parts.append(y[:, k*full:].reshape(-1, c - full, k).transpose(1, 2))
      y = parts[0].cat(*parts[1:], dim=2).reshape(*batch, k, c)
    else: x = x.contiguous()
    # a product reads the rows of x and the columns of y, or 8 or 16 columns at a time if they are shorter than that
    y = y.transpose(-1, -2).contiguous().transpose(-1, -2) if k >= lanes else y.contiguous()
    acc = dtypes.int32 if self.m.values[n.inputs[0]].dims[-1] << (8*(x.dtype.itemsize + y.dtype.itemsize) - 2) < 2**31 else dtypes.int64
    return self.rescale(n, x.cast(dtypes.int32).dot(y, dtype=acc), self.exp(n.inputs[0]) + self.exp(n.inputs[1]))
  def op_Mul(self, n:Node, a:Tensor|str, b:Tensor|str) -> Tensor:
    x, y = self.tensor(a), self.tensor(b)
    if dtypes.is_float(x.dtype): return x * y
    return self.rescale(n, x.cast(dtypes.int32) * y.cast(dtypes.int32), self.exp(n.inputs[0]) + self.exp(n.inputs[1]))
  # ESP-DL adds without a rescale, also where the exponents of the inputs and the output are different
  def op_Add(self, n:Node, a:Tensor|str, b:Tensor|str) -> Tensor:
    x, y = self.tensor(a), self.tensor(b)
    return x + y if dtypes.is_float(x.dtype) else _round_shift(x.cast(dtypes.int32) + y, 0, 8*x.dtype.itemsize)
  def op_Sub(self, n:Node, a:Tensor|str, b:Tensor|str) -> Tensor:
    x, y = self.tensor(a), self.tensor(b)
    return x - y if dtypes.is_float(x.dtype) else _round_shift(x.cast(dtypes.int32) - y, 0, 8*x.dtype.itemsize)
  def op_Div(self, n:Node, a:Tensor|str, b:Tensor|str) -> Tensor:
    x, y = self.tensor(a), self.tensor(b)
    if not dtypes.is_float(x.dtype): raise NotImplementedError("Div of integers")
    return x / y

  # *** functions of one value ***

  def op_RequantizeLinear(self, n:Node, x:Tensor, *_) -> Tensor:
    src, dst = self.m.values[n.inputs[0]], self.m.values[n.outputs[0]]
    if dst.dt == FLOAT: return x.float() * 2.0**src.exp
    if src.dt != FLOAT: y = self.rescale(n, x.cast(dtypes.int32), src.exp); return y.contiguous() if y.dtype.itemsize < x.dtype.itemsize else y
    lim = 1 << (dst.bits - 1)
    return (x * 2.0**-dst.exp + 0.5).floor().clamp(-lim, lim - 1).cast(_from_np_dtype(np.dtype(NP_DTYPE[dst.dt])))
  op_QuantizeLinear = op_DequantizeLinear = op_RequantizeLinear
  def _int8_table(self, n:Node, x:Tensor, fxn) -> Tensor:  # 256 bytes, the value for x is at the byte that x is
    if (lut:=n.attrs.get("lut")) is not None: t = (lut if isinstance(lut, Value) else self.m.weights[lut]).const().reshape(-1)
    else:
      real = np.arange(-128, 128).astype(np.float32) * np.float32(2.0**self.exp(n.inputs[0]))
      t = np.clip(np.floor(fxn(real) * np.float32(2.0**-self.exp(n.outputs[0])) + 0.5), -128, 127).astype(np.int8)
    return _lookup(self.param(n.name + ".lut", np.roll(t, 128)), x.bitcast(dtypes.uint8))
  def op_Swish(self, n:Node, x:Tensor, *_) -> Tensor: return self._int8_table(n, x, lambda v: v / (1 + np.exp(-v)))
  def op_Sigmoid(self, n:Node, x:Tensor, *_) -> Tensor: return self._int8_table(n, x, lambda v: 1 / (1 + np.exp(-v)))
  def op_LUT(self, n:Node, x:Tensor, *_) -> Tensor:  # int16: a table of every step-th value, the nearest entry
    t = (lut if isinstance(lut:=n.attrs["lut"], Value) else self.m.weights[lut]).const().reshape(-1)
    step = 65536 // (t.size - 1)
    return _lookup(self.param(n.name + ".lut", t), (x.cast(dtypes.int32) + 32768 + step // 2) // step)
  def op_PRelu(self, n:Node, x:Tensor, alpha:str) -> Tensor:
    wide, a = x.cast(dtypes.int32), self.param(alpha, self.const(alpha).reshape(-1))
    neg = self.rescale(n, wide * a, self.exp(n.inputs[0]) + self.exp(alpha))
    return (x < 0).where(neg, self.rescale(n, wide, self.exp(n.inputs[0])))
  def op_Sqrt(self, n:Node, x:Tensor) -> Tensor:
    if not dtypes.is_float(x.dtype): raise NotImplementedError("Sqrt of integers")
    return x.sqrt()
  def op_Softmax(self, n:Node, x:Tensor, *_) -> Tensor:
    axis = n.attrs["axis"]
    if x.dtype == dtypes.int8:
      t, wide = self.param(n.name + ".exp", np.exp(-np.arange(256, dtype=np.float32) * np.float32(2.0**self.exp(n.inputs[0])))), x.cast(dtypes.int32)
      p = _lookup(t, (wide.max(axis, keepdim=True).contiguous() - wide).cast(dtypes.uint8))
    else:
      real = x if dtypes.is_float(x.dtype) else x.float() * 2.0**self.exp(n.inputs[0])
      p = (real - real.max(axis, keepdim=True)).exp().contiguous()
    return p * (1 / p.sum(axis, keepdim=True))

  # *** streaming: the last argument is the state, the last result is the next one ***

  def op_StreamingCache(self, n:Node, x:Tensor, state:Tensor) -> list[Tensor]:  # the last frames of the runs before come first
    self.moves(n, n.inputs)
    y = state.cat(x.contiguous(), dim=(axis:=n.attrs["frame_axis"])).contiguous()
    return [y, y.shrink(tuple((d - (n.attrs["window_size"] - 1), d) if i == axis else None for i, d in enumerate(y.shape)))]
  def op_GRU(self, n:Node, x:Tensor, w:str, r:str, b:str, _lengths:str, h0:str, state:Tensor) -> list[Tensor]:
    hidden, gate, y = n.attrs["hidden_size"], n.attrs["gate_exponent"], self.m.values[n.outputs[0]]
    assert x.dtype == dtypes.int16 and n.attrs["linear_before_reset"] == 1 and self.const(w).shape[0] == 1 and not self.const(h0).any()
    def table(name:str, end:float, fxn):  # a float for each value that a gate's input can have, constant outside of -end to end
      last = int(end / 2.0**gate) + 1
      t = self.param(f"gru.{name}{gate}", fxn(np.arange(-last, last + 1) * 2.0**gate).astype(np.float32))
      return lambda i: _lookup(t, i.clamp(-last, last) + last)
    def np_sigmoid(v:np.ndarray) -> np.ndarray:
      pos = (1 / (1 + np.exp(-np.abs(v)))).astype(np.float32)
      return np.where(v < 0, 1 - pos, pos)
    sigmoid, tanh = table("sigmoid", 6.3, np_sigmoid), table("tanh", 3.5, np.tanh)
    def project(v:Tensor, exp:int, m:str, bias:int) -> Tensor:  # v times the matrices of z, r and the new state, int16 with the exponent of the gates
      p = _round_shift(v.cast(dtypes.int32).dot(self.param(m, self.const(m)[0]).T, dtype=dtypes.int64), gate - exp - self.exp(m), 16)
      add = self.param(f"{b}.{bias}", self.const(b).reshape(2, 3*hidden)[bias])
      return _round_shift(p.cast(dtypes.int32) + add, 0, 16).cast(dtypes.int32)
    xs, h, ys = project(x[:, 0], self.exp(n.inputs[0]), w, 0), state[0], []
    for t in range(y.dims[0]):
      xz, xr, xn = xs[t:t+1].split(hidden, dim=1)
      hz, hr, hn = project(h, y.exp, r, 1).split(hidden, dim=1)
      z = sigmoid(xz + hz)
      new = tanh((xn + sigmoid(xr + hr) * hn + 0.5).floor().cast(dtypes.int32))
      h = ((1 - z) * new * 2.0**-y.exp + z * h + 0.5).floor().clamp(-32768, 32767).cast(dtypes.int16)
      ys.append(h)
    return [ys[0].cat(*ys[1:]).reshape(y.dims), h.unsqueeze(0), h.unsqueeze(0)]

  # *** pooling ***

  def _average(self, n:Node, total:Tensor, count:int) -> Tensor:
    scale = np.float32(2.0**self.exp(n.inputs[0])) * np.float32(1.0 / count) * np.float32(2.0**-self.exp(n.outputs[0]))
    return (total.float() * float(scale) + 0.5).floor().clamp(-128, 127).cast(dtypes.int8)
  def op_AveragePool(self, n:Node, x:Tensor) -> Tensor:
    kernel = tuple(n.attrs["kernel_shape"])
    assert not any(n.attrs["pads"])
    return self._average(n, x.permute(0, 3, 1, 2).cast(dtypes.int32)._pool(kernel, tuple(n.attrs["strides"])).sum((-2, -1)).permute(0, 2, 3, 1),
                         math.prod(kernel))
  def op_GlobalAveragePool(self, n:Node, x:Tensor) -> Tensor:
    return self._average(n, x.cast(dtypes.int32).sum((1, 2), keepdim=True), math.prod(self.m.values[n.inputs[0]].dims[1:3]))
  def op_ReduceMean(self, n:Node, x:Tensor, axes:str) -> Tensor:
    ax, keep = tuple(self.ints(axes)), bool(n.attrs["keepdims"])
    if dtypes.is_float(x.dtype): return x.mean(ax, keepdim=keep)
    return self._average(n, x.cast(dtypes.int32).sum(ax, keepdim=keep), math.prod(self.m.values[n.inputs[0]].dims[i] for i in ax))
  def op_ReduceSum(self, n:Node, x:Tensor, axes:str) -> Tensor:
    if not dtypes.is_float(x.dtype): raise NotImplementedError("ReduceSum of integers")
    return x.sum(tuple(self.ints(axes)), keepdim=bool(n.attrs["keepdims"]))
  def op_MaxPool(self, n:Node, x:Tensor) -> Tensor:
    self.moves(n, n.inputs[:1])
    a, (top, left, bottom, right) = n.attrs, n.attrs["pads"]
    y = x.contiguous().permute(0, 3, 1, 2).max_pool2d(tuple(a["kernel_shape"]), a["strides"], a["dilations"], (left, right, top, bottom))
    assert isinstance(y, Tensor)
    return y.permute(0, 2, 3, 1).contiguous()

  # *** movement ***

  def op_Resize(self, n:Node, x:Tensor, roi:str, scales:str) -> Tensor:  # nearest, and it can change the scale
    (_, h, w, c), (sb, sc, sh, sw) = x.shape, self.ints(scales)
    assert sb == sc == 1 and n.attrs["mode"] == "nearest"
    if self.exp(n.inputs[0]) != self.exp(n.outputs[0]): x = self.rescale(n, x.cast(dtypes.int32), self.exp(n.inputs[0]))
    return x.contiguous().reshape(1, h, 1, w, 1, c).expand(1, h, sh, w, sw, c).reshape(1, h*sh, w*sw, c)
  def op_InsertZeros(self, n:Node, x:Tensor) -> Tensor:
    self.moves(n, n.inputs[:1])
    (_, h, w, c), (sh, sw), (oh, ow) = x.shape, n.attrs["stride"], n.attrs["output_padding"]
    y = x.contiguous().reshape(1, h, 1, w, 1, c).pad((None, None, (0, sh-1), None, (0, sw-1), None)).reshape(1, h*sh, w*sw, c)
    return y[:, :h*sh - (sh-1) + oh, :w*sw - (sw-1) + ow]
  def op_Concat(self, n:Node, *xs:Tensor) -> Tensor:
    self.moves(n, n.inputs)
    y = xs[0].cat(*xs[1:], dim=n.attrs["axis"])
    return y.contiguous() if len(xs) > 3 else y  # a kernel with more inputs than that is not merged with the next one: what it stores is int8
  def op_Split(self, n:Node, x:Tensor, sizes:str) -> list[Tensor]:
    self.moves(n, n.inputs[:1])
    return list(x.split(self.ints(sizes), dim=n.attrs["axis"]))
  def op_Reshape(self, n:Node, x:Tensor, shape:str) -> Tensor:
    self.moves(n, n.inputs[:1])
    return x.reshape([x.shape[i] if s == 0 and not n.attrs.get("allowzero") else s for i, s in enumerate(self.ints(shape))])
  def op_Squeeze(self, n:Node, x:Tensor, axes:str) -> Tensor:
    self.moves(n, n.inputs[:1])
    return x.squeeze(tuple(self.ints(axes)))
  def op_Unsqueeze(self, n:Node, x:Tensor, axis:str) -> Tensor:
    self.moves(n, n.inputs[:1])
    return x.unsqueeze(self.ints(axis)[0])
  def op_Flatten(self, n:Node, x:Tensor) -> Tensor:
    self.moves(n, n.inputs[:1])
    return x.reshape(math.prod(x.shape[:n.attrs["axis"]]), -1)
  def op_Transpose(self, n:Node, x:Tensor) -> Tensor:
    self.moves(n, n.inputs[:1])
    y = x.permute(*(perm:=tuple(i % x.ndim for i in n.attrs["perm"])))
    return y.contiguous() if perm == (0, 2, 3, 1) else y  # to the order that a convolution reads
  def op_Slice(self, n:Node, x:Tensor, starts:str, ends:str, axes:str, steps:str) -> Tensor:
    self.moves(n, n.inputs[:1])
    idx = [slice(None)] * x.ndim
    for s, e, a, k in zip(*map(self.ints, (starts, ends, axes, steps))): idx[a] = slice(s, min(e, x.shape[a]), k)
    return x[tuple(idx)]

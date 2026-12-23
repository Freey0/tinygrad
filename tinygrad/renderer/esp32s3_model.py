"""What the compiler does with all kernels of a model on an ESP32-S3, once it is known which data never changes: when a model is exported, and for
TinyJit(prune=True). Kernels are joined and split, weights get the memory layout that their kernel reads consecutively, and the kernels are told which
sums fit in the vector accumulator with these weights."""
import hashlib, itertools
from dataclasses import replace
from functools import partial
from typing import Callable, Container, Iterable, cast
import numpy as np
from tinygrad.codegen import to_program
from tinygrad.codegen.simplify import pm_flatten_range, pm_load_collapse, pm_split_ranges
from tinygrad.device import Buffer
from tinygrad.dtype import DType, _to_np_dtype, dtypes
from tinygrad.helpers import dedup, partition, prod, round_up
from tinygrad.renderer.esp32s3 import ESP32S3Renderer, LANE_MAX, LANES, PIECE_MAX, fits_lanes, lane_count, value_bounds
from tinygrad.tensor import Tensor
from tinygrad.uop.ops import Ops, PatternMatcher, UOp, graph_rewrite
from tinygrad.uop.symbolic import invalid_gate, sym

pm_ungate = PatternMatcher([(invalid_gate, lambda cond,x,i: x)])

# Most steps get the body of a kernel, its buffers, and a function for the data of those that are constant. They return the new body, and can change
# the list of the buffers
ConstData = Callable[[int], np.ndarray|None]

def _buffer(data:np.ndarray, like:UOp) -> UOp: return Tensor(np.ascontiguousarray(data).reshape(-1), device=like.device).realize().uop.base
def _memory(a:UOp) -> Buffer|None: return b.base if a.op is Ops.BUFFER and isinstance(b:=a.buffer, Buffer) else None
def _loads(u:UOp, slot:int|None=None) -> list[UOp]:
  """what is read from the buffers, or from one of them"""
  return [x for x in u.toposort() if x.op is Ops.INDEX and x.src[0].op is Ops.PARAM and slot in (None, x.src[0].arg.slot)]

def _stride(idx:UOp, r:UOp) -> int:
  at = {x: x.const_like(0) for x in idx.ranges}
  return int(idx.substitute(at | {r: r.const_like(1)}).ssimplify()) - int(idx.substitute(at).ssimplify())

def _linear_index(idx:UOp) -> bool:
  """a sum of axes with constant sizes, each one times a constant"""
  return all(r.src[0].op is Ops.CONST for r in idx.ranges) and all(
    u.op in (Ops.ADD, Ops.CONST, Ops.RANGE) or (u.op is Ops.MUL and any(x.op is Ops.CONST for x in u.src)) for u in idx.toposort())

def _window(load:UOp) -> dict[UOp, tuple[int, int]]|None:
  """The steps of an axis in which an INDEX is valid, like the output channels of a conv that is one part of a concat. None for other conditions"""
  ret: dict[UOp, tuple[int, int]] = {}
  for g in load.src[1].get_valid().split_uop(Ops.AND):
    if g is UOp.const(True): continue
    if neg:=(g.op is Ops.CMPEQ and g.src[1].op is Ops.CONST and not g.src[1].val): g = g.src[0]
    if g.op is not Ops.CMPLT or (r:=g.src[0]).op is not Ops.RANGE or r.src[0].op is not Ops.CONST or g.src[1].op is not Ops.CONST: return None
    lo, hi = ret.get(r, (0, int(r.vmax) + 1))
    ret[r] = (max(lo, int(g.src[1].val)), hi) if neg else (lo, min(hi, int(g.src[1].val)))
  return ret if all(lo < hi for lo, hi in ret.values()) else None

def _in_window(u:UOp, window:dict[UOp, tuple[int, int]]) -> tuple[UOp, dict[UOp, UOp]]:
  """u with new axes for the steps in the window, and the old axes for the new ones"""
  new = {r: UOp.range(hi - lo, -1 - i) for i, (r, (lo, hi)) in enumerate(window.items())}
  return graph_rewrite(u.substitute({r: x + window[r][0] for r, x in new.items()}), sym) if new else u, {x: r for r, x in new.items()}

def _reading_order(body:UOp, slot:int) -> tuple[UOp, list[UOp], list[UOp], list[UOp]]|None:
  """If PARAM slot is one factor of a sum: its INDEX, the axes that it has in memory, outermost first, and the order in which it should have them.
  That is the order of the other factor, so both are read consecutively. Axes that the other one does not have (the output channels) are outermost,
  they are the last value."""
  if len(loads:=_loads(body, slot)) != 1: return None
  load, idx = loads[0], loads[0].src[1].get_idx()
  def is_load(u:UOp) -> bool: return u is load or (u.op is Ops.CAST and is_load(u.src[0]))
  sums = [u for u in body.toposort() if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD]
  muls = dedup(m for r in sums for m in r.src[0].toposort() if m.op is Ops.MUL and any(map(is_load, m.src)))
  if len(muls) != 1 or not _linear_index(idx): return None
  # every element is read by exactly one step of the loops
  axes, size = sorted(idx.ranges, key=lambda r: -_stride(idx, r)), 1
  for r in reversed(axes):
    if _stride(idx, r) != size: return None
    size *= int(r.vmax) + 1
  if size != load.src[0].max_numel(): return None
  other = [graph_rewrite(u.src[1], pm_ungate) for f in muls[0].src if not is_load(f) for u in f.toposort() if u.op is Ops.INDEX]
  step = {r: max((abs(_stride(i, r)) for i in other if r in i.ranges), default=0) for r in axes}
  return load, axes, sorted(axes, key=lambda r: (step[r] != 0, -step[r])), [r for r in axes if step[r] == 0]

def _single_store(body:UOp) -> tuple[UOp, UOp, UOp]|None:
  """A kernel that is one loop nest with one store: its END, STORE and the index of the STORE"""
  if len(body.src) != 1 or (end:=body.src[0]).op is not Ops.END or (st:=end.src[0]).op is not Ops.STORE or st.src[0].op is not Ops.INDEX: return None
  if st.src[0].src[0].op is not Ops.PARAM or st.src[0].src[1].get_valid() is not UOp.const(True): return None
  return (end, st, st.src[0].src[1].get_idx()) if all(r.op is Ops.RANGE and r.src[0].op is Ops.CONST for r in end.src[1:]) else None

def fuse_elementwise(linear:UOp, kept:Iterable[UOp]) -> UOp:
  """A kernel that only reads the result of a convolution element by element, like the table of an activation, is done in the kernel of the
  convolution: the intermediate values are not written to PSRAM and read again. The scheduler keeps them apart, because at first a table is a sum
  over its entries"""
  calls = [c.replace(src=(graph_rewrite(c.body, pm_load_collapse, name="tables"), *c.src[1:])) for c in linear.src]
  def used(c:UOp) -> list[int]: return sorted({u.arg.slot for u in c.body.toposort() if u.op is Ops.PARAM and u.arg.slot >= 0})
  uses: dict[Buffer|None, list[int]] = {}
  for i, c in enumerate(calls):
    for slot in used(c): uses.setdefault(_memory(c.src[1+slot]), []).append(i)
  removed, visible = set[int](), set(map(_memory, kept))
  for i, c in enumerate(calls):
    if (user:=_single_store(c.body)) is None or any(u.op is Ops.REDUCE for u in c.body.toposort()): continue
    for load in (loads:=_loads(user[1].src[1])):
      b = c.src[1+load.src[0].arg.slot]
      # it is written by one kernel, and read only here and only once
      if (k:=_memory(b)) is None or k in visible or sum(_memory(c.src[1+u.src[0].arg.slot]) == k for u in loads) != 1: continue
      if len(at:=uses[k]) != 2 or (j:=at[0]) >= i or j in removed or _memory(calls[j].src[1]) != k: continue
      if (made:=_single_store(calls[j].body)) is None or not any(u.op is Ops.REDUCE for u in calls[j].body.toposort()): continue
      if load.src[1].get_valid() is not UOp.const(True) or load.src[0].max_numel() != made[1].src[0].src[0].max_numel(): continue
      if b.buffer is not b.buffer.base or made[1].src[0].dtype != load.dtype: continue
      # every element is read once: the axes of the first kernel are axes of this one
      idx, steps = load.src[1].get_idx(), {r: abs(_stride(made[2], r)) for r in made[0].src[1:]}
      if prod(int(r.vmax) + 1 for r in user[0].src[1:]) != load.src[0].max_numel() or 0 in steps.values(): continue
      axes = {r: (idx // step % (int(r.vmax) + 1)).simplify() for r, step in steps.items()}
      if len(set(axes.values())) != len(axes) or not all(x.op is Ops.RANGE and x.vmax == r.vmax for r, x in axes.items()): continue
      if any(_memory(calls[n].src[1]) in {_memory(a) for a in calls[j].src[2:]} for n in range(j+1, i)): continue  # its inputs are the same until now
      # the reduced axes get new numbers, the buffers new slots
      first, args = max(r.arg[1] for r in c.body.toposort() if r.op is Ops.RANGE) + 1, list(c.src[1:])
      reduced = [r for r in made[1].src[1].toposort() if r.op is Ops.RANGE and r not in axes]
      new = axes | {r: r.replace(arg=(r.arg[0], first + n)) for n, r in enumerate(reduced)}
      for p in [u for u in made[1].src[1].toposort() if u.op is Ops.PARAM and u.arg.slot >= 0]:
        new[p] = p.replace(arg=replace(p.arg, slot=len(args)))
        args.append(calls[j].src[1+p.arg.slot])
      # the axes of both kernels have the same numbers, so what is replaced once stays: with walk nothing is replaced again
      value = graph_rewrite(c.body.substitute({load: made[1].src[1].substitute(new, walk=True)}, walk=True), sym, name="fuse elementwise")
      calls[i] = c.replace(src=(value, *args))
      for slot in used(calls[j])[1:]: uses[_memory(calls[j].src[1+slot])] = sorted([i if n == j else n for n in uses[_memory(calls[j].src[1+slot])]])
      removed.add(j)
      break
  return linear.replace(src=tuple(c for i, c in enumerate(calls) if i not in removed))

def split_concats(linear:UOp) -> UOp:
  """A concat along the consecutive axis whose parts are no whole vectors, like 48, 24 and 24 channels: a kernel for each part, up to where the
  next one starts at a multiple of 16 from its own start"""
  parts: dict[UOp, list[UOp]] = {}
  for c in linear.src:
    if (found:=_single_store(c.body)) is None or found[1].src[0].dtype not in (dtypes.int8, dtypes.uint8, dtypes.int16): continue
    (end, st, idx), n = found, lane_count(c.body)
    for o in end.src[1:]:
      if abs(_stride(idx, o)) != 1: continue
      conds = [u for u in st.src[1].toposort() if u.op is Ops.CMPLT and u.src[0] is o and u.src[1].op is Ops.CONST]
      cuts = [0]
      for at in sorted({int(u.src[1].val) for u in conds if 0 < u.src[1].val <= o.vmax}):
        if (at - cuts[-1]) % n != 0: cuts.append(at)
      if len(cuts) == 1: continue
      bodies = []
      for lo, hi in itertools.pairwise([*cuts, int(o.vmax) + 1]):
        part = o.replace(src=(o.src[0].const_like(hi - lo),))
        store = graph_rewrite(st.substitute({o: part + lo}), sym, name="part of a concat")
        bodies.append(c.body.replace(src=(end.replace(src=(store, *[part if r is o else r for r in end.src[1:]])),)))
      parts[c] = [c.replace(src=(b, *c.src[1:])) for b in bodies]
      break
  return linear.replace(src=tuple(y for x in linear.src for y in parts.get(x, [x])))

def _resized(load:UOp, idx:UOp, size:int, dtype:DType|None=None) -> UOp:
  p = load.src[0]
  return p.replace(src=(p.src[0].const_like(size), *p.src[1:]), arg=replace(p.arg, dtype=dtype or p.dtype)).index(idx)

def pad_vectors(body:UOp, args:list[UOp], const:ConstData) -> UOp:
  """Constants with one value per output channel, like a bias, get zeros behind them: they are read as whole vectors"""
  for slot, a in enumerate(args):
    if a.max_numel() % LANES == 0 or a.max_numel() == 1 or (data:=const(slot)) is None: continue
    if len(loads:=_loads(body, slot)) != 1 or len(loads[0].src[1].get_idx().ranges) != 1: continue
    args[slot] = _buffer(np.pad(data, (0, -data.size % LANES)), a)
    body = body.substitute({loads[0]: _resized(loads[0], loads[0].src[1], args[slot].max_numel())})
  return body

def _layouts(body:UOp, slot:int, data:np.ndarray) -> list[tuple[UOp, UOp|None, str, np.ndarray]]:
  """The memory layouts that are worth a try for constant data, the best one first: its INDEX in the body, the INDEX with the new layout (None if
  it is the one that it has), an instruction that shows that the kernel can use it, and the data"""
  if len(loads:=_loads(body, slot)) != 1 or (window:=_window(load:=loads[0])) is None: return []
  stores = [u for u in body.toposort() if u.op is Ops.STORE]
  stored, old = _in_window(UOp.sink(*[u.src[1] for u in stores]), window)
  if (found:=_reading_order(stored, slot)) is None: return []
  _, axes, order, own = found
  data = data.reshape([int(r.vmax) + 1 for r in axes])
  # an axis of the window in the axes of the kernel
  def axis(r:UOp) -> UOp: return old[r] - window[old[r]][0] if r in old else r
  def moved(exprs:list[tuple[UOp, int]], dtype:DType|None=None) -> UOp:
    flat = UOp.const(0, dtypes.weakint)
    for e, size in exprs: flat = flat * size + e
    return _resized(load, flat.ssimplify().valid(load.src[1].get_valid()), prod(size for _, size in exprs), dtype)
  ret: list[tuple[UOp, UOp|None, str, np.ndarray]] = []
  # the output channels: an axis that only the weights have, or the innermost one of a depthwise convolution
  n, channels = lane_count(body), own[-1:] or [r for r in order[-1:] if any(old.get(r, r) in u.src[0].ranges for u in stores)]
  for o in [*channels, *[r for r in reversed(own[:-1]) if (int(r.vmax) + 1) % n == 0]]:
    if (lo:=window[old[o]][0] if o in old else 0) % n != 0: continue
    rest = [r for r in order if r is not o]
    lanes = data.transpose([axes.index(r) for r in [o, *rest]])
    lanes = np.pad(lanes, [(0, -lanes.shape[0] % n), *[(0, 0)]*len(rest)]).reshape(-1, n, data.size // int(o.vmax + 1))
    ko = old.get(o, o)
    exprs = [(ko // n - lo // n, len(lanes)), *[(axis(r), int(r.vmax) + 1) for r in rest], (ko % n, n)]
    # int8 weights of int16 data are stored as int16
    lanes, dtype, instr = (lanes.astype(np.int16), dtypes.int16, "s16.qacc") if n == 8 and data.dtype == np.int8 else (lanes, None, f"s{128//n}.qacc")
    ret.append((load, moved(exprs, dtype), instr, lanes.transpose(0, 2, 1)))
  rows = None if order == axes else moved([(axis(r), int(r.vmax) + 1) for r in order])
  return [*ret, (load, rows, "ee.vmulas", data.transpose([axes.index(r) for r in order]))]

def reorder_weights(ren:ESP32S3Renderer, body:UOp, args:list[UOp], const:ConstData) -> UOp:
  """Constant factors of a sum, like the weights of a convolution, get the memory layout that their kernel reads consecutively, if that lets it
  use the vector multiply-add: the values for 16 output channels next to each other, or whole rows of the sum."""
  def code(body:UOp) -> str: return to_program(body, ren).src[2].arg
  layouts = {slot: ls for slot in range(len(args)) if (d:=const(slot)) is not None and (ls:=_layouts(body, slot, d))}
  chosen: dict[int, np.ndarray] = {}
  # a kernel with more than one sum: all of them have to be ready for the vectors
  if len(lanes:={slot: ls[0] for slot, ls in layouts.items() if ls[0][2].endswith(".qacc")}) > 1:
    together = body.substitute({load: moved for load, moved, _, _ in lanes.values() if moved is not None})
    if f"s{128//lane_count(body)}.qacc" in (src:=code(together)) and "qdot" not in src:
      body, chosen = together, {slot: x[3] for slot, x in lanes.items()}
  for slot, ls in layouts.items():
    if slot in chosen: continue
    for load, moved, instr, value in ls:
      if moved is not None and instr in code(new_body:=body.substitute({load: moved})):
        body, chosen[slot] = new_body, value
        break
  for slot, value in chosen.items(): args[slot] = _buffer(value, args[slot])
  return body

PACK_READS = 8  # storing a factor is worth it if every value is read more often than this

def pack_factors(linear:UOp, ren:ESP32S3Renderer) -> UOp:
  """Data times data, like in an attention: a factor that is read again and again is stored in the layout that weights have, 16 consecutive values
  for the output lanes, by a kernel of its own before. As it is, its values are far apart: they leave the cache before they are read again"""
  ret: list[UOp] = []
  written = {None, *(_memory(c.src[1]) for c in linear.src)}
  for c in linear.src:
    if (found:=_single_store(c.body)) is not None:
      lanes = [r for r in found[0].src[1:] if abs(_stride(found[2], r)) == 1 and r.vmax >= LANES]
      for red in [u for u in c.body.toposort() if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD and u.src[0].op is Ops.MUL]:
        if len(lanes) != 1 or not all(r.op is Ops.RANGE and r.src[0].op is Ops.CONST for r in red.src[1:]): continue
        for f in [u.src[0] if u.op is Ops.CAST else u for u in red.src[0].src]:
          uops, axes, o = f.toposort(), list(f.ranges), lanes[0]
          params, inner = [u for u in uops if u.op is Ops.PARAM], [r for r in axes if r in red.src[1:]]
          if f.dtype != dtypes.int8 or o not in axes or not inner or not all(r.src[0].op is Ops.CONST for r in axes): continue
          if any(u.op is Ops.REDUCE for u in uops) or not any(_memory(c.src[1+u.arg.slot]) in written for u in params): continue
          reads = prod(int(r.vmax) + 1 for r in [*found[0].src[1:], *red.src[1:]]) // prod(int(r.vmax) + 1 for r in axes)
          if reads < PACK_READS or (f.op is Ops.INDEX and [_stride(f.src[1].get_idx(), r) for r in (o, inner[-1])] == [1, LANES]): continue
          flat, size = UOp.const(0, dtypes.weakint), 1
          for e, n in [*[(r, int(r.vmax) + 1) for r in axes if r not in (o, *inner)], (o // LANES, round_up(int(o.vmax) + 1, LANES) // LANES),
                       *[(r, int(r.vmax) + 1) for r in inner], (o % LANES, LANES)]: flat, size = flat * n + e, size * n
          def param(i:int) -> UOp: return params[0].replace(src=(params[0].src[0].const_like(size), *params[0].src[1:]),
                                                            arg=replace(params[0].arg, slot=i, dtype=dtypes.int8)).index(flat.ssimplify())
          body = c.body.substitute({f: param(slot:=len(c.src) - 1)}, walk=True)
          # the vector code never reads single values of it
          if "s8.qacc" not in (code:=to_program(body, ren).src[2].arg) or f"(*(data{slot}_" in code: continue
          store = param(0).store(f.substitute({p: p.replace(arg=replace(p.arg, slot=i+1)) for i, p in enumerate(params)}, walk=True))
          buf = UOp.new_buffer(c.src[1].device, size, dtypes.int8)
          ret.append(c.replace(src=(c.body.replace(src=(store.end(*axes),)), buf, *[c.src[1+p.arg.slot] for p in params])))
          c = c.replace(src=(body, *c.src[1:], buf))
          break
    ret.append(c)
  return linear.replace(src=tuple(ret))

def _values(load:UOp, data:np.ndarray, axes:list[UOp]) -> np.ndarray:
  """what an INDEX reads, as an array with these axes"""
  idx = load.src[1].get_idx()
  at = np.array(int(idx.substitute({r: r.const_like(0) for r in idx.ranges}).ssimplify()))
  for i, r in enumerate(axes): at = at + (_stride(idx, r) * np.arange(int(r.vmax) + 1)).reshape([-1 if i == j else 1 for j in range(len(axes))])
  return data[at]

def _linear(u:UOp) -> bool:
  return u.src[1].get_valid() is UOp.const(True) and _linear_index(u.src[1].get_idx())

def _sum_steps(shr:UOp, const:ConstData, known:dict[UOp, tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]|None:
  """(sum(a*w) + b) >> s with constants w and b: the least and the largest value of every step, for any a that is possible, and of b as the last one:
  arrays (outputs, steps). The steps have the order that reorder_weights gives them"""
  sums, rest = partition(shr.src[0].split_uop(Ops.ADD), lambda u: u.op is Ops.REDUCE)
  if len(sums) != 1 or sums[0].arg[0] is not Ops.ADD: return None
  mul = sums[0].src[0]
  while mul.op is Ops.CAST and mul.dtype == dtypes.int64: mul = mul.src[0]
  if mul.op is not Ops.MUL: return None
  def const_load(u:UOp) -> tuple[UOp, np.ndarray]|None:
    while u.op is Ops.CAST: u = u.src[0]
    if u.op is not Ops.INDEX or u.src[0].op is not Ops.PARAM or not _linear(u): return None
    return None if (d:=const(u.src[0].arg.slot)) is None else (u, d.astype(np.int64))
  a, b = mul.src
  if (w:=const_load(b)) is None: a, w = b, const_load(a)
  if w is None or a.dtype not in dtypes.ints: return None
  ks, own = list(sums[0].src[1:]), [r for r in w[0].ranges if r not in sums[0].src[1:]]
  if (found:=_reading_order(shr, w[0].src[0].arg.slot)) is None or not set(ks) <= set(taps:=[r for r in found[2] if r in ks]): return None
  v, (lo, hi) = _values(*w, own + taps), value_bounds(a, known)
  v = v.reshape(prod(v.shape[:len(own)]), -1)
  b_all = np.zeros([int(r.vmax) + 1 for r in own], np.int64)
  for u in rest:
    if u.op is Ops.CONST: b_all = b_all + int(u.val)
    elif (c:=const_load(u)) is not None and set(c[0].ranges) <= set(own): b_all = b_all + _values(*c, own)
    else: return None
  prods = np.stack([v * lo, v * hi, v * 0])  # a is 0 where it is padding
  return tuple(np.concatenate([p, b_all.reshape(-1, 1)], axis=1) for p in (prods.min(axis=0), prods.max(axis=0)))  # type: ignore[return-value]

def _fitting_steps(shr:UOp, const:ConstData, known:dict[UOp, tuple[int, int]], lanes:int) -> int|None:
  """See fits_lanes: 0 if all steps fit, or how many do"""
  # outside of the window the weights are 0, and so is the bias if it has the same one
  consts = [u for u in _loads(shr) if const(u.src[0].arg.slot) is not None]
  windows = [_window(u) for u in consts]
  if (window:=next((w for w in windows if w), {})):
    if any(w != window and (w is None or w or any(r in u.ranges for r in window)) for u, w in zip(consts, windows)): return None
    shr = _in_window(shr, window)[0]
  if (found:=_sum_steps(shr, const, known)) is None: return None
  neg, pos = [np.cumsum(np.concatenate([f(x[:, -1:], 0), x[:, :-1]], axis=1), axis=1) for x, f in zip(found, (np.minimum, np.maximum))]
  # b is added first, so what it is alone has to fit too. For int16 the lanes have 40 bits, but an int32 sum wraps around before
  if lanes == 8: return 0 if max(-neg.min(), pos.max()) <= min((1 << 39) - 1, int(shr.dtype.max)) else None
  if -neg.min() <= LANE_MAX and pos.max() <= LANE_MAX: return 0
  total = neg.shape[1] - 1
  for parts in range(2, 17):
    n = round_up(-(-total // parts), 16 if total % 16 == 0 else 1)
    at = [*range(0, total, n), total]
    if all(max(-(neg[:, j] - neg[:, i]).min(), (pos[:, j] - pos[:, i]).max()) <= PIECE_MAX for i, j in zip(at, at[1:])): return n
  return None

def split_axes(body:UOp, args:list[UOp], const:ConstData) -> UOp:
  """If weights are read with r//n or r%n, r is two axes. to_program splits it too, but the passes here look at the axes before that"""
  def split_weights(body:UOp) -> bool:
    idxs = [u.src[1].get_idx().toposort() for u in _loads(body) if const(u.src[0].arg.slot) is not None]
    # the index of a table is a value, with all that it is calculated from
    return any(x.op in (Ops.MOD, Ops.TRUNCMOD, Ops.DIV, Ops.TRUNCDIV) and x.src[0].op is Ops.RANGE
               for idx in idxs if not any(x.op is Ops.INDEX for x in idx) for x in idx)
  while any(u.op is Ops.REDUCE for u in body.toposort()) and split_weights(body):
    if (split:=graph_rewrite(body, pm_split_ranges+pm_flatten_range, init_ctx=dict, name="split axes")) is body: break
    body = graph_rewrite(split, sym+pm_flatten_range, name="simplify split axes")
  return body

def narrow_constants(body:UOp, args:list[UOp], const:ConstData) -> UOp:
  """int64 constants, like the biases of int16 convolutions, are stored as int32 if all their values fit"""
  subs = {}
  for u in _loads(body):
    if u.dtype != dtypes.int64 or (d:=const(slot:=u.src[0].arg.slot)) is None or d.min() < dtypes.int32.min or d.max() > dtypes.int32.max: continue
    subs[u] = _resized(u, u.src[1], d.size, dtypes.int32).cast(dtypes.int64)
    args[slot] = _buffer(d.astype(np.int32), args[slot])
  return body.substitute(subs, walk=True)

def state_narrow_sums(bounds:dict[Buffer, tuple[int, int]], body:UOp, args:list[UOp], const:ConstData) -> UOp:
  """The weights and biases are known here, and from them the values that every buffer can have, which bounds collects: tell the renderer which sums
  fit in the narrow lanes of the vector accumulator."""
  # a buffer that has memory already, like an input or a state, can have other values before it is written
  def buf(p:UOp) -> Buffer|None: return b if (b:=_memory(args[p.arg.slot])) is not None and not b.is_allocated() else None
  known, small = {}, (dtypes.int8, dtypes.uint8, dtypes.int16)
  for p in body.toposort():
    if p.op is not Ops.PARAM or p.dtype not in small: continue
    if (d:=const(p.arg.slot)) is not None: known[p] = int(d.min()), int(d.max())
    elif (k:=buf(p)) is not None and k in bounds: known[p] = bounds[k]
  for st in [u for u in body.toposort() if u.op is Ops.STORE and u.src[0].op is Ops.INDEX]:
    if (p:=st.src[0].src[0]).op is not Ops.PARAM or p.dtype not in small or (k:=buf(p)) is None: continue
    b, old = value_bounds(st.src[1], known), bounds.get(k)
    bounds[k] = b if old is None else (min(b[0], old[0]), max(b[1], old[1]))
  shrs = [u for u in body.toposort() if u.op is Ops.SHR and u.dtype in (dtypes.int32, dtypes.int64)]
  fits = {u: n for u in shrs if (n:=_fitting_steps(u, const, known, lane_count(body))) is not None}
  body = body.substitute({u: u.replace(src=(fits_lanes(u.src[0], n), u.src[1])) for u, n in fits.items()})
  # a clamp that is not needed with these values, for example because they come from a ReLU, is stated again: without it the cast could wrap around
  clamps = {}
  for u in body.toposort():
    if u.op is not Ops.CAST or u.dtype not in (dtypes.int8, dtypes.int16) or u.src[0].dtype not in (dtypes.int32, dtypes.int64): continue
    least, most = int(u.dtype.min), int(u.dtype.max)
    (lo, hi), (klo, khi) = value_bounds(x:=u.src[0], {}), value_bounds(x, known)
    if (lo < least or hi > most) and least <= klo and khi <= most: clamps[u] = u.replace(src=(x.maximum(least).minimum(most),))
  return body.substitute(clamps)

def share_constants(first:dict[tuple, UOp], body:UOp, args:list[UOp], const:ConstData) -> UOp:
  """Constants with the same content are stored once: kernels that share their weights each got a copy of them when these were changed"""
  for slot, a in enumerate(args):
    if (d:=const(slot)) is not None: args[slot] = first.setdefault((a.dtype, d.size, hashlib.sha256(d).digest()), a)
  return body

def prepare_model(ren:ESP32S3Renderer, linear:UOp, inputs:Container[UOp], kept:Iterable[UOp]) -> UOp:
  """linear: the calls of all kernels, linked to their buffers. kept: the buffers that are visible outside"""
  if any(c.op is not Ops.CALL or c.body.op is not Ops.SINK for c in linear.src): return linear
  read: dict[UOp, np.ndarray] = {}  # reading it from a board takes a while
  def each_kernel(linear:UOp, *steps:Callable[[UOp, list[UOp], ConstData], UOp]) -> UOp:
    # what no kernel writes is constant, except for the inputs
    written = {_memory(c.src[1+u.src[0].buf_uop.arg.slot]) for c in linear.src for u in c.body.toposort() if u.op is Ops.STORE}
    def const(args:list[UOp], slot:int) -> np.ndarray|None:
      if (a:=args[slot]) in inputs or (b:=_memory(a)) is None or b in written or not b.is_allocated(): return None
      if a not in read: read[a] = np.frombuffer(cast(Buffer, a.buffer).as_memoryview(), _to_np_dtype(a.dtype))
      return read[a]
    new = []
    for c in linear.src:
      body, args = c.body, list(c.src[1:])
      for step in steps: body = step(body, args, partial(const, args))
      new.append(c.replace(src=(body, *args)))
    return linear.replace(src=tuple(new))
  linear = split_concats(fuse_elementwise(each_kernel(linear, narrow_constants), kept))
  linear = each_kernel(linear, split_axes, partial(state_narrow_sums, {}), pad_vectors, partial(reorder_weights, ren))
  return each_kernel(pack_factors(linear, ren), partial(share_constants, {}))

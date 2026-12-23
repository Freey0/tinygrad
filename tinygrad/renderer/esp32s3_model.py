"""What the compiler does with all kernels of a model on an ESP32-S3, once it is known which data never changes: when a model is exported, and for
TinyJit(prune=True). Kernels are joined and split, weights get the memory layout that their kernel reads consecutively, and the kernels are told which
sums fit in the vector accumulator with these weights."""
import hashlib, itertools, sys
from dataclasses import replace
from functools import partial
from typing import Any, Callable, Container, Iterable, NamedTuple, Sequence, cast
import numpy as np
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.codegen.simplify import pm_flatten_range, pm_load_collapse, pm_split_ranges
from tinygrad.device import Buffer
from tinygrad.dtype import DType, _to_np_dtype, dtypes
from tinygrad.helpers import partition, prod, round_up, unwrap
from tinygrad.renderer.esp32s3 import ESP32S3Renderer, LANE_MAX, LANES, PIECE_MAX, _is_const_rng, _rlen, _strip, fits_lanes, lane_axes, \
                                      lane_count, pm_lane_exact, pm_lane_store, pm_narrow_gate, split_lane, value_bounds
from tinygrad.tensor import Tensor
from tinygrad.uop.ops import Ops, UOp, graph_rewrite
from tinygrad.uop.symbolic import sym

# Most steps get the call of a kernel and a function for the data of its constant buffers. They return the calls that take its place
ConstData = Callable[[int], np.ndarray|None]

def _buffer(data:np.ndarray, like:UOp) -> UOp: return Tensor(np.ascontiguousarray(data).reshape(-1), device=like.device).realize().uop.base
def _memory(a:UOp) -> Buffer|None: return b.base if a.op is Ops.BUFFER and isinstance(b:=a.buffer, Buffer) else None
def _loads(u:UOp, slot:int|None=None) -> list[UOp]:
  """what is read from the buffers, or from one of them"""
  return [x for x in u.toposort() if x.op is Ops.INDEX and x.src[0].op is Ops.PARAM and slot in (None, x.src[0].arg.slot)]

_ALU: dict[Ops, Callable] = {
  Ops.ADD: np.add, Ops.MUL: np.multiply, Ops.SUB: np.subtract, Ops.MAX: np.maximum, Ops.MOD: np.mod, Ops.DIV: np.floor_divide, Ops.TRUNCMOD: np.fmod,
  Ops.TRUNCDIV: lambda a, b: np.trunc(a / b).astype(np.int64), Ops.CMPLT: np.less, Ops.CMPEQ: np.equal, Ops.CMPNE: np.not_equal,
  Ops.AND: np.bitwise_and, Ops.OR: np.bitwise_or, Ops.XOR: np.bitwise_xor, Ops.SHL: np.left_shift, Ops.SHR: np.right_shift, Ops.WHERE: np.where}

def evaluate(u:UOp, at:dict[UOp, np.ndarray]) -> np.ndarray|None:
  """an index or a condition for all values of its axes"""
  done: dict[UOp, np.ndarray] = {}
  for x in u.toposort():
    if x in at: done[x] = at[x]
    elif x.is_invalid: return None
    elif x.op is Ops.CONST: done[x] = np.asarray(x.val)
    elif x.op is Ops.CAST: done[x] = done[x.src[0]]
    elif x.op in _ALU and all(s in done for s in x.src): done[x] = _ALU[x.op](*[done[s] for s in x.src])
    elif x.op is not Ops.RANGE: return None
  return done.get(u)

def _step(idx:UOp, r:UOp) -> int:
  """how far an index goes from the first step of an axis to the second one, 0 if that is not known"""
  first = dict.fromkeys(idx.ranges, np.asarray(0))
  return 0 if (a:=evaluate(idx, first)) is None or (b:=evaluate(idx, first | {r: np.asarray(1)})) is None else abs(int(b) - int(a))

def _reads(load:UOp, axes:Sequence[UOp]) -> tuple[np.ndarray, np.ndarray]|None:
  """the index of a load for all steps of the axes, and if it is valid. None if it depends on anything else"""
  at = dict(zip(axes, np.indices(shape:=[_rlen(r) for r in axes])))
  if (idx:=evaluate(load.src[1].get_idx(), at)) is None or (valid:=evaluate(load.src[1].get_valid(), at)) is None: return None
  return np.broadcast_to(idx, shape), np.broadcast_to(valid, shape)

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
      idx, steps = load.src[1].get_idx(), {r: _step(made[2], r) for r in made[0].src[1:]}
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
      if _step(idx, o) != 1: continue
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

Part = tuple[UOp, Callable[[Any], Any], int]  # an axis, what is taken of it, and how many steps that has
def _position(parts:list[Part], at:dict[UOp, Any]) -> Any:
  """where a value is in a layout, the outermost part first: for the axes as UOps, or for arrays with their steps"""
  ret: Any = 0
  for r, f, size in parts: ret = ret * size + f(at[r])
  return ret

class Factor(NamedTuple):
  f: UOp
  ks: Sequence[UOp]  # the axes of the sum
  other: UOp         # the other factor
  reads: int         # how often each of its values is read

def _factors(body:UOp) -> list[Factor]:
  """The factors of all sums of products. What has one value for each lane, like a bias, is one too: it only gets zeros behind it, up to a vector"""
  ret, uops = list[Factor](), body.toposort()
  for red in [u for u in uops if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD]:
    if (mul:=_strip(red.src[0])).op is not Ops.MUL: continue
    for f, other in (mul.src, mul.src[::-1]):
      ret.append(Factor(f:=_strip(f), red.src[1:], other, prod(map(_rlen, {*red.ranges, *red.src[1:]})) // prod(map(_rlen, f.ranges))))
  ret += [Factor(u, (), u, 1) for u in _loads(body) if len(u.src[1].get_idx().ranges) == 1]
  return [x for i, x in enumerate(ret) if all(map(_is_const_rng, x.f.ranges)) and x.f not in [y.f for y in ret[:i]]]

def _layout(x:Factor, lane:UOp|None, n:int, lo:int=0, hi:int|None=None) -> list[Part]:
  """The order in which a factor is read consecutively: first the axes that are loops around the sum, as they are, then those of the sum, in the order
  that the other factor has in memory. With n the values for n steps of the lane are next to each other. Only the steps from lo to hi are read"""
  idxs = [[u.src[1].get_idx() for u in v.toposort() if u.op is Ops.INDEX] for v in (x.f, x.other)]
  # 0 is outermost: it is an axis that decides which of two buffers is read, like in a concat
  def ordered(axes:Iterable[UOp], idxs:list[UOp]) -> list[UOp]:
    return sorted(axes, key=lambda r: (-(max([_step(i, r) for i in idxs], default=0) or sys.maxsize), r.arg))
  def whole(r:UOp) -> Part: return (r, lambda at: at - lo, hi - lo) if r is lane and hi is not None else (r, lambda at: at, _rlen(r))
  outer = [whole(r) for r in ordered(x.f.ranges, idxs[0]) if r not in x.ks and (r is not lane or not n)]
  inner = [whole(r) for r in ordered(x.f.ranges, idxs[1]) if r in x.ks]
  if not n or lane is None: return outer + inner
  return [*outer, (lane, lambda at: at // n - lo // n, -(-whole(lane)[2] // n)), *inner, (lane, lambda at: at % n, n)]

PACK_READS = 8  # storing a factor is worth it if every value is read more often than this

def lay_out(ren:ESP32S3Renderer, bounds:dict[Buffer, tuple[int, int]], c:UOp, const:ConstData) -> list[UOp]:
  """The axis for the vectors and the layout of the factors are one decision. For every axis that is possible, all factors get the layout that its
  instructions read consecutively, and the first axis that has instructions then is taken. Constant factors, like the weights of a convolution, are
  stored like that. Data that is read again and again, like in an attention, gets a kernel that stores it before: as it is, its values are far apart
  and leave the cache before they are read again"""
  body, factors = c.body, _factors(c.body)
  for pm, lane, m in lane_axes(Scheduler(body, ren)):
    n, moved, data, args, before = 0 if pm is pm_lane_exact else m, dict[UOp, UOp](), dict[int, np.ndarray|None](), list(c.src[1:]), list[UOp]()
    for x in factors:
      if n and lane not in x.f.ranges: continue
      params, axes = [u for u in x.f.toposort() if u.op is Ops.PARAM], list(x.f.ranges)
      if x.f.op is Ops.INDEX and x.f.src[0].op is Ops.PARAM and (old:=const(slot:=params[0].arg.slot)) is not None:
        if len(_loads(body, slot)) != 1 or (reads:=_reads(x.f, axes)) is None: continue
        # every value is read once
        if not np.array_equal(np.sort(idx:=reads[0][reads[1]]), np.arange(old.size)): continue
        steps = dict(zip(axes, np.nonzero(reads[1])))
        lo, hi = (int(steps[lane].min()), int(steps[lane].max()) + 1) if lane in steps else (0, None)
        if n and lo % n != 0: continue
        parts = _layout(x, lane, n, lo, hi)
        # int8 weights of int16 data are stored as int16
        size, dt = prod(size for _, _, size in parts), dtypes.int16 if n == 8 and x.f.dtype == dtypes.int8 and x.ks else x.f.dtype
        new = _resized(x.f, graph_rewrite(_position(parts, {r: r for r in axes}).valid(x.f.src[1].get_valid()), sym), size, dt)
        if new is x.f: continue
        data[slot], moved[x.f] = (values:=np.zeros(size, _to_np_dtype(dt))), new
        values[_position(parts, steps)] = old[idx]
      # if the whole kernel is one store of vectors, none of its values is read alone
      elif pm is pm_lane_store and n == LANES and x.f.dtype == dtypes.int8 and x.reads >= PACK_READS and set(x.ks) & set(axes):
        if any(u.op is Ops.REDUCE for u in x.f.toposort()) or all(const(u.arg.slot) is not None for u in params): continue
        parts = _layout(x, lane, n)
        size, pos = prod(size for _, _, size in parts), graph_rewrite(_position(parts, {r: r for r in axes}), sym)
        if x.f.op is Ops.INDEX and x.f.src[1] is pos: continue
        p = params[0].replace(src=(params[0].src[0].const_like(size), *params[0].src[1:]), arg=replace(params[0].arg, dtype=dtypes.int8))
        moved[x.f], data[len(args)] = p.replace(arg=replace(p.arg, slot=len(args))).index(pos), None
        value = x.f.substitute({u: u.replace(arg=replace(u.arg, slot=i+1)) for i, u in enumerate(params)}, walk=True)
        store = p.replace(arg=replace(p.arg, slot=0)).index(pos).store(value).end(*axes)
        args.append(UOp.new_buffer(args[0].device, size, dtypes.int8))
        before.append(c.replace(src=(body.replace(src=(store,)), args[-1], *[args[u.arg.slot] for u in params])))
    new_body = state_narrow_sums(bounds, body.substitute(moved, walk=True), args, lambda slot: data[slot] if slot in data else const(slot))
    if split_lane(Scheduler(graph_rewrite(new_body, pm_narrow_gate), ren), pm, lane, m) is None: continue
    for slot, d in data.items(): args[slot] = _buffer(d, args[slot]) if d is not None else args[slot]
    return [*before, c.replace(src=(new_body, *args))]
  return [c.replace(src=(state_narrow_sums(bounds, body, list(c.src[1:]), const), *c.src[1:]))]

def _constant(u:UOp, axes:Sequence[UOp], const:ConstData) -> np.ndarray|None:
  """the values of a constant for all steps of the axes, 0 where it is not read"""
  if (u:=_strip(u)).op is Ops.CONST: return np.full([_rlen(r) for r in axes], u.val)
  if u.op is not Ops.INDEX or u.src[0].op is not Ops.PARAM or (d:=const(u.src[0].arg.slot)) is None or (reads:=_reads(u, axes)) is None: return None
  return np.where(reads[1], d.astype(np.int64)[np.where(reads[1], reads[0], 0)], 0)

def _fitting_steps(shr:UOp, const:ConstData, known:dict[UOp, tuple[int, int]], lanes:int) -> int|None:
  """See fits_lanes, for (sum(a*w) + b) >> s with constants w and b, and any a that is possible: 0 if all steps fit, or how many do"""
  sums, rest = partition(shr.src[0].split_uop(Ops.ADD), lambda u: u.op is Ops.REDUCE)
  if len(sums) != 1 or sums[0].arg[0] is not Ops.ADD or (mul:=_strip(sums[0].src[0])).op is not Ops.MUL: return None
  for f, a in (mul.src, mul.src[::-1]):
    own, ks = [r for r in f.ranges if r not in sums[0].src[1:]], sums[0].src[1:]
    if a.dtype in dtypes.ints and set(ks) <= set(f.ranges) and (w:=_constant(f, [*own, *ks], const)) is not None: break
  else: return None
  b = np.zeros([_rlen(r) for r in own], np.int64)
  for u in rest:
    if (v:=_constant(u, own, const)) is None: return None
    b = b + v
  # the steps in the order in which the weights are in memory
  n, order = prod(map(_rlen, own)), np.argsort(unwrap(_reads(_strip(f), [*own, *ks]))[0].reshape(prod(map(_rlen, own)), -1)[0])
  w, b = w.reshape(n, -1)[:, order], b.reshape(n, 1)
  # a is 0 where it is padding. b is added first, so what it is alone has to fit too
  prods = np.stack([w*0, *[w*v for v in value_bounds(a, known)]])
  neg, pos = [np.cumsum(np.concatenate([f(b, 0), x], axis=1), axis=1) for f, x in ((np.minimum, prods.min(axis=0)), (np.maximum, prods.max(axis=0)))]
  # for int16 the lanes have 40 bits, but an int32 sum wraps around before
  if lanes == 8: return 0 if max(-neg.min(), pos.max()) <= min((1 << 39) - 1, int(shr.dtype.max)) else None
  if -neg.min() <= LANE_MAX and pos.max() <= LANE_MAX: return 0
  total = neg.shape[1] - 1
  for parts in range(2, 17):
    n = round_up(-(-total // parts), 16 if total % 16 == 0 else 1)
    at = [*range(0, total, n), total]
    if all(max(-(neg[:, j] - neg[:, i]).min(), (pos[:, j] - pos[:, i]).max()) <= PIECE_MAX for i, j in zip(at, at[1:])): return n
  return None

def split_axes(c:UOp, const:ConstData) -> list[UOp]:
  """what to_program starts with, because the next step looks at the axes and the indices: an axis that is used with % is two axes"""
  body = graph_rewrite(c.body, pm_split_ranges+pm_flatten_range, init_ctx=dict, name="split axes")
  return [c.replace(src=(graph_rewrite(body, sym+pm_flatten_range, name="simplify split axes"), *c.src[1:]))]

def narrow_constants(c:UOp, const:ConstData) -> list[UOp]:
  """int64 constants, like the biases of int16 convolutions, are stored as int32 if all their values fit"""
  subs, args = {}, list(c.src[1:])
  for u in _loads(c.body):
    if u.dtype != dtypes.int64 or (d:=const(slot:=u.src[0].arg.slot)) is None or d.min() < dtypes.int32.min or d.max() > dtypes.int32.max: continue
    subs[u] = _resized(u, u.src[1], d.size, dtypes.int32).cast(dtypes.int64)
    args[slot] = _buffer(d.astype(np.int32), args[slot])
  return [c.replace(src=(c.body.substitute(subs, walk=True), *args))]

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

def share_constants(first:dict[tuple, UOp], c:UOp, const:ConstData) -> list[UOp]:
  """Constants with the same content are stored once: kernels that share their weights each got a copy of them when these were changed"""
  def shared(slot:int, a:UOp) -> UOp:
    return a if (d:=const(slot)) is None else first.setdefault((a.dtype, d.size, hashlib.sha256(d).digest()), a)
  return [c.replace(src=(c.body, *[shared(slot, a) for slot, a in enumerate(c.src[1:])]))]

def prepare_model(ren:ESP32S3Renderer, linear:UOp, inputs:Container[UOp], kept:Iterable[UOp]) -> UOp:
  """linear: the calls of all kernels, linked to their buffers. kept: the buffers that are visible outside"""
  if any(c.op is not Ops.CALL or c.body.op is not Ops.SINK for c in linear.src): return linear
  read: dict[UOp, np.ndarray] = {}  # reading it from a board takes a while
  def each_kernel(linear:UOp, step:Callable[[UOp, ConstData], list[UOp]]) -> UOp:
    # what no kernel writes is constant, except for the inputs
    written = {_memory(c.src[1+u.src[0].buf_uop.arg.slot]) for c in linear.src for u in c.body.toposort() if u.op is Ops.STORE}
    def const(args:Sequence[UOp], slot:int) -> np.ndarray|None:
      if (a:=args[slot]) in inputs or (b:=_memory(a)) is None or b in written or not b.is_allocated(): return None
      if a not in read: read[a] = np.frombuffer(cast(Buffer, a.buffer).as_memoryview(), _to_np_dtype(a.dtype))
      return read[a]
    return linear.replace(src=tuple(y for c in linear.src for y in step(c, partial(const, c.src[1:]))))
  linear = split_concats(fuse_elementwise(each_kernel(linear, narrow_constants), kept))
  linear = each_kernel(each_kernel(linear, split_axes), partial(lay_out, ren, {}))
  return each_kernel(linear, partial(share_constants, {}))

"""ESP32-S3 scheduler optimization and model-level preparation (used by export and TinyJit(prune=True)).
Kernels are joined and split, weights get the memory layout that their kernel reads consecutively, and the kernels are told which sums fit in the
vector accumulator with these weights."""
import hashlib, itertools, sys
from bisect import bisect_right
from dataclasses import replace
from functools import partial
from typing import Callable, Container, Iterable, NamedTuple, Sequence, cast
from tinygrad.codegen import simplify_axes
from tinygrad.codegen.compile import compile_linear
from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.codegen.simplify import pm_flatten_range
from tinygrad.device import Buffer
from tinygrad.dtype import dtypes
from tinygrad.engine.realize import link_linear, run_linear
from tinygrad.helpers import ceildiv, dedup, partition, prod, round_up
from tinygrad.renderer import Renderer
from tinygrad.renderer.esp32s3 import (DCACHE_BYTES, I32, I64, LANE_BITS, LANE_MAX, LANES, PIECE_MAX, SIGNED, SMALL, _axis_step, _bytes, _const_value,
  _index, _is_const_range, _is_pie, _lower_sink, _rows_of_products, _simplify, _size, _strip_casts, fits_lanes, lane_count, pm_forget_fits)
from tinygrad.uop.ops import AxisType, Ops, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.render import syms
from tinygrad.uop.symbolic import parse_valid, sym

# ***** the order of the loops *****

pm_narrow_gate = PatternMatcher([
  # conv(x.int(), padding=1) pads after the cast. The cast goes outside the condition if the pad value fits: then the factor of the sum is narrow
  (UPat.var("cond").where(UPat.var("x", SIGNED).cast(I32), UPat.cvar("pad", I32)), lambda cond,x,pad:
   cond.where(x, x.const_like(pad.val)).cast(I32) if x.dtype.min <= pad.val <= x.dtype.max else None),
  # a condition around a product belongs to the factor with its axes. The other one is the weights
  (UPat.var("cond").where(UPat(Ops.MUL, dtypes.sints, (UPat.var("a"), UPat.var("b"))), UPat.cvar("c")), lambda cond,a,b,c: next(
    (cond.where(x, x.const_like(0)) * y for x, y in ((a, b), (b, a)) if c.val == 0 and cond.ranges.keys() <= x.ranges.keys()), None)),
])
def _share(k:Scheduler) -> Scheduler:
  """The cores share the outermost loop, if all stores are in it. It takes 20 us to start the second core, and of 3 steps one core would do 2"""
  if (cores:=(k.ren.global_max or (1,))[0]) == 1 or prod(s for s in k.full_shape if isinstance(s, int)) < 8192: return k
  axis = next((i for i in k.upcastable_dims() if k.full_shape[i] not in (1, 3) and all(k.rngs[i] in end.src[1:] for end in k.ast.src)), None)
  if axis is not None: k.apply_opt(Opt(OptOps.SPLIT, axis, (cores, AxisType.GLOBAL, True)))
  return k
def _output_index(k:Scheduler) -> UOp|None:
  end = k.ast.src[0]
  return _index(end.src[0].src[0]) if len(k.ast.src) == 1 and end.op is Ops.END and end.src[0].op is Ops.STORE else None
def _order_loops(k:Scheduler) -> Scheduler:
  """the output is written consecutively: the loop with the largest step is outermost. But a factor that is stored first is not stored again"""
  if (index:=_output_index(k)) is None: return k
  found = [x for u in k.ast.toposort() if (x:=_rows_of_products(u, k.rngs)) is not None and x[0]]
  first = found[0][1].ranges if found and all(r.arg[0] is not AxisType.UPCAST for r in k.rngs) else ()
  for i, axis in enumerate(loops:=k.upcastable_dims()):
    if (best:=max(loops[i:], key=lambda j: (k.rngs[j] in first, abs(_axis_step(index, k.rngs[j]) or 0)))) != axis:
      k.apply_opt(Opt(OptOps.SWAP, axis, best))
  return k
def _tile_dcache(k:Scheduler) -> Scheduler:
  """What the outermost loop reads again in every step should still be in the data cache: only a part of it is used at a time, for a block of steps"""
  if len(axes:=k.upcastable_dims()) < 2: return k
  loops, bufs, again = [k.rngs[i] for i in axes], [(_bytes(x.src[0].base), x.src[1].ranges) for x in k.bufs], dict[int, int]()
  for size, ranges in bufs:
    if loops[0] not in ranges and (i:=next((i for i, r in enumerate(loops) if r in ranges), None)) is not None: again[i] = again.get(i, 0) + size
  if not again or (most:=again[at:=max(again, key=again.__getitem__)]) <= DCACHE_BYTES: return k
  sizes, is_small = [_size(r) for r in loops], most <= 40960
  divisors = [[d for d in range(1, n + 1) if n % d == 0] for n in sizes]
  def used(block, everything=False):
    """how much of the buffers that the outermost loop goes through is used in a block"""
    return sum(size * prod(n / full for n, r, full in zip(block, loops, sizes) if r in ranges) for size, ranges in bufs
               if loops[0] in ranges and (everything or loops[at] not in ranges))
  blocks = [b for b in itertools.product(*divisors[:at]) if used(b, is_small) <= (most if is_small else 65536)] if used(sizes) > 131072 else []
  block, ret = max(blocks, key=lambda b: (prod(b), b[-1]), default=()), k.copy()
  part = max(d for d in divisors[at] if d == 1 or most * d <= DCACHE_BYTES * sizes[at])
  try:
    for r, n in (*zip(loops, block), *(zip(loops[at+1:], sizes[at+1:]) if block else ()), (loops[at], part)):
      if n > 1: ret.apply_opt(Opt(OptOps.SPLIT, ret.rngs.index(r), (n, AxisType.LOOP)))
    for inner, outer in itertools.pairwise(() if block else axes[at::-1]): ret.apply_opt(Opt(OptOps.SWAP, inner, outer))
  except KernelOptError: return k
  return ret
def lane_axes(k:Scheduler) -> list[UOp|None]:
  """The axes that can have the vectors, the best one first: that of the output, or those of a sum. An exact sum of products has none"""
  n, index = lane_count(k.ast), _output_index(k)
  def axes(ranges): return [r for r in sorted(ranges, key=lambda r: r.arg) if _is_const_range(r) and r.arg[0] is AxisType.WEAK]
  return dedup([*(r for r in (axes(k.ast.src[0].src[1:]) if index is not None else ()) if _axis_step(index, r) == 1 and _size(r) > n // 4),
                *(r for u in k.ast.toposort() if u.op is Ops.REDUCE and u.dtype in (I32, I64) for r in reversed(axes(u.ranges)) if _size(r) % n == 0),
                None])
def split_lane(k:Scheduler, lane:UOp|None) -> Scheduler|None:
  """k with the steps for a vector as an axis of their own, None if there is no vector code for it"""
  ret, n = k.copy(), lane_count(k.ast)
  if lane is not None:
    axis = k.rngs.index(lane)
    if _size(lane) % n: ret.apply_opt(Opt(OptOps.PADTO, axis, n))
    ret.apply_opt(Opt(OptOps.SPLIT, axis, (n, AxisType.UPCAST)))
  ret.ast = _simplify(ret.ast)
  return ret if (lowered:=_lower_sink(ret.ast)) is not None and any(map(_is_pie, lowered.toposort())) else None
def optimize_esp32s3(k:Scheduler) -> Scheduler:
  (k:=k.copy()).ast = graph_rewrite(k.ast, pm_narrow_gate, name="narrow gates")
  if (with_lanes:=next((x for lane in lane_axes(k) if (x:=split_lane(k, lane)) is not None), None)) is not None:
    return _share(_tile_dcache(_order_loops(with_lanes)))
  k.ast = graph_rewrite(k.ast, pm_forget_fits, name="no lanes")
  return _share(hand_coded_optimizations(k if k.reduceops else _order_loops(k)))

# ***** a whole model *****

# Most steps get the call of a kernel and a function for the data of its constant buffers. They return the calls that take its place
ConstData = Callable[[int], memoryview|None]

def _memory(a:UOp) -> Buffer|None: return b.base if a.op is Ops.BUFFER and isinstance(b:=a.buffer, Buffer) else None
def _loads(u:UOp, slot:int|None=None) -> list[UOp]:
  """what is read from the buffers, or from one of them"""
  return [x for x in u.toposort() if x.op is Ops.INDEX and x.src[0].op is Ops.PARAM and slot in (None, x.src[0].arg.slot)]

def evaluate(u:UOp, axes:Sequence[UOp]) -> list[int]|None:
  """an index or a condition for all steps of the axes. None if it depends on anything else"""
  if not {*u.ranges} <= {*axes} or any(x.is_invalid or x.op not in {Ops.CONST, Ops.RANGE, *syms} for x in u.toposort()): return None
  u = u.substitute({r: UOp.variable(f"i{i}", 0, int(r.vmax)) for i, r in enumerate(axes)})
  return [u.sym_infer({f"i{i}": x for i, x in enumerate(at)}) for at in itertools.product(*[range(_size(r)) for r in axes])]

def split_concat(c:UOp, const:ConstData) -> list[UOp]:
  """A concat along the consecutive axis whose parts are no whole vectors, like 48, 24 and 24 channels: a kernel for each part, up to where the
  next one starts at a multiple of 16 from its own start"""
  if len(ends:=c.body.src) != 1 or (st:=ends[0].src[0]).op is not Ops.STORE or st.src[0].dtype not in SMALL: return [c]
  for o in ends[0].ended_ranges:
    if _axis_step(st.src[0].src[1], o) != 1: continue
    starts, cuts = {u.src[1].val for u in st.toposort() if u.op is Ops.CMPLT and u.src[0] is o and u.src[1].op is Ops.CONST}, [0]
    for at in sorted(x for x in starts if 0 < x <= o.vmax):
      if (at - cuts[-1]) % lane_count(c.body) != 0: cuts.append(at)
    if len(cuts) > 1: return [c.replace(src=(graph_rewrite(c.body.substitute({o: o.replace(src=(o.src[0].const_like(hi - lo),)) + lo}),
                                                           sym+pm_flatten_range, name="part of a concat"), *c.src[1:]))
                              for lo, hi in itertools.pairwise([*cuts, int(o.vmax) + 1])]
  return [c]

class Factor(NamedTuple):
  f: UOp
  ks: Sequence[UOp]  # the axes of the sum
  other: UOp         # the other factor
  reads: int         # how often each of its values is read

def _factors(body:UOp) -> list[Factor]:
  """The factors of all sums of products. What has one value for each lane, like a bias, is one too: it only gets zeros behind it, up to a vector"""
  ret, uops = list[Factor](), body.toposort()
  for red in [u for u in uops if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD]:
    if (mul:=_strip_casts(red.src[0])).op is not Ops.MUL: continue
    for f, other in (mul.src, mul.src[::-1]):
      ret.append(Factor(f:=_strip_casts(f), red.src[1:], other, prod(map(_size, {*red.ranges, *red.src[1:]})) // prod(map(_size, f.ranges))))
  ret += [Factor(u, (), u, 1) for u in _loads(body) if len(u.src[1].get_idx().ranges) == 1]
  return [x for i, x in enumerate(ret) if all(map(_is_const_range, x.f.ranges)) and x.f not in [y.f for y in ret[:i]]]

Steps = dict[UOp, tuple[int, int]]  # of each axis the first step and the one after the last

def _steps_read(load:UOp) -> Steps|None:
  """The steps for which a load of a constant is valid, None if it does not read every value once"""
  steps, at, idx = {r: (0, _size(r)) for r in load.ranges}, 1, load.src[1].get_idx()
  for c in load.src[1].get_valid().split_uop(Ops.AND):
    if c.op is Ops.CONST: continue
    if (parsed:=parse_valid(c)) is None or (r:=parsed[0]) not in steps: return None
    (_, is_upper, limit), (lo, hi) = parsed, steps[r]
    steps[r] = (lo, min(hi, limit + 1)) if is_upper else (max(lo, limit), hi)
  for step, size in sorted((abs(_axis_step(idx, r) or 0), hi - lo) for r, (lo, hi) in steps.items() if hi - lo != 1):
    if step != at: return None
    at *= size
  return steps if at == load.src[0].max_numel() else None

def _layout(x:Factor, steps:Steps, lane:UOp|None, n:int) -> tuple[UOp, int]:
  """Where a value is if the factor is read consecutively, and how many values there are. First come the axes that are loops around the sum, as they
  are, then those of the sum, in the order that the other factor has in memory. The values for n steps of the lane are next to each other"""
  idxs = [[u.src[1].get_idx() for u in v.toposort() if u.op is Ops.INDEX] for v in (x.f, x.other)]
  # 0 is outermost: it is an axis that decides which of two buffers is read, like in a concat
  def ordered(axes:Iterable[UOp], idxs:list[UOp]) -> list[UOp]:
    return sorted(axes, key=lambda r: (-(max([abs(_axis_step(i, r) or 0) for i in idxs], default=0) or sys.maxsize), r.arg))
  def read(r:UOp) -> tuple[UOp, int]: return r - steps[r][0], steps[r][1] - steps[r][0]
  # the outermost part first, each with its number of steps
  parts = [read(r) for r in ordered(x.f.ranges, idxs[0]) if r not in x.ks and r is not lane]
  inner = [read(r) for r in ordered(x.f.ranges, idxs[1]) if r in x.ks]
  parts += inner if lane is None else [(lane // n - steps[lane][0] // n, ceildiv(read(lane)[1], n)), *inner, (lane % n, n)]
  pos = UOp.const(0, dtypes.weakint)
  for u, size in parts: pos = pos * size + u
  return graph_rewrite(pos, sym, name="layout"), prod(size for _, size in parts)

def _stored(f:UOp, new:UOp, steps:Steps, lane:UOp|None=None, n:int=1) -> UOp:
  """The store of a factor in its layout. new: where a value is. With a lane, a last vector that is not full gets zeros behind its values"""
  loops = {r: r.replace(src=(r.src[0].const_like(round_up(hi - lo, n) if r is lane else hi - lo),)) for r, (lo, hi) in steps.items()}
  if lane is not None: f = f.src[0].index(f.src[1].get_idx().valid(f.src[1].get_valid() & (lane < steps[lane][1])))
  store = new.store(f.cast(new.dtype)).substitute({r: loops[r] + lo for r, (lo, _) in steps.items()}, walk=True)
  return graph_rewrite(store, sym, name="store a factor").end(*loops.values())

PACK_READS = 8  # storing a factor is worth it if every value is read more often than this

def lay_out(ren:Renderer, bounds:dict[Buffer, tuple[int, int]], onetime:list[UOp], c:UOp, const:ConstData) -> list[UOp]:
  """The axis for the vectors and the layout of the factors are one decision. For every axis that is possible, all factors get the layout that its
  instructions read consecutively, and the first axis that has instructions then is taken. A kernel stores a factor in its layout. For a constant one,
  like the weights of a convolution, it is one of the onetime kernels. For data that is read again and again, like in an attention, it runs each time:
  as it is, its values are far apart and leave the cache before they are read again"""
  body = graph_rewrite(state_bounds(bounds, c.body, c.src[1:], const), pm_narrow_gate, name="narrow gates")
  factors, n = _factors(body), lane_count(body)
  for lane in lane_axes(Scheduler(body, ren)):
    moved, args, once, before = dict[UOp, UOp](), list(c.src[1:]), list[UOp](), list[UOp]()
    for x in factors:
      if lane is not None and lane not in x.f.ranges: continue
      params, dt, steps = [u for u in x.f.toposort() if u.op is Ops.PARAM], x.f.dtype, {r: (0, _size(r)) for r in x.f.ranges}
      if constant:=x.f.op is Ops.INDEX and x.f.src[0].op is Ops.PARAM and const(slot:=params[0].arg.slot) is not None:
        if len(_loads(body, slot)) != 1 or (read:=_steps_read(x.f)) is None or (lane is not None and read[lane][0] % n != 0): continue
        # int8 weights of int16 data are stored as int16
        steps, dt = read, dtypes.int16 if lane is not None and n == 8 and dt == dtypes.int8 and x.ks else dt
      # if every output has a lane of its own, no value is read alone
      elif lane in body.src[0].src[1:] and n == LANES and dt == dtypes.int8 and x.reads >= PACK_READS and {*x.ks} & {*x.f.ranges}:
        if any(u.op is Ops.REDUCE for u in x.f.toposort()) or all(const(u.arg.slot) is not None for u in params): continue
        slot = len(args)
      else: continue
      pos, size = _layout(x, steps, lane, n)
      p = params[0].replace(src=(params[0].src[0].const_like(size), *params[0].src[1:]), arg=replace(params[0].arg, slot=0, dtype=dt, vmin_vmax=None))
      at = pos.valid(x.f.src[1].get_valid()) if constant else pos
      if x.f.op is Ops.INDEX and at is x.f.src[1] and (not constant or (dt, size) == (x.f.dtype, params[0].max_numel())): continue
      # the zeros behind the values of a constant are in its memory too
      values = [int(x.f.vmin), int(x.f.vmax), *[0]*(size > params[0].max_numel())] if constant and dt in SMALL else None
      moved[x.f] = p.replace(arg=replace(p.arg, slot=slot, vmin_vmax=(min(values), max(values)) if values else None)).index(at)
      value = x.f.substitute({u: u.replace(arg=replace(u.arg, slot=i+1, vmin_vmax=None)) for i, u in enumerate(params)}, walk=True)
      store = _stored(value, p.index(pos), steps, *((lane, n) if constant else ()))
      args[slot:slot+1] = [UOp.new_buffer(args[params[0].arg.slot].device, size, dt)]
      (once if constant else before).append(c.replace(src=(body.replace(src=(store,)), args[slot], *[c.src[1+u.arg.slot] for u in params])))
    new_body = state_fits(body, const, moved)
    if split_lane(Scheduler(new_body, ren), lane) is None: continue
    onetime += once
    return [*before, c.replace(src=(new_body, *args))]
  return [c.replace(src=(state_fits(body, const, {}), *c.src[1:]))]

def _constant(u:UOp, axes:Sequence[UOp], const:ConstData) -> list[int]|None:
  """the values of a constant for all steps of the axes, 0 where it is not read"""
  if (u:=_strip_casts(u)).op is Ops.CONST: return [int(u.val)] * prod(map(_size, axes))
  if u.op is Ops.WHERE:  # like the bias of a layer that is one part of a concat
    gate, x, y = evaluate(u.src[0], axes), *[_constant(v, axes, const) for v in u.src[1:]]
    return None if gate is None or x is None or y is None else [a if g else b for g, a, b in zip(gate, x, y)]
  if u.op is not Ops.INDEX or u.src[0].op is not Ops.PARAM or (d:=const(u.src[0].arg.slot)) is None: return None
  idx, valid = evaluate(u.src[1].get_idx(), axes), evaluate(u.src[1].get_valid(), axes)
  return None if idx is None or valid is None else [d[i] if ok else 0 for i, ok in zip(idx, valid)]

def _fitting_cuts(shr:UOp, const:ConstData, lanes:int, moved:dict[UOp, UOp]) -> tuple[int, ...]|None:
  """See fits_lanes, for (sum(a*w) + b) >> s with constants w and b, and any a that is possible: where the sum has to be cut"""
  sums, rest = partition(shr.src[0].split_uop(Ops.ADD), lambda u: u.op is Ops.REDUCE)
  if len(sums) != 1 or sums[0].arg[0] is not Ops.ADD or (mul:=_strip_casts(sums[0].src[0])).op is not Ops.MUL: return None
  for f, a in (mul.src, mul.src[::-1]):
    if (f:=_strip_casts(f)).op is Ops.INDEX and f.src[0].op is Ops.PARAM and (w:=const(f.src[0].arg.slot)) is not None and \
       a.dtype in dtypes.ints and {*(ks:=sums[0].src[1:])} <= {*f.ranges} and all(_axis_step(f.src[1].get_idx(), r) is not None for r in ks): break
  else: return None
  own = [r for r in f.ranges if r not in ks]
  def index(load:UOp, axes:Sequence[UOp]) -> list[int]|None:  # the other axes are at their first step
    return evaluate(load.src[1].get_idx().substitute({r: r.const_like(0) for r in load.ranges if r not in axes}), axes)
  # where the weights of one sum are: from the start of each one, in the order in which they are in memory
  starts, valid, at, order = index(f, own), evaluate(f.src[1].get_valid(), own), index(f, ks), index(moved.get(f, f), ks)
  bias = [v for u in rest if (v:=_constant(u, own, const)) is not None]
  if starts is None or valid is None or at is None or order is None or len(bias) != len(rest): return None
  cols = [i - at[0] for _, i in sorted(zip(order, at))]
  # How far every product can take the sum down and up. a is 0 where it is padding. b is added first, so what it is alone has to fit too
  data = w.tolist()
  lo, hi, sides = int(a.vmin), int(a.vmax), list[tuple[list[int], list[int]]]()
  down, up = [{v: max(0, v*x, v*y) for v in {0, *data}} for x, y in ((-lo, -hi), (lo, hi))]
  for start, ok, b in zip(starts, valid, map(sum, zip(*bias)) if bias else itertools.repeat(0)):
    row = [data[start+i] for i in cols] if ok else [0]*len(cols)
    sides.append((list(itertools.accumulate(map(down.__getitem__, row), initial=max(-b, 0))),
                  list(itertools.accumulate(map(up.__getitem__, row), initial=max(b, 0)))))
  # for int16 the lanes have 40 bits, but an int32 sum wraps around before
  if lanes == 8: return () if max(x[-1] for s in sides for x in s) <= min((1 << 39) - 1, int(shr.dtype.max)) else None
  # a sum that reaches the limit of its lane stays there. If the steps after that cannot bring it back into the range of int8, the result is the same
  back = LANE_MAX - (127 << (_const_value(shr.src[1]) or LANE_BITS))
  def stays(x:list[int], other:list[int], back:int) -> bool:
    return x[0] <= LANE_MAX and ((i:=bisect_right(x, LANE_MAX)) == len(x) or other[-1] - other[i] <= back)
  if all(stays(up, down, back) and stays(down, up, back - 1) for down, up in sides): return ()
  # every piece is as long as it can be. The first one starts with b, the others with the low bits that are left in the lanes
  cuts, total = [0], len(cols)
  while (i:=cuts[-1]) < total:
    end = min(bisect_right(x, x[i] + most if i else LANE_MAX) - 1 for s in sides for x, most in zip(s, (LANE_MAX, PIECE_MAX)))
    if end < total: end -= (end - i) % (16 if total % 16 == 0 else 1)
    if end <= i: return None
    cuts.append(end)
  return tuple(cuts[1:-1])

def state_bounds(bounds:dict[Buffer, tuple[int, int]], body:UOp, args:Sequence[UOp], const:ConstData) -> UOp:
  """The weights and biases are known here, and from them the values that every buffer can have, which bounds collects. What the kernel reads is told
  to it as the range of a parameter"""
  # a buffer that has memory already, like an input or a state, can have other values before it is written
  def buf(p:UOp) -> Buffer|None: return b if (b:=_memory(args[p.arg.slot])) is not None and not b.is_allocated() else None
  stores, known = {u.src[0].src[0]: u for u in body.toposort() if u.op is Ops.STORE and u.src[0].op is Ops.INDEX}, dict[UOp, UOp]()
  for u in _loads(body):
    if u.dtype not in SMALL or (p:=u.src[0]) in stores: continue
    b = (min(d), max(d)) if (d:=const(p.arg.slot)) is not None else None if (k:=buf(p)) is None else bounds.get(k)
    if b is not None: known[p] = p.replace(arg=replace(p.arg, vmin_vmax=b))
  for p, st in stores.items():
    if p.op is not Ops.PARAM or p.dtype not in SMALL or (k:=buf(p)) is None: continue
    lo, hi, old = int((v:=st.src[1].substitute(known)).vmin), int(v.vmax), bounds.get(k)
    bounds[k] = (lo, hi) if old is None else (min(lo, old[0]), max(hi, old[1]))
  return body.substitute(known)

def state_fits(body:UOp, const:ConstData, moved:dict[UOp, UOp]) -> UOp:
  """The kernel with its factors in their new places. It is told which sums fit in the narrow lanes of the vector accumulator"""
  shrs = [u for u in body.toposort() if u.op is Ops.SHR and u.dtype in (I32, I64)]
  fits = {u: u.replace(src=(fits_lanes(u.src[0], n), u.src[1])) for u in shrs if (n:=_fitting_cuts(u, const, lane_count(body), moved)) is not None}
  # a factor can be stored in a larger type, but its product keeps the type it had
  body = body.substitute(fits).substitute({f: to.cast(f.dtype) for f, to in moved.items()}, walk=True)
  # what has only one value is not read at all
  return body.substitute({u: u.src[1].get_valid().where(u.const_like(u.src[0].vmin), u.const_like(0)) for u in _loads(body)
                          if u.src[0].vmin == u.src[0].vmax})

def share_constants(first:dict[tuple, UOp], c:UOp, const:ConstData) -> list[UOp]:
  """Constants with the same content are stored once: kernels that share their weights each got a copy of them when these were changed"""
  def shared(slot:int, a:UOp) -> UOp:
    return a if (d:=const(slot)) is None else first.setdefault((a.dtype, d.nbytes, hashlib.sha256(d).digest()), a)
  return [c.replace(src=(c.body, *[shared(slot, a) for slot, a in enumerate(c.src[1:])]))]

def prepare_model(ren:Renderer, linear:UOp, inputs:Container[UOp]) -> UOp:
  """linear: the calls of all kernels, linked to their buffers"""
  if any(c.op is not Ops.CALL or c.body.op is not Ops.SINK for c in linear.src): return linear
  read, onetime = dict[UOp, memoryview](), list[UOp]()  # reading it from a board takes a while
  def each_kernel(linear:UOp, step:Callable[[UOp, ConstData], list[UOp]]) -> UOp:
    # what no kernel writes is constant, except for the inputs
    written = {_memory(c.src[1+u.src[0].buf_uop.arg.slot]) for c in linear.src for u in c.body.toposort() if u.op is Ops.STORE}
    def const(args:Sequence[UOp], slot:int) -> memoryview|None:
      if (a:=args[slot]) in inputs or (b:=_memory(a)) is None or b in written or not b.is_allocated(): return None
      if a not in read: read[a] = cast(Buffer, a.buffer).as_memoryview().cast(a.dtype.fmt or "B" if a.dtype in dtypes.ints else "B")
      return read[a]
    return linear.replace(src=tuple(y for c in linear.src for y in step(c, partial(const, c.src[1:]))))
  linear = each_kernel(linear, split_concat)
  linear = linear.replace(src=tuple(c.replace(src=(simplify_axes(c.body), *c.src[1:])) for c in linear.src))
  linear = each_kernel(linear, partial(lay_out, ren, {}, onetime))
  run_linear(link_linear(compile_linear(linear.replace(src=tuple(onetime)), beam=0)))
  return each_kernel(linear, partial(share_constants, {}))

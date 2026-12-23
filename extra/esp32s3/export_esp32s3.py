"""Export a tinygrad model as a standalone ESP32-S3 C/H component (ESP-IDF / Arduino / PlatformIO)."""
from __future__ import annotations
import hashlib, itertools, pathlib, sys
from dataclasses import replace
from typing import Any
import numpy as np
from tinygrad import Context, Tensor, dtypes
from tinygrad.codegen import create_linear, to_program
from tinygrad.codegen.rangeify import pm_insert_stages
from tinygrad.codegen.simplify import pm_flatten_range, pm_load_collapse, pm_split_ranges
from tinygrad.device import Buffer
from tinygrad.dtype import DType, _to_np_dtype, can_lossless_cast
from tinygrad.engine.realize import link_linear
from tinygrad.helpers import Target, dedup, partition, prod, round_up, unwrap
from tinygrad.renderer.esp32s3 import ESP32S3Renderer, LANE_MAX, LANES, PIECE_MAX, fits_lanes, lane_count, value_bounds
from tinygrad.uop.ops import GroupOp, Ops, PatternMatcher, UOp, graph_rewrite
from tinygrad.uop.symbolic import invalid_gate, sym
from extra.esp32s3.row_schedule import interleave_rows
from extra.export_model import compile_net, iter_kernel_calls

def ctype(dt:DType) -> str: return "float" if dt == dtypes.float32 else f"{'' if dt in dtypes.sints else 'u'}int{8*dt.itemsize}_t"

def _hexdump(b:bytes) -> str:
  return ",\n".join("  " + ", ".join(f"0x{x:02x}" for x in b[i:i+16]) for i in range(0, len(b), 16)) or "  0x00"

def _pack_tier(items:list[tuple[str, int, int, int]], budget:int) -> tuple[dict[str, tuple[str, int]], int, int]:
  """First-fit 16B-aligned lifetime packer: hot/small intermediates in internal SRAM (up to budget), overflow in PSRAM."""
  def place(pool:list[tuple[int, int, int, int]], sz:int, lo:int, hi:int, limit:int) -> int|None:
    off = 0
    while off + sz <= limit:
      nxt = max((b for a, b, s, e in pool if s <= hi and lo <= e and a < off + sz and off < b), default=off)
      if nxt == off:
        pool.append((off, off + sz, lo, hi))
        return off
      off = nxt
    return None
  sram_pool: list[tuple[int, int, int, int]] = []
  placed: dict[str, tuple[str, int]] = {}
  for name, sz, lo, hi in (small_first:=sorted(items, key=lambda x: (x[1], x[2]))):
    if (off:=place(sram_pool, sz, lo, hi, budget)) is not None: placed[name] = ("sram", off)
  # no order is always the best one. What ends highest is placed first in the next try
  rest, best = [x for x in small_first if x[0] not in placed], (0, {}) if len(placed) == len(items) else (sys.maxsize, {})
  least = max((sum(sz for _, sz, lo, hi in rest if lo <= step <= hi) for _, _, step, _ in rest), default=0)
  for key in (lambda x: (x[1], x[2]), lambda x: (-x[1], x[2]), lambda x: (-x[1], -x[3]), lambda x: (-x[1]*(x[3]-x[2]+1), x[2])):
    order = sorted(rest, key=key)
    for _ in range(32):
      if best[0] <= least: break
      pool: list[tuple[int, int, int, int]] = []
      offs = {name: ("psram", unwrap(place(pool, sz, lo, hi, sys.maxsize))) for name, sz, lo, hi in order}
      if (size:=max(b for _, b, _, _ in pool)) < best[0]: best = size, offs
      order.insert(0, order.pop(max(range(len(order)), key=lambda i: offs[order[i][0]][1] + order[i][1])))
  return placed | best[1], max((b for _, b, _, _ in sram_pool), default=0), best[0]

pm_ungate = PatternMatcher([(invalid_gate, lambda cond,x,i: x)])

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
  if len(loads:=[u for u in body.toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM and u.src[0].arg.slot == slot]) != 1: return None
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

def fuse_elementwise(linear:UOp, outputs:list[Buffer]) -> UOp:
  """A kernel that only reads the result of a convolution element by element, like the table of an activation, is done in the kernel of the convolution:
  the intermediate values are not written to PSRAM and read again. The scheduler keeps them apart, because at first a table is a sum over its entries"""
  if any(c.op is not Ops.CALL or c.body.op is not Ops.SINK for c in linear.src): return linear
  calls = [c.replace(src=(graph_rewrite(c.body, pm_load_collapse, name="tables"), *c.src[1:])) for c in linear.src]
  def key(a:UOp) -> int|None: return id(a.buffer.base) if a.op is Ops.BUFFER else None
  def used(c:UOp) -> list[int]: return sorted({u.arg.slot for u in c.body.toposort() if u.op is Ops.PARAM and u.arg.slot >= 0})
  uses: dict[int|None, list[int]] = {}
  for i, c in enumerate(calls):
    for slot in used(c): uses.setdefault(key(c.src[1+slot]), []).append(i)
  removed, kept = set[int](), {id(b.base) for b in outputs}
  for i, c in enumerate(calls):
    if (user:=_single_store(c.body)) is None or any(u.op is Ops.REDUCE for u in c.body.toposort()): continue
    for load in (loads:=[u for u in user[1].src[1].toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM]):
      b = c.src[1+load.src[0].arg.slot]
      # it is written by one kernel, and read only here and only once
      if (k:=key(b)) is None or k in kept or sum(key(c.src[1+u.src[0].arg.slot]) == k for u in loads) != 1: continue
      if len(at:=uses[k]) != 2 or (j:=at[0]) >= i or j in removed or key(calls[j].src[1]) != k: continue
      if (made:=_single_store(calls[j].body)) is None or not any(u.op is Ops.REDUCE for u in calls[j].body.toposort()): continue
      if load.src[1].get_valid() is not UOp.const(True) or load.src[0].max_numel() != made[1].src[0].src[0].max_numel(): continue
      if b.buffer is not b.buffer.base or made[1].src[0].dtype != load.dtype: continue
      # every element is read once: the axes of the first kernel are axes of this one
      idx, steps = load.src[1].get_idx(), {r: abs(_stride(made[2], r)) for r in made[0].src[1:]}
      if prod(int(r.vmax) + 1 for r in user[0].src[1:]) != load.src[0].max_numel() or 0 in steps.values(): continue
      axes = {r: (idx // step % (int(r.vmax) + 1)).ssimplify() for r, step in steps.items()}
      if len(set(axes.values())) != len(axes) or not all(x.op is Ops.RANGE and x.vmax == r.vmax for r, x in axes.items()): continue
      if any(key(calls[n].src[1]) in {key(a) for a in calls[j].src[2:]} for n in range(j+1, i)): continue  # its inputs are the same until now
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
      for slot in used(calls[j])[1:]: uses[key(calls[j].src[1+slot])] = sorted([i if n == j else n for n in uses[key(calls[j].src[1+slot])]])
      removed.add(j)
      break
  return linear.replace(src=tuple(c for i, c in enumerate(calls) if i not in removed))

def split_concats(linear:UOp) -> UOp:
  """A concat along the consecutive axis whose parts are no whole vectors, like 48, 24 and 24 channels: a kernel for each part, up to where the
  next one starts at a multiple of 16 from its own start"""
  parts: dict[UOp, list[UOp]] = {}
  for c in iter_kernel_calls(linear):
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

def pad_vectors(linear:UOp) -> UOp:
  """Constants with one value per output channel, like a bias, get zeros behind them: they are read as whole vectors"""
  calls, new = list(iter_kernel_calls(linear)), {}
  written = {id(c.src[1].buffer.base) for c in calls if c.src[1].op is not Ops.PARAM}
  for c in calls:
    body, args = c.body, list(c.src[1:])
    for slot, a in enumerate(args):
      if a.op is not Ops.BUFFER or id(a.buffer.base) in written or a.max_numel() % LANES == 0: continue
      loads = [u for u in body.toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM and u.src[0].arg.slot == slot]
      if len(loads) != 1 or len(loads[0].src[1].get_idx().ranges) != 1 or a.max_numel() == 1: continue
      data = np.frombuffer(a.buffer.as_memoryview(), _to_np_dtype(a.dtype))
      args[slot] = Tensor(np.pad(data, (0, -data.size % LANES)), device=a.device).realize().uop.base
      body = body.substitute({loads[0]: _resized(loads[0], loads[0].src[1], args[slot].max_numel())})
    if body is not c.body: new[c] = c.replace(src=(body, *args))
  return linear.substitute(new)

def _layouts(body:UOp, slot:int, a:UOp) -> list[tuple[UOp, UOp|None, str, np.ndarray]]:
  """The memory layouts that are worth a try for the constant a, the best one first: its INDEX in the body, the INDEX with the new layout (None if
  it is the one that a has), an instruction that shows that the kernel can use it, and the data"""
  loads = [u for u in body.toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM and u.src[0].arg.slot == slot]
  if len(loads) != 1 or (window:=_window(load:=loads[0])) is None: return []
  stores = [u for u in body.toposort() if u.op is Ops.STORE]
  stored, old = _in_window(UOp.sink(*[u.src[1] for u in stores]), window)
  if (found:=_reading_order(stored, slot)) is None: return []
  _, axes, order, own = found
  data = np.frombuffer(a.buffer.as_memoryview(), _to_np_dtype(a.dtype)).reshape([int(r.vmax) + 1 for r in axes])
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

def reorder_weights(linear:UOp, ren:ESP32S3Renderer) -> UOp:
  """Constant factors of a sum, like the weights of a convolution, get the memory layout that their kernel reads consecutively, if that lets it
  use the vector multiply-add: the values for 16 output channels next to each other, or whole rows of the sum."""
  calls = list(iter_kernel_calls(linear))
  written = {id(c.src[1].buffer.base) for c in calls if c.src[1].op is not Ops.PARAM}
  def code(body:UOp) -> str: return to_program(body, ren).src[2].arg
  new: dict[UOp, UOp] = {}
  for c in calls:
    body, args = c.body, list(c.src[1:])
    layouts = {slot: ls for slot, a in enumerate(args) if a.op is Ops.BUFFER and id(a.buffer.base) not in written and (ls:=_layouts(body, slot, a))}
    chosen: dict[int, np.ndarray] = {}
    # a kernel with more than one sum: all of them have to be ready for the vectors
    if len(lanes:={slot: ls[0] for slot, ls in layouts.items() if ls[0][2].endswith(".qacc")}) > 1:
      together = body.substitute({load: moved for load, moved, _, _ in lanes.values()})
      if f"s{128//lane_count(body)}.qacc" in (src:=code(together)) and "qdot" not in src: body, chosen = together, {slot: x[3] for slot, x in lanes.items()}
    for slot, ls in layouts.items():
      if slot in chosen: continue
      for load, moved, instr, value in ls:
        if moved is not None and instr in code(new_body:=body.substitute({load: moved})):
          body, chosen[slot] = new_body, value
          break
    for slot, value in chosen.items():
      args[slot] = Tensor(np.ascontiguousarray(value).reshape(-1), device=args[slot].device).realize().uop.base
    if body is not c.body: new[c] = c.replace(src=(body, *args))
  return linear.substitute(new)

PACK_READS = 8  # storing a factor is worth it if every value is read more often than this

def pack_factors(linear:UOp, ren:ESP32S3Renderer) -> UOp:
  """Data times data, like in an attention: a factor that is read again and again is stored in the layout that weights have, 16 consecutive values
  for the output lanes, by a kernel of its own before. As it is, its values are far apart: they leave the cache before they are read again"""
  ret: list[UOp] = []
  written = {id(c.src[1].buffer.base) for c in iter_kernel_calls(linear) if c.src[1].op is Ops.BUFFER}
  def is_data(a:UOp) -> bool: return a.op is not Ops.BUFFER or id(a.buffer.base) in written
  for c in linear.src:
    if c.op is Ops.CALL and c.body.op is Ops.SINK and (found:=_single_store(c.body)) is not None:
      lanes = [r for r in found[0].src[1:] if abs(_stride(found[2], r)) == 1 and r.vmax >= LANES]
      for red in [u for u in c.body.toposort() if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD and u.src[0].op is Ops.MUL]:
        if len(lanes) != 1 or not all(r.op is Ops.RANGE and r.src[0].op is Ops.CONST for r in red.src[1:]): continue
        for f in [u.src[0] if u.op is Ops.CAST else u for u in red.src[0].src]:
          uops, axes, o = f.toposort(), list(f.ranges), lanes[0]
          params, inner = [u for u in uops if u.op is Ops.PARAM], [r for r in axes if r in red.src[1:]]
          if f.dtype != dtypes.int8 or o not in axes or not inner or not all(r.src[0].op is Ops.CONST for r in axes): continue
          if any(u.op is Ops.REDUCE for u in uops) or not any(is_data(c.src[1+u.arg.slot]) for u in params): continue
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

def _const_data(a:UOp, written:set[int]) -> np.ndarray|None:
  if a.op is not Ops.BUFFER or id(a.buffer.base) in written: return None
  return np.frombuffer(a.buffer.as_memoryview(), _to_np_dtype(a.dtype)).astype(np.int64)

def _values(load:UOp, data:np.ndarray, axes:list[UOp]) -> np.ndarray:
  """what an INDEX reads, as an array with these axes"""
  idx = load.src[1].get_idx()
  at = int(idx.substitute({r: r.const_like(0) for r in idx.ranges}).ssimplify())
  for i, r in enumerate(axes): at = at + (_stride(idx, r) * np.arange(int(r.vmax) + 1)).reshape([-1 if i == j else 1 for j in range(len(axes))])
  return data[at]

def _linear(u:UOp) -> bool:
  return u.src[1].get_valid() is UOp.const(True) and _linear_index(u.src[1].get_idx())

def _sum_steps(shr:UOp, args:list[UOp], written:set[int], known:dict[UOp, tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]|None:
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
    return None if (d:=_const_data(args[u.src[0].arg.slot], written)) is None else (u, d)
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

def _fitting_steps(shr:UOp, args:list[UOp], written:set[int], known:dict[UOp, tuple[int, int]], lanes:int) -> int|None:
  """See fits_lanes: 0 if all steps fit, or how many do"""
  # outside of the window the weights are 0, and so is the bias if it has the same one
  consts = [u for u in shr.toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM and _const_data(args[u.src[0].arg.slot], written) is not None]
  windows = [_window(u) for u in consts]
  if (window:=next((w for w in windows if w), {})):
    if any(w != window and (w is None or w or any(r in u.ranges for r in window)) for u, w in zip(consts, windows)): return None
    shr, known = _in_window(shr, window)[0], known
  if (found:=_sum_steps(shr, args, written, known)) is None: return None
  neg, pos = [np.cumsum(np.concatenate([x[:, -1:].clip(*c), x[:, :-1]], axis=1), axis=1) for x, c in zip(found, ((None, 0), (0, None)))]
  # b is added first, so what it is alone has to fit too. For int16 the lanes have 40 bits, but an int32 sum wraps around before
  if lanes == 8: return 0 if max(-neg.min(), pos.max()) <= min((1 << 39) - 1, int(shr.dtype.max)) else None
  if -neg.min() <= LANE_MAX and pos.max() <= LANE_MAX: return 0
  total = neg.shape[1] - 1
  for parts in range(2, 17):
    n = round_up(-(-total // parts), 16 if total % 16 == 0 else 1)
    at = [*range(0, total, n), total]
    if all(max(-(neg[:, j] - neg[:, i]).min(), (pos[:, j] - pos[:, i]).max()) <= PIECE_MAX for i, j in zip(at, at[1:])): return n
  return None

def split_axes(linear:UOp) -> UOp:
  """If weights are read with r//n or r%n, r is two axes. to_program splits it too, but the passes here look at the axes before that"""
  calls = list(iter_kernel_calls(linear))
  written, new = {id(c.src[1].buffer.base) for c in calls if c.src[1].op is not Ops.PARAM}, {}
  for c in calls:
    def split_weights(body:UOp) -> bool:
      if not any(u.op is Ops.REDUCE for u in body.toposort()): return False
      for u in body.toposort():
        if u.op is not Ops.INDEX or u.src[0].op is not Ops.PARAM or _const_data(c.src[1+u.src[0].arg.slot], written) is None: continue
        idx = u.src[1].get_idx().toposort()
        # the index of a table is a value, with all that it is calculated from
        if any(x.op is Ops.INDEX for x in idx): continue
        if any(x.op in (Ops.MOD, Ops.TRUNCMOD, Ops.DIV, Ops.TRUNCDIV) and x.src[0].op is Ops.RANGE for x in idx): return True
      return False
    body = c.body
    while split_weights(body):
      if (split:=graph_rewrite(body, pm_split_ranges+pm_flatten_range, init_ctx=dict, name="split axes")) is body: break
      body = graph_rewrite(split, sym+pm_flatten_range, name="simplify split axes")
    if body is not c.body: new[c] = c.replace(src=(body, *c.src[1:]))
  return linear.substitute(new)

def narrow_constants(linear:UOp) -> UOp:
  """int64 constants, like the biases of int16 convolutions, are stored as int32 if all their values fit"""
  calls = list(iter_kernel_calls(linear))
  written, new = {id(c.src[1].buffer.base) for c in calls if c.src[1].op is not Ops.PARAM}, {}
  for c in calls:
    args, subs = list(c.src[1:]), {}
    for u in c.body.toposort():
      if u.op is not Ops.INDEX or u.src[0].op is not Ops.PARAM or u.dtype != dtypes.int64: continue
      if (d:=_const_data(c.src[1+(slot:=u.src[0].arg.slot)], written)) is None or d.min() < dtypes.int32.min or d.max() > dtypes.int32.max: continue
      subs[u] = _resized(u, u.src[1], d.size, dtypes.int32).cast(dtypes.int64)
      args[slot] = Tensor(d.astype(np.int32), device=args[slot].device).realize().uop.base
    if subs: new[c] = c.replace(src=(c.body.substitute(subs, walk=True), *args))
  return linear.substitute(new)

def state_narrow_sums(linear:UOp) -> UOp:
  """The weights and biases are known here, and from them the values that every buffer can have: tell the renderer which sums fit in the narrow lanes
  of the vector accumulator."""
  calls = list(iter_kernel_calls(linear))
  def buf(u:UOp) -> int|UOp: return u if u.op is Ops.PARAM else id(u.buffer.base)
  written, bounds = {id(c.src[1].buffer.base) for c in calls if c.src[1].op is not Ops.PARAM}, {}
  new: dict[UOp, UOp] = {}
  for c in calls:
    args, known = list(c.src[1:]), {}
    for p in c.body.toposort():
      if p.op is not Ops.PARAM or p.dtype not in (dtypes.int8, dtypes.uint8, dtypes.int16): continue
      if (d:=_const_data(args[p.arg.slot], written)) is not None: known[p] = int(d.min()), int(d.max())
      elif buf(args[p.arg.slot]) in bounds: known[p] = bounds[buf(args[p.arg.slot])]
    for st in [u for u in c.body.toposort() if u.op is Ops.STORE and u.src[0].op is Ops.INDEX]:
      if (p:=st.src[0].src[0]).op is not Ops.PARAM or p.dtype not in (dtypes.int8, dtypes.uint8, dtypes.int16): continue
      b, old = value_bounds(st.src[1], known), bounds.get(buf(args[p.arg.slot]))
      bounds[buf(args[p.arg.slot])] = b if old is None else (min(b[0], old[0]), max(b[1], old[1]))
    shrs = [u for u in c.body.toposort() if u.op is Ops.SHR and u.dtype in (dtypes.int32, dtypes.int64)]
    fits = {u: n for u in shrs if (n:=_fitting_steps(u, args, written, known, lane_count(c.body))) is not None}
    body = c.body.substitute({u: u.replace(src=(fits_lanes(u.src[0], n), u.src[1])) for u, n in fits.items()})
    # a clamp that is not needed with these values, for example because they come from a ReLU, is stated again: without it the cast could wrap around
    clamps = {}
    for u in body.toposort():
      if u.op is not Ops.CAST or u.dtype not in (dtypes.int8, dtypes.int16) or u.src[0].dtype not in (dtypes.int32, dtypes.int64): continue
      least, most = int(u.dtype.min), int(u.dtype.max)
      (lo, hi), (klo, khi) = value_bounds(x:=u.src[0], {}), value_bounds(x, known)
      if (lo < least or hi > most) and least <= klo and khi <= most: clamps[u] = u.replace(src=(x.maximum(least).minimum(most),))
    body = body.substitute(clamps)
    if body is not c.body: new[c] = c.replace(src=(body, *args))
  return linear.substitute(new)

def share_constants(linear:UOp) -> UOp:
  """Constants with the same content are stored once: kernels that share their weights each got a copy of them when these were changed"""
  calls = list(iter_kernel_calls(linear))
  written = {id(c.src[1].buffer.base) for c in calls if c.src[1].op is not Ops.PARAM}
  first: dict[tuple, UOp] = {}
  def shared(a:UOp) -> UOp:
    if a.op is not Ops.BUFFER or id(a.buffer.base) in written or not a.buffer.is_allocated(): return a
    return first.setdefault((a.dtype, a.max_numel(), hashlib.sha256(a.buffer.as_memoryview()).digest()), a)
  return linear.substitute({c: c.replace(src=(c.body, *map(shared, c.src[1:]))) for c in calls})

def store_repeated_values(fn:UOp) -> UOp:
  """A value that is calculated with floats and read more than once by the same kernel, like a quantized softmax that is a factor of a matmul, is
  stored. The scheduler would calculate it again for every read, which is right for a GPU, but here that takes much longer than a load. The same for
  int8 values that are calculated from int16: a kernel that only reads the result has vectors with twice as many lanes"""
  repeated: set[UOp] = set()
  stages: dict[UOp, UOp] = {}
  for x in reversed(fn.toposort()):
    if x in repeated and x.op in GroupOp.Elementwise and not x.is_virtual and not (x.op is Ops.CAST and can_lossless_cast(x.src[0].dtype, x.dtype)):
      value = x.toposort(gate=lambda u: u is x or u.op in GroupOp.Elementwise|GroupOp.Movement)
      narrowed = x.dtype == dtypes.int8 and any(s.dtype == dtypes.int16 for u in value for s in u.src)
      if narrowed or any(u.op in GroupOp.ALU and u.dtype in dtypes.floats and not u.is_virtual for u in value): stages[x] = x.contiguous()
    passes = x in repeated and x not in stages and x.op not in {Ops.REDUCE, Ops.STAGE}
    repeated |= {s for s in x.src if passes or x.op in GroupOp.Broadcastable|{Ops.EXPAND} and x.max_numel() >= 2*s.max_numel()}
  return graph_rewrite(fn, pm_insert_stages, ctx=stages, bottom_up=True, name="store repeated values")

_SMP_HELPER = (pathlib.Path(__file__).with_name("esp32s3_smp.h")).read_text().strip()

def _in_turns(calls:list[tuple[str, list[str]]]) -> str:
  """kernels that take turns to do one row each. Every kernel counts its own rows: that is its last argument, if it needs the number"""
  buffers = [(fn, *[x for x in args if not x.isdigit()]) for fn, args in calls]
  order = [(kernels:=dedup(buffers)).index(x) for x in buffers]
  assert all(args[-1] == str(order[:i].count(order[i])) for i, (_, args) in enumerate(calls) if args[-1].isdigit())
  numbered = {order[i] for i, (_, args) in enumerate(calls) if args[-1].isdigit()}
  cases = "".join(f"      case {i}: {fn}({', '.join([*args, *([f'row[{i}]++'] if i in numbered else [])])}); break;\n"
                  for i, (fn, *args) in enumerate(kernels))
  return (f"  {{\n    static const unsigned char order[{len(order)}] = {{{','.join(map(str, order))}}};\n"
          + (f"    int row[{len(kernels)}] = {{0}};\n" if numbered else "")
          + f"    for (int i = 0; i < {len(order)}; i++) switch (order[i]) {{\n{cases}    }}\n  }}\n")

def export_esp32s3(model:Any, *inputs:Tensor, model_name:str="model", sram_budget:int=196608) -> tuple[str, str, dict[str, int]]:
  """The model as C (header, source, stats): Flash weights, 16B-aligned SRAM/PSRAM arenas (sram_budget=0 spills all to PSRAM, <0 unlimited),
  and zero-malloc dual-core dispatch."""
  in_ts = [x.contiguous().realize() for x in inputs]
  out = model.forward(*in_ts) if hasattr(model, "forward") else model(*in_ts)
  outs = [o.contiguous() for o in ([out] if isinstance(out, Tensor) else out)]
  fn, externs = Tensor.export(*outs)
  in_uops = [x.uop.base for x in in_ts]
  repl = [UOp.param(in_uops.index(e), e.dtype, e.max_numel(), "NULL") if e in in_uops else e for e in externs]
  # Retarget graph to NULL:ESP32S3 so create_linear/pm_contiguous_views enforce ESP32S3Renderer.view_align (16B) while weights stay readable on host
  fn_esp = fn.substitute({u: u.replace(arg=replace(u.arg, device="NULL")) for u in fn.toposort()
                          if hasattr(u.arg, "device") and u.arg.device is not None})
  with Context(DEV="NULL:ESP32S3", NO_MEMORY_PLANNER=1):
    linear = create_linear(store_repeated_values(fn_esp))
    linear = linear.substitute({u: u.replace(arg=replace(u.arg, device=repl[u.arg.slot].device))
                                for u in linear.toposort() if u.op is Ops.EXTERN and u.arg.name is None})
    linked = link_linear(linear, repl)
  ren, out_bufs = ESP32S3Renderer(Target("NULL", "ESP32S3", "xtensa-lx7-pie", props="aot=1")), [o.uop.base.buffer for o in outs]
  linked = pad_vectors(state_narrow_sums(split_axes(split_concats(fuse_elementwise(narrow_constants(linked), out_bufs)))))
  linked, turns = share_constants(pack_factors(reorder_weights(linked, ren), ren)), []
  num_kernels = len(linked.src)
  if ren.global_max[0] == 1: linked, turns = interleave_rows(linked, out_bufs, lambda body: to_program(body, ren).src[2].arg)
  functions, statements, bufs, weights = compile_net(linked, out_bufs, renderer=ren)
  ins, outs_n, syms = [f"input{i}" for i in range(len(inputs))], [f"output{i}" for i in range(len(out_bufs))], {}
  io_info = {**{f"input{i}": (t.nbytes(), t.dtype) for i, t in enumerate(in_ts)},
             **{f"output{i}": (o.nbytes(), o.dtype) for i, o in enumerate(outs)}}
  for _, args, _, _ in statements:  # a symbolic Variable is a scalar arg of the forward function
    for j, v in enumerate(args):
      if isinstance(v, UOp): syms[v.expr], args[j] = v.dtype, v.expr
  inter = {k for k in bufs if k not in {*weights, *ins, *outs_n}}
  life: dict[str, list[int]] = {}
  for step, (_, args, _, _) in enumerate(statements):
    for a in args:
      if a in inter: life[a] = [life.get(a, [step, step])[0], step]
  placed, sram_bytes, psram_bytes = _pack_tier([(k, round_up(bufs[k][0], 16), *life[k]) for k in inter if k in life],
                                               sram_budget if sram_budget >= 0 else sys.maxsize)
  flash_bytes, pfx = sum(b.nbytes for b in weights.values()), model_name.upper()

  fwd_args = [*(f"const {ctype(io_info[n][1])}* {n}" for n in ins), *(f"{ctype(dt)} {n}" for n, dt in syms.items()),
              *(f"{ctype(io_info[n][1])}* {n}" for n in outs_n)]
  fwd = f"void {model_name}_forward({', '.join(fwd_args)})"
  # the SIMD unit ignores an address's low 4 bits: it would read an unaligned int8/int16 buffer from the 16-byte boundary below it, without a fault
  simd = [n for n in ins + outs_n if io_info[n][1].itemsize < 4]
  note = f"/* {', '.join(simd)}: must be 16-byte aligned (e.g. __attribute__((aligned(16)))), {model_name}_forward traps if not */\n" if simd else ""
  check = f"  if (({' | '.join(f'(uintptr_t){n}' for n in simd)}) & 15u) __builtin_trap();\n" if simd else ""
  io = "".join(f"#define {pfx}_{k.upper()}_BYTES {io_info[k][0]}u\n#define {pfx}_{k.upper()}_NUMEL {io_info[k][0] // io_info[k][1].itemsize}u\n"
               for k in ins + outs_n)
  def arg(a:str) -> str:
    if a in weights: return f"(void*)(uintptr_t){a}_flash"
    if a in placed:
      tier, off = placed[a]
      return f"(void*)({model_name}_{'psram_' if tier == 'psram' else ''}arena + {off}u)"
    return f"(void*)(uintptr_t){a}" if a in ins else f"(void*){a}" if a in outs_n else a
  wrappers: dict[str, str] = {}
  calls: list[str] = []
  written_outs: set[str] = set()
  for kfn, kargs, gs, _ in statements:
    if kargs and kargs[0] in outs_n: written_outs.add(kargs[0])
    if gs[0] > 1:
      if kfn not in wrappers:
        uargs = ", ".join(f"(void*)a[{i}]" if a in bufs else f"({ctype(syms[a]) if a in syms else 'int'})a[{i}]" for i, a in enumerate(kargs))
        wrappers[kfn] = f"static void _tg_w_{kfn}(const uintptr_t *a, int g) {{ {kfn}({uargs}, g); }}"
      vals = ", ".join(f"(uintptr_t)({arg(a)})" for a in kargs)
      calls.append(f"  _tg_run2(_tg_w_{kfn}, (const uintptr_t[]){{{vals}}});\n")
    else:
      calls.append(f"  {kfn}({', '.join(map(arg, kargs))});\n")
  for at, n in reversed(turns): calls[at:at+n] = [_in_turns([(kfn, [arg(a) for a in kargs]) for kfn, kargs, _, _ in statements[at:at+n]])]
  for i, o in enumerate(outs):
    if (on:=f"output{i}") not in written_outs and o.uop.base in in_uops:
      src_in = f"input{in_uops.index(o.uop.base)}"
      calls.append(f"  for (size_t _i = 0; _i < {o.nbytes()}u; _i++) ((unsigned char*){on})[_i] = ((const unsigned char*){src_in})[_i];\n")
  for n in ins:
    if n not in bufs and all(n not in c for c in calls): calls.insert(0, f"  (void){n};\n")
  smp_note = "/* Not thread-safe / non-reentrant (uses static dual-core worker state) */\n" if wrappers else ""
  header = (f"#ifndef {pfx}_ESP32S3_H\n#define {pfx}_ESP32S3_H\n#include <stdint.h>\n#include <stddef.h>\n"
            f"#define {pfx}_FLASH_WEIGHT_BYTES {flash_bytes}u\n#define {pfx}_SRAM_ARENA_BYTES {sram_bytes}u\n"
            f"#define {pfx}_PSRAM_ARENA_BYTES {psram_bytes}u\n{io}#ifdef __cplusplus\nextern \"C\" {{\n#endif\n{note}{smp_note}{fwd};\n"
            f"#ifdef __cplusplus\n}}\n#endif\n#endif\n")
  arenas = [
    *([f"static unsigned char {model_name}_arena[{sram_bytes}] {pfx}_ARENA_ATTR __attribute__((aligned(16)));"] if sram_bytes else []),
    *([f"static unsigned char {model_name}_psram_arena[{psram_bytes}] {pfx}_PSRAM_ATTR __attribute__((aligned(16)));"] if psram_bytes else []),
  ]
  source = "\n\n".join([
    f'#include "{model_name}.h"\n#ifndef {pfx}_ARENA_ATTR\n#define {pfx}_ARENA_ATTR\n#endif\n'
    f'#ifndef {pfx}_PSRAM_ATTR\n#ifdef ESP_PLATFORM\n#include "esp_attr.h"\n#define {pfx}_PSRAM_ATTR EXT_RAM_BSS_ATTR\n#else\n'
    f'#define {pfx}_PSRAM_ATTR\n#endif\n#endif',
    *([_SMP_HELPER] if wrappers else []),
    *functions.values(),
    *(f"static const unsigned char {k}_flash[{b.nbytes}] __attribute__((aligned(16))) = {{\n{_hexdump(bytes(b.as_memoryview()))}\n}};"
      for k, b in weights.items()),
    *arenas, *wrappers.values(), f"{fwd} {{\n{check}" + "".join(calls) + "}\n"])
  return header, source, {"flash_weight_bytes": flash_bytes, "sram_arena_bytes": sram_bytes, "psram_arena_bytes": psram_bytes,
                          "num_kernels": num_kernels}

def export_esp32s3_component(model:Any, *inputs:Tensor, out_dir:str|pathlib.Path, model_name:str="model", sram_budget:int=196608) -> dict[str, Any]:
  header, source, stats = export_esp32s3(model, *inputs, model_name=model_name, sram_budget=sram_budget)
  (out:=pathlib.Path(out_dir)).mkdir(parents=True, exist_ok=True)
  (h:=out / f"{model_name}.h").write_text(header)
  (c:=out / f"{model_name}.c").write_text(source)
  (cm:=out / "CMakeLists.txt").write_text(f'idf_component_register(SRCS "{model_name}.c" INCLUDE_DIRS ".")\n'
                                          # without the limit for the whole file, or in a large model the inner loops call the helpers
                                          'target_compile_options(${COMPONENT_LIB} PRIVATE -O2 --param=inline-unit-growth=1000 -Wno-unused-variable)\n')
  return {"header": h, "source": c, "cmake": cm, **stats}

if __name__ == "__main__":
  import argparse
  p = argparse.ArgumentParser()
  p.add_argument("--out", default="esp32s3_demo_model")
  p.add_argument("--name", default="tiny_mlp")
  p.add_argument("--int8", action="store_true")
  args = p.parse_args()
  with Context(DEV="CPU"):
    if args.int8:
      w, x = Tensor.randint(32, 16, low=-64, high=64, dtype=dtypes.int8).realize(), Tensor.zeros(4, 32, dtype=dtypes.int8)
      def demo_fn(x:Tensor) -> Tensor: return x.matmul(w, dtype=dtypes.int32)
    else:
      w1, b1, w2, b2 = Tensor.randn(16, 32).realize(), Tensor.zeros(32).realize(), Tensor.randn(32, 4).realize(), Tensor.zeros(4).realize()
      x = Tensor.zeros(1, 16)
      def demo_fn(x:Tensor) -> Tensor: return (x @ w1 + b1).relu() @ w2 + b2
    info = export_esp32s3_component(demo_fn, x, out_dir=args.out, model_name=args.name)
    print(f"Exported to {args.out}: flash={info['flash_weight_bytes']} B, sram_arena={info['sram_arena_bytes']} B, kernels={info['num_kernels']}")

"""Kernels that follow each other are done row by row in turns, so the values between them never leave the data cache.

A value between two kernels that is larger than the cache goes over the PSRAM bus three times: a store fills the cache line first, the
line is written back, and the next kernel reads it. If every kernel of a group calculates one row of its output at a time, as soon as the
rows that it needs are there, only a few rows of such a value are used at once. They are kept in a small ring buffer: row y is at y % rows."""
from __future__ import annotations
import collections, functools
from dataclasses import dataclass
from typing import Any, Callable
import numpy as np
from tinygrad.device import Buffer
from tinygrad.helpers import dedup, prod
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.uop.ops import Ops, UOp, graph_rewrite
from tinygrad.uop.render import syms
from tinygrad.uop.symbolic import sym

CACHE = 64 << 10     # bytes of the data cache. A new line replaces the one that came first, also if that is still used
LINE = 64            # bytes of a cache line
IN_CACHE = 20 << 10  # a buffer up to this size is still there when the next kernel reads it, and nothing of one with twice the size
MAX_GROUP = 12       # kernels
# microseconds, measured on the board with the PSRAM at 80 MHz
LOAD = 0.5           # a line that is loaded: the kernel waits for it
STORE = 0.95, 0.42   # a line that is stored, less this part of the time to calculate it, which goes on while an old line is written back
LOST = 0.7           # a line of a ring that has left the cache is written back and loaded again
TAP, VECTOR = 0.005, 0.18  # to calculate 16 values: every product that is added, and every time that they are scaled
START = 1.5          # the start of a kernel for one row
START_BIAS = 0.025   # and for every value of a bias, they are packed at the start
START_TABLE = 1.2    # and for a table of 256 bytes, which becomes one of words

def evaluate(u:UOp, at:dict[UOp, np.ndarray]) -> np.ndarray|None:
  """an index or a condition for all values of its axes. None if it depends on anything else"""
  if not {*u.ranges} <= {*at} or any(x.is_invalid or x.op not in {Ops.CONST, Ops.RANGE, *syms} for x in u.toposort()): return None
  # sym_infer is made for numbers, but the operators in syms do the same with arrays
  axes = {r: UOp.variable(f"i{i}", 0, int(r.vmax)) for i, r in enumerate(at)}
  steps: dict[str, Any] = {v.expr: at[r] for r, v in axes.items()}
  return np.asarray(u.substitute(axes).sym_infer(steps))

def _terms(idx:UOp) -> list[tuple[UOp, int]]:
  """an index as a sum of values that are multiplied by constants"""
  return [(u, int(by)) for u, by in (x.pop_const(Ops.MUL) for x in idx.split_uop(Ops.ADD))]
def _sum(terms:list[tuple[UOp, int]]) -> UOp:
  return graph_rewrite(UOp.const(0, dtypes.weakint).usum(*[u*by for u, by in terms]), sym, name="simplify index")

@dataclass(frozen=True)
class Rows:
  """an access to a buffer, for one row of the output: idx is row*size + col, and it is in the rows lo[y] to hi[y]"""
  row: UOp
  col: UOp
  size: int
  lo: np.ndarray
  hi: np.ndarray

def _rows(index:UOp, y:UOp, size:int) -> Rows|None:
  """splits an INDEX into rows of so many elements. None if it is not certain that this is the same"""
  idx, valid = index.src[1].get_idx(), index.src[1].get_valid()
  total = index.src[0].max_numel()
  if total % size != 0: return None
  axes = list(dict.fromkeys([y, *idx.ranges, *valid.ranges]))
  if not all(r.op is Ops.RANGE and r.src[0].op is Ops.CONST for r in axes): return None
  # an axis like the channels, that is only multiplied and added, needs only its first and last step
  other = {r for u, _ in _terms(idx) if u.op is not Ops.RANGE for r in u.ranges} | set(valid.ranges) | {y}
  steps = [np.arange(int(r.vmax)+1) if r in other else np.array([0, int(r.vmax)]) for r in axes]
  if prod(len(s) for s in steps) > 1 << 23: return None
  at = {r: s.reshape([-1 if i == j else 1 for j in range(len(axes))]) for i, (r, s) in enumerate(zip(axes, steps))}
  shape = tuple(len(s) for s in steps)
  if (flat:=evaluate(idx, at)) is None or (ok:=evaluate(valid, at)) is None: return None
  flat, ok = np.broadcast_to(flat, shape), np.broadcast_to(ok, shape)
  if not ok.any(): return None
  # an index of a padded input is (x + total - pad) % total: without the modulo where it is valid
  plain = idx.substitute({m: m.src[0] - (m.src[0].vmax // m.src[1].val)*m.src[1].val for m in idx.toposort()
                          if m.op is Ops.MOD and m.src[1].op is Ops.CONST and total % m.src[1].val == 0 and y in m.ranges})
  rest, const = graph_rewrite(plain, sym, name="simplify index").pop_const()
  parts = _terms(rest)
  one, crow = UOp.const(1, dtypes.weakint), (const + size//2) // size
  row = _sum([(u, by//size) for u, by in parts if by % size == 0] + [(one, crow)])
  col = _sum([(u, by) for u, by in parts if by % size != 0] + [(one, const - crow*size)])
  if (r:=evaluate(row, at)) is None or (c:=evaluate(col, at)) is None or y in col.ranges: return None
  r, c = np.broadcast_to(r, shape), np.broadcast_to(c, shape)
  if not (r*size + c == flat)[ok].all() or not ((0 <= c) & (c < size))[ok].all(): return None
  rest = tuple(range(1, len(axes)))
  # a row of the output that needs nothing: the same as the row before, or as the first one that needs something
  lo, hi = np.where(ok, r, 1<<40).min(axis=rest), np.where(ok, r, -1).max(axis=rest)
  return Rows(row, col, size, lo, hi)

@dataclass(frozen=True, eq=False)
class RowKernel:
  """a kernel that can calculate one row of its output at a time"""
  call: UOp
  end: UOp                                # the loops, with y as one of them
  y: UOp                                  # the row
  out: Rows
  loads: tuple[tuple[UOp, Rows|None], ...]  # of buffers that other kernels write, None if its rows are not known
  consts: int                             # bytes of all constants
  start: float                            # microseconds for the start of one row
  work: float                             # and for all products and sums, without the memory
  stored: int                             # bytes of its output
  @property
  def count(self) -> int: return int(self.y.vmax) + 1

Key = int|tuple[str, int]
def _base(a:UOp) -> Buffer:
  assert isinstance(a.buffer, Buffer)
  return a.buffer.base
def _key(a:UOp) -> Key: return id(_base(a)) if a.op is Ops.BUFFER else ("input", a.arg.slot)
def _slot(index:UOp) -> int: return index.src[0].arg.slot
def _args(c:UOp, part:UOp) -> set[Key]:
  """the buffers in a part of the body of a call"""
  return {_key(c.src[1+u.arg.slot]) for u in part.toposort() if u.op is Ops.PARAM and u.addrspace is not AddrSpace.ALU}
def _stores(c:UOp) -> list[UOp]: return [u for u in c.body.toposort() if u.op is Ops.STORE]
def writes(c:UOp) -> set[Key]: return {key for st in _stores(c) for key in _args(c, st.src[0].buf_uop)}
def reads(c:UOp) -> set[Key]: return {key for st in _stores(c) for x in (st.src[1], *st.src[0].src[1:]) for key in _args(c, x)}

def _by_rows(c:UOp, sizes:dict[Key, int], values:set[Key]) -> RowKernel|None:
  """sizes: the elements in a row of the buffers that are already known. values: the buffers that are not constant"""
  if len(c.body.src) != 1 or (end:=c.body.src[0]).op is not Ops.END or (st:=end.src[0]).op is not Ops.STORE: return None
  if st.src[0].op is not Ops.INDEX or st.src[0].src[0].op is not Ops.PARAM: return None
  if not all(r.op is Ops.RANGE and r.src[0].op is Ops.CONST for r in end.src[1:]): return None
  if not all(a.op is Ops.PARAM or (a.op is Ops.BUFFER and a.buffer is _base(a)) for a in c.src[1:]): return None
  steps = {u: by for u, by in _terms(st.src[0].src[1].get_idx()) if u.op is Ops.RANGE}
  if not steps or min(steps.values()) < 1 or set(steps) != set(end.src[1:]): return None
  top, by = max(steps.items(), key=lambda x: x[1])
  indexes = [u for u in end.src[0].src[1].toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM]
  loads = [u for u in indexes if _key(c.src[1+_slot(u)]) in values]
  consts = [a for a in dedup(c.src[1+_slot(u)] for u in indexes) if _key(a) not in values]
  start = START + START_BIAS*sum(a.max_numel() for a in consts if a.dtype == dtypes.int32) + \
          START_TABLE*sum(a.max_numel()*a.dtype.itemsize == 256 for a in consts)
  taps = sum(prod(int(r.vmax)+1 for r in u.src[1:]) for u in end.src[0].src[1].toposort() if u.op is Ops.REDUCE)
  stored = prod(int(r.vmax)+1 for r in end.src[1:])*c.src[1].dtype.itemsize  # of a concat only a part
  scaled = sum(u.op is Ops.SHR for u in end.src[0].src[1].toposort())
  work = stored/16*(taps*TAP + max(scaled, 1)*VECTOR)
  # an axis that is all pixels, or all values: as many of its steps are a row as the kernel that writes the input has in a row
  ways = [1]
  for u in loads:
    if (size:=sizes.get(_key(c.src[1+_slot(u)]))) is not None:
      ways += [size//k for t, k in _terms(u.src[1].get_idx()) if t is top and size % k == 0 and (int(top.vmax)+1) % (size//k) == 0]
  best: RowKernel|None = None
  free = max(r.arg[1] for r in end.toposort() if r.op is Ops.RANGE) + 1
  for n in dedup(ways):
    y, new = top, end
    if n > 1:
      y, x = [top.replace(src=(top.src[0].const_like(m),), arg=(top.arg[0], free+i)) for i, m in enumerate(((int(top.vmax)+1)//n, n))]
      axes = [z for r in end.src[1:] for z in ((y, x) if r is top else (r,))]
      new = end.replace(src=(graph_rewrite(end.src[0].substitute({top: y*n + x}), sym), *axes))
    if (out:=_rows(new.src[0].src[0], y, by*n)) is None or not (out.lo == np.arange(int(y.vmax)+1)).all() or not (out.hi == out.lo).all(): continue
    ins = [u for u in new.src[0].src[1].toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM]
    ins = [u for u in ins if _key(c.src[1+_slot(u)]) in values]
    rows = tuple((u, None if (size:=sizes.get(_key(c.src[1+_slot(u)]))) is None else _rows(u, y, size)) for u in ins)
    k = RowKernel(c, new, y, out, rows, sum(a.max_numel()*a.dtype.itemsize for a in consts), start, work, stored)
    if best is None or sum(r is not None for _, r in k.loads) > sum(r is not None for _, r in best.loads): best = k
  return best

@dataclass(frozen=True)
class Group:
  gain: float               # microseconds
  order: tuple[int, ...]    # the kernel that does its next row
  rings: dict[Key, int]     # the rows of the buffers that are only used in the group

def _group(ks:tuple[RowKernel, ...], uses:dict[Key, int], written:dict[Key, int], kept:set[Key]) -> Group|None:
  """how to do these kernels in turns. uses, written: how many kernels of the model read and write a buffer"""
  outs = [_key(k.call.src[1]) for k in ks]
  elems = {_key(a): a.max_numel()*a.dtype.itemsize for k in ks for a in k.call.src[1:]}
  read = [{_key(k.call.src[1+_slot(u)]) for u, _ in k.loads} for k in ks]
  def missing(size:int) -> float: return min(max(size/IN_CACHE - 1, 0), 1)  # the part that is not in the cache
  lines = {key: n/LINE*missing(n) for key, n in elems.items()}
  def time(k:RowKernel, loaded:set[Key], ring:bool=False) -> float:
    store = 0 if ring else max(STORE[0]*k.stored/LINE - STORE[1]*k.work, 0)*missing(k.stored)
    return k.work + store + LOAD*sum(lines[key] for key in loaded)
  before, start = sum(time(k, r) for k, r in zip(ks, read)), sum(k.start*k.count for k in ks)
  if before - sum(k.work for k in ks) <= start or sum(k.consts for k in ks) >= CACHE: return None
  size = {key: k.out.size*k.call.src[1].dtype.itemsize for key, k in zip(outs, ks)}
  readers: dict[Key, list[tuple[int, np.ndarray, np.ndarray]]] = {}
  for i, k in enumerate(ks):
    for u, r in k.loads:
      key = _key(k.call.src[1+_slot(u)])
      if key in outs[i:]: return None  # it is written again after it was read
      if r is None:
        if key in outs: return None
        continue
      size[key] = r.size*u.dtype.itemsize
      # rows that nothing needs anymore, for this and all later rows of the output
      readers.setdefault(key, []).append((i, np.minimum.accumulate(r.lo[::-1])[::-1], r.hi))
  for a, b in ((a, b) for i, a in enumerate(ks) for b in ks[i+1:] if a.call.src[1] is b.call.src[1]):
    # parts of a concat
    (a0, a1), (b0, b1) = [(int(k.out.col.vmin), int(k.out.col.vmax)) for k in (a, b)]
    if a.out.size != b.out.size or not (a1 < b0 or b1 < a0): return None
  done, order, count = [0]*len(ks), list[int](), [k.count for k in ks]
  def ready(i:int) -> bool:
    return done[i] < count[i] and all(done[p] > hi[done[i]] or done[p] == count[p]
                                      for key, rs in readers.items() for j, _, hi in rs if j == i for p, o in enumerate(outs) if o == key)
  # the last one that can go on does its next row: like this the first ones are never far ahead
  live = dict.fromkeys(readers, 0)
  while (i:=next((n for n in reversed(range(len(ks))) if ready(n)), None)) is not None:
    order.append(i)
    for key, rs in readers.items():
      oldest = min([int(lo[done[j]]) for j, lo, _ in rs if done[j] < count[j]], default=1<<40)
      newest = max([done[p] for p, o in enumerate(outs) if o == key and p == i] + [int(hi[done[i]]) for j, _, hi in rs if j == i], default=-1)
      live[key] = max(live[key], newest - oldest + 1)
    done[i] += 1
  if done != count: return None
  rings = {key: live[key] for key in dedup(outs) if key in readers and key not in kept and live[key]*size[key] < elems[key]
           and uses[key] == len({j for j, _, _ in readers[key]}) and written[key] == outs.count(key)}
  window = {key: n*size[key] for key, n in live.items()} | {key: size[key] for key in outs if key not in live}
  keep = sum(window.values()) + sum(k.consts for k in ks)
  if keep >= CACHE: return None
  # an input that several of them read is loaded once
  outside = [{key for key in r if key not in outs and not any(key in x for x in read[:i])} for i, r in enumerate(read)]
  streams = sum(lines[key] for r in outside for key in r) + sum(k.stored/LINE for k, o in zip(ks, outs) if o not in rings)
  lost = streams * (part:=keep/CACHE)*(1 - part/2)/(1 - part)
  gain = before - sum(time(k, r, o in rings) for k, r, o in zip(ks, outside, outs)) - LOST*lost - start
  return Group(gain, tuple(order), rings) if gain > 0 else None

def _in_ring(u:UOp, r:Rows, rows:int, p:UOp) -> UOp:
  """the INDEX u in a buffer that has only so many rows"""
  first = r.row + max(0, -int(r.row.vmin) + rows - 1)//rows*rows
  idx = (first % rows)*r.size + r.col
  return p.index(idx if (ok:=u.src[1].get_valid()) is UOp.const(True) else idx.valid(ok))

def _inside(k:RowKernel) -> tuple[int, int]|None:
  """the first and the last of the rows for which no condition depends on the row or on a loop, like all that do not touch the border of an image"""
  same = np.ones(k.count, dtype=bool)
  for c in (u for u in k.end.toposort() if u.op is Ops.CMPLT and k.y in u.ranges and not u.op_in_backward_slice_with_self(Ops.PARAM)):
    others = [r for r in c.ranges if r is not k.y]
    at = {r: np.arange(int(r.vmax)+1).reshape([-1 if i == j else 1 for j in range(len(others)+1)]) for i, r in enumerate((k.y, *others))}
    if any(r.src[0].op is not Ops.CONST for r in others) or prod([k.count, *(int(r.vmax)+1 for r in others)]) > 1 << 20 or \
       (ok:=evaluate(c, at)) is None: return None
    ok = np.broadcast_to(ok, [k.count, *(int(r.vmax)+1 for r in others)]).reshape(k.count, -1)
    same &= (ok == ok[k.count//2, 0]).all(axis=1)
  lo = hi = k.count//2
  if same.all() or not same[lo]: return None
  while lo > 0 and same[lo-1]: lo -= 1
  while hi+1 < k.count and same[hi+1]: hi += 1
  return lo, hi

def _one_row(k:RowKernel, rings:dict[Key, int], new:dict[Key, UOp], rows:tuple[int, int]) -> UOp:
  """the call for one of these rows, without its last argument: the number of the row"""
  row = UOp.param(len(k.call.src) - 1, dtypes.int32, None, vmin_vmax=rows, name="row", addrspace=AddrSpace.ALU).cast(dtypes.weakint)
  st, args = k.end.src[0], [new.get(_key(a), a) if a.op is Ops.BUFFER else a for a in k.call.src[1:]]
  moved = {}
  for u, r in ((st.src[0], k.out), *k.loads):
    if (key:=_key(k.call.src[1+_slot(u)])) not in rings: continue
    assert r is not None
    moved[u] = _in_ring(u, r, rings[key], u.src[0].replace(src=(u.src[0].src[0].const_like(rings[key]*r.size), *u.src[0].src[1:])))
  st = graph_rewrite(st.substitute(moved, walk=True).substitute({k.y: row}), sym, name="one row")
  return k.call.replace(src=(k.call.body.replace(src=(k.end.replace(src=(st, *[r for r in k.end.src[1:] if r is not k.y])),)), *args))

def in_chains(calls:list[UOp]) -> list[UOp]:
  """Only kernels that follow each other can take turns. So if one kernel alone reads a value, it comes right after the one that writes it, unless its
  own output is larger, which would then be in memory for longer"""
  wr = [writes(c) for c in calls]
  # the memory of an argument is kept for a kernel that does not read it too
  rd = [{_key(a) for a in c.src[1:]} - w | reads(c) for c, w in zip(calls, wr)]
  size = [sum(a.max_numel()*a.dtype.itemsize for a in c.src[1:] if _key(a) in w) for c, w in zip(calls, wr)]
  order: list[int] = []
  for first in range(len(calls)):
    j: int|None = first
    while j is not None and j not in order:
      order.append(j)
      readers = [n for n, r in enumerate(rd) if n != j and wr[j] & r]
      # two kernels stay in their order if one of them writes a buffer that the other one uses
      j = n if len(readers) == 1 and size[n:=readers[0]] <= size[j] and \
        all(i in order for i in range(n) if wr[i] & (rd[n] | wr[n]) or wr[n] & rd[i]) else None
  return [calls[j] for j in order]

def interleave_rows(linear:UOp, outputs:list[Buffer], instructions:Callable[[list[UOp]], list[set[str]]]) -> tuple[UOp, list[tuple[int, int]]]:
  """instructions: the vector instructions in the code of each of these kernels.
  Also returns the parts of the new list of calls that are done in turns, as their first call and their number"""
  if any(c.op is not Ops.CALL or c.body.op is not Ops.SINK for c in linear.src): return linear, []
  calls, kept = list(linear.src), set[Key](id(b.base) for b in outputs)
  values = {key for c in calls for key in writes(c)} | {_key(a) for c in calls for a in c.src[1:] if a.op is Ops.PARAM}
  uses, written = [collections.Counter(key for c in calls for key in f(c)) for f in (reads, writes)]
  sizes: dict[Key, int] = {}
  kernels: dict[UOp, RowKernel|None] = {}
  for c in calls:
    if (k:=kernels.setdefault(c, _by_rows(c, sizes, values))) is not None: sizes[_key(c.src[1])] = k.out.size
  # most groups are the same in both orders
  @functools.cache
  def group(*ks:RowKernel) -> Group|None: return _group(ks, uses, written, kept)
  _, ret, parts = max((_interleaved(order, kernels, group, instructions) for order in (calls, in_chains(calls))), key=lambda x: x[0])
  return linear.replace(src=tuple(ret)), parts

def _interleaved(calls:list[UOp], kernels:dict[UOp, RowKernel|None], group:Callable[..., Group|None],
                 instructions:Callable[[list[UOp]], list[set[str]]]) -> tuple[float, list[UOp], list[tuple[int, int]]]:
  """the same for this order of the calls, with the microseconds that it gains"""
  ks = [kernels[c] for c in calls]
  while True:
    best: list[tuple[float, int, Group|None]] = [(0, 0, None)]  # up to a kernel: the gain, and where its last group starts
    for j in range(1, len(ks)+1):
      best.append((best[j-1][0], j-1, None))
      for i in reversed(range(max(0, j-MAX_GROUP), j)):
        if ks[i] is None: break
        if i < j-1 and (g:=group(*ks[i:j])) is not None and best[i][0] + g.gain > best[j][0]: best[j] = (best[i][0] + g.gain, i, g)
    blocks: list[tuple[int, list[dict[tuple[int, int], UOp]], Group|None]] = []  # their first kernel, and the calls for one of these rows
    j = len(ks)
    while j > 0:
      _, i, g = best[j]
      members = [k for k in ks[i:j] if k is not None] if g is not None else []
      new = {_key(k.call.src[1]): UOp.new_buffer(k.call.src[1].device, g.rings[key]*k.out.size, k.call.src[1].dtype)
             for k in members if g is not None and (key:=_key(k.call.src[1])) in g.rings}
      blocks.append((i, [{rows: _one_row(k, g.rings, new, rows) for rows in ((0, k.count-1), _inside(k)) if rows is not None}
                         for k in members if g is not None], g))
      j = i
    # it has to be as good as the kernel for all rows
    rows = [(i+n, c) for i, cs, _ in blocks for n, by_rows in enumerate(cs) for c in by_rows.values()]
    used = [(bool(x), any("mulas" in name for name in x)) for x in instructions([x for i, c in rows for x in (c.body, calls[i].body)])]
    if (bad:=next((i for (i, _), one, whole in zip(rows, used[::2], used[1::2]) if one != whole), None)) is None: break
    ks[bad] = None
  ret, parts = list[UOp](), list[tuple[int, int]]()
  for i, cs, g in reversed(blocks):
    if g is None: ret.append(calls[i])
    else:
      parts.append((len(ret), len(g.order)))
      done = [0]*len(cs)
      for n in g.order:
        c = [c for (lo, hi), c in cs[n].items() if lo <= done[n] <= hi][-1]
        ret.append(c.replace(src=(*c.src, UOp.const(done[n], dtypes.weakint))))
        done[n] += 1
  return best[-1][0], ret, parts

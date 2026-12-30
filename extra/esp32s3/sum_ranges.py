"""How far the sums of a kernel can go, from the values of the constants that it reads. An accumulator with few bits holds more products if that is known"""
from __future__ import annotations
import itertools, math
from typing import Callable, Iterable, Iterator
import numpy as np
from tinygrad.dtype import dtypes
from tinygrad.helpers import prod
from tinygrad.renderer import esp32s3 as pie
from tinygrad.renderer.esp32s3 import LANES_BYTES, partial_sums
from tinygrad.uop.ops import AxisType, Ops, UOp

Range = tuple[np.ndarray, np.ndarray]  # the smallest and the largest value, for each step of some loops
Constant = Callable[[UOp], np.ndarray|None]  # what is in the buffer of a PARAM, if it is the same in every call

_WITH_CONST = {Ops.SHL: np.left_shift, Ops.SHR: np.right_shift, Ops.DIV: np.floor_divide, Ops.MOD: np.mod}

def _any_value(u:UOp) -> Range: return np.asarray(int(u.vmin)), np.asarray(int(u.vmax))

def value_range(u:UOp, steps:dict[UOp, np.ndarray], constant:Constant) -> Range:
  """steps: the values of the loops that are told apart, each on an axis of its own. The values of u in all steps of the other loops are in the range"""
  def of(x:UOp) -> Range: return value_range(x, steps, constant)
  def corners(f:Callable, x:Range, y:Range) -> Range:
    vals = [f(a, b) for a in x for b in y]
    return np.minimum.reduce(np.broadcast_arrays(*vals)), np.maximum.reduce(np.broadcast_arrays(*vals))
  if u.op is Ops.RANGE and u in steps: return steps[u], steps[u]
  ret: Range|None = None
  if u.op is Ops.CAST and dtypes.is_int(u.src[0].dtype): ret = of(u.src[0])
  elif u.op in {Ops.ADD, Ops.SUB}:
    (a, b), (lo, hi) = map(of, u.src)
    ret = (a+lo, b+hi) if u.op is Ops.ADD else (a-hi, b-lo)
  elif u.op is Ops.MUL: ret = corners(np.multiply, *map(of, u.src))
  elif u.op is Ops.MAX: ret = corners(np.maximum, *map(of, u.src))
  elif u.op in _WITH_CONST and u.src[1].op is Ops.CONST and (c:=int(u.src[1].val)) > 0:
    (a, b), f = of(u.src[0]), _WITH_CONST[u.op]
    # the others grow with x. A remainder does not: it is only known where x is, and never below 0
    if u.op is not Ops.MOD: ret = f(a, c), f(b, c)
    else: ret = np.where(a == b, f(a, c), 0), np.where(a == b, f(a, c), c-1)
  elif u.op is Ops.CMPLT and dtypes.is_int(u.src[0].dtype):
    (a, b), (lo, hi) = map(of, u.src)
    ret = (b < lo).astype(np.int64), (a < hi).astype(np.int64)
  elif u.op is Ops.AND and u.dtype == dtypes.bool: ret = corners(np.minimum, *map(of, u.src))
  elif u.op is Ops.WHERE and not u.src[1].is_invalid and not u.src[2].is_invalid:
    (always, maybe), (a, b), (lo, hi) = map(of, u.src)
    ret = np.where(always, a, np.where(maybe, np.minimum(a, lo), lo)), np.where(always, b, np.where(maybe, np.maximum(b, hi), hi))
  elif u.op is Ops.INDEX and len(u.src) == 2 and u.src[0].op is Ops.PARAM and (data:=constant(u.src[0])) is not None:
    (at, same), (sure, maybe) = of(u.src[1].get_idx()), of(u.src[1].get_valid())
    if np.array_equal(at, same):
      inside = (at >= 0) & (at < data.size)
      vals = np.where(inside, data[np.clip(at, 0, data.size-1)], 0)  # where it is not valid it reads 0
      ret = np.where(sure, vals, np.where(maybe, np.minimum(vals, 0), 0)), np.where(sure, vals, np.where(maybe, np.maximum(vals, 0), 0))
  if ret is None: return _any_value(u)
  # what the type can not hold wraps around, and the rules of tinygrad can know more
  if u.op is not Ops.INDEX and u.dtype in dtypes.ints and (ret[0].min() < u.dtype.min or ret[1].max() > u.dtype.max): return _any_value(u)
  return np.maximum(ret[0], int(u.vmin)), np.minimum(ret[1], int(u.vmax))

def _terms(red:UOp, constant:Constant, most:int=1 << 24) -> tuple[list[UOp], np.ndarray, np.ndarray]|None:
  """The loops of a sum, then those that say which of the sums it is, and the limits of its terms with an axis for each of them"""
  # each step of the loops that read constants is told apart. The others can have any value that is possible
  told = {r for u in red.src[0].toposort(gate=lambda x: x.op is not Ops.REDUCE)
          if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM and constant(u.src[0]) is not None for r in u.ranges}
  loops = [*red.src[1:], *[r for r in told if r not in red.src[1:]]]
  if not told or any(r.op is not Ops.RANGE or not isinstance(r.vmax, int) for r in loops) or prod(sizes:=[int(r.vmax)+1 for r in loops]) > most: return None
  steps = {r: np.arange(n, dtype=np.int64).reshape([n if i == j else 1 for j in range(len(loops))]) for i, (r, n) in enumerate(zip(loops, sizes))}
  lo, hi = [np.broadcast_to(x, sizes) for x in value_range(red.src[0], steps, constant)]
  return loops, lo, hi

def sum_range(red:UOp, constant:Constant) -> tuple[int, int, int]|None:
  """The smallest and the largest value that any part of the terms of a sum can add up to, in any order, and how large all of them are together"""
  if (found:=_terms(red, constant)) is None: return None
  (_, lo, hi), axes = found, tuple(range(len(red.src)-1))
  return int(np.minimum(lo, 0).sum(axes).min()), int(np.maximum(hi, 0).sum(axes).max()), int(np.maximum(-lo, hi).sum(axes).max())

def _in_parts(red:UOp, constant:Constant, limit:int, names:Iterator[int]) -> UOp:
  """The same as a sum of as few sums as possible that stay below the limit: some loops are outside, and one loop may be cut into steps of a vector.
  What is unrolled is no loop any more, it stays inside"""
  if (found:=_terms(red, constant)) is None: return red
  (loops, lo, hi), n = found, len(red.src)-1
  size, best, unrolled = np.maximum(-lo, hi), None, [r.axis_type is AxisType.UPCAST for r in loops]
  for cut, whole in itertools.product(range(n), itertools.product((False, True), repeat=n-1)):
    rest = [i for i in range(n) if i != cut]
    inner, outer = [i for i, x in zip(rest, whole) if not x], [i for i, x in zip(rest, whole) if x]
    if any(unrolled[i] for i in outer): continue
    sums, steps = np.moveaxis(size, cut, 0).sum(tuple(i+(i < cut) for i in inner)), size.shape[cut]
    for step in (d for d in range(steps, 0, -1) if steps % d == 0 and (d == steps or d % LANES_BYTES == 0 and not unrolled[cut])):
      if sums.reshape(-1, step, *sums.shape[1:]).sum(1).max() > limit: continue
      times = prod(size.shape[i] for i in outer)*steps//step
      if best is None or times < best[0]: best = times, cut, step, inner, outer
      break
  if best is None or best[0] == 1: return red
  _, cut, step, inner, outer = best
  term, at, times = red.src[0], loops[cut], size.shape[cut]//step
  each, part = UOp.range(step, next(names), at.axis_type), UOp.range(times, next(names), at.axis_type)
  if times > 1: term = term.substitute({at: part*step + each})
  return term.reduce(*[loops[i] for i in inner], each if times > 1 else at, arg=red.arg[0]).reduce(
    *[loops[i] for i in outer], *([part] if times > 1 else []), arg=red.arg[0])

def _tagged(body:UOp, constant:Constant) -> tuple[UOp, dict[UOp, UOp]]:
  # what adds up other sums has nothing to multiply, it is no work for an accumulator with few bits
  reds = [u for u in body.toposort() if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD and u.dtype in {dtypes.int32, dtypes.int64}
          and not u.src[0].op_in_backward_slice_with_self(Ops.REDUCE)]
  known = {r: x for r in reds if (x:=sum_range(r, constant)) is not None}
  terms = {r: r.src[0].load() if r.src[0].op is Ops.INDEX else r.src[0] for r in known}
  outer = {r: [x for u in body.toposort() if u.op is Ops.REDUCE and r in u.src[0].toposort() for x in u.src[1:] if x in r.ranges] for r in known}
  new = {r: r.replace(src=(partial_sums(terms[r], i, *x, *outer[r]), *r.src[1:])) for i, (r, x) in enumerate(known.items())}
  return body.substitute(new, walk=True), new

def _is_product_of_int8(u:UOp) -> bool: return (m:=pie._extract_widening_mul(u)) is not None and m[2] == dtypes.int8
def _fits_accumulator(s:UOp, nodes:Iterable[UOp]) -> bool:
  """the accumulator holds all products of two int8, up to where they are read"""
  part, size = (min(x, prod(r.vmax+1 for r in s.src[1:])*max(abs(x) for x in pie._limits(s.src[0]))) for x in pie._most(s.src[:1])[:2])
  if part <= pie._qacc_bound(dtypes.int8): return True
  for u in nodes:
    if (c:=pie._clamped(u)) is not None: (y, sh), lo, hi = pie._shifted(c[0]), *c[1:]
    elif u.op is Ops.MUL and u.src[0].op is Ops.CAST and isinstance(f:=pie._const_val(u.src[1]), float) and f > 0 and (n:=-math.log2(f)).is_integer():
      y, sh, lo, hi = u.src[0].src[0], int(n), int(dtypes.int8.min), int(dtypes.int8.max)
    else: continue
    if s in (ts:=pie._flatten_add(y)):
      addend = sum(max(abs(x) for x in pie._limits(t)) for t in ts if t is not s)
      return size + addend <= pie._stays_bound(dtypes.int8, sh, lo, hi, s.dtype, addend)
  return False

def with_sum_ranges(body:UOp, constant:Constant) -> UOp:
  """The kernel, where the terms of its sums say how far any part of them goes, see partial_sums. A sum of products of int8 that is too large for the
  accumulator becomes a sum of sums that are not"""
  ret, tagged = _tagged(body, constant)
  names, nodes = itertools.count(1 + max((u.axis_id[0] for u in body.toposort() if u.op is Ops.RANGE), default=0)), list(ret.toposort())
  # the rest of the sums before takes some of the bits
  parts = {r: x for r, t in tagged.items() if _is_product_of_int8(r.src[0]) and not _fits_accumulator(t, nodes) and
           (x:=_in_parts(r, constant, 7 << 16, names)) is not r}
  return _tagged(body.substitute(parts, walk=True), constant)[0] if parts else ret

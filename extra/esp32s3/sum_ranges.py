"""How far the sums of a kernel can go, from the values of the constants that it reads. An accumulator with few bits holds more products if that is known"""
from __future__ import annotations
from typing import Callable
import numpy as np
from tinygrad.dtype import dtypes
from tinygrad.helpers import prod
from tinygrad.renderer.esp32s3 import partial_sums
from tinygrad.uop.ops import Ops, UOp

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

def sum_range(red:UOp, constant:Constant, most:int=1 << 24) -> tuple[int, int, int]|None:
  """The smallest and the largest value that any part of the terms of a sum can add up to, in any order, and how large all of them are together"""
  # each step of the loops that read constants is told apart. The others can have any value that is possible
  told = {r for u in red.src[0].toposort(gate=lambda x: x.op is not Ops.REDUCE)
          if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM and constant(u.src[0]) is not None for r in u.ranges}
  loops = [*red.src[1:], *[r for r in told if r not in red.src[1:]]]
  if not told or any(r.op is not Ops.RANGE or not isinstance(r.vmax, int) for r in loops) or prod(sizes:=[int(r.vmax)+1 for r in loops]) > most: return None
  steps = {r: np.arange(n, dtype=np.int64).reshape([n if i == j else 1 for j in range(len(loops))]) for i, (r, n) in enumerate(zip(loops, sizes))}
  axes = tuple(range(len(red.src)-1))
  lo, hi = [np.broadcast_to(x, sizes) for x in value_range(red.src[0], steps, constant)]
  return int(np.minimum(lo, 0).sum(axes).min()), int(np.maximum(hi, 0).sum(axes).max()), int(np.maximum(-lo, hi).sum(axes).max())

def with_sum_ranges(body:UOp, constant:Constant) -> UOp:
  """The kernel, where the terms of its sums say how far any part of them goes, see partial_sums"""
  # what adds up other sums has nothing to multiply, it is no work for an accumulator with few bits
  reds = [u for u in body.toposort() if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD and u.dtype in {dtypes.int32, dtypes.int64}
          and not u.src[0].op_in_backward_slice_with_self(Ops.REDUCE)]
  known = {r: x for r in reds if (x:=sum_range(r, constant)) is not None}
  terms = {r: r.src[0].load() if r.src[0].op is Ops.INDEX else r.src[0] for r in known}
  return body.substitute({r: r.replace(src=(partial_sums(terms[r], i, *x), *r.src[1:])) for i, (r, x) in enumerate(known.items())}, walk=True)

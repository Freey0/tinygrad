import itertools
from tinygrad.uop.ops import Ops, UOp, AxisType
from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
from tinygrad.codegen.rangeify import strides
from tinygrad.dtype import DType
from tinygrad.helpers import prod
from tinygrad.renderer.esp32s3 import DCACHE_BYTES, I32, LANES_BYTES, SIMD_INTS, SMALL_INTS

def _contiguous(k) -> tuple[dict[UOp, list[DType]], dict[UOp, list[DType]]]:
  """for each loop the types of what is loaded and stored next to each other in its steps"""
  loads: dict[UOp, list[DType]] = {r: [] for r in k.rngs}
  stores: dict[UOp, list[DType]] = {r: [] for r in k.rngs}
  nodes = k.ast.toposort()
  dst = {u.src[0] for u in nodes if u.op is Ops.STORE}
  for u in nodes:
    if u.op is not Ops.INDEX or u.src[0].op is not Ops.PARAM or u.dtype not in SIMD_INTS: continue
    for r,s in strides(u.src[1]).items():
      if s == 1 and (u in dst or r not in u.src[1].get_valid().ranges): (stores if u in dst else loads)[r].append(u.dtype)
  return loads, stores

def _lanes(dts:list[DType]) -> int: return LANES_BYTES // max(dt.itemsize for dt in dts)
def _size(r:UOp) -> int: return r.vmax+1 if isinstance(r.vmax, int) else 0

def _factors(d:int, most:int) -> tuple[int, ...]:
  """an axis is unrolled in one or two steps, each has a limit"""
  return (d,) if d <= most else next(((f, d//f) for f in range(most, 1, -1) if d % f == 0 and d//f <= most), ())

def _steps(sz:int, least:int, most:int) -> list[int]:
  return [d for d in range(least, min(sz, 64)+1) if sz % d == 0 and _factors(d, most)]

def _step(sz:int, lanes:int, most:int) -> int|None:
  """how many values of a loop are done at once: vectors, half a vector and single ones, with the fewest instructions for each value"""
  half = lanes//2
  return min(_steps(sz, half, most), key=lambda d: (3 + 3*(d//lanes + d%lanes//half) + 6*(d%half))/d, default=None)

def _apply(k, *opts:Opt) -> bool:
  try:
    for opt in opts: k.apply_opt(opt)
  except KernelOptError: return False
  return True

def _unroll(k, r:UOp, d:int, most:int=32) -> bool:
  return _apply(k, *(Opt(OptOps.SPLIT, k.rngs.index(r), (f, AxisType.UPCAST)) for f in _factors(d, most)))

def _share(k):
  """The cores share a loop, if all stores are in it and there is enough to do. The best one leaves whole vectors for each core"""
  if (cores:=(k.ren.global_max or (1,))[0]) == 1 or prod(s for s in k.full_shape if isinstance(s, int)) < 8192: return
  loads, stores = _contiguous(k)
  def score(i:int) -> tuple:
    r, sz = k.rngs[i], k.full_shape[i]
    whole = not (dts:=stores[r]+loads[r]) or sz//cores % (LANES_BYTES//min(dt.itemsize for dt in dts)) == 0
    # one core has nothing to do in the last step of an odd loop, that should be less than 1/16 of the time
    return whole, -sz % cores * 16 <= sz, sz//cores, sz % cores == 0, not stores[r]
  axes = [i for i in k.axes_of(AxisType.WEAK, reduce=False) if isinstance(sz:=k.full_shape[i], int) and sz >= cores and sz not in (1, 3)
          and all(k.rngs[i] in end.src[1:] for end in k.ast.src)]
  if axes: _apply(k, Opt(OptOps.SPLIT, max(axes, key=score), (cores, AxisType.GLOBAL, True)))

def _order_loops(k):
  """the output is written in the order of the memory"""
  stores = [u for u in k.ast.toposort() if u.op is Ops.STORE and u.src[0].op is Ops.INDEX]
  axes = k.axes_of(AxisType.WEAK, reduce=False)
  if len(stores) != 1 or len(axes) != 2: return
  step = strides(stores[0].src[0].src[1])
  if step.get(k.rngs[axes[0]], 0) < step.get(k.rngs[axes[1]], 0): _apply(k, Opt(OptOps.SWAP, axes[0], axes[1]))

def _tile_dcache(k):
  """What the outermost loop reads again in every step should still be in the data cache: only a part of it is used at a time, for a block of steps"""
  loops, core = [k.rngs[i] for i in k.axes_of(AxisType.WEAK, reduce=False)], next((r for r in k.rngs if r.axis_type is AxisType.GLOBAL), None)
  bufs = [(x.src[0].base.max_numel()*x.dtype.itemsize, x.src[1].ranges) for x in k.bufs]
  # how much the loops inside of the outermost one go through that it does not, and the one with the most
  first = [(next((i for i,r in enumerate(loops) if r in ranges), 0), size) for size,ranges in bufs]
  most, at = max(((sum(size for j,size in first if j == i), i) for i in range(1, len(loops))), default=(0, 0))
  if most <= DCACHE_BYTES or not all(sizes:=[_size(r) for r in loops]): return k
  divisors, is_small = [[d for d in range(1, n+1) if n % d == 0] for n in sizes], most <= 40960
  passed = [(size, ranges) for size,ranges in bufs if loops[0] in ranges and (is_small or loops[at] not in ranges)]
  is_large = sum(size for size,ranges in passed if loops[at] not in ranges) > 131072
  # one core uses this much in a block. If all of it stays in the cache anyway, that has all steps
  blocks = [b for b in itertools.product(*divisors[:at]) if is_large and (most if is_small else 65536) >=
            sum(size*prod(n/_size(r) for n,r in zip((1, *b), (core, *loops)) if r in ranges) for size,ranges in passed)]
  block = max(blocks, key=lambda b: (prod(b), b[-1]), default=sizes[:at])
  part, ret = max(d for d in divisors[at] if d == 1 or most*d <= DCACHE_BYTES*sizes[at]), k.copy()
  tiles = (*zip(loops, block), *zip(loops[at+1:], sizes[at+1:]), (loops[at], part))
  return ret if all(_apply(ret, Opt(OptOps.SPLIT, ret.rngs.index(r), (n, AxisType.LOOP))) for r,n in tiles if n > 1) else k

def optimize_esp32s3(k):
  """The loops of which several steps are done at once, for the vectors. Only strides and sizes are looked at"""
  _share(k:=k.copy())
  # what a sum of a small type does not lose at once is lost when it is stored, the accumulators calculate it as int32
  small_sums = [u for u in k.reduceops if u.arg[0] is Ops.ADD and u.dtype in SMALL_INTS]
  wide = {u: x.replace(src=tuple(f.cast(I32) for f in x.src)) if (x:=u.src[0]).op is Ops.MUL else x.cast(I32) for u in small_sums}
  k.ast = k.ast.substitute({u: u.replace(src=(x, *u.src[1:])).cast(u.dtype) for u,x in wide.items()})
  # a sum of sums: only the loops of the inner ones, which have the products
  def sums() -> list[UOp]: return [u for u in k.reduceops if not u.src[0].op_in_backward_slice_with_self(Ops.REDUCE)]
  reduce = [r for r in k.rngs if any(r in u.src[1:] for u in sums())]
  if not reduce: _order_loops(k)
  loads, stores = _contiguous(k)
  others = [r for r in reversed(k.rngs) if r not in k.reduce_ranges]

  # an axis of the output: all steps are whole vectors, or half ones for sums
  out: tuple[UOp, int, list[DType]]|None = None
  for r in others:
    if out is not None or not (dts:=stores[r] or (loads[r] if reduce else [])): continue
    small = [dt for dt in loads[r] if dt in SMALL_INTS]
    n = _lanes(small if reduce and small else dts)
    if _size(r) % n and small and reduce: n = _step(_size(r), n, 16) or n
    if _size(r) >= n and _size(r) % n == 0: out = (r, n, small)
  if not reduce:
    if out is not None: _unroll(k, out[0], out[1], 16)
    # or the last vector is not a whole one
    elif (r:=next((r for r in others if (dts:=stores[r] or loads[r]) and _size(r) > _lanes(dts) and _size(r) % _lanes(dts)), None)) is not None:
      _apply(k, Opt(OptOps.PADTO, axis:=k.rngs.index(r), n:=_lanes(stores[r] or loads[r])), Opt(OptOps.SPLIT, axis, (n, AxisType.UPCAST)))
    return _tile_dcache(k)

  # an axis of a sum: both factors are contiguous, or one is and the other one is gathered when there is nothing better
  dot: tuple[UOp, int]|None = None
  def moving(x:UOp) -> set[UOp]:
    return {r for u in x.toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM for r,s in strides(u.src[1]).items() if s == 1}
  both = {r for u in k.ast.toposort() if u.op is Ops.MUL and u.dtype in SIMD_INTS for r in moving(u.src[0]) & moving(u.src[1])}
  for r, least in [(r, n) for n in ((2,) if out is not None and out[2] else (2, 1)) for r in reduce]:
    small = [dt for dt in loads[r] if dt in SMALL_INTS]
    if dot is not None or not small or (least == 2 and r not in both): continue
    n = _lanes(small)
    if (d:=n if _size(r) >= n and _size(r) % n == 0 else _step(_size(r), n, 32)) is not None: dot = (r, d)

  if dot is not None:
    r, n = dot
    if not (_size(r) % (n*2) == 0 and n*2 <= 32 and _unroll(k, r, done:=n*2)): _unroll(k, r, done:=n)
    # a short loop that is left too: the other factor is loaded once
    short = [r for r in k.rngs if r in k.reduce_ranges and 1 < _size(r) <= 3 and done*_size(r) <= n*3]
    if short: _unroll(k, short[0], _size(short[0]))
  elif out is not None:
    r, n, small = out
    _unroll(k, r, n, 16)
    if small and prod(_size(x) or 1000 for x in reduce) <= (31 if any(dt.itemsize == 1 for dt in loads[r]) else 511):
      # the whole sum fits in the lanes
      for x in reduce:
        if 1 < _size(x) <= 5: _unroll(k, x, _size(x))
        elif _size(x) >= n and _size(x) % n == 0 and any(dt in SMALL_INTS for dt in loads[x]):
          _unroll(k, x, n)
          break
    elif small:
      # the loop of each sum of which the most products are done at once
      for i in range(len(sums())):
        steps = [(n if _size(x) % (n:=_lanes(small)) == 0 else max(_steps(_size(x), 4, 32), default=0), x) for x in sums()[i].src[1:] if _size(x)]
        if steps and (best:=max(steps, key=lambda x: x[0]))[0]: _unroll(k, best[1], best[0])
  return _tile_dcache(k)

import itertools
from tinygrad.uop.ops import Ops, UOp, AxisType
from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
from tinygrad.codegen.rangeify import strides
from tinygrad.codegen.simplify import true_steps, zero_unless
from tinygrad.dtype import DType
from tinygrad.helpers import dedup, prod
from tinygrad.renderer.esp32s3 import DCACHE_BYTES, I16, LANES_BYTES, SIMD_INTS, SMALL_INTS, qacc_limit

def _contiguous(k, nodes=None) -> tuple[dict[UOp, list[DType]], dict[UOp, list[DType]]]:
  loads, stores, nodes = {r: list[DType]() for r in k.rngs}, {r: list[DType]() for r in k.rngs}, nodes if nodes is not None else k.ast.toposort()
  dst = {u.src[0] for u in nodes if u.op is Ops.STORE}
  for u in nodes:
    if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM and u.dtype in SIMD_INTS:
      for r, s in strides(u.src[1]).items():
        if s == 1 and (u in dst or r not in u.src[1].get_valid().ranges): (stores if u in dst else loads)[r].append(u.dtype)
  return loads, stores

def _lanes(dts:list[DType]) -> int: return LANES_BYTES // max(dt.itemsize for dt in dts)
def _size(r:UOp) -> int: return r.vmax+1 if isinstance(r.vmax, int) else 0
def _factors(d:int, most:int) -> tuple[int, ...]:
  return (d,) if d <= most else next(((f, d//f) for f in range(most, 1, -1) if d % f == 0 and d//f <= most), ())
def _steps(sz:int, least:int, most:int) -> list[int]: return [d for d in range(least, min(sz, 64)+1) if sz % d == 0 and _factors(d, most)]
def _step(sz:int, lanes:int, most:int) -> int|None:
  return min(_steps(sz, h:=lanes//2, most), key=lambda d: (3 + 3*(d//lanes + d%lanes//h) + 6*(d%h))/d, default=None)

def _apply(k, *opts:Opt) -> bool:
  try:
    for opt in opts: k.apply_opt(opt)
  except KernelOptError: return False
  return True

def _unroll(k, r:UOp, d:int, most:int=32) -> bool:
  return _apply(k, *(Opt(OptOps.SPLIT, k.rngs.index(r), (f, AxisType.UPCAST)) for f in _factors(d, most)))

def _share(k):
  if (cores:=(k.ren.global_max or (1,))[0]) == 1 or prod(s for s in k.full_shape if isinstance(s, int)) < 8192: return
  loads, stores = _contiguous(k)
  def score(i:int) -> tuple:
    r, sz = k.rngs[i], k.full_shape[i]
    dts = stores[r] + loads[r]
    return (not dts or sz//cores % (LANES_BYTES//min(dt.itemsize for dt in dts)) == 0, -sz%cores*16 <= sz, sz//cores, sz%cores == 0, not stores[r])
  axes = [i for i in k.axes_of(AxisType.WEAK, reduce=False) if isinstance(sz:=k.full_shape[i], int) and sz >= cores and sz not in (1, 3)
          and all(k.rngs[i] in end.src[1:] for end in k.ast.src)]
  if axes: _apply(k, Opt(OptOps.SPLIT, max(axes, key=score), (cores, AxisType.GLOBAL, True)))

def _order_loops(k, reduce:bool):
  stores, axes = [u for u in k.ast.toposort() if u.op is Ops.STORE and u.src[0].op is Ops.INDEX], k.axes_of(AxisType.WEAK, reduce=False)
  if reduce:
    # what is read outside of the sums and is the same in all steps of a loop, like a bias, is only prepared once if that loop is the innermost
    once = [u.ranges for st in stores for u in st.src[1].toposort(gate=lambda u: u.op is not Ops.REDUCE) if u.op is Ops.INDEX]
    if len(axes) > 1 and (best:=max(reversed(axes), key=lambda a: sum(k.rngs[a] not in rngs for rngs in once))) != axes[-1]:
      _apply(k, Opt(OptOps.SWAP, best, axes[-1]))
    return
  if len(stores) == 1 and len(axes) == 2 and (st:=strides(stores[0].src[0].src[1])).get(k.rngs[axes[0]], 0) < st.get(k.rngs[axes[1]], 0):
    _apply(k, Opt(OptOps.SWAP, axes[0], axes[1]))

def _tile_dcache(k):
  loops, core = [k.rngs[i] for i in k.axes_of(AxisType.WEAK, reduce=False)], next((r for r in k.rngs if r.axis_type is AxisType.GLOBAL), None)
  bufs = [(x.src[0].base.max_numel()*x.dtype.itemsize, x.src[1].ranges) for x in k.bufs if len(x.src) > 1]
  first = [(next((i for i, r in enumerate(loops) if r in ranges), 0), size) for size, ranges in bufs]
  most, at = max(((sum(size for j, size in first if j == i), i) for i in range(1, len(loops))), default=(0, 0))
  if most <= DCACHE_BYTES or not all(sizes:=[_size(r) for r in loops]): return k
  divs, is_small = [[d for d in range(1, n+1) if n % d == 0] for n in sizes], most <= 40960
  passed = [(size, ranges) for size, ranges in bufs if loops[0] in ranges and (is_small or loops[at] not in ranges)]
  is_large = sum(size for size, ranges in passed if loops[at] not in ranges) > 131072
  blocks = [b for b in itertools.product(*divs[:at]) if is_large and (most if is_small else 65536) >=
            sum(size*prod(n/_size(r) for n, r in zip((1, *b), (core, *loops)) if r in ranges) for size, ranges in passed)]
  block = max(blocks, key=lambda b: (prod(b), b[-1]), default=sizes[:at])
  part = max(d for d in divs[at] if d == 1 or most*d <= DCACHE_BYTES*sizes[at])
  tiles, ret = (*zip(loops, block), *zip(loops[at+1:], sizes[at+1:]), (loops[at], part)), k.copy()
  return ret if all(_apply(ret, Opt(OptOps.SPLIT, ret.rngs.index(r), (n, AxisType.LOOP))) for r, n in tiles if n > 1) else k

def _without_conditions(k):
  """a condition, like that of a padded input, is evaluated for a loop and not in its steps. Then the loop with the smallest steps is innermost"""
  conds = dedup(c for u in k.reduceops for c in zero_unless(u.src[0]))
  for r in [r for r in reversed(k.rngs) if r not in k.reduce_ranges and r.axis_type in {AxisType.WEAK, AxisType.LOOP}]:
    if not (ats:=[at for c in conds if (at:=true_steps(c, r)) is not None]): continue
    lo, hi = max([0, *(int(at.vmax) for stop, at in ats if not stop)]), min([_size(r), *(int(at.vmin) for stop, at in ats if stop)])
    cuts = tuple(x for x in ((*range(1, lo+1), *range(hi, _size(r))) if lo+_size(r)-hi <= 6 else (lo, hi)) if 0 < x < _size(r))
    if lo < hi and cuts: _apply(k, Opt(OptOps.CUT, k.rngs.index(r), cuts))
    break
  def loops(u:UOp) -> list[UOp]: return [r for r in k.rngs if r in u.src[1:] and r.axis_type is AxisType.WEAK]
  while any(_apply(k, Opt(OptOps.BOUND, k.rngs.index(r))) for u in k.reduceops for r in loops(u)): pass
  def step(r:UOp) -> int: return max((strides(u.src[1]).get(r, 0) for u in k.bufs if u.src[0].op is Ops.PARAM), default=0)
  while any(step(a) < step(b) and _apply(k, Opt(OptOps.SWAP, k.rngs.index(a), k.rngs.index(b)))
            for u in k.reduceops for a, b in itertools.pairwise(loops(u))): pass
  return k

def optimize_esp32s3(k):
  _share(k:=k.copy())
  def sums() -> list[UOp]: return [u for u in k.reduceops if not u.src[0].op_in_backward_slice_with_self(Ops.REDUCE)]
  _order_loops(k, bool(reduce:=[r for r in k.rngs if any(r in u.src[1:] for u in sums())]))
  loads, stores, others = *_contiguous(k), [r for r in reversed(k.rngs) if r not in k.reduce_ranges]
  rloads = _contiguous(k, [u for s in sums() for u in s.toposort()])[0] if reduce else loads
  out: tuple[UOp, int, list[DType]]|None = None
  for r in others:
    if out is not None or not (dts:=stores[r] or (loads[r] if reduce else [])): continue
    small, n = (sm:=[dt for dt in (rloads[r] or loads[r]) if dt in SMALL_INTS]), _lanes(sm if reduce and sm else dts)
    if _size(r) % n and small and reduce:
      n = (n//2 if _size(r) % (n//2) == 0 and prod(_size(x) or 1000 for x in reduce) > n else _step(_size(r), n, 16)) or n
    if _size(r) >= n and _size(r) % n == 0: out = (r, n, small)
  if not reduce:
    if out is not None: _unroll(k, out[0], out[1], 16)
    elif (r:=next((r for r in others if (dts:=stores[r] or loads[r]) and _size(r) > _lanes(dts) and _size(r) % _lanes(dts)), None)) is not None:
      _apply(k, Opt(OptOps.PADTO, axis:=k.rngs.index(r), n:=_lanes(stores[r] or loads[r])), Opt(OptOps.SPLIT, axis, (n, AxisType.UPCAST)))
    return _tile_dcache(k)
  narrow_out = all(u.src[0].dtype in SMALL_INTS for u in k.ast.toposort() if u.op is Ops.STORE and u.src[0].op is Ops.INDEX)
  # a sum of products of int8 is added up in parts, if the accumulator does not hold all of it
  held = out is not None and (any(dt.itemsize == 1 for dt in out[2]) or prod(_size(x) or 1000 for x in reduce) <= qacc_limit(I16))
  def moving(x:UOp) -> set[UOp]:
    return {r for u in x.toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM for r, s in strides(u.src[1]).items() if s == 1}
  both = {r for u in k.ast.toposort() if u.op is Ops.MUL and u.dtype in SIMD_INTS for r in moving(u.src[0]) & moving(u.src[1])}
  mul_axes = {r for u in k.ast.toposort() if u.op is Ops.MUL and u.dtype in SIMD_INTS for r in moving(u.src[0]) | moving(u.src[1])}
  dots: list[tuple[UOp, int]] = []
  if not (out is not None and bool(out[2]) and out[0] in mul_axes and narrow_out and held):
    for s in sums():
      dot = None
      for least in ((2,) if out is not None and out[2] else (2, 1)):
        for r in s.src[1:]:
          if dot is not None or r not in reduce or not (small:=[dt for dt in loads[r] if dt in SMALL_INTS]) or (least == 2 and r not in both):
            continue
          ln = _lanes(small)
          if (d:=ln if _size(r) >= ln and _size(r) % ln == 0 else _step(_size(r), ln, 32)) is not None: dot = (r, d)
      if dot is not None and dot[0] not in [x[0] for x in dots]: dots.append(dot)
  if dots:
    for r, n in dots:
      if not (_size(r) % (n*2) == 0 and n*2 <= 32 and _unroll(k, r, done:=n*2)): _unroll(k, r, done:=n)
      if len(dots) == 1 and (short:=[x for x in k.rngs if x in k.reduce_ranges and 1 < _size(x) <= 3 and done*_size(x) <= n*3]):
        _unroll(k, short[0], _size(short[0]))
  elif out is not None:
    r, n, small = out
    _unroll(k, r, n, 16)
    if small and held:
      ln = _lanes(small)
      wide = [x for x in reduce if _size(x) >= ln and _size(x) % ln == 0 and any(dt in SMALL_INTS for dt in loads[x])][:1]
      for x in wide or reduce:
        if wide or 1 < _size(x) <= 5: _unroll(k, x, ln if wide else _size(x))
    elif small:
      ln = _lanes(small)
      for i in range(len(sums())):
        steps = [(ln if _size(x) % ln == 0 else max(_steps(_size(x), 4, 32), default=0), x) for x in sums()[i].src[1:] if _size(x)]
        if steps and (best:=max(steps, key=lambda x: x[0]))[0]: _unroll(k, best[1], best[0])
  return _without_conditions(_tile_dcache(k))

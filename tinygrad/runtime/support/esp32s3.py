import itertools
from tinygrad.uop.ops import Ops, UOp, AxisType
from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
from tinygrad.codegen.rangeify import strides
from tinygrad.codegen.simplify import true_steps
from tinygrad.dtype import DType
from tinygrad.helpers import dedup, prod
from tinygrad.renderer.esp32s3 import DCACHE_BYTES, I16, LANES_BYTES, SIMD_INTS, SMALL_INTS, qacc_limit

def _stores(k) -> list[UOp]: return [u for u in k.ast.backward_slice if u.op is Ops.STORE]
def _contiguous(k, sums:list[UOp]|None=None) -> tuple[dict[UOp, list[DType]], dict[UOp, list[DType]]]:
  """for each loop the types of what is read, in some sums or everywhere, and of what is stored, if its steps go through memory in a row"""
  loads, stores, dst = {r: list[DType]() for r in k.rngs}, {r: list[DType]() for r in k.rngs}, {u.src[0] for u in _stores(k)}
  for u in k.bufs:
    if u.src[0].op is not Ops.PARAM or u.dtype not in SIMD_INTS or sums is not None and not any(u in x.backward_slice for x in sums): continue
    for r, s in strides(u.src[1]).items():
      if s == 1 and (u in dst or r not in u.src[1].get_valid().ranges): (stores if u in dst else loads)[r].append(u.dtype)
  return loads, stores

def _lanes(dts:list[DType]) -> int: return LANES_BYTES // max(dt.itemsize for dt in dts)
def _size(r:UOp) -> int: return r.vmax+1 if isinstance(r.vmax, int) else 0
def _apply(k, *opts:Opt) -> bool:
  try:
    for opt in opts: k.apply_opt(opt)
  except KernelOptError: return False
  return True

def _unroll(k, r:UOp, d:int) -> bool: return _apply(k, Opt(OptOps.SPLIT, k.rngs.index(r), (d, AxisType.UPCAST)))

def _cut_rest(k, r:UOp, n:int) -> bool:
  """what is left of a loop after its whole vectors is a loop of its own"""
  return _size(r) > n and _size(r) % n != 0 and _apply(k, Opt(OptOps.CUT, k.rngs.index(r), (_size(r)//n*n,)))

def _share(k):
  if (cores:=(k.ren.global_max or (1,))[0]) == 1 or prod(s for s in k.full_shape if isinstance(s, int)) < 8192: return
  loads, stores = _contiguous(k)
  def score(i:int) -> tuple:
    r, sz, dts = (r:=k.rngs[i]), k.full_shape[i], stores[r] + loads[r]
    return (not dts or sz//cores % (LANES_BYTES//min(dt.itemsize for dt in dts)) == 0, -sz%cores*16 <= sz, sz//cores, sz%cores == 0, not stores[r])
  axes = [i for i in k.axes_of(AxisType.WEAK, reduce=False) if isinstance(sz:=k.full_shape[i], int) and sz >= cores and sz not in (1, 3)
          and all(k.rngs[i] in end.src[1:] for end in k.ast.src)]
  if axes: _apply(k, Opt(OptOps.SPLIT, max(axes, key=score), (cores, AxisType.GLOBAL, True)))

def _order_loops(k):
  """the loop with the smallest steps is the innermost one of a sum, or if there is none of what is stored"""
  def step(r:UOp) -> int: return max((strides(u.src[1]).get(r, 0) for u in (k.bufs if k.reduceops else [st.src[0] for st in _stores(k)])
                                      if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM), default=0)
  while any(step(a) < step(b) and _apply(k, Opt(OptOps.SWAP, k.rngs.index(a), k.rngs.index(b))) for u in k.reduceops or k.ast.src
            for a, b in itertools.pairwise(r for r in k.rngs if r in u.src[1:] and r.axis_type is AxisType.WEAK)): pass
  return k

def _tile_dcache(k):
  loops, core = [k.rngs[i] for i in k.axes_of(AxisType.WEAK, reduce=False)], next((r for r in k.rngs if r.axis_type is AxisType.GLOBAL), None)
  # a kernel for one row does not read all of a buffer
  bufs = [(min(x.src[0].base.max_numel(), prod(int(r.vmax)+1 for r in x.src[1].ranges))*x.dtype.itemsize, x.src[1].ranges)
          for x in k.bufs if len(x.src) > 1]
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

def _without_conditions(k, of_sums:bool):
  """a condition, like that of a padded input or one of some that are joined, is evaluated for a loop and not in its steps: a loop is cut where a
  condition changes. Where that depends on other loops each step is a loop of its own, if there are more. A sum has bounds instead"""
  conds, loops = dedup(c for u in k.ast.backward_slice if u.op is Ops.WHERE for c in u.src[0].split_uop(Ops.AND)), list[tuple[set, set, UOp]]()
  for r in [r for r in reversed(k.rngs) if (r in k.reduce_ranges) is of_sums and r.axis_type in {AxisType.WEAK, AxisType.LOOP}]:
    ats = [(x[0], max(0, int(x[1].vmin)), min(_size(r), int(x[1].vmax))) for c in conds if (x:=true_steps(c, r)) is not None
           and (not of_sums or x[1].vmin == x[1].vmax)]
    cuts, depends = [{x for _, lo, hi in ats for x in range(lo, hi+n)} for n in (1, 0)]
    if len(cuts) > 8: cuts = {max([hi for stop, _, hi in ats if not stop] or [0]), min([lo for stop, lo, _ in ats if stop] or [0])}
    if cuts - {0, _size(r)} and len(depends) < _size(r): loops.append((depends, cuts - {0, _size(r)}, r))
  # what depends on other loops is evaluated in each of their steps
  for _, cuts, r in sorted(loops, key=lambda x: not x[0]):
    if _apply(k, Opt(OptOps.CUT, k.rngs.index(r), tuple(sorted(cuts)))): return _without_conditions(k, of_sums)
  if not of_sums:
    while any(_apply(k, Opt(OptOps.BOUND, k.rngs.index(r))) for r in k.rngs if r in k.reduce_ranges and r.axis_type is AxisType.WEAK): pass
    _order_loops(k)
  return k

def _products(k) -> list[tuple[set[UOp], set[UOp]]]:
  """for each product of integers the loops in whose steps its factors are in a row in memory"""
  def moving(x:UOp) -> set[UOp]: return {r for b in k.bufs if b.src[0].op is Ops.PARAM and len(b.src) > 1 and b in x.backward_slice_with_self
                                         for r, s in strides(b.src[1]).items() if s == 1}
  return [(moving(u.src[0]), moving(u.src[1])) for s in _sums(k) for u in s.backward_slice if u.op is Ops.MUL and u.dtype in SIMD_INTS]

def _dots(k, least:int) -> list[tuple[UOp, int]]:
  """for each sum the loop whose steps are products of two vectors, and how many of them at once"""
  loads, both, ret = _contiguous(k)[0], {r for a, b in _products(k) for r in a & b}, list[tuple[UOp, int]]()
  for s in _sums(k):
    for kind, r in itertools.product((2,) if least == 2 else (2, 1), s.src[1:]):
      if r.axis_type is not AxisType.WEAK or not (small:=[dt for dt in loads[r] if dt in SMALL_INTS]) or (kind == 2 and r not in both): continue
      if _size(r) < (n:=_lanes(small)//(2 if _size(r) < _lanes(small) else 1)): continue
      if _cut_rest(k, r, n): return _dots(k, least)
      if _size(r) % n: continue
      if r not in [x[0] for x in ret]: ret.append((r, n))
      break
  return ret

def _sums(k) -> list[UOp]: return [u for u in k.reduceops if not u.src[0].op_in_backward_slice_with_self(Ops.REDUCE)]

def _vector_loops(k, sums:list[UOp]) -> list[tuple[UOp, int, list[DType]]]:
  """for each store the loop that is calculated in vectors, how many of its steps at once, and what the sums read"""
  (loads, stores), ret = _contiguous(k), list[tuple[UOp, int, list[DType]]]()
  rloads = _contiguous(k, sums)[0] if sums else loads
  for r in [r for r in reversed(k.rngs) if r not in k.reduce_ranges]:
    if not (stores[r] or (sums and loads[r])) or \
       any(r in u.ranges and any(x[0] in u.ranges for x in ret) for u in _stores(k)): continue
    small = [dt for dt in rloads[r] if dt in SMALL_INTS]
    # what is read or stored at once fills a register, lanes of a larger type are in several
    n = _lanes(small) if sums and small else LANES_BYTES // min(dt.itemsize for dt in stores[r] + loads[r])
    if small or not sums:
      # whole vectors, then half of one, then what is left
      if small and _size(r) < n: n //= 2
      if _cut_rest(k, r, n): return _vector_loops(k, _sums(k))
    if _size(r) >= n and _size(r) % n == 0: ret.append((r, n, small))
  return ret

def optimize_esp32s3(k):
  k = k.copy()
  _share(k)
  if not _sums(k): _order_loops(k)
  _without_conditions(k, True)
  outs, (loads, _) = _vector_loops(k, _sums(k)), _contiguous(k)
  reduce, out = [r for r in k.rngs if any(r in u.src[1:] for u in _sums(k))], outs[0] if outs else None
  most = max((prod(_size(x) or 1000 for x in u.src[1:]) for u in _sums(k)), default=0)
  if not reduce:
    for r, n, _ in outs: _unroll(k, r, n)
    return _tile_dcache(k)
  narrow_out = all(u.src[0].dtype in SMALL_INTS for u in _stores(k) if u.src[0].op is Ops.INDEX)
  # a sum of products of int8 is added up in parts, if the accumulator does not hold all of it
  held = out is not None and (any(dt.itemsize == 1 for dt in out[2]) or most <= qacc_limit(I16))
  if (out is None or not out[2] or not narrow_out or not held or not any(out[0] in a | b for a, b in _products(k))) and \
     (dots:=_dots(k, 2 if out is not None and out[2] else 1)):
    for r, n in dots:
      if not (_size(r) % (n*2) == 0 and n*2 <= 32 and _unroll(k, r, done:=n*2)): _unroll(k, r, done:=n)
      if len(dots) == 1 and (short:=[x for x in k.rngs if x in k.reduce_ranges and 1 < _size(x) <= 3 and done*_size(x) <= n*3]):
        _unroll(k, short[0], _size(short[0]))
  elif out is not None:
    for r, n, small in outs: _unroll(k, r, n)
    if small and held:
      # without conditions more loops are one, those of a border are other ones
      k, ln = _without_conditions(_tile_dcache(k), False), _lanes(small)
      def wide(loops:tuple[UOp, ...]) -> list[UOp]:  # one load has the factors of a vector of steps
        return [x for x in reversed(loops) if x.axis_type is AxisType.WEAK and _size(x) >= ln and any(dt in SMALL_INTS for dt in loads[x])][:1]
      while (loads:=_contiguous(k)[0]) and any(_cut_rest(k, x, ln) for u in _sums(k) for x in wide(u.src[1:])): pass
      for loops in dedup(u.src[1:] for u in _sums(k)):
        few = [r for r in reversed(loops) if r.axis_type is AxisType.WEAK and r.src[0].op is Ops.CONST]
        for x in (ws:=wide(loops)) or [x for i, x in enumerate(few) if prod(map(_size, few[:i+1])) <= 64 and _size(x) < ln]:
          _unroll(k, x, ln if ws else _size(x))
      return k
  return _without_conditions(_tile_dcache(k), False)

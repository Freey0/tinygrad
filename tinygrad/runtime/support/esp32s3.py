import itertools
from tinygrad.uop.ops import Ops, UOp, AxisType
from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
from tinygrad.codegen.rangeify import strides
from tinygrad.codegen.simplify import true_steps
from tinygrad.dtype import DType
from tinygrad.helpers import dedup, prod
from tinygrad.renderer.esp32s3 import DCACHE_BYTES, LANES_BYTES, SIMD_INTS, SMALL_INTS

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
  """what is read again in each step of an outer loop is read in parts that the data cache keeps: the loop over the parts is the outer one then"""
  loops = [k.rngs[i] for i in k.axes_of(AxisType.WEAK, reduce=False)]
  # a kernel for one row does not read all of a buffer
  size = {x: min(x.src[0].base.max_numel(), prod(map(_size, x.src[1].ranges)))*x.dtype.itemsize for x in k.bufs if len(x.src) > 1}
  first = [(next((i for i, r in enumerate(loops) if r in x.src[1].ranges), 0), n) for x, n in size.items()]
  most, at = max(((sum(n for j, n in first if j == i), i) for i in range(1, len(loops))), default=(0, 0))
  if most <= DCACHE_BYTES or not all(sizes:=[_size(r) for r in loops]): return k
  part = max(d for d in range(1, sizes[at]+1) if sizes[at] % d == 0 and (d == 1 or most*d <= DCACHE_BYTES*sizes[at]))
  tiles, ret = [*zip(loops[:at], sizes), *zip(loops[at+1:], sizes[at+1:]), (loops[at], part)], k.copy()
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

def _sums(k) -> list[UOp]: return [u for u in k.reduceops if not u.src[0].op_in_backward_slice_with_self(Ops.REDUCE)]

def _vector_loops(k, of_sums:bool) -> list[tuple[UOp, int, bool]]:
  """for each store, or each sum, the loop whose steps are the lanes of vectors, how many at once, and if there are factors of a sum among them"""
  (loads, stores), sums, ret = _contiguous(k), _sums(k), list[tuple[UOp, int, bool]]()
  rloads = _contiguous(k, sums)[0] if sums else loads
  # the factors of a product have one type
  factors = [b.dtype for b in k.bufs if b.dtype in SMALL_INTS and any(b in s.backward_slice for s in sums)]
  def moving(x:UOp) -> set[UOp]: return {r for b in k.bufs if b.src[0].op is Ops.PARAM and len(b.src) > 1 and b in x.backward_slice_with_self
                                         for r, s in strides(b.src[1]).items() if s == 1}
  terms = [x for s in sums for x in [u.src for u in s.backward_slice if u.op is Ops.MUL and u.dtype in SIMD_INTS] or [s.src[:1]]]
  whole = {r for x in terms for r in set.intersection(*map(moving, x))}
  for own in [u.src[1:] for u in sums] if of_sums else [tuple(u.ranges) for u in _stores(k)]:
    # best are the loops of a sum in whose steps all factors are vectors
    for r in sorted((r for r in reversed(k.rngs) if r in own), key=lambda r: of_sums and r not in whole):
      if any(x[0] in own for x in ret): break
      if not (small:=any(dt in SMALL_INTS for dt in rloads[r]) and bool(sums)) and (of_sums or not (stores[r] or sums and loads[r])): continue
      # what is read or stored at once fills a register, lanes of a larger type are in several
      n = _lanes(factors) if small else LANES_BYTES // min(dt.itemsize for dt in stores[r] + loads[r])
      # whole vectors, then half of one, then what is left. Half a vector of factors that are used one by one is less than a loop unrolled
      if small or not sums:
        if _size(r) < n and (not of_sums or r in whole): n //= 2
        if _cut_rest(k, r, n): return _vector_loops(k, of_sums)
      if _size(r) >= n and _size(r) % n == 0: ret.append((r, n, small))
  return ret

def optimize_esp32s3(k):
  k = k.copy()
  _share(k)
  if not _sums(k): _order_loops(k)
  _without_conditions(k, True)
  # the lanes of a vector are steps of the output, or if there is no such loop those of a sum
  outs = _vector_loops(k, False)
  dots = not (small:=any(x[2] for x in outs[:1])) and len(_vector_loops(k, True)) > 0
  for r, n, _ in outs if not dots else []: _unroll(k, r, n)
  # without conditions more loops are one, those of a border are other ones
  k = _without_conditions(_tile_dcache(k), False)
  # one load has the factors of a vector of steps
  for r, n, _ in _vector_loops(k, True):
    if not (dots and _size(r) % (n*2) == 0 and _unroll(k, r, n*2)): _unroll(k, r, n)
  # the hardware counts the innermost loop of vector instructions only: loops of a few steps in it are none
  for loops in dedup(u.src[1:] for u in _sums(k) if dots or small and all(r.axis_type is not AxisType.UPCAST for r in u.src[1:])):
    few = [r for r in reversed(loops) if r.axis_type is AxisType.WEAK and r.src[0].op is Ops.CONST]
    for r in [r for i, r in enumerate(few) if prod(map(_size, few[:i+1])) <= 64 and _size(r) < LANES_BYTES]:
      if r in k.rngs: _unroll(k, r, _size(r))
  return k

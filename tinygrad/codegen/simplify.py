import itertools
from typing import Callable
from tinygrad.uop.ops import UOp, PatternMatcher, UPat, Ops, GroupOp, graph_rewrite, _substitute, range_start, AxisType, identity_element
from tinygrad.uop.symbolic import symbolic, parse_valid
from tinygrad.helpers import partition, dedup
from tinygrad.dtype import dtypes

def flatten_range(r:UOp) -> UOp|None:
  off = range_start[r.op]
  rngs = r.src[off:]
  return r.replace(src=r.src[:off]+tuple(dedup(x for s in rngs for x in ((s,) if s.op is Ops.RANGE else s.ranges))))

pm_flatten_range = PatternMatcher([
  # real ranges only
  (UPat((Ops.REDUCE, Ops.END), name="r"), flatten_range),
])

# TODO: something in GroupOp
pure_ops = GroupOp.Elementwise|GroupOp.Irreducible|{Ops.INDEX, Ops.LOAD, Ops.STACK, Ops.NATIVE}
# an inline call is an expression, that is rendered where its value is used
def is_pure(u:UOp) -> bool: return u.op in pure_ops or (u.op is Ops.CALL and u.arg.inline)

def mergeable_pairs(x:UOp) -> list[tuple[UOp, UOp]]:
  # an END or a REDUCE with effects runs its ranges as loops nested by axis id, so only neighbors merge
  if x.op is Ops.REDUCE and all(is_pure(y) or y.op is Ops.REDUCE for y in x.backward_slice): return list(itertools.permutations(x.ended_ranges, 2))
  return list(itertools.pairwise(sorted(x.ended_ranges, key=lambda r: r.arg))) if x.op in {Ops.END, Ops.REDUCE} else []

def merge_ranges(u:UOp) -> UOp|None:
  enders = {x:mergeable_pairs(x) for x in u.backward_slice if x.op in range_start}
  impure = [x for x in u.backward_slice if not is_pure(x)]
  for r0, r1 in dedup(p for pairs in enders.values() for p in pairs):
    # flatten_range can not tell a loop from the loops its size depends on
    if r0.axis_type is not r1.axis_type or r0._ranges or r1._ranges: continue
    # every op that ends r0 or r1 must merge them, and an op that isn't pure must run as often as before
    if any((r0, r1) not in pairs for x, pairs in enders.items() if {r0, r1} & set(x.ended_ranges)): continue
    if any((r0 in x.ranges) != (r1 in x.ranges) for x in impure): continue
    s1 = r1.src[0]
    n = r0.replace(src=((r0.src[0]*s1).simplify(),))
    sub = {r0:n//s1, r1:n%s1}
    ret = graph_rewrite(u, _substitute+symbolic+pm_flatten_range, ctx=sub, name=f"check_merge_{r0.axis_id}_{r1.axis_id}")
    if not any(v in ret.backward_slice for v in sub.values()): return ret
  return None

def mark_gated(ctx, u:UOp):
  if is_pure(u): return
  # a STORE is the only effect with an index of its own
  if u.op is Ops.STORE and (idx:=u.src[0]).op is Ops.INDEX and len(idx.src) > 1 and idx.src[1].op is Ops.WHERE:
    cond = idx.src[1].get_valid()
    # get all ranges r with guards "r < c" for some const c
    guards = {r:c for v in cond.split_uop(Ops.AND) if v.op is Ops.CMPLT and (r:=v.src[0]).op is Ops.RANGE and (c:=v.src[1]).op is Ops.CONST}
  else: guards = {}
  # ensure that we choose max(c_i) for all i where r < c_i
  ctx |= {r:c.minimum(r.src[0]) for r,c in guards.items() if (r not in ctx or ctx[r].vmax < c.val)}
  # but an effect runs every iteration of a range its index doesn't gate
  ctx |= {r:r.src[0] for r in u.ranges if r not in guards}

def do_substitute(ctx:dict, x: UOp, sub_fxn:Callable[[UOp, UOp], UOp]) -> UOp|None:
  # Only the kernel root: rewriting a nested SINK would leave its enclosing END's binders unchanged.
  if x.arg is None: return None
  ret = x.substitute({k:sub_fxn(k,v) for k,v in ctx.items() if v is not None and k in x.backward_slice})
  return None if ret is x else ret.simplify()

pm_simplify_ranges = PatternMatcher([
  (UPat(Ops.SINK, name="u"), merge_ranges),
  # only an effect makes an iteration observable, a read is gated by what consumes it
  (UPat(GroupOp.Effect, name="u"), mark_gated),
  # reduce and stage ranges can't be shrunk
  (UPat((Ops.REDUCE, Ops.STAGE), name="x"), lambda ctx, x: ctx.update({r:r.src[0] for e in x.ended_ranges for r in e.ranges})),
  (UPat(Ops.SINK, name="x"), lambda ctx, x: do_substitute(ctx, x, lambda r,c: r.replace(src=(c,)))),
])

def mark_range_mod(ctx:dict[UOp, UOp|None], r:UOp, c:UOp) -> None:
  # ranges that aren't looped over can't be split
  if r not in ctx and r.axis_type not in {AxisType.WARP, AxisType.DEVICE} \
    and r.src[0].op is Ops.CONST and r.src[0].divides(c.val) is not None: ctx[r] = c

pm_split_ranges = PatternMatcher([
  (UPat(Ops.RANGE, name="r")%UPat.cvar("c"), mark_range_mod),
  (UPat(Ops.SINK, name="x"), lambda ctx, x: do_substitute(ctx, x,
    lambda k,v: k.replace(src=(k.src[0]//v,), arg=k.arg+(0,))*v + k.replace(src=(v,), arg=k.arg+(1,)))),
])

# **** loads of the same buffer ****

def one_load(x:UOp, h:UOp, a:UOp, b:UOp) -> UOp|None:
  """what is read at i in the first half of the steps of x and at i+n in the second half, like the parts of a split, is one load"""
  if x.dtype != dtypes.weakint or not (0 <= x.vmin and x.vmax < 2*h.val): return None
  memo: dict[tuple[UOp, UOp], UOp|None] = {}
  def merge(a:UOp, b:UOp) -> UOp|None:
    if a is b: return a
    if (key:=(a, b)) in memo: return memo[key]
    if (a.op, a.arg, a.dtype, len(a.src)) != (b.op, b.arg, b.dtype, len(b.src)) or a.op is Ops.REDUCE: ret: UOp|None = None
    elif a.op is Ops.INDEX and len(a.src) == 2 and a.src[0] is b.src[0] and (gate:=a.src[1].get_valid()) is b.src[1].get_valid():
      n = (b.src[1].get_idx() - (i:=a.src[1].get_idx())).simplify()
      ret = a.replace(src=(a.src[0], (i + x//h*n).simplify().valid(gate))) if n.op is Ops.CONST else None
    else:
      src = [merge(s, t) for s, t in zip(a.src, b.src)]
      ret = None if any(s is None for s in src) else a.replace(src=tuple(s for s in src if s is not None))
    memo[key] = ret
    return ret
  return merge(a, b) if a is not b else None

pm_one_load = PatternMatcher([((UPat.var("x") < UPat.cvar("h")).where(UPat.var("a"), UPat.var("b")), one_load)])

# **** conditions of loops ****

def zero_unless(u:UOp) -> list[UOp]:
  """conditions without which an integer is 0. An invalid lane of a load reads 0"""
  if u.op is Ops.WHERE and u.src[1] is u.src[1].const_like(0): return [u.src[0].logical_not(), *zero_unless(u.src[2])]
  if u.op is Ops.WHERE: return [*u.src[0].split_uop(Ops.AND), *zero_unless(u.src[1])] if u.src[2] is u.src[2].const_like(0) else []
  if u.op is Ops.INDEX: return list(u.src[1].get_valid().split_uop(Ops.AND))
  if u.op is Ops.REDUCE: return [c for c in zero_unless(u.src[0]) if u.arg[0] is Ops.ADD and not any(r in c.ranges for r in u.src[1:])]
  return [c for s in u.src for c in zero_unless(s)] if u.op in {Ops.CAST, Ops.LOAD, Ops.MUL} and dtypes.is_int(u.dtype) else []

def true_steps(cond:UOp, r:UOp) -> tuple[bool, UOp]|None:
  """(True, stop) or (False, start) if a condition is the same as r < stop or start <= r"""
  if r not in cond.ranges or (v:=parse_valid(cond)) is None: return None
  if not any(s.op is Ops.CONST for s in (cond if cond.op is Ops.CMPLT else cond.src[0]).src): return None
  parts = [u.pop_const(Ops.MUL) for u in v[0].split_uop(Ops.ADD)]
  by, rest = sum(n for u, n in parts if u is r), v[0].const_like(0).usum(*[u*n for u, n in parts if u is not r])
  if by <= 0 or r in rest.ranges: return None
  return v[1], ((v[2]-rest)//by + 1 if v[1] else (v[2]-rest+by-1)//by).simplify()

# **** reduce simplification ****

def no_range(u:UOp) -> bool: return not u.op_in_backward_slice_with_self(Ops.RANGE)

def reduce_unparented(red:UOp) -> UOp|None:
  assert all(x.op is Ops.RANGE for x in red.src[1:]), "some reduce srcs aren't ranges"
  reduce_parented, reduce_unparented = partition(red.src[1:], lambda x: x in red.src[0].ranges)
  if len(reduce_unparented) == 0: return None
  ret = red.replace(src=(red.src[0],)+tuple(reduce_parented)) if len(reduce_parented) or red.arg[1] else red.src[0]
  # the op applied n times, MAX and bool ADD/MUL (OR/AND) are idempotent. an empty range is the identity
  n, op = UOp.uprod(*[r.src[0] for r in reduce_unparented]), red.arg[0]
  if op is not Ops.MAX and red.dtype is not dtypes.bool: ret = ret*n if op is Ops.ADD else ret**n
  return (n > 0).where(ret, ret.const_like(identity_element(op, red.dtype)))

pm_reduce_unparented = PatternMatcher([
  # remove any ranges from a REDUCE that aren't referenced in the reduce source
  (UPat(Ops.REDUCE, name="red"), reduce_unparented),
])

pm_reduce_collapse = pm_reduce_unparented + PatternMatcher([
  # lift x+y out of reduce on lt
  (UPat(Ops.ADD, dtypes.sints+(dtypes.weakint,), [UPat.var("x"), UPat.var("y")]) < UPat.var("c"),
   lambda x,y,c: (x < (c-y)) if no_range(y) and no_range(c) else None),
  # lift x*y out of reduce
  (UPat(Ops.MUL, dtypes.sints+(dtypes.weakint,), [UPat.var("x"), UPat.var("y")]) < UPat.var("c"),
   lambda x,y,c: (x < ((c+y-1) // y)) if no_range(y) and no_range(c) and y.vmin > 0 else None),
  # sum over r in [0,N) of [lower<=r<upper]*val -> max(min(upper,N) - max(lower,0), 0) * val
  (UPat.any(
    (UPat(Ops.RANGE, name="r") < UPat.var("upper")).where(UPat.var("val"), 0),
    (UPat(Ops.RANGE, name="r") < UPat.var("lower")).where(0, UPat.var("val")),
    ((UPat.var("r")<UPat.var("lower")).logical_not()&(UPat(Ops.RANGE, name="r")<UPat.var("upper"))).where(UPat.var("val"), 0),
  ).reduce(UPat.var("r"), arg=Ops.ADD), lambda r,val,lower=None,upper=None:
    ((upper.minimum(r.src[0]) if upper is not None else r.src[0]) -
     (lower.maximum(0) if lower is not None else r.const_like(0))).maximum(0) * val if no_range(val) else None),
  ((UPat.var("x")+UPat.var("y")).reduce(arg=Ops.ADD, allow_any_len=True, name="r"),
   lambda x,y,r: x.reduce(*r.src[1:], arg=Ops.ADD) + y.reduce(*r.src[1:],arg=Ops.ADD)),
  # AND on WHERE
  ((UPat(Ops.PARAM, name="x") & UPat.var("y")).where(UPat.var("c"), 0).reduce(arg=Ops.ADD, allow_any_len=True, name="r"),
    lambda x,y,c,r: y.where(c, 0).reduce(*r.src[1:], arg=Ops.ADD)*x),
  # MUL casted bool
  ((UPat.var("x") * UPat.var("gate", dtype=dtypes.bool).cast()), lambda x,gate: gate.where(x, 0)),
])+symbolic

pm_reduce_load_collapse = pm_reduce_collapse + PatternMatcher([
  # lift x+y out of reduce on eq
  ((UPat.var("x", dtypes.wints)+UPat.var("y")).or_casted("a").eq(UPat.var("c", dtypes.wints)),
   lambda x,y,a,c: x.eq(c.cast(y.dtype)-y) if no_range(y) and no_range(c) and not no_range(x) and
   (a.op is not Ops.CAST or not a.src[0].overflows(a.dtype)) and not c.overflows(y.dtype) else None),
  # reduce on gated load becomes can substitute the range and remove the reduce
  (UPat.var("idx", dtypes.wints).eq(UPat(Ops.RANGE, name="r").or_casted("rc")).where(UPat.var("expr"), 0)
   .reduce(UPat.var("r"), arg=Ops.ADD),
   lambda r,rc,idx,expr: None if r.overflows(rc.dtype) else
   (v:=(idx.cast(r.dtype) >= 0) & (idx.cast(r.dtype) < r.src[0])).where(expr.substitute({r:idx.cast(r.dtype).valid(v)}),0)),
])

def reduce_collapse(red:UOp, u:UOp, pm:PatternMatcher=pm_reduce_collapse) -> UOp|None:
  for r in red.src[1:]:
    included = u.toposort(gate=lambda x: r in x.ranges)
    if any(x.op in GroupOp.Effect|{Ops.REDUCE, Ops.AFTER} for x in included): return None
    replaces: dict[UOp, UOp] = {}
    for u in included:
      for s in u.src:
        if s in included or s in replaces or s.op in GroupOp.Defines|{Ops.CONST}: continue
        replaces[s] = UOp.variable(f'in{len(replaces)}', s.vmin, s.vmax, s.dtype)
    collapse_fxn = u.substitute(replaces).reduce(r, arg=Ops.ADD)
    sink = graph_rewrite(collapse_fxn, pm_flatten_range+pm, name="reduce_collapse")
    if not no_range(sink): return None
    # an input that depends on an effect can't fold away
    folded = [k for k,v in replaces.items() if v is not sink and v not in sink.backward_slice]
    if any(k.op_in_backward_slice_with_self(*GroupOp.Effect) for k in folded): return None
    u = sink.substitute({v:k for k,v in replaces.items()})
  return u

def reduce_load_collapse(red:UOp, u:UOp) -> UOp|None: return reduce_collapse(red, u, pm=pm_reduce_load_collapse)

# remove REDUCE without loads (generic arange opt / indexing).
pm_reduce_simplify = pm_reduce_unparented + PatternMatcher([
  (UPat(Ops.REDUCE, src=(UPat.var("u"),), allow_any_len=True, arg=(Ops.ADD, 0), name="red"), reduce_collapse),
])
# remove REDUCE on load, comes from indexing a tensor with another tensor
def no_load(u:UOp) -> bool: return not u.op_in_backward_slice_with_self(Ops.INDEX)
pm_load_collapse = PatternMatcher([
  (UPat(Ops.REDUCE, arg=(Ops.ADD, 0), src=(UPat.var("u"), UPat()), name="red"), reduce_load_collapse),
  # we want to make sure we dont do math on a loaded index since that can cause overflow, this undoes the rule in pm_reduce_load_collapse
  ((UPat.var("x", dtypes.weakint)+UPat.var("y"))<UPat.var("c"), lambda x,y,c: x < c-y if no_load(y) and no_load(c) and not no_load(x) else None),
])

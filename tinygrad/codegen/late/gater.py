# this is a temporary intermediate step while we remove this index style
from tinygrad.uop.ops import PatternMatcher, UPat, UOp, Ops
from tinygrad.dtype import Invalid, dtypes
from tinygrad.uop.symbolic import invalid_gate, invalid_pat, pm_data_invalid

def move_where_load(gate, l, a): return None if a.is_invalid else l.replace(src=(l.src[0], a.cast(l.dtype), l.src[2]))
def move_where_load_lane(cond, x, l, a, neg=False):
  if a.is_invalid or not (negates(cond, l.src[2]) if neg else set(cond.split_uop(Ops.AND)) == set(l.src[2].split_uop(Ops.AND))): return None
  return x.replace(src=(l.replace(src=(l.src[0], l.vconst_like(a.arg), l.src[2])), *x.src[1:]))
def negates(a:UOp, b:UOp) -> bool:
  sa, sb = ([s.src[0] if s.op is Ops.CAST and s.src[0].op is Ops.CONST else s for s in u.src] for u in (a, b))
  return a.op is b.op is Ops.CMPLT and dtypes.is_int(a.src[0].dtype) and any(
    x0 is y1 and x1.op is y0.op is Ops.CONST and x1.arg == y0.arg+1 for (x0,x1),(y0,y1) in ((sa,sb),(sb,sa)))
_lane = UPat(Ops.INDEX, src=(UPat(Ops.LOAD, src=(UPat(), UPat(), UPat()), name="l"), UPat()), name="x")
def ungate(x, gate): return x.replace(src=tuple(s.src[1] if s.op is Ops.WHERE and s.src[0] is gate and s.src[2].is_invalid else s for s in x.src))
gated_mop = UPat((Ops.INDEX, Ops.SHRINK), src=(UPat(), UPat.var("gate").where(UPat(), UPat(arg=Invalid))), name="mop", allow_any_len=True)

pm_move_gates_from_index = pm_data_invalid + PatternMatcher([
  (invalid_gate.after(name="a", allow_any_len=True), lambda cond,x,i,a: cond.where(x.after(*a.src[1:]), i)),
  (UPat.var("a").where(invalid_gate, invalid_pat), lambda a,cond,x,i: (a&cond).where(x, i)),
  # here we create the alt value for load to be 0s and remove the where Invalid
  (gated_mop.load(name="l"), lambda mop,gate,l: ungate(mop, gate).load(l.vconst_like(0), gate)),
  (gated_mop.store(UPat.var("data")), lambda mop,gate,data: ungate(mop, gate).store(data, gate)),

  # Where after gated load becomes alt value
  (UPat.var("gate").where(UPat().load(UPat(), UPat.var("gate", dtype=dtypes.bool), name="l"), UPat.var("a")), move_where_load),
  (UPat.var("cond").where(_lane, UPat.cvar("a")), move_where_load_lane),
  (UPat.var("cond").where(UPat.cvar("a"), _lane), lambda cond,x,l,a: move_where_load_lane(cond, x, l, a, neg=True)),
])

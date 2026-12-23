import itertools, sys
from collections import Counter
from dataclasses import dataclass, field, replace
from tinygrad.uop.ops import PatternMatcher, UOp, UPat, GroupOp, Ops, graph_rewrite, KernelInfo, BottomUpGate, resolve, sint, AddrSpace
from tinygrad.uop.ops import AxisType, rewrite_group, SENTINEL, StageOpts
from tinygrad.uop.symbolic import symbolic, invalid_pat
from tinygrad.uop.spec import type_verify, spec_kernel_graph
from tinygrad.codegen.simplify import pm_load_collapse, pm_reduce_simplify
from tinygrad.device import Device
from tinygrad.dtype import can_lossless_cast, dtypes
from tinygrad.helpers import dedup, VIZ, SPEC, MAX_KERNEL_BUFFERS, to_tuple
from tinygrad.codegen.prepare import pm_views
from tinygrad.codegen.indexing import apply_movement_op

sys.setrecursionlimit(10000)

def new_ranges(shape:tuple[sint, ...], rid=itertools.count(1)) -> tuple[UOp, ...]:
  return tuple(UOp.range(sz, -next(rid), AxisType.WEAK) for sz in shape)

def broadcast_ranges(x:UOp, s:UOp, rngs:tuple[UOp, ...]) -> tuple[UOp, ...]:
  if x.op not in GroupOp.Broadcastable: return rngs
  return tuple(UOp.const(0) if sz == 1 else r for sz,r in zip(s.shape, rngs[len(x.shape)-len(s.shape):]))

pm_add_ranges = PatternMatcher([
  (UPat.var("dst").store(UPat.var("src")), lambda dst, src: dst.index(*(r:=new_ranges(dst.shape))).store(src.index(*r)).end(*r)),
  (UPat.var("x").reduce(name="r", allow_any_len=True), lambda r, x:
   x.index(*(rr:=new_ranges(x.shape[:r.arg[1]]))).reduce(*rr, *r.src[1:], arg=(r.arg[0], 0)) if r.arg[1] else None),
  (UPat.var("x").stage(name="st", allow_any_len=True),
  lambda st, x: x.index(*(r:=new_ranges(x.shape))).stage(*st.src[1:], *r, arg=st.arg).view_as(st.shape)),
])

def _stack_select(rcmp:UOp, srcs:list[UOp]) -> UOp:
  # MSB-first bit tree.
  if len(srcs) == 1: return srcs[0]
  half = 1 << ((len(srcs)-1).bit_length()-1)
  return (rcmp % (2*half) < half).where(_stack_select(rcmp, srcs[:half]), _stack_select(rcmp, srcs[half:]))

def gate_index(idxs:tuple[UOp, ...], ret:UOp) -> UOp:
  # an invalid index reads 0, a valid is false where it is Invalid
  gates = [g.get_valid() & g.get_idx() for r in idxs if (g:=r.get_valid()) is not UOp.const(True)]
  return UOp.uprod(*gates).where(ret, ret.dtype.const(0)) if gates else ret

def convert_index_to_where(ind:UOp, x:UOp) -> UOp:
  # the gates inside the index math are lifted out first
  if x.op is not Ops.PAD: return gate_index(tuple(s.simplify() for s in ind.src[1:]), ind)
  return gate_index(axes:=apply_movement_op(x.op, x.src[0].shape, x.marg, ind.src[1:]), x.src[0].index(*axes))

def fold_invalid_after(x:UOp, ind:UOp, e:UOp, i:UOp) -> UOp|None:
  covered = all(r in UOp.sink(*ind.src[1:]).ranges for r in e.src[1:])
  return i if covered and resolve(UOp.const(1).uprod(*[r.src[0] for r in e.src[1:]]).eq(x.numel()), default=False) else None

pm_convert_index_to_where = PatternMatcher([(UPat.var("x").index(name="ind", allow_any_len=True), convert_index_to_where)])

pm_push_ranges = PatternMatcher([
  (UPat(Ops.STACK, name="x").index(name="ind", allow_any_len=True),
  lambda ind, x: _stack_select(ind.src[1], [s.index(*ind.src[2:]) for s in x.src])),
  (UPat(Ops.PAD, name="x").index(name="ind", allow_any_len=True), convert_index_to_where),
  (UPat.var("x").after(UPat.var("x").index(name="ind", allow_any_len=True).store(invalid_pat).end(allow_any_len=True, name="e"))
  .index(allow_any_len=True), fold_invalid_after),
  (UPat.var("x").index(name="j", allow_any_len=True).index(name="i", allow_any_len=True), lambda i, j, x: x.index(*j.src[1:], *i.src[1:])),
  (UPat(GroupOp.Elementwise, name="x").index(name="ind", allow_any_len=True),
  lambda ind, x: x.replace(src=tuple(s if s.op is Ops.CONST else s.index(*broadcast_ranges(x, s, ind.src[1:])) for s in x.src))),
  (UPat.var("x").reduce(name="r", allow_any_len=True).index(name="ind", allow_any_len=True),
  lambda ind, r, x: x.index(*ind.src[1:]).reduce(*r.src[1:], arg=r.arg)),
  (UPat(GroupOp.Movement, name="m", src=(UPat.var("x"),), allow_any_len=True).index(name="ind", allow_any_len=True),
  lambda ind, m, x: x.index(*apply_movement_op(m.op, x.shape, m.marg, ind.src[1:]))),
])

def kernel_boundary(x:UOp) -> bool:
  if x.op is Ops.STAGE: return x.arg is not None and x.arg.addrspace is AddrSpace.GLOBAL and not x.arg.removable
  return x.has_buffer_identity(after_ok=True) or (x.op is Ops.MSTACK and all(s.has_buffer_identity(after_ok=True) for s in x.src))

def call_arg(x:UOp) -> bool:
  if x.op is Ops.RANGE: return x.axis_type is AxisType.DEVICE
  return kernel_boundary(x) or ((p:=x.without_after).op in {Ops.PARAM,Ops.EXTERN} and p.arg.addrspace is AddrSpace.ALU)

def is_dilated(x:UOp) -> bool:
  # a dilation pads and then shrinks, so the value that this is a view of is smaller
  s = x
  while s.op in GroupOp.Movement: s = s.src[0]
  return s.max_numel() < x.max_numel()

def count_uses(tsink:UOp) -> dict[UOp, UOp]:
  uses: dict[UOp, UOp] = {tsink:tsink}
  stages: dict[UOp, UOp] = {}
  for x in reversed(tsink.toposort()):
    # a cast that keeps every value is not staged, its source is: that has the smaller dtype, and it is cast again where it is read
    if (use:=uses[x]) is SENTINEL and x.op in GroupOp.Elementwise|{Ops.REDUCE,Ops.SHRINK} and not x.is_virtual and \
       not (x.op is Ops.CAST and can_lossless_cast(x.src[0].dtype, x.dtype)) and not (x.op is Ops.SHRINK and is_dilated(x)):
      keep = x.op in GroupOp.Elementwise and (dev:=x.device or tsink.device) is not None and \
        any(ren.slow_to_repeat(x) for ren in Device.renderer_types(dev))
      stages.setdefault(x, x.stage(arg=StageOpts(device=x.device or tsink.device, removable=not keep)))
    # A kernel, a movement op, or a REDUCE are all distinct uses. If a uop receives >1 distinct use, it gets staged.
    if x in stages or kernel_boundary(x) or x.op is Ops.CALL or x.op in GroupOp.Movement|{Ops.REDUCE} and use is not SENTINEL: use = x
    for s in x.src:
      src_use = SENTINEL if x.op in GroupOp.Broadcastable|{Ops.EXPAND} and x.max_numel() >= 2*s.max_numel() else use
      if uses.setdefault(s, src_use) is not src_use: uses[s] = SENTINEL
    # MSTACK, MSELECT, and custom kernel or program srcs are always materialized. MSTACK and MSELECT srcs drop their views.
    if x.op is Ops.MSTACK or x.op is Ops.MSELECT or x.op is Ops.CALL and (x.body.op is Ops.PROGRAM or isinstance(x.body.arg, KernelInfo)):
      for s in x.src_without_body:
        if not (call_arg(a:=s if x.op is Ops.CALL else s.base) or a.op is Ops.CONST):
          stages[a] = a.stage(arg=StageOpts(device=a.device or tsink.device))
  return {k:v for k,v in stages.items() if not v.arg.removable or k.ndim > 0}

pm_insert_stages = PatternMatcher([
  (UPat(GroupOp.All-{Ops.STAGE}, name="x"), lambda ctx, x: x.replace(src=tuple(ctx.get(s, s) for s in x.src)))
])

def split_graph(src:UOp, device=None) -> UOp:
  src_ranges = [r for r in src.ranges if r.axis_type is not AxisType.DEVICE]
  rngs = new_ranges(tuple(r.src[0] for r in src_ranges))
  st = src.substitute(dict(zip(src_ranges, rngs)), extra_pm=pm_gate_ranges).stage(*rngs, arg=StageOpts(src.device or device))
  return st.index(*src_ranges)

def buffer_limit(d:str|tuple[str, ...]|None) -> int: return MAX_KERNEL_BUFFERS.value or {'WEBGPU':8}.get(str(to_tuple(d)[0]).split(":")[0], 0)

def count_srcs(ctx, op, src):
  buffers, reduce = [], False
  for s in src:
    if kernel_boundary(s) or s.is_variable: buffers.append(s)
    else: buffers, reduce = buffers + ctx[s][0], reduce or ctx[s][1]
  return dedup(buffers), reduce or (op is Ops.REDUCE and buffers)

def count_buffers(ctx, x:UOp):
  buffers, reduce = count_srcs(ctx, x.op, (prev_src:=x.src_without_body))
  if x.op is Ops.STAGE and x.arg is not None and (len(buffers) > 3 or reduce):
    x = x.replace(arg=replace(x.arg, removable=False))
  if x.op in GroupOp.Elementwise|{Ops.STACK} and len(buffers) >= buffer_limit(x.device) > 0:
    x = x.replace(src=tuple(split_graph(s) if s.op in GroupOp.Elementwise|{Ops.STACK} and not s.is_virtual else s for s in x.src))
    buffers, reduce = count_srcs(ctx, x.op, tuple(ss if ss is sp else ss.buf_uop for ss,sp in zip(x.src, prev_src)))
  ctx[x] = (buffers, reduce)
  return x

pm_count_buffers = PatternMatcher([(UPat(GroupOp.All, name="x"), count_buffers)])

def gate_ranges(ctx, x:UOp) -> None:
  if not any(r in ctx for r in x.ranges): raise BottomUpGate()

pm_gate_ranges = PatternMatcher([(UPat(GroupOp.All, name="x"), gate_ranges)])

def stage_to_store(st:UOp) -> UOp|None:
  if st.arg is None or st.arg.addrspace is not AddrSpace.GLOBAL: return None
  if st.arg.device is None: raise RuntimeError("global storage needs a device, give the STAGE one")
  alloc = UOp.alloc(st.shape, st.dtype, device=st.arg.device)
  return alloc.base.after(alloc.index(*(r:=st.src[1:])).store(st.src[0]).end(*r)).view_as(st.shape) if not st.src[0].is_invalid else alloc

def fix_store_hazard(ctx:int, ind:UOp, dst:UOp, src:UOp) -> UOp|None:
  # Fresh ALLOCs inserted via rangeify are never store hazards.  Global STAGES are always inlined or lowered, so we can skip them initially.
  if (alloc:=dst.base).op is Ops.ALLOC and alloc.arg.slot >= ctx: return None
  reads = []
  for r in src.toposort(gate=lambda x: not ((x.op is Ops.STAGE and x.arg is not None and x.arg.addrspace is AddrSpace.GLOBAL) or kernel_boundary(x))):
    if r.op is Ops.INDEX and r.buf_uop is dst.buf_uop: reads.append(r)
  return None if all(r.src[1].get_idx() is ind.src[1].get_idx() for r in reads) else ind.store(split_graph(src, dst.device))

pm_stage_to_store = PatternMatcher([
  (UPat(Ops.STAGE, name="st"), stage_to_store),
  (UPat.var("dst").index(name="ind", allow_any_len=True).store(UPat.var("src")), fix_store_hazard),
  (UPat.var("x").stage(name="st", allow_any_len=True).index(name="ind", allow_any_len=True),
  lambda ind, st, x: gate_index(ind.src[1:], x.substitute(dict(zip(st.src[1:], ind.src[1:])), extra_pm=pm_gate_ranges))
   if st.arg is None or st.arg.removable else ind),
  (UPat(Ops.MSELECT, src=(UPat(Ops.MSTACK, name="mstk"),), name="msel"), lambda msel, mstk: mstk.src[msel.arg]),
  (UPat((Ops.MSELECT,Ops.MSTACK), name="m"), lambda m: m.replace(src=tuple(s.base for s in m.src)).view_as(m.shape))
])

@dataclass
class SplitCtx:
  rids: dict[tuple[AxisType, int], int]
  args: list[UOp] = field(default_factory=list)

def add_arg(ctx, x:UOp) -> UOp|None:
  if not call_arg(x): return None
  ctx.args.append(a:=UOp.variable("_device_num", 0, x.vmax, x.dtype) if x.op is Ops.RANGE else x)
  return a.param_like(slot=len(ctx.args)-1)

pm_kernel_args = PatternMatcher([(UPat(GroupOp.All, name="x"), add_arg)])
pm_kernel_ranges = PatternMatcher([
  (UPat(Ops.RANGE, name="r"), lambda ctx, r: r.replace(arg=(r.axis_type, ctx.rids[r.arg]))),
])

def split_kernel(s:UOp) -> UOp|None:
  # Codegen prefers that ranges are ordered and renumbered according to creation order.  Initial ID < 0 => a RANGE inserted by rangeify.
  rargs = [x.arg for x in s.toposort(gate=lambda x: not kernel_boundary(x)) if x.op is Ops.RANGE]
  rids = {arg:i for i,arg in enumerate(sorted(rargs, key=lambda arg: (arg[0], arg[1] < 0, abs(arg[1]))))}
  s = graph_rewrite(s, pm_kernel_ranges, bpm=pm_kernel_args, ctx=(ctx:=SplitCtx(rids)), walk=True, name="kernel")
  return s.end(*sorted([r for r in s.ranges if r.axis_type is not AxisType.DEVICE], key=lambda r: r.arg)).sink(arg=KernelInfo()).call(*ctx.args)

pm_split_kernels = PatternMatcher([
  (UPat((Ops.STORE, Ops.END), name="s"), lambda s: split_kernel(s.src[0] if s.op is Ops.END else s)),
  (UPat(GroupOp.Movement|{Ops.UNSHARD}, src=(UPat.var("x"),), allow_any_len=True), lambda x: x),
])

def remove_invariant_axes(ind, st, x):
  if not (st.arg is None or st.arg.removable): return None
  varying = [r if r in x.ranges else UOp.const(0) for r in st.src[1:]]
  return x.stage(*varying, arg=st.arg).index(*[sr if sr.op is Ops.CONST else ir for ir,sr in zip(ind.src[1:], varying)])

def fuse_lookup(ctx:Counter[tuple[UOp, ...]], t:UOp, x:UOp) -> UOp|None:
  # an index into a table was a REDUCE over its entries, and the value that is looked up was staged because of that. It is not needed anymore
  # if this is the only one that reads it, once for each element. ctx: how often the STAGE with these axes is read
  uops = x.toposort(gate=lambda u: u.op is not Ops.STAGE and not kernel_boundary(u))
  reads = [u for u in uops if u.op is Ops.INDEX]
  tables = [u for u in reads if any(s.op_in_backward_slice_with_self(Ops.INDEX) for s in u.src[1:])]
  if any(u.op is Ops.REDUCE for u in uops) or not tables: return None
  loops = {r for s in (t if t.op is Ops.STAGE else t.src[0]).src[1:] for r in s.ranges}
  for ind in reads:
    st, axes = ind.src[0], [r for r in ind.src[1:] if r.op is not Ops.CONST]
    if st.op is not Ops.STAGE or st.arg is None or not st.arg.removable or ctx[st.src[1:]] != 1: continue
    if len(axes) != len(loops) or set(axes) != loops: continue
    value = st.src[0].substitute(dict(zip(st.src[1:], ind.src[1:])), extra_pm=pm_gate_ranges)
    return t.replace(src=tuple(x.substitute({ind: value}) if s is x else s for s in t.src))
  # a float is faster to look up again than to load, if it is wider than what it is looked up by
  if x.dtype in dtypes.floats and any(u.dtype.itemsize < x.dtype.itemsize and loops <= set(u.ranges) for u in reads if u not in tables): return None
  # the others are still as slow as a REDUCE to repeat
  return t.replace(arg=replace(t.arg, removable=False)) if t.op is Ops.STAGE and t.arg is not None and t.arg.removable else None

pm_fuse_lookup = PatternMatcher([
  (UPat(Ops.STAGE, src=(UPat.var("x"),), allow_any_len=True, name="t"), fuse_lookup),
  (UPat(Ops.STORE, src=(UPat(Ops.INDEX), UPat.var("x")), name="t"), fuse_lookup),
])

# a removable STAGE is not visible outside, so its dtype and the order of its axes are free

def stage_narrow(ind:UOp, st:UOp, c:UOp, x:UOp) -> UOp|None:
  if st.arg is None or not st.arg.removable or not can_lossless_cast(x.dtype, c.dtype): return None
  return x.stage(*st.src[1:], arg=st.arg).index(*ind.src[1:]).cast(c.dtype)

def stage_reads(ctx:dict[UOp, tuple], st:UOp) -> tuple[list[UOp], list[dict[UOp, tuple[int, int, int]]]]:
  # the reduced axes in the value of a STAGE, and for every buffer it reads the dimension, the largest and the smallest stride of the axes.
  # A STAGE without REDUCE is likely to be removed, so this looks through it
  if (ret:=ctx.get(st)) is not None: return ret
  uops = st.src[0].toposort(gate=lambda u: u.op is not Ops.STAGE and not kernel_boundary(u))
  reduced = [r for u in uops if u.op is Ops.REDUCE for r in u.src[1:] if r.op is Ops.RANGE]
  rngs, reads = [r for r in st.src[1:] if r.op is Ops.RANGE] + reduced, []
  for ind in uops:
    if ind.op is not Ops.INDEX: continue
    through:list[dict] = [{}]
    if (src:=ind.src[0]).op is Ops.STAGE and src.arg is not None and src.arg.removable and not (inner:=stage_reads(ctx, src))[0]: through = inner[1]
    terms = [(i, *t.pop_const(Ops.MUL)) for i,s in enumerate(ind.src[1:]) for t in s.get_idx().split_uop(Ops.ADD)]
    for at in through:
      read: dict[UOp, tuple[int, int, int]] = {}
      for i,t,c in terms:
        if at and src.src[1+i] not in at: continue
        dim, most, least = at[src.src[1+i]] if at else (i, 1, 1)
        for r in rngs:
          if r not in t.ranges: continue
          d, x, y = read.get(r, (dim, 0, sys.maxsize))
          if d == dim: read[r] = (d, max(x, abs(int(c))*most), min(y, abs(int(c))*least))
      if read not in reads: reads.append(read)
  return ctx.setdefault(st, (reduced, reads))

def stage_in_read_order(ctx:dict[UOp, tuple], ind:UOp, st:UOp, x:UOp) -> UOp|None:
  # the axes get the order they have in what the STAGE reads
  if st.arg is None or not st.arg.removable: return None
  rngs, reads = [r for r in st.src[1:] if r.op is Ops.RANGE], []
  reduced, positions = stage_reads(ctx, st)
  for pos in positions:
    # a sum of products replaces one axis with another: the output channels of a convolution take the place of the input channels.
    # Those are the reduced axis that does not overlap with others, a window does
    def overlap(r:UOp, q:UOp) -> bool:
      return pos[q][0] == pos[r][0] and pos[q][1] <= pos[r][1]*int(r.vmax) and pos[r][1] <= pos[q][1]*int(q.vmax)
    new, free = [r for r in rngs if r not in pos], [r for r in reduced if r in pos and not any(q in pos and overlap(r, q) for q in rngs)]
    place = {**pos, new[0]: pos[free[0]]} if len(new) == 1 and len(free) == 1 else pos
    reads.append(sorted([r for r in rngs if r in place], key=lambda r: (place[r][0], -place[r][1])))
  if not (orders:=[o for o in reads if len(o) == len(rngs) > 0]): return None
  order = orders[0]
  if any(read != [r for r in order if r in read] for read in reads):
    # the reads do not agree: the axis that most of them read consecutively is innermost
    inner = {o[-1]: sum(pos[o[-1]][2] == 1 for pos in positions if o[-1] in pos) for o in orders}
    if list(inner.values()).count(max(inner.values())) != 1: return None
    order = next(o for o in orders if inner[o[-1]] == max(inner.values()))
  if order == rngs: return None
  it = iter(order)
  perm = [st.src.index(next(it)) if r.op is Ops.RANGE else i for i,r in enumerate(st.src[1:], 1)]
  return x.stage(*[st.src[i] for i in perm], arg=st.arg).index(*[ind.src[i] for i in perm])

pm_stage_storage = PatternMatcher([
  (UPat.var("x").cast(name="c").stage(name="st", allow_any_len=True).index(name="ind", allow_any_len=True), stage_narrow),
  (UPat.var("x").stage(name="st", allow_any_len=True).index(name="ind", allow_any_len=True), stage_in_read_order),
])

pm_simplify_graph = PatternMatcher([
  (UPat.var("x").stage(name="st", allow_any_len=True).index(name="ind", allow_any_len=True), remove_invariant_axes),
  (UPat(Ops.RESHAPE, src=(UPat(GroupOp.Defines, name="x"), UPat(Ops.STACK, src=()))), lambda x: x),
  (UPat(GroupOp.Defines, name="x", src=(UPat(Ops.STACK, src=()),)), lambda x: x.replace(src=(UOp.const(1),)) if kernel_boundary(x) else None),
  (UPat.var("x").index(), lambda x: x.index(UOp.const(0)) if kernel_boundary(x) else x),
  (invalid_pat.stage(allow_any_len=True).index(allow_any_len=True), lambda i: i),
  (UPat.var("x").store(UPat.var("x")), lambda x: UOp(Ops.NOOP).after(*a.src[1:]) if (a:=x.src[0]).op is Ops.AFTER else UOp(Ops.NOOP)),
])

@rewrite_group(new_ctx=False)
def get_kernel_graph(tsink:UOp) -> UOp:
  tsink = graph_rewrite(tsink, pm_insert_stages, ctx=count_uses(tsink), bottom_up=True, name="insert stages")
  tsink = graph_rewrite(tsink, pm_add_ranges+pm_convert_index_to_where, walk=True, name="add ranges")
  tsink = graph_rewrite(tsink, pm_push_ranges, bottom_up=True, name="push ranges")
  tsink = graph_rewrite(tsink, pm_simplify_graph+pm_views+symbolic+pm_reduce_simplify, name="simplify graph")

  tsink = graph_rewrite(tsink, pm_load_collapse, name="collapse loads")
  reads = Counter(u.src[0].src[1:] for u in tsink.toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.STAGE)
  tsink = graph_rewrite(tsink, pm_fuse_lookup, ctx=reads, name="fuse lookups")
  tsink = graph_rewrite(tsink, pm_stage_storage, ctx={}, name="stage storage")
  tsink = graph_rewrite(tsink, pm_count_buffers, ctx={}, walk=True, name="count buffers")
  tsink = graph_rewrite(tsink, pm_stage_to_store+pm_views+pm_push_ranges, ctx=next(UOp.unique_num), bottom_up=True, name="stage to store")
  tsink = graph_rewrite(tsink, pm_split_kernels, bottom_up=True, name="split kernels")

  if VIZ: graph_rewrite(tsink, PatternMatcher([]), name="View Kernel Graph")
  if SPEC: type_verify(tsink, spec_kernel_graph)
  return tsink

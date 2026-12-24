"""Minimal orthogonal ESP32-S3 PIE renderer prototype.

Design principles (x86-style, tinygrad-native):
  1. Scheduler only chooses UPCAST(16/8) on the unit-stride output axis.
  2. Three-stage PatternMatcher: pm_canon -> pm_legalize -> pm_emit.
  3. 19 orthogonal PIEOps; QACC is a single-instance physical register managed by
     tinygrad's LinearScanRegallocContext (no IF_* in QACC_DEF_OPS, no _group_if_blocks).
  4. No Conv/Pool/QRowSplit/LUT concepts in the renderer — dot products and PReLU
     emerge directly from RANGE + QACC + ALU composition.
"""
import itertools
from typing import Iterator
from tinygrad.codegen import line_rewrite
from tinygrad.codegen.late.regalloc import LinearScanRegallocContext, regalloc_rewrite
from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import Target, dedup, partition, prod, unwrap
from dataclasses import replace
from tinygrad.renderer import Compiler, Estimates
from tinygrad.renderer.cstyle import ClangRenderer, TCCRenderer, pm_narrow_uint
from tinygrad.renderer.x86 import LinearContext, rdef, vdef, vreg
from tinygrad.uop import FastEnum, Ops, auto
from tinygrad.uop.ops import AxisType, GroupOp, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.symbolic import sym

LANES, LANE_BITS, LOW_BITS = 16, 20, 12
LANE_MAX = (1 << (LANE_BITS - 1)) - 1
PIECE_MAX = LANE_MAX - (1 << LOW_BITS) + 1
_I_OP = (dtypes.int8, dtypes.int16)
_A, _B, _C = UPat.var("a"), UPat.var("b"), UPat.var("c")

# ***** 1. Orthogonal PIE ISA (19 ops) & physical registers *****

class PIEOps(FastEnum):
  # Memory (4) + scratch (1)
  VLD = auto(); VLD_U = auto(); VLDBC = auto(); VST = auto(); VSCRATCH = auto()  # noqa: E702
  # ALU (11)
  VZERO = auto(); VADDS = auto(); VSUBS = auto(); VMIN = auto(); VMAX = auto()  # noqa: E702
  VCMPLT = auto(); VCMPEQ = auto(); VAND = auto(); VOR = auto(); VXOR = auto(); VNOT = auto()  # noqa: E702
  # QACC lifecycle (7)
  QZERO = auto(); QINIT = auto(); QMAC_V = auto(); QMAC_B = auto(); QREAD = auto(); QSPLIT = auto(); QJOIN = auto()  # noqa: E702
  # ACCX scalar dot-product lifecycle (3, 40-bit exact int32 sum)
  AZERO = auto(); AMAC = auto(); AREAD = auto()  # noqa: E702

Q_DEF_OPS = {PIEOps.VLD, PIEOps.VLD_U, PIEOps.VLDBC, PIEOps.VZERO, PIEOps.VSCRATCH, PIEOps.VADDS, PIEOps.VSUBS,
             PIEOps.VMIN, PIEOps.VMAX, PIEOps.VCMPLT, PIEOps.VCMPEQ, PIEOps.VAND, PIEOps.VOR,
             PIEOps.VXOR, PIEOps.VNOT, PIEOps.QREAD, PIEOps.QJOIN}
QACC_DEF_OPS = {PIEOps.QZERO, PIEOps.QINIT, PIEOps.QMAC_V, PIEOps.QMAC_B, PIEOps.QSPLIT, PIEOps.AZERO, PIEOps.AMAC, PIEOps.AREAD}

Q = tuple(UOp.placeholder((1,), dtypes.uint64, i, AddrSpace.REG) for i in range(8))
QACC = UOp.placeholder((1,), dtypes.uint64, 8, AddrSpace.REG)

from tinygrad.renderer.esp32s3 import _cval, _is_const_rng, _rlen, _strip, index_step as _index_step

def _vec(u:UOp) -> UOp: return u.ins(Ops.VECTORIZE, dtype=u.dtype) if u.op is Ops.INDEX else u
def _at(buf:UOp, idx:UOp) -> UOp: return buf.index(idx.cast(dtypes.int32))
def _s(dt:DType) -> str: return "s16" if dt == dtypes.int16 else "s8"
def _q(u:UOp) -> str: return f"q{(u if u in Q else rdef(u)).arg.slot}"
def _largest(u:UOp) -> int: return max(abs(int(u.vmin)), abs(int(u.vmax)))
def _scratch(n:int, *deps:UOp, dt:DType=dtypes.int8) -> list[UOp]:
  return [UOp(Ops.NOOP).ins(PIEOps.VSCRATCH, UOp.const(j, dtypes.int32), *deps, dtype=dt) for j in range(n)]

# ***** 2. Stage 1: pure algebraic canonicalization (zero ctx) *****

pm_canon = PatternMatcher([
  (UPat(Ops.CAST, dtypes.sints, src=(UPat.var("x", dtypes.sints),)), lambda x: x),
  ((_A ^ -1) ^ -1, lambda a: a),
  (UPat(Ops.WHERE, dtypes.sints, src=(_A < _B, _A, _B)), lambda a,b: (a ^ -1).maximum(b ^ -1) ^ -1),
  (UPat(Ops.WHERE, dtypes.sints, src=(_B < _A, _B, _A)), lambda a,b: (a ^ -1).maximum(b ^ -1) ^ -1),
])

# ***** 3. Lowering context (bounds + physical slot counter) *****

class MinCtx:
  def __init__(self, lane:UOp, dt:DType, axis:Iterator[int], slot:Iterator[int]):
    self.lane, self.dt, self.axis, self.slot = lane, dt, axis, slot
    self.lanes = LANES // dt.itemsize
    self.lo, self.hi = dt.min, dt.max
    self.zero = {lane: lane.const_like(0)}
    self.consts: dict[tuple[int, ...], UOp] = {}

  def fits(self, u:UOp) -> bool: return self.lo <= u.vmin and u.vmax <= self.hi

  def const_vec(self, val:int) -> UOp:
    key = (val,)
    if key not in self.consts:
      buf = UOp.alloc((self.lanes,), self.dt, next(self.slot), AddrSpace.REG)
      li = UOp.range(self.lanes, next(self.axis))
      init = buf.index(li).store(UOp.const(val, self.dt)).end(li)
      self.consts[key] = (buf, init)
    buf, init = self.consts[key]
    return buf.index(UOp.const(0, dtypes.weakint)).ins(PIEOps.VLD, init, dtype=self.dt)

  def packed_bias(self, bias:int) -> UOp|None:
    if bias == 0: return None
    key = ("bias", bias)
    if key not in self.consts:
      v = bias & 0xffffffff
      w = [(v & 0xfffff) | ((v << 20) & 0xffffffff),
           ((v >> 12) & 0xff) | (((v & 0xfffff) << 8) & 0xffffffff) | ((v << 28) & 0xffffffff),
           ((v >> 4) & 0xffff) | ((v << 16) & 0xffffffff),
           ((v >> 16) & 0xf) | (((v & 0xfffff) << 4) & 0xffffffff) | ((v << 24) & 0xffffffff),
           ((v >> 8) & 0xfff) | ((v << 12) & 0xffffffff)]
      words = [w[0], w[1], w[2], w[3], w[0], w[1], w[2], w[3], w[4], w[4], 0, 0]
      buf = UOp.alloc((12,), dtypes.uint32, next(self.slot), AddrSpace.REG)
      init = UOp.group(*[buf.index(UOp.const(i, dtypes.weakint)).store(UOp.const(val, dtypes.uint32)) for i, val in enumerate(words)])
      self.consts[key] = (buf, init)
    buf, init = self.consts[key]
    return buf.after(init).index(UOp.const(0, dtypes.weakint))

  def qwide(self, shift:int) -> UOp:
    key = ("qwide", shift)
    if key not in self.consts:
      mask = sum(((1 << LOW_BITS) - 1) << (LANE_BITS * i) for i in range(8))
      words = [*[mask >> (32 * i) & 0xffffffff for i in range(4)], *[min(1 << (LOW_BITS - min(shift, LOW_BITS)), 64) * 0x01010101] * 4]
      buf = UOp.alloc((8,), dtypes.uint32, next(self.slot), AddrSpace.REG)
      init = UOp.group(*[buf.index(UOp.const(i, dtypes.weakint)).store(UOp.const(w, dtypes.uint32)) for i, w in enumerate(words)])
      self.consts[key] = (buf, init)
    buf, init = self.consts[key]
    return buf.after(init)

# ***** 4. Stage 2 & 3: legalize + orthogonal 1-to-1 emit *****

pm_clamp = PatternMatcher([
  (UPat(Ops.CAST, dtypes.sints, src=(UPat.var("x", dtypes.sints),)), lambda x: x),
  ((_A ^ -1) ^ -1, lambda a: a),
  (UPat(Ops.MAX, dtypes.sints, src=(_A, _B)), lambda ctx,a,b: a if (c:=_cval(b)) is not None and c <= ctx.lo else b if (c:=_cval(a)) is not None and c <= ctx.lo else None),
  (UPat(Ops.MAX, src=(_A ^ -1, _B)) ^ -1, lambda ctx,a,b: a if (c:=_cval(b)) is not None and (~c) >= ctx.hi else None),
  (UPat(Ops.MAX, src=(_B, _A ^ -1)) ^ -1, lambda ctx,a,b: a if (c:=_cval(b)) is not None and (~c) >= ctx.hi else None),
  (UPat(Ops.MAX, src=(_A ^ -1, _B ^ -1)) ^ -1, lambda ctx,a,b: a if (c:=_cval(b)) is not None and c >= ctx.hi else b if (c:=_cval(a)) is not None and c >= ctx.hi else None),
])

def _sel_vec(ctx:MinCtx, u:UOp) -> UOp|None:
  u = _strip(u)
  if u.op is Ops.CALL and u.body.op is Ops.NATIVE and isinstance(u.body.arg.code, PIEOps): return u
  if (c:=_cval(u)) is not None and ctx.fits(u): return UOp(Ops.NOOP).ins(PIEOps.VZERO, dtype=ctx.dt) if c == 0 else ctx.const_vec(c)
  if u.op is Ops.INDEX and u.src[1].get_valid() is UOp.const(True) and _index_step(u.src[1].get_idx(), ctx.lane) == 1:
    return _at(u.src[0], u.src[1].get_idx().substitute(ctx.zero)).ins(PIEOps.VLD, dtype=ctx.dt)
  v = graph_rewrite(u, pm_emit, ctx=ctx, bottom_up=True, name="emit_sub")
  return v if v.op is Ops.CALL and v.body.op is Ops.NATIVE and isinstance(v.body.arg.code, PIEOps) else None

def _emit_dot_reduce(ctx:MinCtx, u:UOp) -> UOp|None:
  """Canonical UPCAST(16) dot product: REDUCE(ADD, MUL(w, a), *ks) >> shift (+ bias).
  Assumes output-channel axis is UPCAST(16), so weight is unit-stride along lane and
  activation is scalar-broadcast across lane."""
  if ctx.dt != dtypes.int8: return None
  if (dkey:=("dot", u)) in ctx.consts: return ctx.consts[dkey]
  acc, shift = (u.src[0], _cval(u.src[1])) if u.op is Ops.SHR else (u, 0)
  if shift is None or not 0 <= shift < LANE_BITS: return None
  sums, rest = partition(graph_rewrite(acc, sym, name="sum").split_uop(Ops.ADD), lambda x: x.op is Ops.REDUCE)
  if len(sums) != 1 or sums[0].arg[0] is not Ops.ADD: return None
  r = sums[0]
  mul, ks = _strip(r.src[0]), list(r.src[1:])
  if mul.op is not Ops.MUL or not all(map(_is_const_rng, ks)) or not all(map(ctx.fits, mul.src)): return None
  f0, f1 = (_strip(s) for s in mul.src)
  # One side is unit-stride vector load along lane; the other is broadcast scalar or also unit-stride (DWConv)
  def _unwrap_a(u:UOp) -> tuple[UOp|None, UOp|None]:
    if u.op is Ops.WHERE and _cval(u.src[2]) == 0 and u.src[1].op is Ops.INDEX: return u.src[0], u.src[1]
    if u.op is Ops.INDEX: return (v if (v:=u.src[1].get_valid()) is not UOp.const(True) else None), u
    return None, None
  a_cond, a_vec = None, False
  if f0.op is Ops.INDEX and f0.src[1].get_valid() is UOp.const(True) and _index_step(f0.src[1].get_idx(), ctx.lane) == 1:
    w, (a_cond, a) = f0, _unwrap_a(f1)
  elif f1.op is Ops.INDEX and f1.src[1].get_valid() is UOp.const(True) and _index_step(f1.src[1].get_idx(), ctx.lane) == 1:
    w, (a_cond, a) = f1, _unwrap_a(f0)
  else: return None
  if a is None: return None
  if ctx.lane in a.ranges:
    if _index_step(a.src[1].get_idx(), ctx.lane) != 1 or (a_cond is not None and ctx.lane in a_cond.ranges): return None
    a_vec = True
  a_op, mac_op = (PIEOps.VLD, PIEOps.QMAC_V) if a_vec else (PIEOps.VLDBC, PIEOps.QMAC_B)
  # Emit straight loop: QZERO/QINIT -> for k: QMAC_B(VLD(w), VLDBC(a)) -> QREAD(shift)
  loads, consts = partition([t.src[0] if t.op is Ops.CAST and t.dtype == dtypes.int64 else t for t in rest], lambda t: _cval(t) is None)
  b_load = None
  if loads:
    if len(loads) != 1 or loads[0].op is not Ops.INDEX or loads[0].dtype != dtypes.int32 or _index_step(loads[0].src[1].get_idx(), ctx.lane) != 1:
      return None
    b_load = loads[0]
  bias = sum(unwrap(_cval(c)) for c in consts)
  qdep = UOp.group(w.src[1].get_idx().substitute(ctx.zero).substitute({k: k.const_like(0) for k in ks}),
                   a.src[1].get_idx().substitute(ctx.zero if a_vec else {}).substitute({k: k.const_like(0) for k in ks}))
  if b_load is not None:
    b_buf = UOp.alloc((12,), dtypes.uint32, next(ctx.slot), AddrSpace.REG)
    b_ptr = _at(b_load.src[0], b_load.src[1].get_idx().substitute(ctx.zero))
    qacc = b_buf.index(UOp.const(0, dtypes.weakint)).ins(PIEOps.QINIT, b_ptr, UOp.const(bias, dtypes.int32), qdep, dtype=dtypes.void)
  else:
    qacc = qdep.ins(PIEOps.QZERO, dtype=dtypes.void) if bias == 0 else ctx.packed_bias(bias).ins(PIEOps.QINIT, qdep, dtype=dtypes.void)
  total, one, add = prod(_rlen(k) for k in ks), max(1, _largest(f0) * _largest(f1)), abs(bias)
  if ctx.dt == dtypes.int8 and total * one + add > LANE_MAX:
    if not 4 <= shift <= 18: return None
    chunk_len = (LANE_MAX - max(add, LANE_MAX - PIECE_MAX)) // one
    if chunk_len <= 0: return None
    ks_sorted = sorted(ks, key=_rlen)
    outer_ks, k_in = ks_sorted[:-1], ks_sorted[-1]
    n_in = _rlen(k_in)
    sub_outer = dict(zip(outer_ks, (UOp.range(_rlen(k), next(ctx.axis)) for k in outer_ks)))
    if n_in <= chunk_len and outer_ks:
      n_chunks, step, ko, kr = 1, n_in, None, UOp.range(n_in, next(ctx.axis))
      k_expr = kr
    else:
      n_chunks, step = (n_in + chunk_len - 1) // chunk_len, chunk_len
      ko, kr = UOp.range(n_chunks, next(ctx.axis)), UOp.range(step, next(ctx.axis))
      k_expr = ko * step + kr
    saved_cuts = (prod(_rlen(k) for k in outer_ks) if outer_ks else 1) * n_chunks - 1
    if saved_cuts <= 0 or saved_cuts > 62: return None
    sub = sub_outer | {k_in: k_expr}
    sub_w = sub_outer | {k_in: k_expr.minimum(n_in - 1) if n_in % step != 0 else k_expr}
    cut = UOp.const(0, dtypes.int32)
    for k in outer_ks: cut = cut * _rlen(k) + sub_outer[k].cast(dtypes.int32)
    if ko is not None: cut = cut * n_chunks + ko.cast(dtypes.int32)
    cond = a_cond.substitute(sub) if a_cond is not None else None
    if n_in % step != 0:
      inb = k_expr < n_in
      cond = inb if cond is None else (cond & inb)
    pieces = UOp.alloc((saved_cuts * LANES,), dtypes.int8, next(ctx.slot), AddrSpace.REG)
    wide = ctx.qwide(shift)
    vw = _at(w.src[0], w.src[1].get_idx().substitute(ctx.zero).substitute(sub_w)).ins(PIEOps.VLD, dtype=ctx.dt)
    ai = a.src[1].get_idx().substitute(ctx.zero if a_vec else {}).substitute(sub)
    va = _at(a.src[0], ai).ins(a_op, dtype=ctx.dt) if cond is None else _at(a.src[0], ai).ins(a_op, cond, dtype=ctx.dt)
    mac = qacc.ins(mac_op, vw, va, dtype=dtypes.void).end(kr)
    s0, s1, s2 = _scratch(3, mac, dt=dtypes.int8)
    mac = mac.ins(PIEOps.QSPLIT, pieces.index((cut * LANES).cast(dtypes.int32)), wide.index(UOp.const(0, dtypes.weakint)),
                  cut, UOp.const(saved_cuts, dtypes.int32), s0, s1, s2, dtype=dtypes.void)
    if ko is not None: mac = mac.end(ko)
    for okr in sub_outer.values(): mac = mac.end(okr)
    w0, w1 = _scratch(2, mac, dt=dtypes.int8)
    ret = mac.ins(PIEOps.QJOIN, pieces.index(UOp.const(0, dtypes.weakint)), wide.index(UOp.const(4, dtypes.weakint)),
                  UOp.const(shift, dtypes.int32), UOp.const(saved_cuts, dtypes.int32), w0, w1, dtype=ctx.dt)
    ctx.consts[dkey] = ret
    return ret
  sub = dict(zip(ks, (UOp.range(_rlen(k), next(ctx.axis)) for k in ks)))
  w_idx = w.src[1].get_idx().substitute(ctx.zero).substitute(sub)
  a_idx = a.src[1].get_idx().substitute(ctx.zero if a_vec else {}).substitute(sub)
  vw = _at(w.src[0], w_idx).ins(PIEOps.VLD, dtype=ctx.dt)
  va = _at(a.src[0], a_idx).ins(a_op, dtype=ctx.dt) if a_cond is None else _at(a.src[0], a_idx).ins(a_op, a_cond.substitute(sub), dtype=ctx.dt)
  mac = qacc.ins(mac_op, vw, va, dtype=dtypes.void)
  for kr in sub.values(): mac = mac.end(kr)
  ret = mac.ins(PIEOps.QREAD, UOp.const(shift, dtypes.int32), dtype=ctx.dt)
  ctx.consts[dkey] = ret
  return ret

def _emit_prelu(ctx:MinCtx, x:UOp, neg:UOp, pos:UOp) -> UOp|None:
  """x < 0 ? (x*a + half) >> shift : x, purely composed from orthogonal PIEOps."""
  if ctx.dt != dtypes.int8: return None
  x, neg, pos = _strip(x), _strip(neg), _strip(pos)
  if pos is not x or not ctx.fits(x) or neg.op is not Ops.SHR: return None
  if (shift:=_cval(neg.src[1])) is None or not 0 < shift < LANE_BITS: return None
  half = (1 << shift) >> 1
  consts, terms = partition(neg.src[0].split_uop(Ops.ADD), lambda t: _cval(t) is not None)
  if sum(unwrap(_cval(c)) for c in consts) != half or len(terms) != 1 or terms[0].op is not Ops.MUL: return None
  f0, f1 = (_strip(s) for s in terms[0].src)
  if x not in (f0, f1): return None
  a = f1 if f0 is x else f0
  if not ctx.fits(a): return None
  vx, va = _sel_vec(ctx, x), _sel_vec(ctx, a)
  if vx is None or va is None: return None
  vz = UOp(Ops.NOOP).ins(PIEOps.VZERO, dtype=ctx.dt)
  vm = vx.ins(PIEOps.VCMPLT, vz, dtype=ctx.dt)
  vn = vx.ins(PIEOps.VMIN, vz, dtype=ctx.dt)
  vp = vx.ins(PIEOps.VMAX, vz, dtype=ctx.dt)
  vh = ctx.const_vec(-half)
  acc = vx.ins(PIEOps.QZERO, dtype=dtypes.void).ins(PIEOps.QMAC_V, vn, va, dtype=dtypes.void).ins(PIEOps.QMAC_V, vm, vh, dtype=dtypes.void)
  return vp.ins(PIEOps.VOR, acc.ins(PIEOps.QREAD, UOp.const(shift, dtypes.int32), dtype=ctx.dt), dtype=ctx.dt)

def _emit_max_reduce(ctx:MinCtx, r:UOp) -> UOp|None:
  """REDUCE(MAX, INDEX(x), *ks) -> acc_buf loop using VLD/VMAX/VST (zero new PIEOps)."""
  if r.arg[0] is not Ops.MAX or ctx.lane not in r.ranges: return None
  x, ks, cond = _strip(r.src[0]), list(r.src[1:]), None
  if x.op is Ops.WHERE and _cval(x.src[2]) == ctx.lo:
    cond, x = x.src[0], _strip(x.src[1])
    if x.op is Ops.WHERE and _cval(x.src[2]) == 0 and x.src[1].op is Ops.INDEX:
      cond, x = (cond if cond is x.src[0] else cond & x.src[0]), x.src[1]
  if x.op is not Ops.INDEX or not all(map(_is_const_rng, ks)): return None
  if _index_step(x.src[1].get_idx(), ctx.lane) != 1: return None
  if (valid:=x.src[1].get_valid()) is not UOp.const(True): cond = valid if cond is None else (cond if cond is valid else cond & valid)
  if cond is not None and ctx.lane in cond.ranges: return None
  sub = dict(zip(ks, (UOp.range(_rlen(k), next(ctx.axis)) for k in ks)))
  acc_buf = UOp.alloc((ctx.lanes,), ctx.dt, next(ctx.slot), AddrSpace.REG)
  acc_ptr = acc_buf.index(UOp.const(0, dtypes.weakint))
  xdep = x.src[1].get_idx().substitute(ctx.zero).substitute({k: k.const_like(0) for k in ks})
  vlo = ctx.const_vec(ctx.lo)
  init = acc_ptr.ins(PIEOps.VST, vlo, xdep, dtype=dtypes.void)
  xi = x.src[1].get_idx().substitute(ctx.zero).substitute(sub)
  vx = _at(x.src[0], xi).ins(PIEOps.VLD, dtype=ctx.dt) if cond is None else _at(x.src[0], xi).ins(PIEOps.VLD, cond.substitute(sub), vlo, dtype=ctx.dt)
  va = acc_buf.after(init, *sub.values()).index(UOp.const(0, dtypes.weakint)).ins(PIEOps.VLD, dtype=ctx.dt)
  st = acc_ptr.ins(PIEOps.VST, va.ins(PIEOps.VMAX, vx, dtype=ctx.dt), dtype=dtypes.void)
  for kr in sub.values(): st = st.end(kr)
  return acc_buf.after(st).index(UOp.const(0, dtypes.weakint)).ins(PIEOps.VLD, dtype=ctx.dt)

def _bin(ctx:MinCtx, op:PIEOps, a:UOp, b:UOp) -> UOp|None:
  if ctx.lane not in a.ranges|b.ranges: return None
  va, vb = _sel_vec(ctx, a), _sel_vec(ctx, b)
  return va.ins(op, vb, dtype=ctx.dt) if va is not None and vb is not None else None

_W_OP = (*_I_OP, dtypes.int32, dtypes.int64)

pm_emit = PatternMatcher([
  (UPat(Ops.WHERE, _W_OP, src=(UPat(Ops.CMPLT, src=(_A, _B), name="c"), UPat.var("t"), UPat.var("f"))),
   lambda ctx,c,a,b,t,f: _emit_prelu(ctx, a, t, f) if _cval(b) == 0 and (ctx.lane in c.ranges or _strip(a).op is Ops.CALL) else None),
  (UPat(Ops.REDUCE, _W_OP, name="r"), _emit_max_reduce),
  (UPat((Ops.SHR, Ops.ADD), _W_OP, name="u"),
   lambda ctx,u: _emit_dot_reduce(ctx, u) if ctx.lane in u.ranges else None),
  (UPat(Ops.ADD, _W_OP, src=(_A, UPat(Ops.MUL, src=(_B, _C)))),
   lambda ctx,a,b,c: _bin(ctx, PIEOps.VSUBS, a, b) if _cval(c) == -1 else None),
  (UPat(Ops.ADD, _W_OP, src=(UPat(Ops.MUL, src=(_B, _C)), _A)),
   lambda ctx,a,b,c: _bin(ctx, PIEOps.VSUBS, a, b) if _cval(c) == -1 else None),
  (UPat(Ops.ADD, _W_OP, src=(_A, _B)), lambda ctx,a,b: _bin(ctx, PIEOps.VADDS, a, b)),
  (UPat(Ops.MAX, _W_OP, src=(_A, _B)), lambda ctx,a,b: _bin(ctx, PIEOps.VMAX, a, b)),
  (UPat(Ops.MAX, _W_OP, src=(_A ^ -1, _B ^ -1)) ^ -1, lambda ctx,a,b: _bin(ctx, PIEOps.VMIN, a, b)),
  (UPat(Ops.AND, _W_OP, src=(_A, _B)), lambda ctx,a,b: _bin(ctx, PIEOps.VAND, a, b)),
  (UPat(Ops.OR, _W_OP, src=(_A, _B)), lambda ctx,a,b: _bin(ctx, PIEOps.VOR, a, b)),
  (UPat(Ops.XOR, _W_OP, src=(_A, _B)), lambda ctx,a,b: _bin(ctx, PIEOps.VXOR, a, b)),
])

# ***** 5. Register allocation via tinygrad's LinearScanRegallocContext *****

class MinLinearContext(LinearContext):
  def __init__(self, ren, uops:list[UOp]):
    super().__init__(ren, uops)
    slot = max((u.arg.slot for u in uops if u.op in {Ops.BUFFER, Ops.PARAM}), default=-1) + 1
    self.spill_buf = UOp._buffer(0, dtypes.int8, slot, AddrSpace.REG)
  def assign_spill_slot(self, r:UOp) -> int:
    off = self.stack_size
    self.stack_size += LANES
    return off
  def insert_linearized(self, uops:list[UOp]) -> list[UOp]:
    if self.stack_size == 0: return uops
    buf = UOp._buffer(self.stack_size, dtypes.int8, self.spill_buf.arg.slot, AddrSpace.REG)
    return [buf] + [u.substitute({self.spill_buf: buf}) for u in uops]

def _alloc_vreg(ctx:MinLinearContext, x:UOp) -> tuple[UOp, list[UOp]]|None:
  if not (x.body.op is Ops.NATIVE and isinstance(code:=x.body.arg.code, PIEOps)): return None
  if code in Q_DEF_OPS: r = (vreg(next(ctx.vregs), x.dtype, Q),)
  elif code in QACC_DEF_OPS: r = (QACC,)
  else: return None
  nx = x.src[1].ins(code, *x.src[2:], dtype=x.dtype, regs=r)
  return nx, [nx]

pm_pre_regalloc = PatternMatcher([(UPat(Ops.CALL, name="x"), _alloc_vreg)])
pm_regalloc = PatternMatcher([(UPat({Ops.CALL, Ops.RANGE, Ops.END}, name="x"), regalloc_rewrite)])

# ***** 6. Xtensa LX7 PIE ASM table (19 orthogonal ops) *****

def _asm(ins:str, ops:str="") -> str: return f'__asm__ volatile("{ins}" : : {ops} : "memory");'

def _qsplit_asm(u:UOp, a:dict[int, str]) -> str:
  w0, w1, w2 = _q(u.src[6]), _q(u.src[7]), _q(u.src[8])
  cuts = unwrap(_cval(u.src[5]))
  lines = [
    "ee.st.qacc_l.l.128.ip %0, 16", "ee.st.qacc_h.l.128.ip %0, -16", "rur.qacc_l_4 %1", "rur.qacc_h_4 %2",
    f"ee.srcmb.s8.qacc {w0}, %5, 0", f"ee.vst.128.ip {w0}, %3, 0", "and %1, %1, %6", "and %2, %2, %6",
    f"ee.vld.128.ip {w2}, %4, 0", f"ee.vld.128.ip {w0}, %0, 16", f"ee.vld.128.ip {w1}, %0, -16",
    f"ee.andq {w0}, {w0}, {w2}", f"ee.andq {w1}, {w1}, {w2}", f"ee.vst.128.ip {w0}, %0, 16", f"ee.vst.128.ip {w1}, %0, -16",
    "ee.ld.qacc_l.l.128.ip %0, 16", "ee.ld.qacc_h.l.128.ip %0, 0", "wur.qacc_l_4 %1", "wur.qacc_h_4 %2"]
  return (f'if ({a[3]} < {cuts}) {{{{ unsigned _v[8] __attribute__((aligned(16))), *_p = _v; int _a, _b; __asm__ volatile("{"\\n".join(lines)}" '
          f': "+r"(_p), "=&r"(_a), "=&r"(_b) : "r"({a[1]}), "r"({a[2]}), "r"({LOW_BITS}), "r"(0xfff00f) : "memory"); }}}}')

def _qjoin_asm(u:UOp, a:dict[int, str]) -> str:
  qd, w0, w1 = _q(u), _q(u.src[6]), _q(u.src[7])
  shift, cuts = unwrap(_cval(u.src[4])), unwrap(_cval(u.src[5]))
  low = min(shift, LOW_BITS)
  reps = 1 << max(0, LOW_BITS - low - 6)
  lines = [f"ee.srcmb.s8.qacc {w0}, %1, 0", f"ee.vld.128.ip {w1}, %2, 0", f"ee.vld.128.ip {w0}, %0, 16"]
  if reps == 1:
    lines += [*(["loopgtz %3, 1f", f"ee.vmulas.s8.qacc.ld.ip {w0}, %0, 16, {w0}, {w1}", "1:"] if cuts > 1 else []),
              f"ee.vmulas.s8.qacc {w0}, {w1}"]
  else:
    body = [f"ee.vmulas.s8.qacc {w0}, {w1}"] * reps
    if cuts > 1: lines += ["loopgtz %3, 1f", *body, f"ee.vld.128.ip {w0}, %0, 16", "1:"]
    lines += body
  lines.append(f"ee.srcmb.s8.qacc {qd}, %4, 0")
  return (f'{{{{ const void *_h = {a[1]}; __asm__ volatile("{"\\n".join(lines)}" : "+r"(_h) '
          f': "r"({low}), "r"({a[2]}), "r"({cuts - 1}), "r"({shift - low}) : "memory"); }}}}')

def _qinit_asm(u:UOp, a:dict[int, str]) -> str:
  ld = _asm("ee.ld.qacc_l.l.128.ip %0, 16\\nee.ld.qacc_h.l.128.ip %0, 16\\n"
            "ee.ld.qacc_l.h.32.ip %0, 4\\nee.ld.qacc_h.h.32.ip %0, -36", f'"a"({a[0]})')
  if 2 not in a: return ld
  return (f'{{{{ unsigned *_o = {a[0]}; const int *_a = {a[1]}; int _d = {a[2]}; '
          'for (int _h = 0; _h < 2; _h++, _a += 8) {{ '
          'unsigned _v0 = _a[0]+_d, _v1 = _a[1]+_d, _v2 = _a[2]+_d, _v3 = _a[3]+_d, '
          '_v4 = _a[4]+_d, _v5 = _a[5]+_d, _v6 = _a[6]+_d, _v7 = _a[7]+_d; '
          '_o[4*_h] = (_v0 & 0xfffffu) | _v1 << 20; '
          '_o[4*_h+1] = (_v1 >> 12 & 0xffu) | (_v2 & 0xfffffu) << 8 | _v3 << 28; '
          '_o[4*_h+2] = (_v3 >> 4 & 0xffffu) | _v4 << 16; '
          '_o[4*_h+3] = (_v4 >> 16 & 0xfu) | (_v5 & 0xfffffu) << 4 | _v6 << 24; '
          '_o[8+_h] = (_v6 >> 8 & 0xfffu) | _v7 << 12; }} '
          f'{ld} }}}}')

def _vld_asm(u:UOp, a:dict[int, str]) -> str:
  ld = _asm(f"ee.vld.128.ip {_q(u)}, %0, 0", f'"r"({a[0]})')
  if 1 not in a: return ld
  else_ins = _asm(f"ee.orq {_q(u)}, {_q(u.src[3])}, {_q(u.src[3])}") if len(u.src) > 3 else _asm(f"ee.zero.q {_q(u)}")
  return f'if ({a[1]}) {{{{ {ld} }}}} else {{{{ {else_ins} }}}}'

ASM = {
  PIEOps.VLD:    _vld_asm,
  PIEOps.VLD_U:  lambda u, a: _asm(f"ee.vld.128.ip {_q(u)}, %0, 0", f'"r"({a[0]})'),
  PIEOps.VLDBC:  lambda u, a: _asm(f"ee.vldbc.{8*u.dtype.itemsize}.ip {_q(u)}, %0, 0", f'"r"({a[0]})') if 1 not in a else f'if ({a[1]}) {{{{ {_asm(f"ee.vldbc.{8*u.dtype.itemsize}.ip {_q(u)}, %0, 0", f"\"r\"({a[0]})")} }}}} else {{{{ {_asm(f"ee.zero.q {_q(u)}")} }}}}',
  PIEOps.VST:    lambda u, a: _asm(f"ee.vst.128.ip {_q(u.src[2])}, %0, 0", f'"r"({a[0]})'),
  PIEOps.VZERO:  lambda u, a: _asm(f"ee.zero.q {_q(u)}"),
  PIEOps.VADDS:  lambda u, a: _asm(f"ee.vadds.{_s(u.dtype)} {_q(u)}, {_q(u.src[1])}, {_q(u.src[2])}"),
  PIEOps.VSUBS:  lambda u, a: _asm(f"ee.vsubs.{_s(u.dtype)} {_q(u)}, {_q(u.src[1])}, {_q(u.src[2])}"),
  PIEOps.VMIN:   lambda u, a: _asm(f"ee.vmin.{_s(u.dtype)} {_q(u)}, {_q(u.src[1])}, {_q(u.src[2])}"),
  PIEOps.VMAX:   lambda u, a: _asm(f"ee.vmax.{_s(u.dtype)} {_q(u)}, {_q(u.src[1])}, {_q(u.src[2])}"),
  PIEOps.VCMPLT: lambda u, a: _asm(f"ee.vcmp.lt.{_s(u.dtype)} {_q(u)}, {_q(u.src[1])}, {_q(u.src[2])}"),
  PIEOps.VCMPEQ: lambda u, a: _asm(f"ee.vcmp.eq.{_s(u.dtype)} {_q(u)}, {_q(u.src[1])}, {_q(u.src[2])}"),
  PIEOps.VAND:   lambda u, a: _asm(f"ee.andq {_q(u)}, {_q(u.src[1])}, {_q(u.src[2])}"),
  PIEOps.VOR:    lambda u, a: _asm(f"ee.orq {_q(u)}, {_q(u.src[1])}, {_q(u.src[2])}"),
  PIEOps.VXOR:   lambda u, a: _asm(f"ee.xorq {_q(u)}, {_q(u.src[1])}, {_q(u.src[2])}"),
  PIEOps.VNOT:   lambda u, a: _asm(f"ee.notq {_q(u)}, {_q(u.src[1])}"),
  PIEOps.QZERO:  lambda u, a: _asm("ee.zero.qacc"),
  PIEOps.QINIT:  _qinit_asm,
  PIEOps.QMAC_V: lambda u, a: _asm(f"ee.vmulas.{_s(u.src[2].dtype)}.qacc {_q(u.src[2])}, {_q(u.src[3])}"),
  PIEOps.QMAC_B: lambda u, a: _asm(f"ee.vmulas.{_s(u.src[2].dtype)}.qacc {_q(u.src[2])}, {_q(u.src[3])}"),
  PIEOps.QREAD:  lambda u, a: _asm(f"ee.srcmb.{_s(u.dtype)}.qacc {_q(u)}, %0, 0", f'"r"({a[1]})'),
  PIEOps.QSPLIT: _qsplit_asm,
  PIEOps.QJOIN:  _qjoin_asm,
  PIEOps.AZERO:  lambda u, a: _asm("ee.zero.accx"),
  PIEOps.AMAC:   lambda u, a: _asm(f"ee.vmulas.{_s(u.src[2].dtype)}.accx {_q(u.src[2])}, {_q(u.src[3])}"),
  PIEOps.AREAD:  lambda u, a: f'{{{{ int _v; __asm__ volatile("rur.accx_0 %0" : "=r"(_v) : : "memory"); *{a[1]} = _v; }}}}',
}

def _emit_pie(ctx:set[UOp], x:UOp) -> tuple[UOp, list[UOp]]|None:
  if not (x.body.op is Ops.NATIVE and isinstance(code:=x.body.arg.code, PIEOps)): return None
  if code is PIEOps.VSCRATCH: return UOp(Ops.NOOP), []
  scalar_args = [(i, s) for i, s in enumerate(x.src[1:])
                 if s.dtype != dtypes.void and s.op not in {Ops.NOOP, Ops.END} and s not in Q and vdef(s) is None]
  extra = [u for _, s in scalar_args if s not in ctx for u in ([s.src[1], s] if s.op is Ops.INDEX else [s]) if u not in ctx]
  ctx.update(extra)
  placeholders = {i: f"{{{k}}}" for k, (i, _) in enumerate(scalar_args)}
  stmt = UOp.native((ASM[code](x, placeholders),), dtype=dtypes.void, fmt=True).call(*(s for _, s in scalar_args))
  return (r if (r:=vdef(x)) in Q else stmt), extra + [stmt]

pm_post_regalloc = PatternMatcher([(UPat(Ops.CALL, name="x"), _emit_pie)])

# ***** 7. Thin Scheduler + Renderer *****

def _optimize_min(k):
  k = k.copy()
  st = next((u for u in k.ast.toposort() if u.op is Ops.STORE), None)
  if st is not None and st.src[0].dtype in _I_OP:
    lanes = LANES // st.src[0].dtype.itemsize
    out_idx = st.src[0].src[1].get_idx()
    for r in k.rngs:
      if r.op is Ops.RANGE and r.src[0].op is Ops.CONST and _rlen(r) % lanes == 0 and _index_step(out_idx, r) == 1:
        k.apply_opt(Opt(OptOps.SPLIT, k.rngs.index(r), (lanes, AxisType.UPCAST)))
        return k
  return hand_coded_optimizations(k)


def _emit_accx_dot(ctx:dict, end:UOp, o:UOp, x_raw:UOp, lane:UOp) -> UOp|None:
  """Fallback scalar 40-bit ACCX dot product when both MUL sides are unit-stride along a
  reduction axis k_in divisible by LANES (e.g. OHWI Conv2d, transposed Matmul)."""
  reduces = [u for u in x_raw.toposort() if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD]
  if len(reduces) != 1: return None
  r = reduces[0]
  mul, ks = _strip(r.src[0]), list(r.src[1:])
  if mul.op is not Ops.MUL or not all(map(_is_const_rng, ks)): return None
  f0, f1 = (_strip(s) for s in mul.src)
  if f0.op is not Ops.INDEX or f1.op is not Ops.INDEX or f0.dtype != f1.dtype or f0.dtype != dtypes.int8: return None
  k_in = next((k for k in ks if _rlen(k) % LANES == 0 and _index_step(f0.src[1].get_idx(), k) == 1 and _index_step(f1.src[1].get_idx(), k) == 1), None)
  if k_in is None: return None
  dt = f0.dtype
  v0, v1 = (f.src[1].get_valid() for f in (f0, f1))
  c0, c1 = (v if v is not UOp.const(True) else None for v in (v0, v1))
  if (c0 is not None and k_in in c0.ranges) or (c1 is not None and k_in in c1.ranges): return None
  loop_lane = UOp.range(LANES, next(ctx["axis"]))
  outer_ks = [k for k in ks if k is not k_in]
  sub_k = {k_in: (kv:=UOp.range(_rlen(k_in) // LANES, next(ctx["axis"]))) * LANES}
  sub = {lane: loop_lane, **{k: UOp.range(_rlen(k), next(ctx["axis"])) for k in outer_ks}} | sub_k
  acc_buf = UOp.alloc((1,), dtypes.int32, next(ctx["slot"]), AddrSpace.REG)
  qdep = UOp.group(loop_lane, f0.src[1].get_idx().substitute(sub | {k: k.const_like(0) for k in outer_ks} | {k_in: UOp.const(0, dtypes.int32)}))
  mac = qdep.ins(PIEOps.AZERO, dtype=dtypes.void)
  a_idx, b_idx = f0.src[1].get_idx().substitute(sub), f1.src[1].get_idx().substitute(sub)
  va = _at(f0.src[0], a_idx).ins(PIEOps.VLD, dtype=dt) if c0 is None else _at(f0.src[0], a_idx).ins(PIEOps.VLD, c0.substitute(sub), dtype=dt)
  vb = _at(f1.src[0], b_idx).ins(PIEOps.VLD, dtype=dt) if c1 is None else _at(f1.src[0], b_idx).ins(PIEOps.VLD, c1.substitute(sub), dtype=dt)
  mac = mac.ins(PIEOps.AMAC, va, vb, dtype=dtypes.void)
  for kr in (kv, *(sub[k] for k in outer_ks)): mac = mac.end(kr)
  aread = mac.ins(PIEOps.AREAD, acc_buf.index(UOp.const(0, dtypes.weakint)), dtype=dtypes.void)
  nx = x_raw.substitute({r: acc_buf.after(aread).index(UOp.const(0, dtypes.weakint)), lane: loop_lane})
  no = o.substitute({lane: loop_lane})
  rem = [loop_lane, *(rr for rr in end.src[1:] if rr is not lane)]
  return no.store(nx).end(*rem)

def _lower_store(ctx:dict, end:UOp, o:UOp, x:UOp) -> UOp|None:
  lanes = LANES // o.dtype.itemsize
  ups = [r for r in end.src[1:] if r.op is Ops.RANGE and r.arg[0] == AxisType.UPCAST and r.src[0].op is Ops.CONST and _rlen(r) == lanes]
  if len(ups) != 1: return None
  lane = ups[0]
  idx = graph_rewrite(o.src[1].get_idx(), sym, name="idx")
  if _index_step(idx, lane) != 1: return None
  mctx = MinCtx(lane, o.dtype, ctx["axis"], ctx["slot"])
  x_c = graph_rewrite(graph_rewrite(graph_rewrite(x, pm_canon, name="canon"), sym, name="fold_canon"), pm_clamp, ctx=mctx, name="clamp")
  if (vx:=pm_emit.rewrite(x_c, mctx)) is None: vx = graph_rewrite(x_c, pm_emit, ctx=mctx, bottom_up=True, name="emit")
  if not (vx.op is Ops.CALL and vx.body.op is Ops.NATIVE and isinstance(vx.body.arg.code, PIEOps)):
    return _emit_accx_dot(ctx, end, o, x, lane) if o.dtype == dtypes.int8 else None
  out_ptr = _at(o.src[0], idx.substitute(mctx.zero))
  st = out_ptr.ins(PIEOps.VST, vx, dtype=dtypes.void)
  rem = [r for r in end.src[1:] if r is not lane]
  return st.end(*rem) if rem else st

_STORE = UPat(Ops.END, src=(UPat(Ops.STORE, src=(UPat(Ops.INDEX, _I_OP, name="o"), UPat.var("x"))),),
              allow_any_len=True, name="end")
pm_store = PatternMatcher([(_STORE, _lower_store)])

def _lower_min(sink:UOp) -> UOp|None:
  if sink.arg.estimates is not None: return None
  uops = sink.toposort()
  next_axis = max((u.arg[1] for u in uops if u.op is Ops.RANGE), default=-1) + 1
  next_slot = max((u.arg.slot for u in uops if u.op in {Ops.BUFFER, Ops.PARAM}), default=-1) + 1
  ctx = {"axis": itertools.count(next_axis), "slot": itertools.count(next_slot)}
  ret = graph_rewrite(sink, pm_store, ctx=ctx, bottom_up=True, name="min_store")
  return ret.replace(arg=replace(sink.arg, estimates=Estimates(0, 0, 0))) if ret is not sink else None

class ESP32S3MinRenderer(ClangRenderer):
  has_shared, packed_args, supports_float4 = False, False, False
  string_rewrite = PatternMatcher([
    (UPat(Ops.CALL, src=(UPat(Ops.NATIVE, name="f"),), allow_any_len=True, name="x"),
     lambda ctx,x,f: f.arg.code[0].format(*[ctx[y] for y in x.src[1:]]) if isinstance(f.arg.code, tuple) else None),
  ]) + TCCRenderer.string_rewrite
  pre_expand_matcher = PatternMatcher([(UPat(Ops.SINK, name="sink"), _lower_min)])
  extra_matcher = pm_narrow_uint
  def render_buffer(self, x:UOp):
    return super().render_buffer(x)[:-1] + " __attribute__((aligned(16)));"
  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None) -> str:
    return super().render_kernel(function_name, kernel, bufs, [u for u in uops if not (u.op is Ops.NATIVE and isinstance(u.arg.code, tuple))], prefix)

  def __init__(self, target:Target=Target("NULL", "ESP32S3", "xtensa-lx7-pie,1c")):
    from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler
    self.target = target
    self.global_max = (1, 0, 0)
    self.compiler = Compiler() if target.device == "NULL" else ESP32S3Compiler(mock=target.interface == "MOCK")

  def _render_entry(self, function_name:str, bufs:list[tuple[str, tuple[UOp, bool]]]) -> str:
    if self.target.device == "NULL": return ""
    a = [f"*(const {self.render_dtype(u.dtype)}*)&a[{i}]" if u.addrspace is AddrSpace.ALU else f"(void*)a[{i}]" for i, (_, (u, _)) in enumerate(bufs)]
    return ('__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int gidx0) { '
            f'{function_name}({", ".join(a)}); }}')

  def optimize(self, k): return _optimize_min(k)
  def is_two_address(self, x:UOp) -> bool: return False
  def spill(self, spill_slot:int, x:UOp) -> UOp:
    return self._lin_ctx.spill_buf.index(UOp.cconst(spill_slot, dtypes.int32)).ins(PIEOps.VST, x, dtype=dtypes.void)
  def fill(self, spill_slot:int, x:UOp, reg:UOp) -> UOp:
    return self._lin_ctx.spill_buf.index(UOp.cconst(spill_slot, dtypes.int32)).ins(PIEOps.VLD, dtype=x.dtype, regs=(reg,))

  def render(self, uops:list[UOp]) -> str:
    if any(u.op is Ops.CALL and u.body.op is Ops.NATIVE and isinstance(u.body.arg.code, PIEOps) for u in uops):
      self._lin_ctx = lin_ctx = MinLinearContext(self, uops)
      uops = line_rewrite(uops, pm_pre_regalloc, lin_ctx)
      reg_ctx = LinearScanRegallocContext(lin_ctx, [u for u in uops if u.op is not Ops.BUFFER], self)
      uops = line_rewrite(uops, pm_regalloc, reg_ctx)
      uops = lin_ctx.insert_linearized(uops)
      uops = line_rewrite(uops, pm_post_regalloc, set(uops))
    return super().render(uops)

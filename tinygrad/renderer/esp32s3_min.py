"""Minimal orthogonal ESP32-S3 PIE renderer (3 layers: thin UPCAST+2c scheduler, PIEOps + QACC, LinearScanRegalloc)."""
import functools, itertools
from dataclasses import dataclass, replace
from typing import Any, Callable, Collection, Iterator, Sequence
from tinygrad.codegen import line_rewrite
from tinygrad.codegen.late.regalloc import LinearScanRegallocContext, regalloc_rewrite
from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import Target, partition, prod, unwrap
from tinygrad.renderer import Compiler, Estimates
from tinygrad.renderer.cstyle import ClangRenderer, TCCRenderer, pm_narrow_uint
from tinygrad.renderer.esp32s3 import (_clamped_int, _cval, _is_const_rng, _out_step, _outermost, _rlen, _strip,
                                       _tile_dcache, _turns, called_helpers, index_step as _index_step)
from tinygrad.renderer.x86 import LinearContext, rdef, vdef, vreg
from tinygrad.uop import FastEnum, Ops, auto
from tinygrad.uop.ops import AxisType, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.symbolic import sym, uop_given_valid

LANES, LANE_BITS, LOW_BITS, MULTICORE_MIN_WORK = 16, 20, 12, 8192
LANE_MAX, PIECE_MAX = (1 << (LANE_BITS - 1)) - 1, (1 << (LANE_BITS - 1)) - (1 << LOW_BITS)
_I_OP, _V_OP = (dtypes.int8, dtypes.int16), (dtypes.int8, dtypes.uint8, dtypes.int16)
_W_OP = (*_V_OP, dtypes.int32, dtypes.int64)
_A, _B, _C, _TRUE, _FALSE, _NL, _MEM = UPat.var("a"), UPat.var("b"), UPat.var("c"), UOp.const(True), UOp.const(False), "\\n", ' : "memory"'
_LANE_SPEC = {dtypes.int16: (40, (1 << 39) - 1), dtypes.int8: (LANE_BITS, LANE_MAX), dtypes.uint8: (LANE_BITS, LANE_MAX)}

# ***** 1. Orthogonal PIEOps & physical registers *****

class PIEOps(FastEnum):
  VLD, VLD_U, VLDBC, VEXT, VST, VSCRATCH, VZERO, VADDS, VSUBS = auto(), auto(), auto(), auto(), auto(), auto(), auto(), auto(), auto()
  VMIN, VMAX, VCMPLT, VCMPEQ, VAND, VOR, VXOR, VNOT, VWIDE, VLUT = auto(), auto(), auto(), auto(), auto(), auto(), auto(), auto(), auto(), auto()
  QZERO, QPACK, QINIT, QMAC, VSMULAS, QTAP, QREAD, QSPLIT, QJOIN = auto(), auto(), auto(), auto(), auto(), auto(), auto(), auto(), auto()
  QSUMS, AZERO, AMAC, AREAD, IF_B, IF_ELSE, IF_E = auto(), auto(), auto(), auto(), auto(), auto(), auto()

Q_DEF_OPS = {PIEOps.VLD, PIEOps.VLD_U, PIEOps.VLDBC, PIEOps.VEXT, PIEOps.VZERO, PIEOps.VSCRATCH, PIEOps.VADDS, PIEOps.VSUBS, PIEOps.VMIN,
             PIEOps.VMAX, PIEOps.VCMPLT, PIEOps.VCMPEQ, PIEOps.VAND, PIEOps.VOR, PIEOps.VXOR, PIEOps.VNOT, PIEOps.QREAD, PIEOps.QJOIN, PIEOps.VLUT}
QACC_DEF_OPS = {PIEOps.QZERO, PIEOps.QINIT, PIEOps.QMAC, PIEOps.VSMULAS, PIEOps.QTAP, PIEOps.QSPLIT, PIEOps.QSUMS,
                PIEOps.AZERO, PIEOps.AMAC, PIEOps.AREAD}
Q = tuple(UOp.placeholder((1,), dtypes.uint64, i, AddrSpace.REG) for i in range(8))
QACC = UOp.placeholder((1,), dtypes.uint64, 8, AddrSpace.REG)

def _at(buf:UOp, idx:UOp|int=0) -> UOp: return buf.index(UOp.const(idx, dtypes.weakint) if isinstance(idx, int) else idx.cast(dtypes.int32))
def _c32(v:int) -> UOp: return UOp.const(v, dtypes.int32)
def _s(dt:DType) -> str: return {dtypes.int16: "s16"}.get(dt, "s8")
def _q(u:UOp) -> str: return f"q{(u if u in Q else rdef(u)).arg.slot}"
def _opt(x:UOp|None) -> tuple[UOp, ...]: return () if x is None else (x,)
def _largest(u:UOp) -> int: return max(abs(int(u.vmin)), abs(int(u.vmax)))
def _is_pie(u:UOp) -> bool: return u.op is Ops.CALL and u.body.op is Ops.NATIVE and isinstance(u.body.arg.code, PIEOps)
def _is_fits(u:UOp) -> bool: return u.op is Ops.CALL and u.body.op is Ops.NATIVE and isinstance(c:=u.body.arg.code, tuple) and c[0] == "fits"
def _scratch(n:int, *deps:UOp, dt:DType=dtypes.int8) -> list[UOp]:
  return [UOp(Ops.NOOP).ins(PIEOps.VSCRATCH, _c32(j), *deps, dtype=dt) for j in range(n)]
def _and_all(ps:Sequence[UOp]) -> UOp|None: return functools.reduce(lambda x, y: x & y, ps) if ps else None
def _sub_cond(c:UOp|None, sub:dict[UOp, UOp]) -> UOp|None:
  return None if c is None or (r:=graph_rewrite(c.substitute(sub), sym)) is _TRUE else r
def _lin(ks:Sequence[UOp], sub:dict[UOp, UOp]|None=None, dt:DType=dtypes.weakint) -> UOp:
  return sum(((sub[k] if sub else k).cast(dt) * prod(_rlen(o) for o in ks[i+1:]) for i, k in enumerate(ks)), UOp.const(0, dt))
def _step(idx:UOp, r:UOp) -> int|None:
  if (s:=_index_step(idx, r)) is not None: return s
  i0 = idx.substitute({r: r.const_like(0)})
  s = _cval(graph_rewrite(idx.substitute({r: r.const_like(1)}) - i0, sym))
  return s if s is not None and _cval((idx - i0 - r * s).simplify()) == 0 else None
def _wrap_if(dep:UOp, cond:UOp, ft:Callable[[UOp], UOp], ff:Callable[[UOp], UOp]|None, *pin:UOp) -> UOp:
  ib = dep.ins(PIEOps.IF_B, cond, *pin, dtype=dtypes.void)
  return (ib.ins(PIEOps.IF_E, ft(ib), dtype=dtypes.void) if ff is None else
          (ie:=ib.ins(PIEOps.IF_ELSE, ft(ib), dtype=dtypes.void)).ins(PIEOps.IF_E, ff(ie), dtype=dtypes.void))

# ***** 2. Canonicalization & lowering context *****

def _fround_shr(x:UOp, s:UOp) -> UOp|None:
  is_sum = x.op is Ops.REDUCE and x.arg[0] is Ops.ADD and all(map(_is_const_rng, x.src[1:]))
  mx, c = (_largest(x.src[0]) * prod(_rlen(k) for k in x.src[1:]) if is_sum else _largest(x)), float(s.arg)
  return (((x + (inv >> 1)) >> (inv.bit_length() - 1)).cast(dtypes.float32) if c > 0 and (inv:=round(1.0 / c)) > 1
          and (inv & (inv - 1)) == 0 and c * inv == 1.0 and mx < (1 << 23) else None)
_FY = UPat.var("x", dtypes.sints).cast(dtypes.float32) * UPat.cvar("s") + UPat.cvar("h")
_FT = UPat(Ops.TRUNC, src=(_FY,))
pm_canon = PatternMatcher([
  ((_A ^ -1) ^ -1, lambda a: a),
  (UPat(Ops.WHERE, dtypes.float32, src=(_FY < _FT, _FT + UPat.cvar("m1"), _FT)),
   lambda x, s, h, m1: _fround_shr(x, s) if float(h.arg) == 0.5 and float(m1.arg) == -1.0 else None),
  (UPat(Ops.WHERE, dtypes.sints, src=(_A < _B, _A, _B)), lambda a, b: (a ^ -1).maximum(b ^ -1) ^ -1),
])

class MinCtx:
  def __init__(self, lane:UOp, dt:DType, axis:Iterator[int], slot:Iterator[int], valid:UOp=_TRUE,
               guards:tuple[UOp, ...]=(), gate_dep:UOp|None=None, n_val:UOp|None=None):
    self.lane, self.dt, self.axis, self.slot, self.valid, self.guards, self.gate_dep, self.n_val = (
      lane, dt, axis, slot, valid, guards, gate_dep, n_val)
    self.lanes, self.lo, self.hi, self.zero = LANES // dt.itemsize, dt.min, dt.max, {lane: lane.const_like(0)}
    self.gd, self.consts, (self.lane_bits, self.lane_max) = _opt(gate_dep), dict[tuple, Any](), _LANE_SPEC[dt]
    self.last_qread: UOp|None = None
  def fits(self, u:UOp, dt:DType|None=None) -> bool: return (d:=dt or self.dt).min <= u.vmin and u.vmax <= d.max
  def max_acc(self, add:int, shift:int, raw:bool) -> int:
    return self.lane_max if raw or add > self.lane_max else max(self.lane_max, 2 * self.lane_max - (self.hi << shift))
  def _memo(self, k:tuple, fn:Callable[[], Any]) -> Any: return self.consts[k] if k in self.consts else self.consts.setdefault(k, fn())
  def strip_valid(self, v:UOp|None, drop_valid:bool=False) -> UOp|None:
    skip = (*self.guards, self.valid) if drop_valid else self.guards
    return None if v in (None, _TRUE) else _and_all([p for p in unwrap(v).split_uop(Ops.AND) if p not in skip])
  def safe_valid(self, u:UOp, lanes:int|None=None) -> bool:
    v = self.strip_valid(u.src[1].get_valid())
    return v is None or (v is self.valid and u.src[0].op is Ops.PARAM
                         and u.src[1].get_idx().substitute(self.zero).vmax + (lanes or self.lanes) <= (_cval(u.src[0].src[0]) or 0))
  def _u32_table(self, key:tuple, words:list[int]) -> UOp:
    return self._memo(key, lambda: (b:=UOp.alloc((len(words),), dtypes.uint32, next(self.slot), AddrSpace.REG)).after(
      UOp.group(*(_at(b, i).store(UOp.const(w, dtypes.uint32)) for i, w in enumerate(words)))))
  def const_vec(self, val:int, dt:DType|None=None) -> UOp:
    if val == 0: return UOp(Ops.NOOP).ins(PIEOps.VZERO, *self.gd, dtype=dt or self.dt)
    buf, st = self._memo(("c", d:=dt or self.dt, val), lambda: (b:=UOp.alloc((n:=LANES // d.itemsize,), d, next(self.slot), AddrSpace.REG),
                         b.index(li:=UOp.range(n, next(self.axis))).store(UOp.const(val, d)).end(li)))
    return _at(buf).ins(PIEOps.VLD, st, *self.gd, dtype=d)
  def packed_bias(self, bias:int) -> UOp:
    n, b = {dtypes.int16: (4, 40)}.get(self.dt, (8, LANE_BITS))
    w = [(sum((bias & ((1 << b) - 1)) << (b * i) for i in range(n)) >> (32 * i)) & 0xffffffff for i in range(5)]
    return _at(self._u32_table(("bias", self.dt, bias), [*w[:4], *w[:4], w[4], w[4], 0, 0]))
  def alloc_pieces(self, sc:int, shift:int) -> tuple[UOp, UOp]:
    mask = sum(((1 << LOW_BITS) - 1) << (LANE_BITS * i) for i in range(8))
    wide = self._u32_table(("qwide", shift), [*[mask >> (32 * i) & 0xffffffff for i in range(4)],
                                              *[min(1 << (LOW_BITS - min(shift, LOW_BITS)), 64) * 0x01010101] * 4])
    return UOp.alloc((sc * LANES,), dtypes.int8, next(self.slot), AddrSpace.REG), wide
  def vwide(self, buf:UOp) -> UOp:
    return self._memo(("vwide", buf), lambda: _at((w:=UOp.alloc((256,), dtypes.uint32, next(self.slot), AddrSpace.REG)).after(
      _at(w).ins(PIEOps.VWIDE, _at(buf), *_scratch(4), dtype=dtypes.void))))
  def qinit(self, bias:int, b_load:UOp|None, qdep:UOp) -> UOp:
    qdep = UOp.group(*(d for d in (qdep, self.last_qread, self.gate_dep) if d is not None))
    if b_load is None:
      return qdep.ins(PIEOps.QZERO, dtype=dtypes.void) if bias == 0 else self.packed_bias(bias).ins(PIEOps.QINIT, qdep, dtype=dtypes.void)
    b_idx = graph_rewrite(b_load.src[1].get_idx().substitute(self.zero), sym, name="b_idx")
    b_rngs, g_cond = sorted(b_idx.ranges, key=lambda r: r.arg[1]), _and_all(self.guards)
    hoist = bool(b_rngs and all(map(_is_const_rng, b_rngs)) and prod(_rlen(r) for r in b_rngs) <= 64
                 and (g_cond is None or set(g_cond.ranges) <= set(b_rngs)))
    rngs, sub_b = (b_rngs, {r: UOp.range(_rlen(r), next(self.axis)) for r in b_rngs}) if hoist else ([], {})
    buf = UOp.alloc((prod(_rlen(r) for r in rngs) * 12,), dtypes.uint32, next(self.slot), AddrSpace.REG)
    pk = _at(buf, _lin(rngs, sub_b) * 12).ins(PIEOps.QPACK, _at(b_load.src[0], b_idx.substitute(sub_b)), _c32(bias), _c32(self.lanes),
                                              *(_opt(_sub_cond(g_cond, sub_b)) if hoist else self.gd), dtype=dtypes.void).end(*sub_b.values())
    return _at(buf.after(pk), _lin(rngs) * 12).ins(PIEOps.QINIT, qdep, dtype=dtypes.void)

def _loop_emit(ctx:MinCtx, cur:UOp, oks:list[UOp], fn:Callable[[UOp, dict[UOp, UOp]], UOp], unroll:int=9) -> UOp:
  if prod(_rlen(k) for k in oks) <= unroll:
    for vs in itertools.product(*(range(_rlen(k)) for k in oks)): cur = fn(cur, {k: k.const_like(v) for k, v in zip(oks, vs)})
    return cur
  return fn(cur, sub:={k: UOp.range(_rlen(k), next(ctx.axis)) for k in oks}).end(*sub.values())
def _inside_cond(cond:UOp|None, oks:list[UOp]) -> UOp|None:
  if cond is None or not (cks:=[k for k in oks if k in cond.ranges]): return None
  parts: list[UOp] = []
  for p in cond.split_uop(Ops.AND):
    if prod(_rlen(k) for k in cks if k in p.ranges) > 25: return None
    pks = [k for k in cks if k in p.ranges]
    parts.extend(p.substitute({k: k.const_like(v) for k, v in zip(pks, vs)}) for vs in itertools.product(*(range(_rlen(k)) for k in pks)))
  return None if (ins:=graph_rewrite(unwrap(_and_all(parts)), sym, name="inside")) in (_TRUE, _FALSE) else ins

# ***** 3. Clamp legalization + orthogonal UPat -> PIEOps *****

pm_clamp = PatternMatcher([
  (UPat(Ops.CAST, _W_OP, src=(UPat(Ops.CAST, dtypes.float32, src=(UPat.var("x", dtypes.sints),)),)), lambda x: x),
  (UPat(Ops.WHERE, dtypes.float32, src=(UPat.cvar("c") < _A, UPat.cvar("c"), _A)), lambda ctx, a, c: a if float(c.arg) >= ctx.hi else None),
  (UPat(Ops.MAX, dtypes.float32, src=(_A, UPat.cvar("c"))), lambda ctx, a, c: a if float(c.arg) <= ctx.lo else None),
  (UPat(Ops.CAST, _W_OP, src=(UPat.var("x", _W_OP),)), lambda x: x),
  ((_A ^ -1) ^ -1, lambda a: a),
  (UPat(Ops.MAX, dtypes.sints, src=[_A, _B]), lambda ctx, a, b: a if (c:=_cval(b)) is not None and c <= ctx.lo else None),
  (UPat(Ops.MAX, src=[_A ^ -1, _B]).or_casted() ^ -1, lambda ctx, a, b: a if (c:=_cval(b)) is not None and (~c) >= ctx.hi else None),
  (UPat(Ops.MAX, src=[_A ^ -1, _B ^ -1]).or_casted() ^ -1, lambda ctx, a, b: a if (c:=_cval(b)) is not None and c >= ctx.hi else None),
])
def _unwrap_clamp(ctx:MinCtx, u:UOp, dt:DType|None=None) -> UOp:
  c = ctx if dt in (None, ctx.dt) else MinCtx(ctx.lane, unwrap(dt), ctx.axis, ctx.slot, ctx.valid, ctx.guards, ctx.gate_dep)
  while True:
    if (nu:=pm_clamp.rewrite(u, ctx=c)) is not None: u = nu
    elif u.op is Ops.CAST and u.dtype in _W_OP and u.src[0].dtype == dtypes.float32 and (ns:=pm_clamp.rewrite(u.src[0], ctx=c)) is not None:
      u = ns.cast(u.dtype)
    else: return u
def _sel_vlut(ctx:MinCtx, u:UOp, d:DType, idx:UOp) -> UOp|None:
  if u.src[0].op is not Ops.PARAM or _index_step(idx, ctx.lane) is not None or (tlen:=_cval(u.src[0].src[0])) is None: return None
  if d in (dtypes.int8, dtypes.uint8) and tlen == 256:
    ix = idx.src[0] if idx.op is Ops.CAST and idx.src[0].dtype == dtypes.uint8 else idx
    ix = ix.src[0] if ix.op is Ops.BITCAST and ix.src[0].dtype == dtypes.int8 else ix
    vx = v if (v:=_sel_vec(ctx, ix, d)) is not None else (_sel_vec(ctx, ix, dtypes.uint8) if ix.dtype == dtypes.uint8 else None)
    return ctx.vwide(u.src[0]).ins(PIEOps.VLUT, vx, *_scratch(6, vx, *ctx.gd, dt=d), *ctx.gd, dtype=d) if vx is not None else None
  if d != dtypes.int16 or (ix:=_strip(idx)).op not in (Ops.SHR, Ops.DIV) or (dc:=_cval(ix.src[1])) is None: return None
  sh = dc if ix.op is Ops.SHR else (dc.bit_length() - 1 if dc > 0 and (dc & (dc - 1)) == 0 else None)
  a0, bias = _strip(ix.src[0]).pop_const()
  if (sh is None or not 2 <= sh <= 15 or not isinstance(bias, int) or bias % (1 << (sh - 1)) != 0 or not 0 <= (co:=bias >> (sh - 1)) <= 32767
      or not (0 <= (((-32768 >> (sh - 1)) + co) >> 1) and (((32767 >> (sh - 1)) + co) >> 1) < tlen) or (vx:=_sel_vec(ctx, a0, d)) is None):
    return None
  return _at(u.src[0]).ins(PIEOps.VLUT, vx, ctx.const_vec(1, d), ctx.const_vec(co, d), *_scratch(4, vx, *ctx.gd, dt=d), _c32(sh - 1),
                           *ctx.gd, dtype=d)
def _sel_index(ctx:MinCtx, u:UOp, d:DType) -> UOp|None:
  idx = u.src[1].get_idx()
  if u.dtype == d:
    safe, tail_ok = ctx.safe_valid(u, LANES // d.itemsize), ctx.n_val is not None and ctx.strip_valid(u.src[1].get_valid()) is ctx.valid
    if safe and ctx.lane not in idx.ranges: return _at(u.src[0], idx).ins(PIEOps.VLDBC, *ctx.gd, dtype=d)
    if (safe or tail_ok) and _index_step(idx, ctx.lane) == 1:
      idx0 = graph_rewrite(idx.substitute(ctx.zero), sym, name="idx0")
      if safe and idx0.divides(LANES // d.itemsize) is not None: return _at(u.src[0], idx0).ins(PIEOps.VLD, *ctx.gd, dtype=d)
      nm1 = [graph_rewrite(unwrap(ctx.n_val) * d.itemsize - 1, sym)] if not safe and tail_ok else []
      return _at(u.src[0], idx0).ins(PIEOps.VLD_U, *_scratch(2, idx0, *ctx.gd, dt=d), *nm1, *ctx.gd, dtype=d)
    return _sel_vlut(ctx, u, d, idx)
  if (d == dtypes.int16 and u.dtype == dtypes.int8 and ctx.safe_valid(u, 8) and _index_step(idx, ctx.lane) == 1
      and (idx0:=graph_rewrite(idx.substitute(ctx.zero), sym, name="idx0")).divides(8) is not None):
    return _at(u.src[0], idx0).ins(PIEOps.VEXT, *_scratch(3, idx0, *ctx.gd, dt=d), *ctx.gd, dtype=d)
  return None
def _sel_vec(ctx:MinCtx, u:UOp, dt:DType|None=None) -> UOp|None:
  d, u = dt or ctx.dt, _strip(_unwrap_clamp(ctx, u, dt))
  if _is_pie(u): return u if u.dtype == d else None
  if (c:=_cval(u)) is not None and ctx.fits(u, d): return ctx.const_vec(c, d)
  if u.op is Ops.INDEX: return _sel_index(ctx, u, d)
  v = pm_emit.rewrite(u, ctx) if d == ctx.dt else None
  return v if v is not None and _is_pie(v) and v.dtype == d else None

# ***** 4. QACC reduction & streaming MAC lowering *****

def _qsp(pieces:UOp, wide:UOp, cut:UOp, sc:int) -> tuple[UOp, ...]: return (_at(pieces, cut * LANES), _at(wide), cut, _c32(sc))
@dataclass(frozen=True)
class QAccSpec:
  ctx: MinCtx
  w: UOp
  a: UOp
  w_i0: UOp|None
  a_i0: UOp
  a_cond: UOp|None
  a_vec: bool
  k_g: UOp|None
  g_mode: int
  g_len: int
  def mac(self, qacc:UOp, sub:dict, cond:UOp|None, use_g:bool, n_reps:int=1, qsp:tuple=()) -> UOp:
    ctx = self.ctx
    a_sub = self.a_i0.substitute(ctx.zero if self.a_vec else {}).substitute(sub)
    a_idx = graph_rewrite(uop_given_valid(cond, a_sub) if cond is not None else a_sub, sym, name="a_idx")
    if use_g:
      cfg = (self.g_mode << 24) | ((self.g_len or ctx.lanes) << 16) | n_reps
      return qacc.ins(PIEOps.VSMULAS, _at(self.w.src[0], unwrap(self.w_i0).substitute(sub)), _at(self.a.src[0], a_idx),
                      *_scratch(3, qacc, dt=ctx.dt), _c32(cfg), *qsp, *_opt(cond), dtype=dtypes.void)
    a_ptr, a_u = _at(self.a.src[0], a_idx), self.a_vec and a_idx.divides(ctx.lanes) is None
    if cond is not None and self.w_i0 is not None:
      return qacc.ins(PIEOps.QMAC, _at(self.w.src[0], self.w_i0.substitute(sub)), a_ptr, cond,
                      *_scratch(2, qacc, dt=ctx.dt), _c32(2 if a_u else int(self.a_vec)), dtype=dtypes.void)
    vw = self.w if self.w_i0 is None else _at(self.w.src[0], self.w_i0.substitute(sub)).ins(PIEOps.VLD, *ctx.gd, dtype=ctx.dt)
    va = (a_ptr.ins(PIEOps.VLD_U, *_scratch(2, a_ptr, *ctx.gd, dt=ctx.dt), *ctx.gd, dtype=ctx.dt) if a_u
          else a_ptr.ins(PIEOps.VLD if self.a_vec else PIEOps.VLDBC, *_opt(cond), *ctx.gd, dtype=ctx.dt))
    return qacc.ins(PIEOps.QMAC, vw, va, dtype=dtypes.void)
  def emit_rem(self, m:UOp, k_in:UOp, sub:dict, cond:UOp|None, off:int, rem_g:int) -> UOp:
    if rem_g >= 3: return replace(self, g_mode=2, g_len=rem_g).mac(m, sub | {k_in: k_in.const_like(off)}, cond, True)
    for ti in range(rem_g): m = self.mac(m, sub | {k_in: k_in.const_like(off + ti)}, cond, False)
    return m
  def step(self, m:UOp, sub:dict, cond:UOp|None) -> UOp:
    m = self.mac(m, sub, cond, self.k_g is not None, _rlen(self.k_g) // self.g_len if self.k_g is not None else 1)
    return (self.emit_rem(m, self.k_g, sub, cond, _rlen(self.k_g) - rem_g, rem_g)
            if self.k_g is not None and (rem_g:=_rlen(self.k_g) % self.g_len) > 0 else m)

def _unwrap_a(x:UOp) -> tuple[UOp|None, UOp|None]:
  if x.op is Ops.WHERE and _cval(x.src[2]) == 0 and (ix:=_strip(x.src[1])).op is Ops.INDEX: return x.src[0], ix
  return (None if (v:=x.src[1].get_valid()) is _TRUE else v, x) if x.op is Ops.INDEX else (None, None)
def _extract_bias(ctx:MinCtx, rest:list[UOp]) -> tuple[int, UOp|None]|None:
  loads, consts = partition([t.src[0] if t.op is Ops.CAST and t.dtype == dtypes.int64 else t for t in rest], lambda t: _cval(t) is None)
  if loads and (len(loads) != 1 or loads[0].op is not Ops.INDEX or loads[0].dtype != dtypes.int32
                or not ctx.safe_valid(loads[0]) or _index_step(loads[0].src[1].get_idx(), ctx.lane) != 1): return None
  return sum(unwrap(_cval(c)) for c in consts), loads[0] if loads else None
def _find_kg(ctx:MinCtx, bks:list[UOp], wi:UOp, ai:UOp, ac:UOp|None, allow_small:bool=False) -> tuple[UOp|None, int, int]:
  cands = [k for k in bks if _index_step(ai, k) == 1 and _index_step(wi, k) == ctx.lanes
           and (ac is None or k not in ac.ranges) and wi.substitute({k: k.const_like(0)}).divides(ctx.lanes) is not None]
  for m_id, gl in (((0, ctx.lanes), (1, ctx.lanes // 2)) if allow_small else ((0, ctx.lanes),)):
    if (km:=next((k for k in cands if _rlen(k) % gl == 0 and ai.substitute({k: k.const_like(0)}).divides(gl) is not None), None)) is not None:
      return km, m_id, gl
  if allow_small and (km:=next((k for k in cands if _rlen(k) >= 3), None)) is not None: return km, 2, min(_rlen(km), ctx.lanes)
  return None, 0, ctx.lanes
def _coalesce(ctx:MinCtx, outer_ks:list[UOp], n_reps:int, ai:UOp, wi:UOp, ac:UOp|None, unit:int=0) -> tuple[list[UOp], int, list[UOp]]:
  outer_ks, coalesced, u = list(outer_ks), list[UOp](), unit or ctx.lanes
  while (kc:=next((k for k in outer_ks if _step(ai, k) == n_reps * u
                   and _step(wi, k) == n_reps * u * ctx.lanes and (ac is None or k not in ac.ranges)), None)) is not None:
    n_reps, coalesced, outer_ks = n_reps * _rlen(kc), [*coalesced, kc], [k for k in outer_ks if k is not kc]
  return outer_ks, n_reps, coalesced
def _mat_a(ctx:MinCtx, expr:UOp, bks:list[UOp], max_n:int=256, allow_scalar:bool=True) -> UOp|None:
  if ctx.lane in expr.ranges or (allow_scalar and not ctx.fits(expr)) or (tot:=prod(_rlen(k) for k in bks)) > max_n: return None
  tmp = UOp.alloc((tot,), ctx.dt, next(ctx.slot), AddrSpace.REG)
  stm: UOp|None = None
  if bks and _rlen(k_in:=bks[-1]) % ctx.lanes == 0 and prod(_rlen(k) for k in bks[:-1]) <= 8:
    outer, n_in, stms = bks[:-1], _rlen(k_in), list[UOp]()
    for oi, vals in enumerate(itertools.product(*(range(_rlen(k)) for k in outer))):
      ln, blk = UOp.range(ctx.lanes, next(ctx.axis)), UOp.range(n_in // ctx.lanes, next(ctx.axis))
      mctx = MinCtx(ln, ctx.dt, ctx.axis, ctx.slot, ctx.valid, ctx.guards, ctx.gate_dep)
      ex = graph_rewrite(expr.substitute({k: k.const_like(v) for k, v in zip(outer, vals)} | {k_in: blk * ctx.lanes + ln}), sym)
      if (vm:=_sel_vec(mctx, _unwrap_clamp(mctx, ex))) is None:
        stms = []
        break
      stms.append(_at(tmp, oi * n_in + blk * ctx.lanes).ins(PIEOps.VST, vm, dtype=dtypes.void).end(blk))
    if stms: stm = stms[0] if len(stms) == 1 else UOp.group(*stms)
  if stm is None:
    if not allow_scalar: return None
    stm = tmp.index(_lin(bks, sm:={k: UOp.range(_rlen(k), next(ctx.axis)) for k in bks})).store(expr.substitute(sm).cast(ctx.dt)).end(*sm.values())
  ctx.last_qread = stm
  return tmp.after(stm).index(_lin(bks))
def _qacc_finish(ctx:MinCtx, mac:UOp, shift:int, raw_buf:UOp|None, dkey:tuple, sc:int=0, pieces:UOp|None=None, wide:UOp|None=None) -> UOp:
  ctx.last_qread = ret = (mac.ins(PIEOps.QJOIN, _at(unwrap(pieces)), _at(unwrap(wide), 4), _c32(shift), _c32(sc), *_scratch(2, mac), dtype=ctx.dt)
                          if sc else mac.ins(PIEOps.QSUMS, _at(raw_buf), _c32(ctx.lanes), dtype=dtypes.void) if raw_buf is not None
                          else mac.ins(PIEOps.QREAD, _c32(shift), dtype=ctx.dt))
  if raw_buf is None: ctx.consts[dkey] = ret
  return ret
def _qacc_simple(ctx:MinCtx, rest:list[UOp], shift:int, dkey:tuple) -> UOp|None:
  consts, terms = partition(rest, lambda t: _cval(t) is not None)
  if len(terms) != 1: return None
  t0, bias = terms[0], sum(unwrap(_cval(c)) for c in consts)
  def ok(s:UOp) -> bool: return ctx.fits(s) or s.op is Ops.SHR or ("qacc", s) in ctx.consts
  if t0.op is Ops.MUL and all(ok(s) for s in t0.src) and (va:=_sel_vec(ctx, t0.src[0])) is not None and (vb:=_sel_vec(ctx, t0.src[1])) is not None:
    mx = _largest(va) * _largest(vb)
  elif shift > 0 and ok(t0) and (va:=_sel_vec(ctx, t0)) is not None: vb, mx = ctx.const_vec(1), _largest(va)
  else: return None
  return None if mx + abs(bias) > ctx.lane_max else _qacc_finish(
    ctx, ctx.qinit(bias, None, UOp.group(va, vb)).ins(PIEOps.QMAC, va, vb, dtype=dtypes.void), shift, None, dkey)
def _extract_branches(ctx:MinCtx, ks:list[UOp], w_i0:UOp, a_raw:UOp):
  if (k_sel:=next((k for k in ks if k in a_raw.src[0].ranges and _rlen(k) <= 4), None)) is not None:
    specs = [([k for k in ks if k is not k_sel], w_i0.substitute(sv:={k_sel: k_sel.const_like(v)}), a_raw.substitute(sv), 64, False)
             for v in range(_rlen(k_sel))]
  elif (len(ks) == 1 and a_raw.src[0].op is Ops.CMPLT and a_raw.src[0].src[0] is ks[0] and (sp:=_cval(a_raw.src[0].src[1])) is not None
        and 0 < sp < (kl:=_rlen(k0:=ks[0])) and sp % ctx.lanes == 0 and (kl - sp) % ctx.lanes == 0):
    r0_b, r1_b = UOp.range(sp, next(ctx.axis)), UOp.range(kl - sp, next(ctx.axis))
    specs = [([r0_b], w_i0.substitute({k0: r0_b}), a_raw.src[1].substitute({k0: r0_b}), 256, True),
             ([r1_b], w_i0.substitute({k0: r1_b + sp}), uop_given_valid(k0 >= sp, a_raw.src[2]).substitute({k0: r1_b + sp}), 256, True)]
  else: return None
  out = []
  for bks, wi_e, ex_e, mx, asc in specs:
    ac_v, a_v = _unwrap_a(ex:=graph_rewrite(ex_e, sym, name="br_a"))
    if (a_v is None or a_v.dtype != ctx.dt) and (asc or len(bks) == 1): ac_v, a_v = None, _mat_a(ctx, ex, bks, mx, asc)
    if a_v is None or a_v.dtype != ctx.dt or ctx.lane in a_v.ranges: return None
    wi_v, ai_v, ac_v = graph_rewrite(wi_e, sym, name="br_w"), a_v.src[1].get_idx(), ctx.strip_valid(ac_v)
    out.append((bks, wi_v, a_v, ai_v, ac_v, _find_kg(ctx, bks, wi_v, ai_v, ac_v)[0]))
  return out
def _qacc_branches(ctx:MinCtx, ks:list[UOp], w:UOp, w_i0:UOp, a_raw:UOp, rest:list[UOp], one:int, shift:int, cuts:Any, raw_buf:UOp|None, dkey:tuple):
  if (branches:=_extract_branches(ctx, ks, w_i0, a_raw)) is None or (bi:=_extract_bias(ctx, rest)) is None: return None
  bias, b_load = bi
  split = (cuts is None and prod(_rlen(k) for k in ks) * one + abs(bias) > ctx.max_acc(abs(bias), shift, raw_buf is not None)) or bool(cuts)
  sc = sum(prod(_rlen(k) for k in bks if k is not kg) * (_rlen(unwrap(kg)) // LANES) for bks, *_, kg in branches) - 1 if split else 0
  if split and (raw_buf is not None or ctx.dt != dtypes.int8 or not 4 <= shift <= 18
                or not all(b[-1] is not None for b in branches) or not 0 < sc <= 62): return None
  mac = ctx.qinit(bias, b_load, UOp.group(*(u.substitute({k: k.const_like(0) for k in bks}) for bks, wi, _, ai, *_ in branches for u in (wi, ai))))
  (pieces, wide), cut_off = (ctx.alloc_pieces(sc, shift) if split else (None, None)), 0
  for bks, wi_v, a_v, ai_v, ac_v, kg_v in branches:
    oks, nr = [k for k in bks if k is not kg_v], _rlen(kg_v) // ctx.lanes if kg_v is not None else 1
    sub_o = {k: UOp.range(_rlen(k), next(ctx.axis)) for k in oks}
    sub = sub_o | ({kg_v: _c32(0)} if kg_v is not None else {})
    qsp = _qsp(unwrap(pieces), unwrap(wide), _c32(cut_off) + _lin(oks, sub_o, dtypes.int32) * nr, sc) if split else ()
    mac = QAccSpec(ctx, w, a_v, wi_v, ai_v, ac_v, False, kg_v, 0, ctx.lanes).mac(
      mac, sub, _sub_cond(ac_v, sub), kg_v is not None, nr, qsp).end(*sub_o.values())
    cut_off += prod(_rlen(k) for k in oks) * nr
  return _qacc_finish(ctx, mac, shift, raw_buf, dkey, sc, pieces, wide)
def _qacc_fast(sp:QAccSpec, m_in:UOp, oks:list[UOp], ins:UOp|None=None) -> UOp|None:
  ai_u = graph_rewrite(uop_given_valid(ins, sp.a_i0), sym) if ins is not None else sp.a_i0
  if sp.k_g is None:
    if not sp.a_vec or sp.w_i0 is None: return None
    if (pick:=next(((k, w0, wi0, a0, ai0, sa) for w0, wi0, a0, ai0 in ((sp.w, sp.w_i0, sp.a, ai_u), (sp.a, ai_u, sp.w, sp.w_i0))
                    for k in oks if _rlen(k) >= 2 and _step(wi0, k) == sp.ctx.lanes and (sa:=_step(ai0, k)) is not None
                    and sa % sp.ctx.lanes == 0 and ai0.substitute({k: k.const_like(0)}).divides(sp.ctx.lanes) is not None), None)) is None:
      return None
    kt, w0, wi0, a0, ai0, sa = pick
    return _loop_emit(sp.ctx, m_in, [k for k in oks if k is not kt], lambda cur, sub: cur.ins(
      PIEOps.QTAP, _at(w0.src[0], graph_rewrite(wi0.substitute(sub | {kt: kt.const_like(0)}), sym)),
      _at(a0.src[0], graph_rewrite(ai0.substitute(sub | {kt: kt.const_like(0)}), sym)),
      *_scratch(4, cur, dt=sp.ctx.dt), _c32(_rlen(kt)), _c32(sa * sp.ctx.dt.itemsize), dtype=dtypes.void))
  exact = _rlen(sp.k_g) % sp.g_len == 0
  if sp.g_mode not in (0, 2) or (sp.g_mode == 0 and not exact): return None
  o2, nr2, coal = _coalesce(sp.ctx, oks, _rlen(sp.k_g) // sp.g_len if exact else _rlen(sp.k_g),
                            ai_u, unwrap(sp.w_i0), None, sp.g_len if exact else 1)
  if not coal: return None
  sp2, z2 = replace(sp, a_i0=ai_u, g_len=sp.g_len if exact else 1), {k: k.const_like(0) for k in (sp.k_g, *coal)}
  return _loop_emit(sp.ctx, m_in, o2, lambda cur, sub: sp2.mac(cur, sub | z2, None, True, nr2))
def _qacc_guarded(sp:QAccSpec, m_in:UOp, oks:list[UOp], sub_b:dict[UOp, UOp], cond_c:UOp|None) -> UOp:
  z_g = {sp.k_g: sp.k_g.const_like(0)} if sp.k_g is not None else {}
  if not oks: return m_in if cond_c is _FALSE else sp.step(m_in, sub_b | z_g, None if cond_c is _TRUE else cond_c)
  if prod(_rlen(k) for k in oks) > 25:
    sub = sub_b | z_g | {k: UOp.range(_rlen(k), next(sp.ctx.axis)) for k in oks}
    return sp.step(m_in, sub, _sub_cond(cond_c, sub)).end(*(sub[k] for k in oks))
  ko = max(oks, key=lambda k: (1 if _step(sp.a_i0, k) is None else 0, abs(_step(sp.w_i0, k) or 0) if sp.w_i0 is not None else 0))
  rem, m = [k for k in oks if k is not ko], m_in
  for v in range(_rlen(ko)):
    if (c1:=_sub_cond(cond_c, sv:={ko: ko.const_like(v)})) is _FALSE: continue
    ph, pr = partition(c1.split_uop(Ops.AND), lambda q: not any(k in q.ranges for k in rem)) if c1 is not None else ([], [])
    s1, c_h, c_r = sub_b | sv, _and_all(ph), _and_all(pr)
    fn = functools.partial(_qacc_guarded, sp, oks=rem, sub_b=s1, cond_c=c_r)
    m = _wrap_if(m, c_h, fn, None) if c_h is not None else fn(m)
  return m
def _qacc_exact_cuts(sp:QAccSpec, qacc:UOp, ks:list[UOp], cuts:tuple[int, ...], shift:int) -> tuple[UOp, int, UOp, UOp]|None:
  outer_ks = sorted([k for k in ks if k is not sp.k_g], key=lambda k: -abs(_index_step(unwrap(sp.w_i0), k) or 0))
  if prod(_rlen(k) for k in outer_ks) > 9: return None
  kg, n_in, sc, cut_map = unwrap(sp.k_g), _rlen(unwrap(sp.k_g)), len(cuts), {c: i for i, c in enumerate(cuts)}
  pieces, wide = sp.ctx.alloc_pieces(sc, shift)
  def _run(m:UOp, ins_c:UOp|None) -> UOp:
    pos, pend, ai_base = 0, None, graph_rewrite(uop_given_valid(ins_c, sp.a_i0), sym) if ins_c is not None else sp.a_i0
    def flush(cur:UOp, p) -> UOp: return replace(sp, a_i0=p[1]).mac(cur, p[0], None, True, p[3] // LANES) if p else cur
    for vals in itertools.product(*(range(_rlen(k)) for k in outer_ks)):
      bsub = {k: k.const_like(v) for k, v in zip(outer_ks, vals)}
      cond, pts = (None if ins_c is not None else _sub_cond(sp.a_cond, bsub)), [0, *(c - pos for c in cuts if pos < c < pos + n_in), n_in]
      for s0, s1 in zip(pts, pts[1:]):
        s_sub = bsub | {kg: kg.const_like(s0)}
        if cond is None:
          wi_s = graph_rewrite(unwrap(sp.w_i0).substitute(s_sub), sym)
          ai_s = graph_rewrite(uop_given_valid(ins_c, ai_base.substitute(s_sub)) if ins_c is not None else ai_base.substitute(s_sub), sym)
          if pend and _cval((ai_s - pend[1]).simplify()) == pend[3] and _cval((wi_s - pend[2]).simplify()) == pend[3] * sp.ctx.lanes:
            pend = (pend[0], pend[1], pend[2], pend[3] + (s1 - s0))
          else: m, pend = flush(m, pend), (s_sub, ai_s, wi_s, s1 - s0)
        elif cond is not _FALSE: m, pend = sp.mac(flush(m, pend), s_sub, cond, True, (s1 - s0) // LANES), None
        if (ci:=cut_map.get(pos + s1)) is not None:
          m, pend = flush(m, pend).ins(PIEOps.QSPLIT, *_qsp(pieces, wide, _c32(ci), sc), *_scratch(3, m), dtype=dtypes.void), None
      pos += n_in
    return flush(m, pend)
  return (_wrap_if(qacc, ins, lambda ib: _run(ib, ins), lambda ie: _run(ie, None))
          if (ins:=_inside_cond(sp.a_cond, outer_ks)) is not None else _run(qacc, None)), sc, pieces, wide
def _qacc_chunked(sp:QAccSpec, qacc:UOp, ks:list[UOp], chunk_len:int, shift:int) -> tuple[UOp, int, UOp, UOp]|None:
  if sp.k_g is None or sp.g_mode not in (0, 2) or _rlen(sp.k_g) < LANES or chunk_len < LANES: return None
  outer_ks, k_in, n_in = [k for k in ks if k is not sp.k_g], sp.k_g, _rlen(sp.k_g)
  if sp.g_mode == 2 and n_in % LANES != 0:
    n_full, rem_g, step = (n_in // LANES) * LANES, n_in % LANES, (chunk_len // LANES) * LANES
    if len(ks) != 1 or not 0 < (sc:=(n_full + step - 1) // step) <= 62: return None
    (pieces, wide), mac, sp2 = sp.ctx.alloc_pieces(sc, shift), qacc, replace(sp, g_mode=2, g_len=LANES)
    for ci, pos in enumerate(range(0, n_full, step)):
      mac = sp2.mac(mac, {k_in: _c32(pos)}, sp.a_cond, True, min(step, n_full - pos) // LANES)
      mac = mac.ins(PIEOps.QSPLIT, *_qsp(pieces, wide, _c32(ci), sc), *_scratch(3, mac), dtype=dtypes.void)
    return sp.emit_rem(mac, k_in, {}, sp.a_cond, n_full, rem_g), sc, pieces, wide
  outer_ks, n_reps, coalesced = _coalesce(sp.ctx, outer_ks, n_in // LANES, sp.a_i0, unwrap(sp.w_i0), sp.a_cond)
  if not 0 < (sc:=prod(_rlen(k) for k in outer_ks) * n_reps - 1) <= 62: return None
  (pieces, wide), z_in = sp.ctx.alloc_pieces(sc, shift), {k: _c32(0) for k in (k_in, *coalesced)}
  return _loop_emit(sp.ctx, qacc, outer_ks, lambda cur, sub_o: sp.mac(
    cur, sub_o | z_in, _sub_cond(sp.a_cond, sub_o | z_in), True, n_reps,
    _qsp(pieces, wide, graph_rewrite(_lin(outer_ks, sub_o, dtypes.int32) * n_reps, sym), sc)), 9 if sp.a_cond is not None else 0), sc, pieces, wide
def _unpack_qacc(ctx:MinCtx, u:UOp, raw_buf:UOp|None) -> tuple[int, Any, list[UOp], list[UOp]]|None:
  acc, shift = (u.src[0], _cval(u.src[1])) if u.op is Ops.SHR and raw_buf is None else (u, 0)
  if shift is None or not 0 <= shift < ctx.lane_bits: return None
  cuts, acc = (acc.body.arg.code[1], acc.src[1]) if _is_fits(acc) else (None, acc)
  raw = [_strip(p) for p in graph_rewrite(acc, sym, name="sum").split_uop(Ops.ADD)]
  cuts = cuts if cuts is not None else next((p.body.arg.code[1] for p in raw if _is_fits(p)), None)
  parts = [q for p in raw for q in ([_strip(x) for x in p.src[1].split_uop(Ops.ADD)] if _is_fits(p) else [p])]
  return shift, cuts, *partition(parts, lambda x: x.op is Ops.REDUCE)
def _match_qacc_body(ctx:MinCtx, r0:UOp, ks:list[UOp], rest:list[UOp], shift:int, cuts:Any, raw_buf:UOp|None, dkey:tuple):
  if (body:=_strip(r0.src[0])).op is Ops.MUL:
    if not all(map(ctx.fits, body.src)): return None
    f0, f1 = (_strip(s) for s in body.src)
    def is_w(f:UOp) -> bool: return f.op is Ops.INDEX and f.dtype == ctx.dt and ctx.safe_valid(f) and _index_step(f.src[1].get_idx(), ctx.lane) == 1
    w, a_raw = (f0, f1) if is_w(f0) else ((f1, f0) if is_w(f1) else (None, None))
    if w is None or (w_i0:=w.src[1].get_idx().substitute(ctx.zero)).divides(ctx.lanes) is None: return None
    one, (a_cond, a) = max(1, _largest(f0) * _largest(f1)), _unwrap_a(unwrap(a_raw))
    if a is None and unwrap(a_raw).op is Ops.WHERE and _cval(unwrap(a_raw).src[2]) != 0:
      if (br:=_qacc_branches(ctx, ks, w, w_i0, unwrap(a_raw), rest, one, shift, cuts, raw_buf, dkey)) is not None: return ("done", br)
    if (a is None or a.dtype != ctx.dt) and (ma:=_mat_a(ctx, unwrap(a_raw), ks)) is not None: a_cond, a = None, ma
    return (w, w_i0, a_cond, a, one)
  if ctx.fits(body) and (ua:=_unwrap_a(body))[1] is not None: return (ctx.const_vec(1), None, ua[0], ua[1], max(1, _largest(body)))
  if ((tot:=prod(_rlen(k) for k in ks)) <= 128 and (ctx.lane in body.ranges or any(x.op is Ops.REDUCE for x in body.toposort()))
      and (sub_m:={k: UOp.range(_rlen(k), next(ctx.axis)) for k in ks}) and (vb:=_sel_vec(ctx, body.substitute(sub_m))) is not None):
    tmp = UOp.alloc((tot * ctx.lanes,), ctx.dt, next(ctx.slot), AddrSpace.REG)
    ctx.last_qread = st_m = _at(tmp, _lin(ks, sub_m) * ctx.lanes).ins(PIEOps.VST, vb, dtype=dtypes.void).end(*sub_m.values())
    return (ctx.const_vec(1), None, None, tmp.after(st_m).index(_lin(ks) * ctx.lanes + ctx.lane), max(abs(ctx.lo), abs(ctx.hi)))
  return None
def _qacc_split(sp:QAccSpec, qacc:UOp, ks:list[UOp], cuts:Any, one:int, add:int, b_load:UOp|None, shift:int):
  chunk_len = (LANE_MAX - max(add, LANE_MAX - PIECE_MAX, LANE_MAX // 2 if b_load is not None else 0)) // one
  if sp.ctx.dt != dtypes.int8 or not 4 <= shift <= 18 or (not cuts and chunk_len <= 0): return None
  if cuts and sp.k_g is not None and sp.g_mode == 0 and 0 < len(cuts) <= 62 and all(c % LANES == 0 for c in cuts):
    if (res:=_qacc_exact_cuts(sp, qacc, ks, cuts, shift)) is not None: return res
  return _qacc_chunked(sp, qacc, ks, chunk_len, shift) if chunk_len > 0 else None
def _qacc_emit(sp:QAccSpec, qacc:UOp, ks:list[UOp]) -> UOp:
  outer_ks, z_g = [k for k in ks if k is not sp.k_g], ({sp.k_g: sp.k_g.const_like(0)} if sp.k_g is not None else {})
  if (outer_ks and (ins:=_inside_cond(sp.a_cond, outer_ks)) is not None
      and (mf:=_qacc_fast(sp, ib:=qacc.ins(PIEOps.IF_B, ins, dtype=dtypes.void), outer_ks, ins)) is not None):
    return (ie:=ib.ins(PIEOps.IF_ELSE, mf, dtype=dtypes.void)).ins(PIEOps.IF_E, _qacc_guarded(sp, ie, outer_ks, {}, sp.a_cond), dtype=dtypes.void)
  if outer_ks and sp.a_cond is None and (mf:=_qacc_fast(sp, qacc, outer_ks)) is not None: return mf
  return _loop_emit(sp.ctx, qacc, outer_ks, lambda cur, sub: cur if (c:=_sub_cond(sp.a_cond, sub | z_g)) is _FALSE
                    else sp.step(cur, sub | z_g, c), 25 if sp.k_g is None else 9)
def _build_qacc_spec(ctx:MinCtx, ks:list[UOp], w:UOp, w_i0:UOp|None, a_cond:UOp|None, a:UOp, bias:int, b_load:UOp|None):
  a_vec, a_idx = ctx.lane in a.ranges, a.src[1].get_idx()
  a_cond = ctx.strip_valid(a_cond, drop_valid=a_vec)
  if a_vec and (_index_step(a_idx, ctx.lane) != 1 or (a_cond is not None and ctx.lane in a_cond.ranges)): return None
  a_i0, z_ks = a_idx.substitute(ctx.zero), {k: k.const_like(0) for k in ks}
  qacc = ctx.qinit(bias, b_load, UOp.group(w if w_i0 is None else w_i0.substitute(z_ks), a_i0.substitute(ctx.zero if a_vec else {}).substitute(z_ks)))
  k_g, g_mode, g_len = _find_kg(ctx, ks, w_i0, a_i0, a_cond, allow_small=True) if not a_vec and w_i0 is not None else (None, 0, ctx.lanes)
  return QAccSpec(ctx, w, a, w_i0, a_i0, a_cond, a_vec, k_g, g_mode, g_len), qacc
def _emit_qacc_op(ctx:MinCtx, u:UOp, raw_buf:UOp|None=None) -> UOp|None:
  if ctx.dt not in _I_OP: return None
  if raw_buf is None and (dkey:=("qacc", u)) in ctx.consts: return ctx.consts[dkey]
  if (up:=_unpack_qacc(ctx, u, raw_buf)) is None: return None
  shift, cuts, sums, rest = up
  if not sums: return None if raw_buf is not None else _qacc_simple(ctx, rest, shift, ("qacc", u))
  if len(sums) != 1 or (r0:=sums[0]).arg[0] is not Ops.ADD or not all(map(_is_const_rng, ks:=list(r0.src[1:]))): return None
  if (mb:=_match_qacc_body(ctx, r0, ks, rest, shift, cuts, raw_buf, ("qacc", u))) is None: return None
  if mb[0] == "done": return mb[1]
  w, w_i0, a_cond, a, one = mb
  if (a is None or a.dtype != ctx.dt or (bi:=_extract_bias(ctx, rest)) is None
      or (built:=_build_qacc_spec(ctx, ks, w, w_i0, a_cond, a, bi[0], bi[1])) is None): return None
  (sp, qacc), total, add = built, prod(_rlen(k) for k in ks), abs(bi[0])
  if (cuts is None and total * one + add > ctx.max_acc(add, shift, raw_buf is not None)) or bool(cuts):
    return (None if raw_buf is not None or (res:=_qacc_split(sp, qacc, ks, cuts, one, add, bi[1], shift)) is None
            else _qacc_finish(ctx, res[0], shift, None, ("qacc", u), res[1], res[2], res[3]))
  return _qacc_finish(ctx, _qacc_emit(sp, qacc, ks), shift, raw_buf, ("qacc", u))
def _parse_max_reduce(ctx:MinCtx, r:UOp) -> tuple[UOp, list[UOp], UOp|None, UOp]|None:
  if ctx.dt not in _I_OP or r.arg[0] is not Ops.MAX or ctx.lane not in r.ranges: return None
  x, ks, cond = _strip(r.src[0]), list(r.src[1:]), None
  if x.op is Ops.WHERE and _cval(x.src[2]) == ctx.lo:
    cond, x = x.src[0], _strip(x.src[1])
    if x.op is Ops.WHERE and _cval(x.src[2]) == 0 and x.src[1].op is Ops.INDEX: cond, x = (cond if cond is x.src[0] else cond & x.src[0]), x.src[1]
  if x.op is not Ops.INDEX or x.dtype != ctx.dt or not all(map(_is_const_rng, ks)) or _index_step(x.src[1].get_idx(), ctx.lane) != 1: return None
  if (valid:=x.src[1].get_valid()) is not _TRUE: cond = valid if cond is None else (cond if cond is valid else cond & valid)
  return (None if (cond is not None and ctx.lane in cond.ranges) or (idx0:=x.src[1].get_idx().substitute(ctx.zero)).divides(ctx.lanes) is None
          else (x, ks, cond, idx0))
def _emit_max_reduce(ctx:MinCtx, r:UOp) -> UOp|None:
  if (pm:=_parse_max_reduce(ctx, r)) is None or prod(_rlen(k) for k in pm[1]) > 25: return None
  x, ks, cond, idx0 = pm
  vlo, z_ks, ins = ctx.const_vec(ctx.lo), {k: k.const_like(0) for k in ks}, _inside_cond(cond, ks)
  def _unroll(dep:UOp|None, guarded:bool) -> UOp:
    acc_u: UOp|None = None
    src_b = x.src[0] if dep is None else x.src[0].after(dep)
    for vals in itertools.product(*(range(_rlen(k)) for k in ks)):
      sub = {k: k.const_like(v) for k, v in zip(ks, vals)}
      if (c:=_sub_cond(cond, sub) if guarded else None) is _FALSE: continue
      iv = graph_rewrite(uop_given_valid(ins, idx0.substitute(sub)) if not guarded and ins is not None else idx0.substitute(sub), sym)
      vx = _at(src_b, iv).ins(PIEOps.VLD, *([c, vlo] if c is not None else []), dtype=ctx.dt)
      acc_u = vx if acc_u is None and c is None else (vlo if acc_u is None else acc_u).ins(PIEOps.VMAX, vx, dtype=ctx.dt)
    return vlo if acc_u is None else acc_u
  if ins is None: return _unroll(None, True)
  acc = UOp.alloc((ctx.lanes,), ctx.dt, next(ctx.slot), AddrSpace.REG)
  def _st(d:UOp, g:bool) -> UOp: return _at(acc.after(d)).ins(PIEOps.VST, _unroll(d, g), dtype=dtypes.void)
  done = _wrap_if(UOp(Ops.NOOP), ins, lambda ib: _st(ib, False), lambda ie: _st(ie, True), idx0.substitute(z_ks))
  return _at(acc.after(done)).ins(PIEOps.VLD, dtype=ctx.dt)
def _bin(ctx:MinCtx, op:PIEOps, a:UOp, b:UOp, signed:bool=True) -> UOp|None:
  if (signed and ctx.dt not in _I_OP) or (ctx.lane not in a.ranges|b.ranges and not (_is_pie(a) or _is_pie(b))): return None
  if signed and not all(ctx.fits(s) or s.op in (Ops.SHR, Ops.WHERE) or _is_pie(s) for s in (a, b)): return None
  return va.ins(op, vb, dtype=ctx.dt) if (va:=_sel_vec(ctx, a)) is not None and (vb:=_sel_vec(ctx, b)) is not None else None
def _shl(ctx:MinCtx, a:UOp, b:UOp) -> UOp|None:
  if ctx.dt not in _I_OP or (c:=_cval(b)) is None or not 0 <= c <= 8 or (ctx.lane not in a.ranges and not _is_pie(a)): return None
  if (v:=_sel_vec(ctx, a)) is None: return None
  for _ in range(c): v = v.ins(PIEOps.VADDS, v, dtype=ctx.dt)
  return v
def _emit_where(ctx:MinCtx, cmp_op:PIEOps, a:UOp, b:UOp, t:UOp, f:UOp) -> UOp|None:
  if ctx.lane not in a.ranges|b.ranges|t.ranges|f.ranges and not any(_is_pie(x) for x in (a, b, t, f)): return None
  cdt = dtypes.int8 if ctx.dt == dtypes.uint8 else ctx.dt
  if None in (vs:=[_sel_vec(ctx, a, cdt), _sel_vec(ctx, b, cdt), _sel_vec(ctx, t), _sel_vec(ctx, f)]): return None
  m, vt, vf = unwrap(vs[0]).ins(cmp_op, unwrap(vs[1]), dtype=cdt), unwrap(vs[2]), unwrap(vs[3])
  return vt.ins(PIEOps.VAND, m, dtype=ctx.dt).ins(PIEOps.VOR, vf.ins(PIEOps.VAND, m.ins(PIEOps.VNOT, dtype=cdt), dtype=ctx.dt), dtype=ctx.dt)
pm_emit = PatternMatcher([
  *[(UPat(Ops.WHERE, _W_OP, src=(UPat(op, src=(_A, _B)), UPat.var("t"), UPat.var("f"))),
     lambda ctx, a, b, t, f, p=p: _emit_where(ctx, p, a, b, t, f)) for op, p in ((Ops.CMPLT, PIEOps.VCMPLT), (Ops.CMPEQ, PIEOps.VCMPEQ))],
  (UPat(Ops.REDUCE, _W_OP, name="r"), _emit_max_reduce),
  (UPat((Ops.SHR, Ops.ADD, Ops.MUL), _W_OP, name="u"),
   lambda ctx, u: _emit_qacc_op(ctx, u) if ctx.lane in u.ranges or any(_is_pie(x) for x in u.toposort()) else None),
  (UPat(Ops.ADD, _W_OP, src=[_A, UPat(Ops.MUL, src=(_B, _C))]), lambda ctx, a, b, c: _bin(ctx, PIEOps.VSUBS, a, b) if _cval(c) == -1 else None),
  (UPat(Ops.MAX, _W_OP, src=(_A ^ -1, _B ^ -1)).or_casted() ^ -1, lambda ctx, a, b: _bin(ctx, PIEOps.VMIN, a, b)),
  (UPat(Ops.MAX, _W_OP, src=[_A ^ -1, _B]).or_casted() ^ -1,
   lambda ctx, a, b: _bin(ctx, PIEOps.VMIN, a, UOp.const(~c, ctx.dt)) if (c:=_cval(b)) is not None and ctx.lo <= ~c <= ctx.hi else None),
  *[(UPat(op, _W_OP, src=(_A, _B)), lambda ctx, a, b, p=p, s=s: _bin(ctx, p, a, b, s))
    for op, p, s in ((Ops.ADD, PIEOps.VADDS, True), (Ops.MAX, PIEOps.VMAX, True),
                     (Ops.AND, PIEOps.VAND, False), (Ops.OR, PIEOps.VOR, False), (Ops.XOR, PIEOps.VXOR, False))],
  (UPat(Ops.SHL, _W_OP, src=(_A, _B)), _shl),
])

# ***** 5. LinearScanRegallocContext + Xtensa LX7 PIE ASM table *****

class MinLinearContext(LinearContext):
  def __init__(self, ren, uops:list[UOp]):
    super().__init__(ren, uops)
    self.spill_buf = UOp._buffer(0, dtypes.int8, max((u.arg.slot for u in uops if u.op in {Ops.BUFFER, Ops.PARAM}), default=-1) + 1, AddrSpace.REG)
  def assign_spill_slot(self, r:UOp) -> int:
    self.stack_size += LANES
    return self.stack_size - LANES
  def insert_linearized(self, uops:list[UOp]) -> list[UOp]:
    if self.stack_size == 0: return uops
    buf = UOp._buffer(self.stack_size, dtypes.int8, self.spill_buf.arg.slot, AddrSpace.REG)
    return [buf, *(u.substitute({self.spill_buf: buf}) for u in uops)]

def _alloc_vreg(ctx:MinLinearContext, x:UOp) -> tuple[UOp, list[UOp]]|None:
  if not _is_pie(x): return None
  code = x.body.arg.code
  r = (vreg(next(ctx.vregs), x.dtype, Q),) if code in Q_DEF_OPS else (
    (QACC, Q[5], Q[6], Q[7]) if code is PIEOps.QSPLIT else ((QACC,) if code in QACC_DEF_OPS else None))
  return None if r is None else (nx:=x.src[1].ins(code, *x.src[2:], dtype=x.dtype, regs=r), [nx])
pm_pre_regalloc = PatternMatcher([(UPat(Ops.CALL, name="x"), _alloc_vreg)])
pm_regalloc = PatternMatcher([(UPat({Ops.CALL, Ops.RANGE, Ops.END}, name="x"), regalloc_rewrite)])
def _asm(ins:str, ops:str="", mem:bool=True) -> str: return f'__asm__ volatile("{ins}" : : {ops}{_MEM if mem else ""});'
def _if_c(a:dict[int, str], idx:int, body:str, els:str="") -> str:
  return body if idx not in a else (f'if ({a[idx]}) {body} else {els}' if els else f'if ({a[idx]}) {body}')
def _rep_asm(body:list[str], n:int, cnt_op:str="%[cnt]") -> tuple[list[str], int]:
  return (([], 0) if n <= 0 else (body, 0) if n == 1 else ([f"loopgtz {cnt_op}, 1f", *body, "1:"], n))
def _cdef(name:str, body:str) -> str:
  return f"#ifndef __{name}_DEF\n#define __{name}_DEF\nstatic __attribute__((noinline)) void {body}\n#endif"
def _qsp_lines(q0:str, q1:str, q2:str, h_inc:int) -> list[str]:
  return ["ee.st.qacc_l.l.128.ip %[vp], 16", "ee.st.qacc_h.l.128.ip %[vp], -16", "rur.qacc_l_4 %[t0]", "rur.qacc_h_4 %[t1]",
          f"ee.srcmb.s8.qacc {q0}, %[s12], 0", f"ee.vst.128.ip {q0}, %[h], {h_inc}", "and %[t0], %[t0], %[mk]", "and %[t1], %[t1], %[mk]",
          f"ee.vld.128.ip {q2}, %[m], 0", f"ee.vld.128.ip {q0}, %[vp], 16", f"ee.vld.128.ip {q1}, %[vp], -16",
          f"ee.andq {q0}, {q0}, {q2}", f"ee.andq {q1}, {q1}, {q2}", f"ee.vst.128.ip {q0}, %[vp], 16", f"ee.vst.128.ip {q1}, %[vp], -16",
          "ee.ld.qacc_l.l.128.ip %[vp], 16", "ee.ld.qacc_h.l.128.ip %[vp], -16", "wur.qacc_l_4 %[t0]", "wur.qacc_h_4 %[t1]"]

_HELPERS = (
  ("__min_qpack8(", _cdef("MIN_QPACK8", (
    "__min_qpack8(unsigned *_o, const int *_a, int _d) { for (int _h = 0; _h < 2; _h++, _a += 4) {\n"
    "  unsigned _l[4], _u[4]; for (int _i = 0; _i < 4; _i++) { long long _x = (long long)_a[_i]+_d; _l[_i]=(unsigned)_x; _u[_i]=_x>>32&0xffu; }\n"
    "  _o[4*_h]=_l[0]; _o[4*_h+1]=_u[0]|_l[1]<<8; _o[4*_h+2]=_l[1]>>24|_u[1]<<8|_l[2]<<16;\n"
    "  _o[4*_h+3]=_l[2]>>16|_u[2]<<16|_l[3]<<24; _o[8+_h]=_l[3]>>8|_u[3]<<24; }}"))),
  ("__min_qpack16(", _cdef("MIN_QPACK16", (
    "__min_qpack16(unsigned *_o, const int *_a, int _d) { for (int _h = 0; _h < 2; _h++, _a += 8) {\n"
    "  unsigned _v0=_a[0]+_d,_v1=_a[1]+_d,_v2=_a[2]+_d,_v3=_a[3]+_d,_v4=_a[4]+_d,_v5=_a[5]+_d,_v6=_a[6]+_d,_v7=_a[7]+_d;\n"
    "  _o[4*_h]=(_v0&0xfffffu)|_v1<<20; _o[4*_h+1]=(_v1>>12&0xffu)|(_v2&0xfffffu)<<8|_v3<<28;\n"
    "  _o[4*_h+2]=(_v3>>4&0xffffu)|_v4<<16; _o[4*_h+3]=(_v4>>16&0xfu)|(_v5&0xfffffu)<<4|_v6<<24; _o[8+_h]=(_v6>>8&0xfffu)|_v7<<12; }}"))),
  ("__min_qsplit(", _cdef("MIN_QSPLIT", (
    "__min_qsplit(void *_h, const void *_m) { unsigned _v[8] __attribute__((aligned(16))), *_p = _v; int _a, _b;\n"
    f'  __asm__ volatile("{_NL.join(_qsp_lines("q5", "q6", "q7", 0))}" : [vp]"+r"(_p), [t0]"=&r"(_a), [t1]"=&r"(_b) '
    f': [h]"r"(_h), [m]"r"(_m), [s12]"r"({LOW_BITS}), [mk]"r"(0xfff00f) : "memory"); }}'))),
)
def _qsplit_asm(u:UOp, a:dict[int, str]) -> str: return f'if ({a[3]} < {unwrap(_cval(u.src[5]))}) __min_qsplit({a[1]}, {a[2]});'
def _qpack_asm(u:UOp, a:dict[int, str]) -> str:
  return _if_c(a, 4, f"{ {8: '__min_qpack8', 16: '__min_qpack16'}[unwrap(_cval(u.src[4]))] }({a[0]}, {a[1]}, {a[2]});")
def _qjoin_asm(u:UOp, a:dict[int, str]) -> str:
  qd, w0, w1, shift, cuts = _q(u), _q(u.src[6]), _q(u.src[7]), unwrap(_cval(u.src[4])), unwrap(_cval(u.src[5]))
  low, reps = min(shift, LOW_BITS), 1 << max(0, LOW_BITS - min(shift, LOW_BITS) - 6)
  step = ([f"ee.vmulas.s8.qacc.ld.ip {w0}, %0, 16, {w0}, {w1}"] if reps == 1
          else [*([f"ee.vmulas.s8.qacc {w0}, {w1}"] * reps), f"ee.vld.128.ip {w0}, %0, 16"])
  lines = [f"ee.srcmb.s8.qacc {w0}, %1, 0", f"ee.vld.128.ip {w1}, %2, 0", f"ee.vld.128.ip {w0}, %0, 16",
           *(["loopgtz %3, 1f", *step, "1:"] if cuts > 1 else []), *([f"ee.vmulas.s8.qacc {w0}, {w1}"] * reps), f"ee.srcmb.s8.qacc {qd}, %4, 0"]
  return (f'{{{{ const void *_h = {a[1]}; __asm__ volatile("{_NL.join(lines)}" : "+r"(_h) '
          f': "r"({low}), "r"({a[2]}), "r"({cuts - 1}), "r"({shift - low}) : "memory"); }}}}')
def _vld_asm(u:UOp, a:dict[int, str]) -> str:
  ld = _asm(f"ee.vld.128.ip {_q(u)}, %0, 0", f'"r"({a[0]}), "m"(*(const char(*)[16])({a[0]}))', mem=False)
  if 1 not in a: return ld
  q3 = _q(u.src[3]) if len(u.src) > 3 and u.src[3].dtype != dtypes.void else None
  els = _asm(f"ee.orq {_q(u)}, {q3}, {q3}" if q3 else f"ee.zero.q {_q(u)}", mem=False)
  return f'if ({a[1]}) {{{{ {ld} }}}} else {{{{ {els} }}}}'
def _vldu_asm(u:UOp, a:dict[int, str]) -> str:
  qd, qt = _q(u), _q(u.src[3]) if _q(u.src[3]) != _q(u) else _q(u.src[2])
  end_i, extra = ("add %[e], %[p], %[n]", f', [n]"r"({a[3]})') if 3 in a else ("addi %[e], %[p], 15", "")
  ins = f"{end_i}\\nee.ld.128.usar.ip {qd}, %[p], 0\\nee.vld.128.ip {qt}, %[e], 0\\nee.src.q {qd}, {qd}, {qt}"
  return f'{{{{ const void *_p = {a[0]}; void *_e; __asm__ volatile("{ins}" : [e]"=&r"(_e) : [p]"r"(_p), "m"(*(const char(*)[16])_p){extra}); }}}}'
def _vldbc_asm(u:UOp, a:dict[int, str]) -> str:
  ld = _asm(f"ee.vldbc.{8 * u.dtype.itemsize}.ip {_q(u)}, %0, 0", f'"r"({a[0]}), "m"(*(const char(*)[2])({a[0]}))', mem=False)
  return _if_c(a, 1, f"{{{{ {ld} }}}}", f"{{{{ {_asm(f'ee.zero.q {_q(u)}', mem=False)} }}}}")
def _qmac_asm(u:UOp, a:dict[int, str]) -> str:
  if len(u.src) == 4: return _asm(f"ee.vmulas.{_s(u.src[2].dtype)}.qacc {_q(u.src[2])}, {_q(u.src[3])}", mem=False)
  qw, qa, kind, dt = _q(u.src[5]), _q(u.src[6]), unwrap(_cval(u.src[7])), u.src[5].dtype
  if kind == 2:
    ins = (f"addi %[e], %[a], 15\\nee.ld.128.usar.ip {qa}, %[a], 0\\nee.vld.128.ip {qw}, %[e], 0\\nee.src.q {qa}, {qa}, {qw}"
           f"\\nee.vld.128.ip {qw}, %[w], 0\\nee.vmulas.{_s(dt)}.qacc {qw}, {qa}")
    return (f'if ({a[3]}) {{{{ void *_e; __asm__ volatile("{ins}" : [e]"=&r"(_e) '
            f': [w]"r"({a[1]}), [a]"r"({a[2]}), "m"(*(const char(*)[16])({a[1]})), "m"(*(const char(*)[16])({a[2]}))); }}}}')
  ld_a = {1: f"ee.vld.128.ip {qa}, %1, 0", 0: f"ee.vldbc.{8 * dt.itemsize}.ip {qa}, %1, 0"}[kind]
  ops = f'"r"({a[1]}), "r"({a[2]}), "m"(*(const char(*)[16])({a[1]}))'
  return f'if ({a[3]}) {{{{ {_asm(_NL.join((f"ee.vld.128.ip {qw}, %0, 0", ld_a, f"ee.vmulas.{_s(dt)}.qacc {qw}, {qa}")), ops, mem=False)} }}}}'
def _amac_asm(u:UOp, a:dict[int, str]) -> str:
  if len(u.src) == 4: return _asm(f"ee.vmulas.{_s(u.src[2].dtype)}.accx {_q(u.src[2])}, {_q(u.src[3])}", mem=False)
  q0, q1, n, st = _q(u.src[4]), _q(u.src[5]), unwrap(_cval(u.src[6])), _s(u.src[4].dtype)
  mid, cnt = _rep_asm([f"ee.vmulas.{st}.accx.ld.ip {q0}, %[a], 16, {q0}, {q1}", f"ee.vld.128.ip {q1}, %[b], 16"], n - 1)
  lines = [f"ee.vld.128.ip {q0}, %[a], 16", f"ee.vld.128.ip {q1}, %[b], 16", *mid, f"ee.vmulas.{st}.accx {q0}, {q1}"]
  return (f'{{{{ const void *_a = {a[1]}, *_b = {a[2]}; __asm__ volatile("{_NL.join(lines)}" '
          f': [a]"+r"(_a), [b]"+r"(_b) {f": [cnt]{chr(34)}r{chr(34)}({cnt})" if cnt else ":"}); }}}}')
def _qtap_asm(u:UOp, a:dict[int, str]) -> str:
  a0, a1, w0, w1, st = _q(u.src[4]), _q(u.src[5]), _q(u.src[6]), _q(u.src[7]), _s(u.src[4].dtype)
  n_t, sb = unwrap(_cval(u.src[8])), unwrap(_cval(u.src[9]))
  sfx, stp, s_op = ("ip", str(sb), "") if -496 <= sb <= 496 and sb % 16 == 0 else ("xp", "%[s]", f'[s]"r"({sb})')
  qs = ((a0, w0), (a1, w1))
  lines = [*(s for qa, qw in qs for s in (f"ee.vld.128.{sfx} {qa}, %[a], {stp}", f"ee.vld.128.ip {qw}, %[w], 16")),
           *(s for i in range(n_t - 2) for qa, qw in (qs[i & 1],) for s in
             (f"ee.vmulas.{st}.qacc.ld.{sfx} {qa}, %[a], {stp}, {qa}, {qw}", f"ee.vld.128.ip {qw}, %[w], 16")),
           *(f"ee.vmulas.{st}.qacc {qs[i & 1][0]}, {qs[i & 1][1]}" for i in (n_t - 2, n_t - 1))]
  return f'{{{{ const void *_w = {a[1]}, *_a = {a[2]}; __asm__ volatile("{_NL.join(lines)}" : [w]"+r"(_w), [a]"+r"(_a) : {s_op}); }}}}'
def _vsmulas_qsplit_asm(u:UOp, a:dict[int, str], qa:str, w0:str, w1:str, vsm:list[str], n_reps:int, plain:Callable) -> str:
  cut_c, sc, qsp = _cval(u.src[10]), unwrap(_cval(u.src[11])), _qsp_lines(qa, w0, w1, 16)
  do_tail = cut_c is not None and (cut_c + n_reps - 1) < sc
  lp, cnt = _rep_asm([*vsm, *qsp], n_reps if do_tail else n_reps - 1)
  tail = f' if (({a[9]} + {n_reps - 1}) < {sc}) __min_qsplit(_h, {a[8]});' if cut_c is None and n_reps - 1 < sc else ""
  c_op, lines = (f'[cnt]"r"({cnt}), ' if cnt else ""), [*lp, *([] if do_tail else vsm)]
  fused = (f'{{{{ const void *_w = {a[1]}, *_a = {a[2]}; void *_h = {a[7]}; unsigned _v[8] __attribute__((aligned(16))), *_p = _v; int _t0, _t1; '
           f'__asm__ volatile("{_NL.join(lines)}" : [w]"+r"(_w), [a]"+r"(_a), [vp]"+r"(_p), [h]"+r"(_h), [t0]"=&r"(_t0), [t1]"=&r"(_t1) '
           f': {c_op}[m]"r"({a[8]}), [s12]"r"({LOW_BITS}), [mk]"r"(0xfff00f) : "memory");{tail} }}}}')
  z_loop = (f'{{{{ signed char *_hz = (signed char*)({a[7]}); __asm__ volatile("ee.zero.q {qa}" : : : "memory"); '
            f'for (int _zi = 0; _zi < {n_reps} && ({a[9]} + _zi) < {sc}; _zi++) '
            f'__asm__ volatile("ee.vst.128.ip {qa}, %0, 16" : "+r"(_hz) : : "memory"); }}}}')
  return _if_c(a, 11, fused if lp or tail else plain(vsm), z_loop)
def _vsmulas_asm(u:UOp, a:dict[int, str]) -> str:
  qa, w0, w1, cfg, dt = _q(u.src[4]), _q(u.src[5]), _q(u.src[6]), unwrap(_cval(u.src[7])), u.src[4].dtype
  g_mode, g, n_reps, st, ws, lanes = cfg >> 24, (cfg >> 16) & 0xff, cfg & 0xffff, _s(dt), (w0, w1), LANES // dt.itemsize
  w_ld = [f"ee.vld.128.ip {w0}, %[w], 16", f"ee.vld.128.ip {w1}, %[w], 16"]
  def macs(k:int, ll:bool=False) -> list[str]:
    return [f"ee.vsmulas.{st}.qacc{f'.ld.incp {ws[i%2]}, %[w], ' if (ll or i+2 < k) else ' '}{ws[i%2]}, {qa}, {i}" for i in range(k)]
  def _plain(lines:list[str], cnt:int=0) -> str:
    e_d, e_o = (' void *_e;', ', [e]"=&r"(_e)') if g_mode == 2 else ("", "")
    return (f'{{{{ const void *_w = {a[1]}, *_a = {a[2]};{e_d} __asm__ volatile("{_NL.join(lines)}" '
            f': [w]"+r"(_w), [a]"+r"(_a){e_o} {f": [cnt]{chr(34)}r{chr(34)}({cnt})" if cnt else ":"}); }}}}')
  if g_mode == 2 and len(u.src) < 12:
    n_full, rem = divmod(g * n_reps, lanes)
    def u_blk(k:int, adv:int) -> list[str]:
      return [f"addi %[e], %[a], {k * dt.itemsize - 1}", f"ee.ld.128.usar.ip {qa}, %[a], {adv}",
              f"ee.vld.128.ip {w0}, %[e], 0", f"ee.src.q {qa}, {qa}, {w0}", *w_ld[:min(k, 2)], *macs(k)]
    lp, cnt = _rep_asm(u_blk(lanes, 16 if (n_full > 1 or rem) else 0), n_full)
    return _if_c(a, 7, _plain([*lp, *(u_blk(rem, 0) if rem else [])], cnt))
  ld_a = f"ee.vld.l.64.ip {qa}, %[a], 8" if g_mode == 1 else f"ee.vld.128.ip {qa}, %[a], 16"
  if len(u.src) >= 12: return _vsmulas_qsplit_asm(u, a, qa, w0, w1, [ld_a, *w_ld, *macs(g)], n_reps, _plain)
  lp, cnt = _rep_asm([*macs(g, True)[:-1], f"ee.vsmulas.{st}.qacc.ld.incp {qa}, %[a], {w1}, {qa}, {g - 1}", w_ld[1]] if g_mode == 0
                     else [*macs(g, True), ld_a], n_reps - 1)
  return _if_c(a, 7, _plain([ld_a, *w_ld, *lp, *macs(g)], cnt))
def _vst_asm(u:UOp, a:dict[int, str]) -> str:
  qv, st128, ro, rt = _q(u.src[2]), f"ee.vst.128.ip {_q(u.src[2])}, %0, 0", '"r"(_o)', '"r"(_t)'
  if len(u.src) >= 6 and (u.src[4] in Q or vdef(u.src[4]) is not None):
    qt, qs = _q(u.src[4]), _q(u.src[5])
    fast = _asm(f"ee.orq {qt}, {qv}, {qv}\\nee.vunzip.8 {qt}, {qs}\\nee.vst.l.64.ip {qt}, %0, 0", ro)
    st_t = _asm(st128, rt)
    return (f'{{{{ signed char *_o = (signed char*)({a[0]}); int _n = {a[2]}; if (_n == 8 && ((unsigned)_o & 7) == 0) {{{{ {fast} }}}} else {{{{ '
            f'short _t[8] __attribute__((aligned(16))); {st_t} for (int _i = 0; _i < _n; _i++) _o[_i] = (signed char)_t[_i]; }}}} }}}}')
  if 2 not in a: return _asm(st128, f'"r"({a[0]})')
  return (f'{{{{ void *_o = {a[0]}; int _n = ({a[2]}) * {u.src[2].dtype.itemsize}; if ((((unsigned)_o | (unsigned)_n) & 7) == 0) {{{{ '
          f'if (_n) __asm__ volatile("ee.vst.l.64.ip {qv}, %0, 8" : "+r"(_o) : : "memory"); '
          f'if (_n > 8) __asm__ volatile("ee.vst.h.64.ip {qv}, %0, 0" : "+r"(_o) : : "memory"); }}}} else {{{{ '
          f'signed char _t[16] __attribute__((aligned(16))); {_asm(st128, rt)} __builtin_memcpy(_o, _t, _n); }}}} }}}}')
def _vwide_asm(u:UOp, a:dict[int, str]) -> str:
  s0, s1, s2, s3 = _q(u.src[3]), _q(u.src[4]), _q(u.src[5]), _q(u.src[6])
  ins = _NL.join(["loopgtz %2, 1f", f"ee.vld.128.ip {s0}, %1, 16", f"ee.zero.q {s1}", f"ee.zero.q {s2}", f"ee.zero.q {s3}",
                  f"ee.vzip.8 {s0}, {s1}", f"ee.vzip.16 {s0}, {s2}", f"ee.vzip.16 {s1}, {s3}",
                  *(f"ee.vst.128.ip {q}, %0, 16" for q in (s0, s2, s1, s3)), "1:"])
  return f'{{{{ void *_o = {a[0]}; const void *_t = {a[1]}; int _n = 16; __asm__ volatile("{ins}" : "+r"(_o), "+r"(_t), "+r"(_n) : : "memory"); }}}}'
def _vext_asm(u:UOp, a:dict[int, str]) -> str:
  qd, (s0, s1) = _q(u), [q for q in (_q(u.src[i]) for i in range(2, 5)) if q != _q(u)][:2]
  fast = _asm(f"ee.vld.l.64.ip {qd}, %0, 0\\nee.zero.q {s1}\\nee.vcmp.lt.s8 {s0}, {qd}, {s1}\\nee.vzip.8 {qd}, {s0}", '"r"(_p)')
  slow = _asm(f"ee.vld.128.ip {qd}, %0, 0", '"r"(_t)')
  return (f'{{{{ const signed char *_p = (const signed char*)({a[0]}); if (((unsigned)_p & 7) == 0) {{{{ {fast} }}}} else {{{{ '
          f'short _t[8] __attribute__((aligned(16))); for (int _i = 0; _i < 8; _i++) _t[_i] = _p[_i]; {slow} }}}} }}}}')
def _vlut_asm(u:UOp, a:dict[int, str]) -> str:
  qd, vx = _q(u), _q(u.src[2])
  if u.dtype == dtypes.int16:
    v1, vc, sh = _q(u.src[3]), _q(u.src[4]), unwrap(_cval(u.src[9]))
    s0, s1, s2 = [q for q in (_q(u.src[i]) for i in range(5, 9)) if q != qd][:3]
    ins = _NL.join(["ssr %[sh]", f"ee.vmul.s16 {s0}, {vx}, {v1}", f"ee.vadds.s16 {s1}, {v1}, {v1}", f"ee.vadds.s16 {s0}, {s0}, {vc}",
                    "ssai 2", f"ee.vmul.s16 {s2}, {s0}, {v1}", f"ee.andq {s0}, {s0}, {s1}", f"ee.vcmp.eq.s16 {s0}, {s0}, {s1}",
                    *(f"ee.ldxq.32 {qd}, {s2}, %[t], {i}, {i}" for i in range(4)),
                    *(f"ee.ldxq.32 {s1}, {s2}, %[t], {i}, {i + 4}" for i in range(4)),
                    f"ee.vunzip.16 {qd}, {s1}", f"ee.xorq {s1}, {s1}, {qd}", f"ee.andq {s1}, {s1}, {s0}", f"ee.xorq {qd}, {qd}, {s1}"])
    return f'__asm__ volatile("{ins}" : : [t]"r"({a[0]}), [sh]"r"({sh}) : "memory");'
  s0, s1, s2, s3, s4 = [q for q in (_q(u.src[i]) for i in range(3, 9)) if q != qd][:5]
  return _asm(_NL.join([f"ee.orq {s0}, {vx}, {vx}", f"ee.zero.q {s1}", f"ee.vzip.8 {s0}, {s1}",
                        *(f"ee.ldxq.32 {(qd, s2, s3, s4)[i // 4]}, {(s0, s1)[i // 8]}, %0, {i % 4}, {i % 8}" for i in range(16)),
                        f"ee.vunzip.16 {qd}, {s2}", f"ee.vunzip.16 {s3}, {s4}", f"ee.vunzip.8 {qd}, {s3}"]), f'"r"({a[0]})')
def _qsums_asm(u:UOp, a:dict[int, str]) -> str:
  st_ins = "ee.st.qacc_l.l.128.ip %0, 16\\nee.st.qacc_h.l.128.ip %0, 16\\nee.st.qacc_l.h.32.ip %0, 4\\nee.st.qacc_h.h.32.ip %0, 0"
  body, step = {
    8: ('_s[0]=(int)_a; _s[1]=(int)((_b>>8)|(_c<<24)); _s[2]=(int)((_c>>16)|(_d<<16)); _s[3]=(int)((_d>>24)|(_e<<8));', 4),
    16: (('_s[0]=(int)(_a<<12)>>12; _s[1]=(int)((_a>>20|_b<<12)<<12)>>12; _s[2]=(int)(_b<<4)>>12; _s[3]=(int)((_b>>28|_c<<4)<<12)>>12; '
          '_s[4]=(int)((_c>>16|_d<<16)<<12)>>12; _s[5]=(int)(_d<<8)>>12; _s[6]=(int)((_d>>24|_e<<8)<<12)>>12; _s[7]=(int)_e>>12;'), 8),
  }[unwrap(_cval(u.src[3]))]
  return (f'{{{{ unsigned _v[10] __attribute__((aligned(16))), *_o = _v; int *_s = {a[1]}; '
          f'__asm__ volatile("{st_ins}" : "+r"(_o) : : "memory"); for (int _h = 0; _h < 2; _h++, _s += {step}) '
          f'{{{{ unsigned _a = _v[4*_h], _b = _v[4*_h+1], _c = _v[4*_h+2], _d = _v[4*_h+3], _e = _v[8+_h]; {body} }}}} }}}}')

_QINIT_INS = "ee.ld.qacc_l.l.128.ip %0, 16\\nee.ld.qacc_h.l.128.ip %0, 16\\nee.ld.qacc_l.h.32.ip %0, 4\\nee.ld.qacc_h.h.32.ip %0, -36"
ASM = {
  PIEOps.VLD: _vld_asm, PIEOps.VLD_U: _vldu_asm, PIEOps.VLDBC: _vldbc_asm, PIEOps.VEXT: _vext_asm, PIEOps.VST: _vst_asm,
  PIEOps.VWIDE: _vwide_asm, PIEOps.VLUT: _vlut_asm, PIEOps.QSUMS: _qsums_asm, PIEOps.QPACK: _qpack_asm,
  PIEOps.QINIT: lambda u, a: _asm(_QINIT_INS, f'"a"({a[0]}), "m"(*(const unsigned(*)[12])({a[0]}))', mem=False),
  PIEOps.QMAC: _qmac_asm, PIEOps.VSMULAS: _vsmulas_asm, PIEOps.QTAP: _qtap_asm, PIEOps.QSPLIT: _qsplit_asm, PIEOps.QJOIN: _qjoin_asm,
  PIEOps.VZERO: lambda u, a: _asm(f"ee.zero.q {_q(u)}", mem=False), PIEOps.QZERO: lambda u, a: _asm("ee.zero.qacc", mem=False),
  PIEOps.AZERO: lambda u, a: _asm("ee.zero.accx", mem=False), PIEOps.VNOT: lambda u, a: _asm(f"ee.notq {_q(u)}, {_q(u.src[1])}", mem=False),
  PIEOps.QREAD: lambda u, a: _asm(f"ee.srcmb.{_s(u.dtype)}.qacc {_q(u)}, %0, 0", f'"r"({a[1]})', mem=False), PIEOps.AMAC: _amac_asm,
  PIEOps.AREAD: lambda u, a: f'{{{{ int _v; __asm__ volatile("rur.accx_0 %0" : "=r"(_v)); *{a[1]} = _v; }}}}',
  PIEOps.IF_B: lambda u, a: f'if ({a[1]}) {{{{', PIEOps.IF_ELSE: lambda u, a: '}} else {{', PIEOps.IF_E: lambda u, a: '}}',
  **{op: (lambda mn: lambda u, a: _asm(f"{mn.format(_s(u.dtype))} {_q(u)}, {_q(u.src[1])}, {_q(u.src[2])}", mem=False))(mn)
     for op, mn in [(PIEOps.VADDS, "ee.vadds.{}"), (PIEOps.VSUBS, "ee.vsubs.{}"), (PIEOps.VMIN, "ee.vmin.{}"), (PIEOps.VMAX, "ee.vmax.{}"),
                    (PIEOps.VCMPLT, "ee.vcmp.lt.{}"), (PIEOps.VCMPEQ, "ee.vcmp.eq.{}"),
                    (PIEOps.VAND, "ee.andq"), (PIEOps.VOR, "ee.orq"), (PIEOps.VXOR, "ee.xorq")]},
}
def _missing(cur:set[UOp], srcs) -> list[UOp]:
  cur.update(extra:=list(dict.fromkeys(u for s in srcs if s not in cur for u in s.toposort(
    gate=lambda v: v not in cur and v.op not in {Ops.AFTER, Ops.END, Ops.RANGE, Ops.STORE, Ops.CALL, Ops.NATIVE}))))
  return extra
def _emit_pie(ctx:list[set[UOp]], x:UOp) -> tuple[UOp, list[UOp]]|None:
  if not _is_pie(x): return None
  if (code:=x.body.arg.code) is PIEOps.VSCRATCH: return UOp(Ops.NOOP), []
  if code in (PIEOps.IF_ELSE, PIEOps.IF_E) and len(ctx) > 1: ctx.pop()
  sargs = [(i, s) for i, s in enumerate(x.src[1:]) if s.dtype != dtypes.void and s.op not in {Ops.NOOP, Ops.END} and s not in Q and vdef(s) is None]
  extra = _missing(ctx[-1], [s for _, s in sargs])
  if code in (PIEOps.IF_B, PIEOps.IF_ELSE): ctx.append(ctx[-1].copy())
  stmt = UOp.native((ASM[code](x, {i: f"{{{k}}}" for k, (i, _) in enumerate(sargs)}),), dtype=dtypes.void, fmt=True).call(*(s for _, s in sargs))
  return (r if (r:=vdef(x)) is not None and r in Q else stmt), extra + [stmt]
def _sync_scope(ctx:list[set[UOp]], x:UOp) -> tuple[UOp, list[UOp]]|None:
  if x.op is Ops.END: del ctx[max(1, len(ctx) - sum(r.op is Ops.RANGE for r in x.src[1:])):]
  ex = _missing(ctx[-1], x.src) if len(ctx) > 1 and x.op not in {Ops.END, Ops.RANGE} else []
  ctx[-1].add(x)
  if x.op is Ops.RANGE: ctx.append(ctx[-1].copy())
  return (x, ex + [x]) if ex else None
pm_post_regalloc = PatternMatcher([(UPat(Ops.CALL, name="x"), _emit_pie), (UPat(tuple(Ops), name="x"), _sync_scope)])

# ***** 6. Thin Scheduler + Renderer *****

def _vdt_for(dt:DType, x:UOp) -> tuple[DType|None, Collection[UOp], bool]:
  vdt = (dt if dt in _V_OP else next((f.dtype for u in x.toposort() if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD for b in (_strip(u.src[0]),)
         for s in (b.src if b.op is Ops.MUL else (b,)) if (f:=_strip(s)).op is Ops.INDEX and f.dtype in _I_OP), None)
         if dt == dtypes.float32 else None)
  uops: Collection[UOp] = x.toposort() if vdt is not None and dt in _V_OP else ()
  ix_dts = {u.dtype for u in uops if u.op is Ops.INDEX}
  narrow = (bool(uops) and dt in (dtypes.int8, dtypes.uint8) and dtypes.int16 in ix_dts
            and not (ix_dts & {dtypes.int8, dtypes.uint8}) and not any(u.op is Ops.REDUCE for u in uops))
  return (dtypes.int16 if narrow else vdt), uops, narrow
def _has_accx(reds:list[UOp], vdt:DType, lanes:int) -> bool:
  return any(u.dtype == dtypes.int32 and all((f:=_strip(s)).op is Ops.INDEX and f.dtype == vdt for s in _strip(u.src[0]).src)
             and any(_is_const_rng(r) and _rlen(r) % lanes == 0 and all(_index_step(_strip(s).src[1].get_idx(), r) == 1
                     for s in _strip(u.src[0]).src) for r in u.src[1:]) for u in reds)
def _pick_upcast(k, st:UOp, vdt:DType, st_uops:Collection[UOp]) -> bool:
  lanes, out_idx = LANES // vdt.itemsize, st.src[0].src[1].get_idx()
  reds = [u for u in st.src[1].toposort() if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD and _strip(u.src[0]).op is Ops.MUL]
  has_accx = _has_accx(reds, vdt, lanes)
  w_idxs = [f.src[1].get_idx() for u in reds for s in _strip(u.src[0]).src if (f:=_strip(s)).op is Ops.INDEX and f.dtype == vdt]
  ew_idxs = [] if reds else [u.src[1].get_idx() for u in st_uops if u.op is Ops.INDEX and u.dtype == vdt]
  def w_ok(r:UOp) -> bool: return not has_accx or not w_idxs or any(_index_step(wi, r) == 1 for wi in w_idxs)
  preds = (lambda r: _rlen(r) % lanes == 0 and _index_step(out_idx, r) == 1 and w_ok(r),
           lambda r: _rlen(r) % lanes == 0 and any(_index_step(wi, r) == 1 for wi in w_idxs),
           lambda r: _rlen(r) > lanes // 4 and _index_step(out_idx, r) == 1 and w_ok(r)
           and (bool(reds) or all(r not in ei.ranges or _index_step(ei, r) == 1 for ei in ew_idxs)))
  if (pick:=next((i for p in preds for i in k.upcastable_dims() if _is_const_rng(k.rngs[i]) and p(k.rngs[i])), None)) is not None:
    if _rlen(k.rngs[pick]) % lanes != 0: k.apply_opt(Opt(OptOps.PADTO, pick, lanes))
    k.apply_opt(Opt(OptOps.SPLIT, pick, (lanes, AxisType.UPCAST)))
  return has_accx
def _optimize_min(k):
  k, st = k.copy(), next((u for u in k.ast.toposort() if u.op is Ops.STORE), None)
  if st is None or st.src[0].dtype not in (*_V_OP, dtypes.int32, dtypes.float32): return hand_coded_optimizations(k)
  vdt, st_uops, _ = _vdt_for(st.src[0].dtype, st.src[1])
  if st_uops and (any(u.op is Ops.REDUCE and dtypes.is_float(u.dtype) for u in st_uops) or (any(dtypes.is_float(u.dtype) for u in st_uops)
      and not any(u.op is Ops.REDUCE and u.dtype in (dtypes.int32, dtypes.int64) for u in st_uops))): vdt = None
  if not (_pick_upcast(k, st, vdt, st_uops) if vdt is not None else False) and not any(r.arg[0] is AxisType.UPCAST for r in k.rngs):
    return hand_coded_optimizations(k)
  has_up = any(r.arg[0] is AxisType.UPCAST for r in k.rngs)
  if has_up and len(k.ast.src) == 1: k = _tile_dcache(_outermost(k, functools.partial(_out_step, k)))
  if (nc:=k.ren.global_max[0]) > 1 and prod(s for s in k.full_shape if isinstance(s, int)) >= MULTICORE_MIN_WORK:
    if cands:=[i for i in k.upcastable_dims() if k.rngs[i].arg[0] is not AxisType.UPCAST and _rlen(k.rngs[i]) >= nc]:
      k.apply_opt(Opt(OptOps.SPLIT, max(cands, key=lambda i: _rlen(k.rngs[i])), (nc, AxisType.GLOBAL, True)))
  return k
def _accx_body(ctx:dict, base:UOp, f0:UOp, f1:UOp, k_in:UOp, sub_o:dict, dt:DType, lanes:int, n_v:int, gd:tuple[UOp, ...]) -> UOp:
  i0, i1 = (graph_rewrite(f.src[1].get_idx().substitute(sub_o | {k_in: k_in.const_like(0)}), sym) for f in (f0, f1))
  if n_v >= 2 and i0.divides(lanes) is not None and i1.divides(lanes) is not None:
    return base.ins(PIEOps.AMAC, _at(f0.src[0], i0), _at(f1.src[0], i1), *_scratch(2, base, dt=dt), _c32(n_v), dtype=dtypes.void)
  kv = UOp.range(n_v, next(ctx["axis"]))
  def _vld(f:UOp) -> UOp:
    idx, buf = graph_rewrite(f.src[1].get_idx().substitute(sub_o | {k_in: kv * lanes}), sym, name="accx_idx"), f.src[0].after(*gd) if gd else f.src[0]
    return _at(buf, idx).ins(PIEOps.VLD, dtype=dt) if idx.divides(lanes) is not None else _at(buf, idx).ins(
      PIEOps.VLD_U, *_scratch(2, idx, *gd, dt=dt), dtype=dt)
  return base.ins(PIEOps.AMAC, _vld(f0), _vld(f1), dtype=dtypes.void).end(kv)
def _emit_accx_dot(ctx:dict, end:UOp, o:UOp, x_raw:UOp, lane:UOp|None) -> UOp|None:
  reduces = [u for u in x_raw.toposort() if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD]
  if len(reduces) != 1 or (r:=reduces[0]).dtype != dtypes.int32 or (mul:=_strip(r.src[0])).op is not Ops.MUL: return None
  if not all(map(_is_const_rng, ks:=list(r.src[1:]))) or any(_strip(s).op is not Ops.INDEX for s in mul.src): return None
  f0, f1 = (_strip(s) for s in mul.src)
  if (dt:=f0.dtype) not in _I_OP or f1.dtype != dt: return None
  lanes, cs = LANES // dt.itemsize, [v for f in (f0, f1) if (v:=f.src[1].get_valid()) is not _TRUE]
  k_in = next((k for k in ks if _rlen(k) % lanes == 0 and all(_index_step(f.src[1].get_idx(), k) == 1 for f in (f0, f1))), None)
  if k_in is None or any(k_in in c.ranges for c in cs): return None
  c_all, outer_ks, n_v = _and_all(list(dict.fromkeys(cs))), [k for k in ks if k is not k_in], _rlen(k_in) // lanes
  sub_l = {lane: UOp.range(_rlen(lane), next(ctx["axis"]))} if lane is not None else {}
  sub_o = {**sub_l, **{k: UOp.range(_rlen(k), next(ctx["axis"])) for k in outer_ks}}
  acc_buf = UOp.alloc((1,), dtypes.int32, next(ctx["slot"]), AddrSpace.REG)
  end_rngs = (*sub_l.values(), *(rr for rr in end.src[1:] if rr is not lane))
  az = UOp(Ops.NOOP).ins(PIEOps.AZERO, *end_rngs, dtype=dtypes.void)
  mac = (_wrap_if(az, c_all.substitute(sub_o), lambda ib: _accx_body(ctx, ib, f0, f1, k_in, sub_o, dt, lanes, n_v, (ib,)),
                  None, *(sub_o[k] for k in outer_ks)) if c_all is not None else
         _accx_body(ctx, az, f0, f1, k_in, sub_o, dt, lanes, n_v, ())).end(*(sub_o[k] for k in outer_ks))
  return o.substitute(sub_l).store(x_raw.substitute({r: _at(acc_buf.after(mac.ins(PIEOps.AREAD, _at(acc_buf), dtype=dtypes.void))),
                                                     **sub_l})).end(*end_rngs)
def _store_n_val(ov:UOp, lane:UOp, lanes:int) -> UOp|None:
  if ov is _TRUE: return _c32(lanes)
  return (graph_rewrite((ov.src[1] - ov.src[0].substitute({lane: lane.const_like(0)})).minimum(lanes), sym)
          if ov.op is Ops.CMPLT and _index_step(ov.src[0], lane) == 1 and lane not in ov.src[1].ranges else None)
def _lower_vec_store(ctx:dict, o:UOp, x:UOp, lane:UOp, vdt:DType, narrow_i16:bool, rem:list[UOp], canon:Callable[[UOp], UOp]) -> UOp|None:
  idx, ov, lanes = graph_rewrite(o.src[1].get_idx(), sym, name="idx"), o.src[1].get_valid(), LANES // vdt.itemsize
  if o.dtype not in _V_OP or _index_step(idx, lane) != 1 or (n_val:=_store_n_val(ov, lane, lanes)) is None: return None
  idx0 = graph_rewrite(idx.substitute({lane: lane.const_like(0)}), sym, name="o_idx0")
  def _emit_split(val:UOp, guards:tuple[UOp, ...]=(), gd:UOp|None=None, depth:int=0) -> UOp|None:
    mctx = MinCtx(lane, vdt, ctx["axis"], ctx["slot"], ov, guards, gd, n_val)
    if (vx:=_sel_vec(mctx, _unwrap_clamp(mctx, vc:=canon(val)))) is not None:
      tail = [n_val, *_scratch(2, vx, dt=dtypes.int16)] if narrow_i16 else ([n_val] if ov is not _TRUE or idx0.divides(lanes) is None else [])
      return _at(o.src[0], idx0).ins(PIEOps.VST, vx, *tail, *mctx.gd, dtype=dtypes.void)
    if depth >= 3: return None
    red_rngs = {r for u in vc.toposort() if u.op is Ops.REDUCE for r in u.src[1:]}
    w = next((u for u in reversed(vc.toposort()) if u.op is Ops.WHERE
              and (_cval(u.src[2]) not in (0, o.dtype.min) or (_cval(u.src[2]) == 0 and lane in u.src[1].ranges and bool(red_rngs)))
              and lane not in u.src[0].ranges and not (u.src[0].ranges.keys() & red_rngs)), None)
    if w is None: return None
    ib = UOp(Ops.NOOP).ins(PIEOps.IF_B, w.src[0], *([gd] if gd is not None else rem), dtype=dtypes.void)
    ws = [u for u in vc.toposort() if u.op is Ops.WHERE and u.src[0] is w.src[0]]
    if (st0:=_emit_split(vc.substitute({u: u.src[1] for u in ws}), (*guards, w.src[0]), ib, depth + 1)) is None: return None
    ie = ib.ins(PIEOps.IF_ELSE, st0, dtype=dtypes.void)
    st1 = _emit_split(vc.substitute({u: u.src[2] for u in ws}), (*guards, w.src[0].logical_not()), ie, depth + 1)
    return None if st1 is None else ie.ins(PIEOps.IF_E, st1, dtype=dtypes.void)
  return st.end(*rem) if (st:=_emit_split(x)) is not None else None
def _lower_qacc_scalar(ctx:dict, o:UOp, xc:UOp, lane:UOp, vdt:DType, rem:list[UOp]) -> UOp|None:
  mctx, loop_lane = MinCtx(lane, vdt, ctx["axis"], ctx["slot"], o.src[1].get_valid()), UOp.range(LANES // vdt.itemsize, next(ctx["axis"]))
  red_rngs, repl = {r for w in xc.toposort() if w.op is Ops.REDUCE for r in w.src[1:]}, dict[UOp, UOp]()
  for u in reversed(xc.toposort()):
    if (u.dtype in _W_OP and mctx.fits(u) and lane in u.ranges and not (u.ranges.keys() & red_rngs) and not any(u in r.toposort() for r in repl)
        and any(x.op is Ops.REDUCE and x.arg[0] is Ops.ADD for x in u.toposort())
        and (vx:=_emit_qacc_op(mctx, _unwrap_clamp(mctx, u))) is not None):
      t = UOp.alloc((mctx.lanes,), vdt, next(ctx["slot"]), AddrSpace.REG)
      repl[u] = t.after(_at(t).ins(PIEOps.VST, vx, dtype=dtypes.void)).index(loop_lane).cast(u.dtype)
  for r in xc.toposort():
    if (r.op is Ops.REDUCE and r.arg[0] is Ops.ADD and r.dtype == dtypes.int32 and lane in r.ranges and not (r.ranges.keys() & red_rngs)
        and not any(r in k.toposort() for k in repl)
        and (done:=_emit_qacc_op(mctx, r, raw_buf=(t:=UOp.alloc((mctx.lanes,), dtypes.int32, next(ctx["slot"]), AddrSpace.REG)))) is not None):
      repl[r] = t.after(done).index(loop_lane)
  return o.substitute(sub_l:={lane: loop_lane}).store(xc.substitute(repl).substitute(sub_l)).end(loop_lane, *rem) if repl else None
def _lower_store(ctx:dict, end:UOp, o:UOp, x:UOp) -> UOp|None:
  vdt, _, narrow_i16 = _vdt_for(o.dtype, x)
  ups = ([] if vdt is None else
         [r for r in end.src[1:] if r.op is Ops.RANGE and r.arg[0] == AxisType.UPCAST and _is_const_rng(r) and _rlen(r) == LANES // vdt.itemsize])
  if vdt is None or len(ups) != 1: return _emit_accx_dot(ctx, end, o, x, None)
  lane, rem = ups[0], [r for r in end.src[1:] if r is not ups[0]]
  def canon(v:UOp) -> UOp: return graph_rewrite(graph_rewrite(v, pm_canon, name="canon"), sym, name="fc")
  if (st:=_lower_vec_store(ctx, o, x, lane, vdt, narrow_i16, rem, canon)) is not None: return st
  if vdt in _I_OP:
    xc = canon(x)
    if any(u.op is Ops.REDUCE and u.arg[0] is Ops.ADD and lane in u.ranges for u in xc.toposort()):
      if (st:=_lower_qacc_scalar(ctx, o, xc, lane, vdt, rem)) is not None: return st
  return _emit_accx_dot(ctx, end, o, x, lane)
pm_store = PatternMatcher([(UPat(Ops.END, src=(UPat(Ops.STORE, src=(UPat(Ops.INDEX, (*_V_OP, dtypes.int32, dtypes.float32), name="o"),
                                                                    UPat.var("x"))),), allow_any_len=True, name="end"), _lower_store)])
def _lower_min(sink:UOp) -> UOp|None:
  if sink.arg.estimates is not None: return None
  uops = sink.toposort()
  ctx = {"axis": itertools.count(max((u.arg[1] for u in uops if u.op is Ops.RANGE), default=-1) + 1),
         "slot": itertools.count(max((u.arg.slot for u in uops if u.op in {Ops.BUFFER, Ops.PARAM}), default=-1) + 1)}
  ret = graph_rewrite(graph_rewrite(sink, pm_store, ctx=ctx, bottom_up=True, name="min_store"),
                      PatternMatcher([(UPat(Ops.CALL, name="x"), lambda x: x.src[1] if _is_fits(x) else None)]), name="forget_fits")
  return ret.replace(arg=replace(sink.arg, estimates=Estimates(0, 0, 0))) if ret is not sink else None
_AT_LEAST = ((v:=UPat.var("v", dtypes.float32)) < UPat.cvar("lo")).where(UPat.cvar("lo"), v)
class ESP32S3MinRenderer(ClangRenderer):
  has_shared, packed_args, supports_float4, code_for_workitem = False, False, False, {"g": lambda x: f"__gidx{x}"}
  code_for_op = {**{k: v for k, v in ClangRenderer.code_for_op.items() if k is not Ops.SQRT},
    Ops.TRUNC: lambda x, dtype: f"({{ float _x = {x}; __builtin_fabsf(_x) < 8388608.0f ? __builtin_copysignf((float)(int)_x, _x) : _x; }})"}
  string_rewrite = PatternMatcher([
    (UPat(Ops.RANGE, name="x"), lambda ctx, x: None if x not in ctx.turns else
     f"for (int {ctx[x]}_by = (__turn[{ctx.core}] ^= 1) ? 1 : -1, {ctx[x]} = {ctx[x]}_by > 0 ? 0 : {_rlen(x)-1}; "
     f"(unsigned){ctx[x]} < {_rlen(x)}; {ctx[x]} += {ctx[x]}_by) {{"),
    (UPat(Ops.CALL, src=(UPat(Ops.NATIVE, name="f"),), allow_any_len=True, name="x"),
     lambda ctx, x, f: f.arg.code[0].format(*[ctx[y] for y in x.src[1:]]) if isinstance(f.arg.code, tuple) else None),
  ]) + TCCRenderer.string_rewrite
  pre_expand_matcher = PatternMatcher([(UPat(Ops.SINK, name="sink"), _lower_min)])
  extra_matcher = pm_narrow_uint + PatternMatcher([
    ((UPat.cvar("hi") < _AT_LEAST).where(UPat.cvar("hi"), _AT_LEAST).cast((*_I_OP, dtypes.uint8), name="out"), _clamped_int)])
  def render_buffer(self, x:UOp):
    return (f"{self._render_dtype(x.dtype)} *{self[x]} = __builtin_alloca_with_align({sz}, 128);" if (sz:=x.max_numel() * x.dtype.itemsize) >= 1024
            else super().render_buffer(x)[:-1] + " __attribute__((aligned(16)));")
  def _render(self, uops:list[UOp]):
    self.turns, self.core = _turns(uops), "__gidx0" if any(u.op is Ops.SPECIAL for u in uops) else "0"
    return super()._render(uops)
  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None) -> str:
    hdr = [*(prefix or []), *(h.code for h in called_helpers(uops)), *(["static int __turn[2];"] if self.turns else []),
           *(fn for tok, fn in _HELPERS if any(tok in ln for ln in kernel))]
    self.extra_args = ["int __gidx0"] if self.core == "__gidx0" else []
    uops = [u for u in uops if u.op is not Ops.NATIVE or not isinstance(u.arg.code, tuple)]
    return super().render_kernel(function_name, kernel, bufs, uops, hdr or None)
  def __init__(self, target:Target=Target("NULL", "ESP32S3", "xtensa-lx7-pie,1c")):  # pylint: disable=super-init-not-called
    from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler
    self.target, self.global_max = target, (1, 0, 0) if ",1c" in (target.arch or "") else (2, 0, 0)
    self.turns, self.core, self.suffix = list[UOp](), "0", f"{'MOCK_' if target.interface == 'MOCK' else ''}{self.global_max[0]}c"
    self.compiler = Compiler() if target.device == "NULL" else ESP32S3Compiler(mock=target.interface == "MOCK")
  def _render_entry(self, function_name:str, bufs:list[tuple[str, tuple[UOp, bool]]]) -> str:
    args = [f"*(const {self.render_dtype(u.dtype)}*)&a[{i}]" if u.addrspace is AddrSpace.ALU else f"(void*)a[{i}]"
            for i, (_, (u, _)) in enumerate(bufs)] + ["gidx0"] * len(self.extra_args)
    return ("" if self.target.device == "NULL" else f'__attribute__((section(".text.entry"), used)) '
            f'void __tiny_entry(const unsigned int *a, int gidx0) {{ {function_name}({", ".join(args)}); }}')
  def optimize(self, k): return _optimize_min(k)
  def prepare_model(self, linear, inputs):
    from tinygrad.renderer.esp32s3_model import prepare_model
    return prepare_model(self, linear, inputs)  # type: ignore[arg-type]
  def is_two_address(self, x:UOp) -> bool: return False
  def spill(self, s:int, x:UOp) -> UOp: return _at(self._lin_ctx.spill_buf, _c32(s)).ins(PIEOps.VST, x, dtype=dtypes.void)
  def fill(self, s:int, x:UOp, reg:UOp) -> UOp: return _at(self._lin_ctx.spill_buf, _c32(s)).ins(PIEOps.VLD, dtype=x.dtype, regs=(reg,))
  def render(self, uops:list[UOp]) -> str:
    if any(_is_pie(u) for u in uops):
      self._lin_ctx = lc = MinLinearContext(self, uops)
      uops = line_rewrite(uops, pm_pre_regalloc, lc)
      rc = LinearScanRegallocContext(lc, [u for u in uops if u.op is not Ops.BUFFER], self)  # type: ignore[arg-type]
      uops = line_rewrite(lc.insert_linearized(line_rewrite(uops, pm_regalloc, rc)), pm_post_regalloc, [set()])
    return super().render(uops)

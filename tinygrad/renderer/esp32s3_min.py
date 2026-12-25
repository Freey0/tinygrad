"""Minimal orthogonal ESP32-S3 PIE renderer (3 layers: thin UPCAST+2c scheduler, ~20 PIEOps + QACC, LinearScanRegalloc)."""
import functools, itertools
from dataclasses import replace
from typing import Any, Callable, Iterator, Sequence
from tinygrad.codegen import line_rewrite
from tinygrad.codegen.late.regalloc import LinearScanRegallocContext, regalloc_rewrite
from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import Target, partition, prod, unwrap
from tinygrad.renderer import Compiler, Estimates
from tinygrad.renderer.cstyle import ClangRenderer, TCCRenderer, pm_narrow_uint
from tinygrad.renderer.esp32s3 import _cval, _is_const_rng, _rlen, _strip, index_step as _index_step
from tinygrad.renderer.x86 import LinearContext, rdef, vdef, vreg
from tinygrad.uop import FastEnum, Ops, auto
from tinygrad.uop.ops import AxisType, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.symbolic import sym, uop_given_valid

LANES, LANE_BITS, LOW_BITS, DCACHE_BYTES, TURN_MAX, MULTICORE_MIN_WORK = 16, 20, 12, 32768, 4096, 8192
LANE_MAX, PIECE_MAX = (1 << (LANE_BITS - 1)) - 1, (1 << (LANE_BITS - 1)) - (1 << LOW_BITS)
_I_OP, _V_OP = (dtypes.int8, dtypes.int16), (dtypes.int8, dtypes.uint8, dtypes.int16)
_W_OP = (*_V_OP, dtypes.int32, dtypes.int64)
_A, _B, _C = UPat.var("a"), UPat.var("b"), UPat.var("c")

# ***** 1. Orthogonal PIEOps & physical registers *****

class PIEOps(FastEnum):
  VLD, VLD_U, VLDBC, VST, VSCRATCH, VZERO = auto(), auto(), auto(), auto(), auto(), auto()
  VADDS, VSUBS, VMIN, VMAX, VCMPLT, VCMPEQ = auto(), auto(), auto(), auto(), auto(), auto()
  VAND, VOR, VXOR, VNOT, VWIDE, VLUT = auto(), auto(), auto(), auto(), auto(), auto()
  QZERO, QPACK, QINIT, QMAC, VSMULAS, QREAD, QSPLIT, QJOIN, QSUMS = (
    auto(), auto(), auto(), auto(), auto(), auto(), auto(), auto(), auto())
  AZERO, AMAC, AREAD, IF_B, IF_ELSE, IF_E = auto(), auto(), auto(), auto(), auto(), auto()

Q_DEF_OPS = {PIEOps.VLD, PIEOps.VLD_U, PIEOps.VLDBC, PIEOps.VZERO, PIEOps.VSCRATCH, PIEOps.VADDS, PIEOps.VSUBS, PIEOps.VMIN, PIEOps.VMAX,
             PIEOps.VCMPLT, PIEOps.VCMPEQ, PIEOps.VAND, PIEOps.VOR, PIEOps.VXOR, PIEOps.VNOT, PIEOps.QREAD, PIEOps.QJOIN, PIEOps.VLUT}
QACC_DEF_OPS = {PIEOps.QZERO, PIEOps.QINIT, PIEOps.QMAC, PIEOps.VSMULAS, PIEOps.QSPLIT, PIEOps.QSUMS, PIEOps.AZERO, PIEOps.AMAC, PIEOps.AREAD}
Q = tuple(UOp.placeholder((1,), dtypes.uint64, i, AddrSpace.REG) for i in range(8))
QACC = UOp.placeholder((1,), dtypes.uint64, 8, AddrSpace.REG)

def _at(buf:UOp, idx:UOp|int=0) -> UOp: return buf.index(UOp.const(idx, dtypes.weakint) if isinstance(idx, int) else idx.cast(dtypes.int32))
def _c32(v:int) -> UOp: return UOp.const(v, dtypes.int32)
def _lin(ks:Sequence[UOp], sub:dict[UOp, UOp]|None=None, dt:DType=dtypes.weakint) -> UOp:
  return sum(((sub[k] if sub else k).cast(dt) * prod(_rlen(o) for o in ks[i+1:]) for i, k in enumerate(ks)), UOp.const(0, dt))
def _s(dt:DType) -> str: return "s16" if dt == dtypes.int16 else "s8"
def _q(u:UOp) -> str: return f"q{(u if u in Q else rdef(u)).arg.slot}"
def _largest(u:UOp) -> int: return max(abs(int(u.vmin)), abs(int(u.vmax)))
def _is_pie(u:UOp) -> bool: return u.op is Ops.CALL and u.body.op is Ops.NATIVE and isinstance(u.body.arg.code, PIEOps)
def _is_fits(u:UOp) -> bool: return u.op is Ops.CALL and u.body.op is Ops.NATIVE and isinstance(c:=u.body.arg.code, tuple) and c[0] == "fits"
def _scratch(n:int, *deps:UOp, dt:DType=dtypes.int8) -> list[UOp]:
  return [UOp(Ops.NOOP).ins(PIEOps.VSCRATCH, _c32(j), *deps, dtype=dt) for j in range(n)]

# ***** 2. Canonicalization & lowering context *****

def _fround_shr(x:UOp, s:UOp) -> UOp|None:
  is_sum = x.op is Ops.REDUCE and x.arg[0] is Ops.ADD and all(map(_is_const_rng, x.src[1:]))
  mx = _largest(x.src[0]) * prod(_rlen(k) for k in x.src[1:]) if is_sum else _largest(x)
  c = float(s.arg)
  if c > 0 and (inv:=round(1.0 / c)) > 1 and (inv & (inv - 1)) == 0 and c * inv == 1.0 and mx < (1 << 23):
    return ((x + (inv >> 1)) >> (inv.bit_length() - 1)).cast(dtypes.float32)
  return None

_FY = UPat.var("x", dtypes.sints).cast(dtypes.float32) * UPat.cvar("s") + UPat.cvar("h")
_FT = UPat(Ops.TRUNC, src=(_FY,))
pm_canon = PatternMatcher([
  ((_A ^ -1) ^ -1, lambda a: a),
  (UPat(Ops.WHERE, dtypes.float32, src=(_FY < _FT, _FT + UPat.cvar("m1"), _FT)),
   lambda x, s, h, m1: _fround_shr(x, s) if float(h.arg) == 0.5 and float(m1.arg) == -1.0 else None),
  (UPat(Ops.WHERE, dtypes.sints, src=(_A < _B, _A, _B)), lambda a, b: (a ^ -1).maximum(b ^ -1) ^ -1),
  (UPat(Ops.WHERE, dtypes.sints, src=(_B < _A, _B, _A)), lambda a, b: (a ^ -1).maximum(b ^ -1) ^ -1),
])

class MinCtx:
  def __init__(self, lane:UOp, dt:DType, axis:Iterator[int], slot:Iterator[int], valid:UOp=UOp.const(True),
               guards:tuple[UOp, ...]=(), gate_dep:UOp|None=None, n_val:UOp|None=None):
    self.lane, self.dt, self.axis, self.slot, self.valid, self.guards, self.gate_dep, self.n_val = (
      lane, dt, axis, slot, valid, guards, gate_dep, n_val)
    self.lanes, self.lo, self.hi, self.zero = LANES // dt.itemsize, dt.min, dt.max, {lane: lane.const_like(0)}
    self.gd, self.consts = ([gate_dep] if gate_dep is not None else []), dict[tuple, Any]()
    self.last_qread: UOp|None = None
    self.lane_bits, self.lane_max = (40, (1 << 39) - 1) if dt == dtypes.int16 else (LANE_BITS, LANE_MAX)
  def fits(self, u:UOp, dt:DType|None=None) -> bool: return (d:=dt or self.dt).min <= u.vmin and u.vmax <= d.max
  def strip_valid(self, v:UOp|None, drop_valid:bool=False) -> UOp|None:
    if v is None or v is UOp.const(True): return None
    rem = [p for p in v.split_uop(Ops.AND) if p not in ((*self.guards, self.valid) if drop_valid else self.guards)]
    return functools.reduce(lambda x, y: x & y, rem) if rem else None
  def safe_valid(self, u:UOp, lanes:int|None=None) -> bool:
    if (v:=self.strip_valid(u.src[1].get_valid())) is None: return True
    return (v is self.valid and u.src[0].op is Ops.PARAM
            and u.src[1].get_idx().substitute(self.zero).vmax + (lanes or self.lanes) <= (_cval(u.src[0].src[0]) or 0))
  def _u32_table(self, key:tuple, words:list[int]) -> UOp:
    if key not in self.consts:
      buf = UOp.alloc((len(words),), dtypes.uint32, next(self.slot), AddrSpace.REG)
      self.consts[key] = buf.after(UOp.group(*(_at(buf, i).store(UOp.const(w, dtypes.uint32)) for i, w in enumerate(words))))
    return self.consts[key]
  def const_vec(self, val:int, dt:DType|None=None) -> UOp:
    d = dt or self.dt
    if val == 0: return UOp(Ops.NOOP).ins(PIEOps.VZERO, *self.gd, dtype=d)
    if (key:=("c", d, val)) not in self.consts:
      buf, li = UOp.alloc((LANES // d.itemsize,), d, next(self.slot), AddrSpace.REG), UOp.range(LANES // d.itemsize, next(self.axis))
      self.consts[key] = (buf, buf.index(li).store(UOp.const(val, d)).end(li))
    return _at(self.consts[key][0]).ins(PIEOps.VLD, self.consts[key][1], *self.gd, dtype=d)
  def packed_bias(self, bias:int) -> UOp:
    n, b = (4, 40) if self.dt == dtypes.int16 else (8, LANE_BITS)
    v = sum((bias & ((1 << b) - 1)) << (b * i) for i in range(n))
    w = [(v >> (32 * i)) & 0xffffffff for i in range(5)]
    return _at(self._u32_table(("bias", self.dt, bias), [*w[:4], *w[:4], w[4], w[4], 0, 0]))
  def qwide(self, shift:int) -> UOp:
    mask = sum(((1 << LOW_BITS) - 1) << (LANE_BITS * i) for i in range(8))
    return self._u32_table(("qwide", shift), [*[mask >> (32 * i) & 0xffffffff for i in range(4)],
                                              *[min(1 << (LOW_BITS - min(shift, LOW_BITS)), 64) * 0x01010101] * 4])
  def vwide(self, buf:UOp) -> UOp:
    if (key:=("vwide", buf)) not in self.consts:
      w = UOp.alloc((256,), dtypes.uint32, next(self.slot), AddrSpace.REG)
      self.consts[key] = _at(w.after(_at(w).ins(PIEOps.VWIDE, _at(buf), *_scratch(4), dtype=dtypes.void)))
    return self.consts[key]
  def qinit(self, bias:int, b_load:UOp|None, qdep:UOp) -> UOp:
    qdep = UOp.group(*(d for d in (qdep, self.last_qread, self.gate_dep) if d is not None))
    if b_load is None:
      return qdep.ins(PIEOps.QZERO, dtype=dtypes.void) if bias == 0 else self.packed_bias(bias).ins(PIEOps.QINIT, qdep, dtype=dtypes.void)
    b_idx = graph_rewrite(b_load.src[1].get_idx().substitute(self.zero), sym, name="b_idx")
    b_rngs, g_cond = sorted(b_idx.ranges, key=lambda r: r.arg[1]), functools.reduce(lambda x, y: x & y, self.guards) if self.guards else None
    if (b_rngs and all(map(_is_const_rng, b_rngs)) and (tot_b:=prod(_rlen(r) for r in b_rngs)) <= 64
        and (g_cond is None or set(g_cond.ranges) <= set(b_rngs))):
      sub_b, buf = {r: UOp.range(_rlen(r), next(self.axis)) for r in b_rngs}, UOp.alloc((tot_b * 12,), dtypes.uint32, next(self.slot), AddrSpace.REG)
      g_arg = [graph_rewrite(g_cond.substitute(sub_b), sym, name="b_guard")] if g_cond is not None else []
      pk = _at(buf, _lin(b_rngs, sub_b) * 12).ins(
        PIEOps.QPACK, _at(b_load.src[0], b_idx.substitute(sub_b)), _c32(bias), _c32(self.lanes), *g_arg, dtype=dtypes.void).end(*sub_b.values())
      return _at(buf.after(pk), _lin(b_rngs) * 12).ins(PIEOps.QINIT, qdep, dtype=dtypes.void)
    buf = UOp.alloc((12,), dtypes.uint32, next(self.slot), AddrSpace.REG)
    pk = _at(buf).ins(PIEOps.QPACK, _at(b_load.src[0], b_idx), _c32(bias), _c32(self.lanes), *self.gd, dtype=dtypes.void)
    return _at(buf.after(pk)).ins(PIEOps.QINIT, qdep, dtype=dtypes.void)

# ***** 3. Clamp legalization + orthogonal UPat -> PIEOps *****

pm_clamp = PatternMatcher([
  (UPat(Ops.CAST, _W_OP, src=(UPat(Ops.CAST, dtypes.float32, src=(UPat.var("x", dtypes.sints),)),)), lambda x: x),
  (UPat(Ops.WHERE, dtypes.float32, src=(UPat(Ops.CMPLT, src=(UPat.cvar("c"), _A)), UPat.cvar("c"), _A)),
   lambda ctx, a, c: a if float(c.arg) >= ctx.hi else None),
  (UPat(Ops.MAX, dtypes.float32, src=(_A, UPat.cvar("c"))), lambda ctx, a, c: a if float(c.arg) <= ctx.lo else None),
  (UPat(Ops.CAST, _W_OP, src=(UPat.var("x", _W_OP),)), lambda x: x),
  ((_A ^ -1) ^ -1, lambda a: a),
  (UPat(Ops.MAX, dtypes.sints, src=(_A, _B)),
   lambda ctx, a, b: a if (c:=_cval(b)) is not None and c <= ctx.lo else b if (c:=_cval(a)) is not None and c <= ctx.lo else None),
  (UPat(Ops.MAX, src=(_A ^ -1, _B)).or_casted() ^ -1, lambda ctx, a, b: a if (c:=_cval(b)) is not None and (~c) >= ctx.hi else None),
  (UPat(Ops.MAX, src=(_B, _A ^ -1)).or_casted() ^ -1, lambda ctx, a, b: a if (c:=_cval(b)) is not None and (~c) >= ctx.hi else None),
  (UPat(Ops.MAX, src=(_A ^ -1, _B ^ -1)).or_casted() ^ -1,
   lambda ctx, a, b: a if (c:=_cval(b)) is not None and c >= ctx.hi else b if (c:=_cval(a)) is not None and c >= ctx.hi else None),
])

def _unwrap_clamp(ctx:MinCtx, u:UOp, dt:DType|None=None) -> UOp:
  c = ctx if dt is None or dt == ctx.dt else MinCtx(ctx.lane, dt, ctx.axis, ctx.slot, ctx.valid, ctx.guards, ctx.gate_dep)
  while True:
    if (nu:=pm_clamp.rewrite(u, ctx=c)) is not None: u = nu
    elif u.op is Ops.CAST and u.dtype in _W_OP and u.src[0].dtype == dtypes.float32 and (ns:=pm_clamp.rewrite(u.src[0], ctx=c)) is not None:
      u = ns.cast(u.dtype)
    else: return u

def _sel_vec(ctx:MinCtx, u:UOp, dt:DType|None=None) -> UOp|None:
  d, u = dt or ctx.dt, _strip(_unwrap_clamp(ctx, u, dt))
  if _is_pie(u): return u if u.dtype == d else None
  if (c:=_cval(u)) is not None and ctx.fits(u, d): return ctx.const_vec(c, d)
  if u.op is Ops.INDEX and u.dtype == d:
    safe, idx = ctx.safe_valid(u, LANES // d.itemsize), u.src[1].get_idx()
    tail_ok = not safe and ctx.n_val is not None and ctx.strip_valid(u.src[1].get_valid()) is ctx.valid
    if safe or tail_ok:
      if safe and ctx.lane not in idx.ranges: return _at(u.src[0], idx).ins(PIEOps.VLDBC, *ctx.gd, dtype=d)
      if _index_step(idx, ctx.lane) == 1:
        idx0 = graph_rewrite(idx.substitute(ctx.zero), sym, name="idx0")
        if safe and idx0.divides(LANES // d.itemsize) is not None: return _at(u.src[0], idx0).ins(PIEOps.VLD, *ctx.gd, dtype=d)
        nm1 = [graph_rewrite(ctx.n_val * d.itemsize - 1, sym)] if tail_ok and ctx.n_val is not None else []
        return _at(u.src[0], idx0).ins(PIEOps.VLD_U, *_scratch(2, idx0, *ctx.gd, dt=d), *nm1, *ctx.gd, dtype=d)
    if d in (dtypes.int8, dtypes.uint8) and u.src[0].op is Ops.PARAM and _cval(u.src[0].src[0]) == 256 and _index_step(idx, ctx.lane) is None:
      ix = idx.src[0] if idx.op is Ops.CAST and idx.src[0].dtype == dtypes.uint8 else idx
      if ix.dtype == dtypes.uint8 and (vx:=_sel_vec(ctx, ix, d) or _sel_vec(ctx, ix, dtypes.uint8)) is not None:
        return ctx.vwide(u.src[0]).ins(PIEOps.VLUT, vx, *_scratch(6, vx, *ctx.gd, dt=d), *ctx.gd, dtype=d)
  if d != ctx.dt: return None
  v = pm_emit.rewrite(u, ctx)
  return v if v is not None and _is_pie(v) and v.dtype == d else None

def _emit_mac(ctx:MinCtx, qacc:UOp, w:UOp, a:UOp, w_i0:UOp|None, a_i0:UOp, a_vec:bool, sub:dict, sub_w:dict,
              cond:UOp|None, use_g:bool, n_reps:int=1, qsp:tuple=(), g_mode:int=0, g_len:int=0) -> UOp:
  a_sub = a_i0.substitute(ctx.zero if a_vec else {}).substitute(sub)
  if cond is not None: a_sub = uop_given_valid(cond, a_sub)
  a_idx = graph_rewrite(a_sub, sym, name="a_idx")
  if use_g:
    cfg = (g_mode << 24) | ((g_len or ctx.lanes) << 16) | n_reps
    return qacc.ins(PIEOps.VSMULAS, _at(w.src[0], unwrap(w_i0).substitute(sub)), _at(a.src[0], a_idx),
                    *_scratch(3, qacc, dt=ctx.dt), _c32(cfg), *qsp, *([cond] if cond is not None else []), dtype=dtypes.void)
  a_ptr, a_u = _at(a.src[0], a_idx), a_vec and a_idx.divides(ctx.lanes) is None
  if cond is not None and w_i0 is not None:
    return qacc.ins(PIEOps.QMAC, _at(w.src[0], w_i0.substitute(sub_w)), a_ptr, cond,
                    *_scratch(2, qacc, dt=ctx.dt), _c32(2 if a_u else int(a_vec)), dtype=dtypes.void)
  vw = w if w_i0 is None else _at(w.src[0], w_i0.substitute(sub_w)).ins(PIEOps.VLD, *ctx.gd, dtype=ctx.dt)
  va = (a_ptr.ins(PIEOps.VLD_U, *_scratch(2, a_ptr, *ctx.gd, dt=ctx.dt), *ctx.gd, dtype=ctx.dt) if a_u
        else a_ptr.ins(PIEOps.VLD if a_vec else PIEOps.VLDBC, *([cond] if cond is not None else []), *ctx.gd, dtype=ctx.dt))
  return qacc.ins(PIEOps.QMAC, vw, va, dtype=dtypes.void)

def _emit_qacc_op(ctx:MinCtx, u:UOp, raw_buf:UOp|None=None) -> UOp|None:
  if ctx.dt not in _I_OP: return None
  if raw_buf is None and (dkey:=("qacc", u)) in ctx.consts: return ctx.consts[dkey]
  acc, shift = (u.src[0], _cval(u.src[1])) if u.op is Ops.SHR and raw_buf is None else (u, 0)
  if shift is None or not 0 <= shift < ctx.lane_bits: return None
  cuts, acc = (acc.body.arg.code[1], acc.src[1]) if _is_fits(acc) else (None, acc)
  parts: list[UOp] = []
  for p in graph_rewrite(acc, sym, name="sum").split_uop(Ops.ADD):
    if _is_fits(p:=_strip(p)):
      cuts = cuts if cuts is not None else p.body.arg.code[1]
      parts.extend(_strip(q) for q in p.src[1].split_uop(Ops.ADD))
    else: parts.append(p)
  sums, rest = partition(parts, lambda x: x.op is Ops.REDUCE)

  def _finish(mac:UOp, sc:int=0, pieces:UOp|None=None, wide:UOp|None=None) -> UOp:
    if sc:
      ret = mac.ins(PIEOps.QJOIN, _at(unwrap(pieces)), _at(unwrap(wide), 4), _c32(shift), _c32(sc), *_scratch(2, mac), dtype=ctx.dt)
    elif raw_buf is not None: ret = mac.ins(PIEOps.QSUMS, _at(raw_buf), _c32(ctx.lanes), dtype=dtypes.void)
    else: ret = mac.ins(PIEOps.QREAD, _c32(shift), dtype=ctx.dt)
    ctx.last_qread = ret
    if raw_buf is None: ctx.consts[dkey] = ret
    return ret

  if not sums:
    if raw_buf is not None: return None
    consts, terms = partition(rest, lambda t: _cval(t) is not None)
    if len(terms) != 1: return None
    bias = sum(unwrap(_cval(c)) for c in consts)
    ok = lambda s: ctx.fits(s) or s.op is Ops.SHR or ("qacc", s) in ctx.consts  # noqa: E731
    if terms[0].op is Ops.MUL and all(ok(s) for s in terms[0].src):
      if (va:=_sel_vec(ctx, terms[0].src[0])) is None or (vb:=_sel_vec(ctx, terms[0].src[1])) is None: return None
      mx = _largest(va) * _largest(vb)
    elif shift > 0 and ok(terms[0]) and (va:=_sel_vec(ctx, terms[0])) is not None:
      vb, mx = ctx.const_vec(1), _largest(va)
    else: return None
    if mx + abs(bias) > ctx.lane_max: return None
    return _finish(ctx.qinit(bias, None, UOp.group(va, vb)).ins(PIEOps.QMAC, va, vb, dtype=dtypes.void))
  if len(sums) != 1 or (r0:=sums[0]).arg[0] is not Ops.ADD or not all(map(_is_const_rng, ks:=list(r0.src[1:]))): return None

  def _unwrap_a(x:UOp) -> tuple[UOp|None, UOp|None]:
    if x.op is Ops.WHERE and _cval(x.src[2]) == 0 and (ix:=_strip(x.src[1])).op is Ops.INDEX: return x.src[0], ix
    return (v if (v:=x.src[1].get_valid()) is not UOp.const(True) else None, x) if x.op is Ops.INDEX else (None, None)
  def _mat_a(expr:UOp, bks:list[UOp], max_n:int=256, allow_scalar:bool=True) -> UOp|None:
    if ctx.lane in expr.ranges or (allow_scalar and not ctx.fits(expr)) or (tot:=prod(_rlen(k) for k in bks)) > max_n: return None
    tmp, stm, lin_k = UOp.alloc((tot,), ctx.dt, next(ctx.slot), AddrSpace.REG), None, None
    if len(bks) == 1 and tot % ctx.lanes == 0:
      ln, blk = UOp.range(ctx.lanes, next(ctx.axis)), UOp.range(tot // ctx.lanes, next(ctx.axis))
      mctx = MinCtx(ln, ctx.dt, ctx.axis, ctx.slot, ctx.valid, ctx.guards, ctx.gate_dep)
      if (vm:=_sel_vec(mctx, _unwrap_clamp(mctx, expr.substitute({bks[0]: blk * ctx.lanes + ln})))) is not None:
        stm, lin_k = _at(tmp, blk * ctx.lanes).ins(PIEOps.VST, vm, dtype=dtypes.void).end(blk), bks[0]
    if stm is None:
      if not allow_scalar: return None
      sub_m = {k: UOp.range(_rlen(k), next(ctx.axis)) for k in bks}
      stm, lin_k = tmp.index(_lin(bks, sub_m)).store(expr.substitute(sub_m).cast(ctx.dt)).end(*sub_m.values()), _lin(bks)
    ctx.last_qread = stm
    return tmp.after(stm).index(unwrap(lin_k))
  def _extract_bias() -> tuple[int, UOp|None]|None:
    loads, consts = partition([t.src[0] if t.op is Ops.CAST and t.dtype == dtypes.int64 else t for t in rest], lambda t: _cval(t) is None)
    if loads and (len(loads) != 1 or loads[0].op is not Ops.INDEX or loads[0].dtype != dtypes.int32
                  or not ctx.safe_valid(loads[0]) or _index_step(loads[0].src[1].get_idx(), ctx.lane) != 1): return None
    return sum(unwrap(_cval(c)) for c in consts), loads[0] if loads else None
  def _find_kg(bks:list[UOp], wi:UOp, ai:UOp, ac:UOp|None, allow_small:bool=False) -> tuple[UOp|None, int, int]:
    cands = [k for k in bks if _index_step(ai, k) == 1 and _index_step(wi, k) == ctx.lanes
             and (ac is None or k not in ac.ranges) and wi.substitute({k: k.const_like(0)}).divides(ctx.lanes) is not None]
    for m_id, gl in (((0, ctx.lanes), (1, ctx.lanes // 2)) if allow_small else ((0, ctx.lanes),)):
      if (km:=next((k for k in cands if _rlen(k) % gl == 0 and ai.substitute({k: k.const_like(0)}).divides(gl) is not None), None)) is not None:
        return km, m_id, gl
    if allow_small and (km:=next((k for k in cands if _rlen(k) >= 3), None)) is not None: return km, 2, min(_rlen(km), ctx.lanes)
    return None, 0, ctx.lanes
  def _coalesce(outer_ks:list[UOp], n_reps:int, ai:UOp, wi:UOp, ac:UOp|None) -> tuple[list[UOp], int, list[UOp]]:
    outer_ks, coalesced = list(outer_ks), []
    while (kc:=next((k for k in outer_ks if _index_step(ai, k) == n_reps * LANES
                     and _index_step(wi, k) == n_reps * LANES * LANES and (ac is None or k not in ac.ranges)), None)) is not None:
      n_reps *= _rlen(kc)
      coalesced.append(kc)
      outer_ks.remove(kc)
    return outer_ks, n_reps, coalesced
  def _qsp(pieces:UOp, wide:UOp, cut:UOp, sc:int) -> tuple[UOp, ...]: return (_at(pieces, cut * LANES), _at(wide), cut, _c32(sc))

  if (body:=_strip(r0.src[0])).op is Ops.MUL:
    if not all(map(ctx.fits, body.src)): return None
    f0, f1 = (_strip(s) for s in body.src)
    is_w = lambda f: f.op is Ops.INDEX and f.dtype == ctx.dt and ctx.safe_valid(f) and _index_step(f.src[1].get_idx(), ctx.lane) == 1  # noqa: E731
    if is_w(f0): w, a_raw = f0, f1
    elif is_w(f1): w, a_raw = f1, f0
    else: return None
    w_i0, one = w.src[1].get_idx().substitute(ctx.zero), max(1, _largest(f0) * _largest(f1))
    if w_i0.divides(ctx.lanes) is None: return None
    a_cond, a = _unwrap_a(a_raw)
    if a is None and a_raw.op is Ops.WHERE and _cval(a_raw.src[2]) != 0:
      branches: list[tuple[list[UOp], UOp, UOp, UOp, UOp|None, UOp|None]] | None = None
      if (k_sel:=next((k for k in ks if k in a_raw.src[0].ranges and _rlen(k) <= 4), None)) is not None:
        ks_rem, branches = [k for k in ks if k is not k_sel], []
        for v in range(_rlen(k_sel)):
          sv = {k_sel: k_sel.const_like(v)}
          expr_v = graph_rewrite(a_raw.substitute(sv), sym, name="cat_a")
          ac_v, a_v = _unwrap_a(expr_v)
          if a_v is None and len(ks_rem) == 1: ac_v, a_v = None, _mat_a(expr_v, ks_rem, 64, False)
          if a_v is None or a_v.dtype != ctx.dt or ctx.lane in a_v.ranges:
            branches = None
            break
          wi_v, ai_v, ac_v = graph_rewrite(w_i0.substitute(sv), sym, name="cat_w"), a_v.src[1].get_idx(), ctx.strip_valid(ac_v)
          branches.append((ks_rem, wi_v, a_v, ai_v, ac_v, _find_kg(ks_rem, wi_v, ai_v, ac_v)[0]))
      elif len(ks) == 1 and a_raw.src[0].op is Ops.CMPLT and a_raw.src[0].src[0] is ks[0] and (sp:=_cval(a_raw.src[0].src[1])) is not None:
        k0, kl = ks[0], _rlen(ks[0])
        if 0 < sp < kl and sp % ctx.lanes == 0 and (kl - sp) % ctx.lanes == 0:
          r0_b, r1_b = UOp.range(sp, next(ctx.axis)), UOp.range(kl - sp, next(ctx.axis))
          def _ba(expr_b:UOp, rb:UOp):
            acb, ab = _unwrap_a(expr_b)
            return (acb, ab) if ab is not None and ab.dtype == ctx.dt else (None, _mat_a(expr_b, [rb]))
          ac0, a0 = _ba(graph_rewrite(a_raw.src[1].substitute({k0: r0_b}), sym, name="sp_a0"), r0_b)
          ac1, a1 = _ba(graph_rewrite(uop_given_valid(k0 >= sp, a_raw.src[2]).substitute({k0: r1_b + sp}), sym, name="sp_a1"), r1_b)
          if a0 is not None and a1 is not None and a0.dtype == ctx.dt and a1.dtype == ctx.dt and ctx.lane not in a0.ranges | a1.ranges:
            branches = []
            for rb, ab, acb, off in ((r0_b, a0, ctx.strip_valid(ac0), 0), (r1_b, a1, ctx.strip_valid(ac1), sp)):
              wib, aib = graph_rewrite(w_i0.substitute({k0: rb + off}), sym, name="sp_w"), ab.src[1].get_idx()
              branches.append(([rb], wib, ab, aib, acb, _find_kg([rb], wib, aib, acb)[0]))
      if branches is not None:
        if (bi:=_extract_bias()) is None: return None
        bias, b_load = bi
        qacc = ctx.qinit(bias, b_load, UOp.group(*(wi.substitute({k: k.const_like(0) for k in bks}) for bks, wi, *_ in branches),
                                                 *(ai.substitute({k: k.const_like(0) for k in bks}) for bks, _, _, ai, *_ in branches)))
        total, add = prod(_rlen(k) for k in ks), abs(bias)
        max_acc = ctx.lane_max if raw_buf is not None or add > ctx.lane_max else max(ctx.lane_max, 2 * ctx.lane_max - (ctx.hi << shift))
        if (cuts is None and total * one + add > max_acc) or bool(cuts):
          if raw_buf is not None or ctx.dt != dtypes.int8 or not 4 <= shift <= 18 or any(kg is None for *_, kg in branches): return None
          saved_cuts = sum(prod(_rlen(k) for k in bks) // LANES for bks, *_ in branches) - 1
          if not 0 < saved_cuts <= 62: return None
          pieces, wide, mac, cut_off = UOp.alloc((saved_cuts * LANES,), dtypes.int8, next(ctx.slot), AddrSpace.REG), ctx.qwide(shift), qacc, 0
          for bks, wi_v, a_v, ai_v, ac_v, kg_v in branches:
            kg = unwrap(kg_v)
            outer_ks, n_reps, coalesced = _coalesce([k for k in bks if k is not kg], _rlen(kg) // LANES, ai_v, wi_v, ac_v)
            sub_o, z_in = {k: UOp.range(_rlen(k), next(ctx.axis)) for k in outer_ks}, {k: _c32(0) for k in (kg, *coalesced)}
            cut = _lin(outer_ks, sub_o, dtypes.int32) * n_reps + cut_off
            mac = _emit_mac(ctx, mac, w, a_v, wi_v, ai_v, False, sub_o | z_in, sub_o | z_in,
                            ac_v.substitute(sub_o | z_in) if ac_v is not None else None, True, n_reps, _qsp(pieces, wide, cut, saved_cuts))
            for okr in sub_o.values(): mac = mac.end(okr)
            cut_off += (prod(_rlen(k) for k in outer_ks) if outer_ks else 1) * n_reps
          return _finish(mac, saved_cuts, pieces, wide)
        mac = qacc
        for bks, wi_v, a_v, ai_v, ac_v, kg_v in branches:
          sub = {k: _c32(0) if k is kg_v else UOp.range(_rlen(k), next(ctx.axis)) for k in bks}
          mac = _emit_mac(ctx, mac, w, a_v, wi_v, ai_v, False, sub, sub, ac_v.substitute(sub) if ac_v is not None else None,
                          kg_v is not None, _rlen(kg_v) // ctx.lanes if kg_v is not None else 1)
          for k in bks: mac = mac if k is kg_v else mac.end(sub[k])
        return _finish(mac)
    if (a is None or a.dtype != ctx.dt) and (ma:=_mat_a(a_raw, ks)) is not None: a_cond, a = None, ma
  elif ctx.fits(body) and (ua:=_unwrap_a(body))[1] is not None:
    w, w_i0, (a_cond, a), one = ctx.const_vec(1), None, ua, max(1, _largest(body))
  elif ((tot:=prod(_rlen(k) for k in ks)) <= 64 and (ctx.lane in body.ranges or any(x.op is Ops.REDUCE for x in body.toposort()))
        and (sub_m:={k: UOp.range(_rlen(k), next(ctx.axis)) for k in ks}) and (vb:=_sel_vec(ctx, body.substitute(sub_m))) is not None):
    tmp = UOp.alloc((tot * ctx.lanes,), ctx.dt, next(ctx.slot), AddrSpace.REG)
    st_m = _at(tmp, _lin(ks, sub_m) * ctx.lanes).ins(PIEOps.VST, vb, dtype=dtypes.void).end(*sub_m.values())
    ctx.last_qread = st_m
    w, w_i0, a_cond, a, one = ctx.const_vec(1), None, None, tmp.after(st_m).index(_lin(ks) * ctx.lanes + ctx.lane), max(abs(ctx.lo), abs(ctx.hi))
  else: return None

  if a is None or a.dtype != ctx.dt: return None
  a_vec, a_i0 = ctx.lane in a.ranges, a.src[1].get_idx()
  a_cond = ctx.strip_valid(a_cond, drop_valid=a_vec)
  if a_vec and (_index_step(a_i0, ctx.lane) != 1 or (a_cond is not None and ctx.lane in a_cond.ranges)): return None
  if (bi:=_extract_bias()) is None: return None
  bias, b_load, z_ks = bi[0], bi[1], {k: k.const_like(0) for k in ks}
  qacc = ctx.qinit(bias, b_load, UOp.group(w if w_i0 is None else w_i0.substitute(z_ks), a_i0.substitute(ctx.zero if a_vec else {}).substitute(z_ks)))
  k_g, g_mode, g_len = _find_kg(ks, w_i0, a_i0, a_cond, allow_small=True) if not a_vec and w_i0 is not None else (None, 0, ctx.lanes)
  total, add = prod(_rlen(k) for k in ks), abs(bias)
  max_acc = ctx.lane_max if raw_buf is not None or add > ctx.lane_max else max(ctx.lane_max, 2 * ctx.lane_max - (ctx.hi << shift))
  if (cuts is None and total * one + add > max_acc) or bool(cuts):
    if raw_buf is not None: return None
    chunk_len = (LANE_MAX - max(add, LANE_MAX - PIECE_MAX, LANE_MAX // 2 if b_load is not None else 0)) // one
    if ctx.dt != dtypes.int8 or not 4 <= shift <= 18 or chunk_len <= 0: return None
    use_g = k_g is not None and g_mode == 0 and chunk_len >= LANES
    outer_ks, k_in = ([k for k in ks if k is not k_g], unwrap(k_g)) if use_g else (sorted(ks, key=_rlen)[:-1], sorted(ks, key=_rlen)[-1])
    n_in = _rlen(k_in)
    step = next((d for d in range((chunk_len // LANES) * LANES, 0, -LANES) if n_in % d == 0), LANES) if use_g else chunk_len
    if use_g and step == LANES:
      outer_ks, n_reps, coalesced = _coalesce(outer_ks, n_in // LANES, a_i0, unwrap(w_i0), a_cond)
      saved_cuts = (prod(_rlen(k) for k in outer_ks) if outer_ks else 1) * n_reps - 1
      if not 0 < saved_cuts <= 62: return None
      pieces, wide = UOp.alloc((saved_cuts * LANES,), dtypes.int8, next(ctx.slot), AddrSpace.REG), ctx.qwide(shift)
      z_in = {k: _c32(0) for k in (k_in, *coalesced)}
      if outer_ks and a_cond is not None and prod(_rlen(k) for k in outer_ks) <= 9:
        mac, cut_i = qacc, 0
        for vals in itertools.product(*(range(_rlen(k)) for k in outer_ks)):
          sub = {k: _c32(v) for k, v in zip(outer_ks, vals)} | z_in
          cond = graph_rewrite(a_cond.substitute(sub), sym, name="tap_cond")
          mac = _emit_mac(ctx, mac, w, a, w_i0, a_i0, False, sub, sub, None if cond is UOp.const(True) else cond, True, n_reps,
                          _qsp(pieces, wide, _c32(cut_i), saved_cuts))
          cut_i += n_reps
      else:
        sub_o = {k: UOp.range(_rlen(k), next(ctx.axis)) for k in outer_ks}
        sub = sub_o | z_in
        mac = _emit_mac(ctx, qacc, w, a, w_i0, a_i0, False, sub, sub, a_cond.substitute(sub) if a_cond is not None else None,
                        True, n_reps, _qsp(pieces, wide, _lin(outer_ks, sub_o, dtypes.int32) * n_reps, saved_cuts))
        for okr in sub_o.values(): mac = mac.end(okr)
    else:
      sub_o = {k: UOp.range(_rlen(k), next(ctx.axis)) for k in outer_ks}
      n_chunks = 1 if (n_in <= step and outer_ks) else (n_in // step if use_g else (n_in + step - 1) // step)
      ko = UOp.range(n_chunks, next(ctx.axis)) if n_chunks > 1 else None
      kr = UOp.range(min(n_in, step) // LANES if use_g else min(n_in, step), next(ctx.axis))
      k_expr = (ko * step + (kr * LANES if use_g else kr)) if ko is not None else (kr * LANES if use_g else kr)
      saved_cuts = (prod(_rlen(k) for k in outer_ks) if outer_ks else 1) * n_chunks - 1
      if not 0 < saved_cuts <= 62: return None
      sub, sub_w = sub_o | {k_in: k_expr}, sub_o | {k_in: k_expr.minimum(n_in - 1) if (not use_g and n_in % step != 0) else k_expr}
      cut = _lin(outer_ks, sub_o, dtypes.int32) * n_chunks + (ko.cast(dtypes.int32) if ko is not None else 0)
      cond = a_cond.substitute(sub) if a_cond is not None else None
      if not use_g and n_in % step != 0: cond = (k_expr < n_in) if cond is None else (cond & (k_expr < n_in))
      pieces, wide = UOp.alloc((saved_cuts * LANES,), dtypes.int8, next(ctx.slot), AddrSpace.REG), ctx.qwide(shift)
      mac = _emit_mac(ctx, qacc, w, a, w_i0, a_i0, a_vec, sub, sub_w, cond, use_g).end(kr).ins(
        PIEOps.QSPLIT, *_qsp(pieces, wide, cut, saved_cuts), *_scratch(3, qacc), dtype=dtypes.void)
      for okr in ([ko] if ko is not None else []) + list(sub_o.values()): mac = mac.end(okr)
    return _finish(mac, saved_cuts, pieces, wide)

  def _emit_step(mac_in:UOp, sub:dict, cond:UOp|None) -> UOp:
    m = _emit_mac(ctx, mac_in, w, a, w_i0, a_i0, a_vec, sub, sub, cond,
                  k_g is not None, _rlen(k_g) // g_len if k_g is not None else 1, g_mode=g_mode, g_len=g_len)
    if k_g is not None and (rem_g:=_rlen(k_g) % g_len) > 0:
      off = _rlen(k_g) - rem_g
      if rem_g >= 3:
        st = sub | {k_g: k_g.const_like(off)}
        m = _emit_mac(ctx, m, w, a, w_i0, a_i0, a_vec, st, st, cond, True, 1, g_mode=2, g_len=rem_g)
      else:
        for ti in range(rem_g): m = _emit_mac(ctx, m, w, a, w_i0, a_i0, a_vec, st:=sub | {k_g: k_g.const_like(off + ti)}, st, cond, False)
    return m
  if (outer_ks:=[k for k in ks if k is not k_g]) and prod(_rlen(k) for k in outer_ks) <= (25 if k_g is None else 9):
    mac, z_g = qacc, ({k_g: k_g.const_like(0)} if k_g is not None else {})
    for vals in itertools.product(*(range(_rlen(k)) for k in outer_ks)):
      sub = {k: k.const_like(v) for k, v in zip(outer_ks, vals)} | z_g
      cond = graph_rewrite(a_cond.substitute(sub), sym, name="tap_cond") if a_cond is not None else None
      if cond is not UOp.const(False): mac = _emit_step(mac, sub, None if cond is UOp.const(True) else cond)
  else:
    sub = {k: _c32(0) if k is k_g else UOp.range(_rlen(k), next(ctx.axis)) for k in ks}
    mac = _emit_step(qacc, sub, a_cond.substitute(sub) if a_cond is not None else None)
    for k in ks: mac = mac if k is k_g else mac.end(sub[k])
  return _finish(mac)
def _emit_max_reduce(ctx:MinCtx, r:UOp) -> UOp|None:
  if ctx.dt not in _I_OP or r.arg[0] is not Ops.MAX or ctx.lane not in r.ranges: return None
  x, ks, cond = _strip(r.src[0]), list(r.src[1:]), None
  if x.op is Ops.WHERE and _cval(x.src[2]) == ctx.lo:
    cond, x = x.src[0], _strip(x.src[1])
    if x.op is Ops.WHERE and _cval(x.src[2]) == 0 and x.src[1].op is Ops.INDEX: cond, x = (cond if cond is x.src[0] else cond & x.src[0]), x.src[1]
  if x.op is not Ops.INDEX or x.dtype != ctx.dt or not all(map(_is_const_rng, ks)) or _index_step(x.src[1].get_idx(), ctx.lane) != 1: return None
  if (valid:=x.src[1].get_valid()) is not UOp.const(True): cond = valid if cond is None else (cond if cond is valid else cond & valid)
  idx0 = x.src[1].get_idx().substitute(ctx.zero)
  if (cond is not None and ctx.lane in cond.ranges) or idx0.divides(ctx.lanes) is None: return None
  sub, vlo = {k: UOp.range(_rlen(k), next(ctx.axis)) for k in ks}, ctx.const_vec(ctx.lo)
  acc = UOp.alloc((ctx.lanes,), ctx.dt, next(ctx.slot), AddrSpace.REG)
  init = _at(acc).ins(PIEOps.VST, vlo, UOp.group(UOp(Ops.NOOP), idx0.substitute({k: k.const_like(0) for k in ks})), dtype=dtypes.void)
  vx = _at(x.src[0], idx0.substitute(sub)).ins(PIEOps.VLD, *([cond.substitute(sub), vlo] if cond is not None else []), dtype=ctx.dt)
  cur = _at(acc.after(init, *sub.values())).ins(PIEOps.VLD, dtype=ctx.dt)
  st = _at(acc).ins(PIEOps.VST, cur.ins(PIEOps.VMAX, vx, dtype=ctx.dt), dtype=dtypes.void).end(*sub.values())
  return _at(acc.after(st)).ins(PIEOps.VLD, dtype=ctx.dt)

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
  va, vb, vt, vf = (unwrap(v) for v in vs)
  m = va.ins(cmp_op, vb, dtype=cdt)
  return vt.ins(PIEOps.VAND, m, dtype=ctx.dt).ins(PIEOps.VOR, vf.ins(PIEOps.VAND, m.ins(PIEOps.VNOT, dtype=cdt), dtype=ctx.dt), dtype=ctx.dt)

pm_emit = PatternMatcher([
  (UPat(Ops.WHERE, _W_OP, src=(UPat(Ops.CMPLT, src=(_A, _B)), UPat.var("t"), UPat.var("f"))),
   lambda ctx, a, b, t, f: _emit_where(ctx, PIEOps.VCMPLT, a, b, t, f)),
  (UPat(Ops.WHERE, _W_OP, src=(UPat(Ops.CMPEQ, src=(_A, _B)), UPat.var("t"), UPat.var("f"))),
   lambda ctx, a, b, t, f: _emit_where(ctx, PIEOps.VCMPEQ, a, b, t, f)),
  (UPat(Ops.REDUCE, _W_OP, name="r"), _emit_max_reduce),
  (UPat((Ops.SHR, Ops.ADD, Ops.MUL), _W_OP, name="u"),
   lambda ctx, u: _emit_qacc_op(ctx, u) if ctx.lane in u.ranges or any(_is_pie(x) for x in u.toposort()) else None),
  (UPat(Ops.ADD, _W_OP, src=(_A, UPat(Ops.MUL, src=(_B, _C)))), lambda ctx, a, b, c: _bin(ctx, PIEOps.VSUBS, a, b) if _cval(c) == -1 else None),
  (UPat(Ops.ADD, _W_OP, src=(UPat(Ops.MUL, src=(_B, _C)), _A)), lambda ctx, a, b, c: _bin(ctx, PIEOps.VSUBS, a, b) if _cval(c) == -1 else None),
  (UPat(Ops.ADD, _W_OP, src=(_A, _B)), lambda ctx, a, b: _bin(ctx, PIEOps.VADDS, a, b)),
  (UPat(Ops.MAX, _W_OP, src=(_A, _B)), lambda ctx, a, b: _bin(ctx, PIEOps.VMAX, a, b)),
  (UPat(Ops.MAX, _W_OP, src=(_A ^ -1, _B ^ -1)).or_casted() ^ -1, lambda ctx, a, b: _bin(ctx, PIEOps.VMIN, a, b)),
  (UPat(Ops.MAX, _W_OP, src=(_A ^ -1, _B)).or_casted() ^ -1,
   lambda ctx, a, b: _bin(ctx, PIEOps.VMIN, a, UOp.const(~c, ctx.dt)) if (c:=_cval(b)) is not None and ctx.lo <= ~c <= ctx.hi else None),
  (UPat(Ops.MAX, _W_OP, src=(_B, _A ^ -1)).or_casted() ^ -1,
   lambda ctx, a, b: _bin(ctx, PIEOps.VMIN, a, UOp.const(~c, ctx.dt)) if (c:=_cval(b)) is not None and ctx.lo <= ~c <= ctx.hi else None),
  (UPat(Ops.AND, _W_OP, src=(_A, _B)), lambda ctx, a, b: _bin(ctx, PIEOps.VAND, a, b, False)),
  (UPat(Ops.OR, _W_OP, src=(_A, _B)), lambda ctx, a, b: _bin(ctx, PIEOps.VOR, a, b, False)),
  (UPat(Ops.XOR, _W_OP, src=(_A, _B)), lambda ctx, a, b: _bin(ctx, PIEOps.VXOR, a, b, False)),
  (UPat(Ops.SHL, _W_OP, src=(_A, _B)), _shl),
])

# ***** 4. LinearScanRegallocContext + Xtensa LX7 PIE ASM table *****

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
    return [buf] + [u.substitute({self.spill_buf: buf}) for u in uops]

def _alloc_vreg(ctx:MinLinearContext, x:UOp) -> tuple[UOp, list[UOp]]|None:
  if not _is_pie(x): return None
  code = x.body.arg.code
  r = (vreg(next(ctx.vregs), x.dtype, Q),) if code in Q_DEF_OPS else (QACC,) if code in QACC_DEF_OPS else None
  if r is None: return None
  nx = x.src[1].ins(code, *x.src[2:], dtype=x.dtype, regs=r)
  return nx, [nx]

pm_pre_regalloc = PatternMatcher([(UPat(Ops.CALL, name="x"), _alloc_vreg)])
pm_regalloc = PatternMatcher([(UPat({Ops.CALL, Ops.RANGE, Ops.END}, name="x"), regalloc_rewrite)])

def _asm(ins:str, ops:str="") -> str: return f'__asm__ volatile("{ins}" : : {ops} : "memory");'

def _qsp_lines(q0:str, q1:str, q2:str, h_inc:int) -> list[str]:
  return [
    "ee.st.qacc_l.l.128.ip %[vp], 16", "ee.st.qacc_h.l.128.ip %[vp], -16", "rur.qacc_l_4 %[t0]", "rur.qacc_h_4 %[t1]",
    f"ee.srcmb.s8.qacc {q0}, %[s12], 0", f"ee.vst.128.ip {q0}, %[h], {h_inc}", "and %[t0], %[t0], %[mk]", "and %[t1], %[t1], %[mk]",
    f"ee.vld.128.ip {q2}, %[m], 0", f"ee.vld.128.ip {q0}, %[vp], 16", f"ee.vld.128.ip {q1}, %[vp], -16",
    f"ee.andq {q0}, {q0}, {q2}", f"ee.andq {q1}, {q1}, {q2}", f"ee.vst.128.ip {q0}, %[vp], 16", f"ee.vst.128.ip {q1}, %[vp], -16",
    "ee.ld.qacc_l.l.128.ip %[vp], 16", "ee.ld.qacc_h.l.128.ip %[vp], -16", "wur.qacc_l_4 %[t0]", "wur.qacc_h_4 %[t1]",
  ]

def _qsplit_asm(u:UOp, a:dict[int, str]) -> str:
  body = "\\n".join(_qsp_lines(_q(u.src[6]), _q(u.src[7]), _q(u.src[8]), 0))
  return (f'if ({a[3]} < {unwrap(_cval(u.src[5]))}) {{{{ unsigned _v[8] __attribute__((aligned(16))), *_p = _v; int _a, _b; '
          f'__asm__ volatile("{body}" : [vp]"+r"(_p), [t0]"=&r"(_a), [t1]"=&r"(_b) '
          f': [h]"r"({a[1]}), [m]"r"({a[2]}), [s12]"r"({LOW_BITS}), [mk]"r"(0xfff00f) : "memory"); }}}}')

def _qjoin_asm(u:UOp, a:dict[int, str]) -> str:
  qd, w0, w1, shift, cuts = _q(u), _q(u.src[6]), _q(u.src[7]), unwrap(_cval(u.src[4])), unwrap(_cval(u.src[5]))
  low, reps = min(shift, LOW_BITS), 1 << max(0, LOW_BITS - min(shift, LOW_BITS) - 6)
  lines = [f"ee.srcmb.s8.qacc {w0}, %1, 0", f"ee.vld.128.ip {w1}, %2, 0", f"ee.vld.128.ip {w0}, %0, 16"]
  if reps == 1:
    lines += [*((["loopgtz %3, 1f", f"ee.vmulas.s8.qacc.ld.ip {w0}, %0, 16, {w0}, {w1}", "1:"]) if cuts > 1 else []),
              f"ee.vmulas.s8.qacc {w0}, {w1}"]
  else:
    loop = ["loopgtz %3, 1f", *[f"ee.vmulas.s8.qacc {w0}, {w1}"] * reps, f"ee.vld.128.ip {w0}, %0, 16", "1:"] if cuts > 1 else []
    lines += loop + [f"ee.vmulas.s8.qacc {w0}, {w1}"] * reps
  ins = "\\n".join([*lines, f"ee.srcmb.s8.qacc {qd}, %4, 0"])
  ops = f'"r"({low}), "r"({a[2]}), "r"({cuts - 1}), "r"({shift - low})'
  return f'{{{{ const void *_h = {a[1]}; __asm__ volatile("{ins}" : "+r"(_h) : {ops} : "memory"); }}}}'

_QPACK8_FN = (
  "#ifndef __MIN_QPACK8_DEF\n#define __MIN_QPACK8_DEF\n"
  "static __attribute__((noinline)) void __min_qpack8(unsigned *_o, const int *_a, int _d) { for (int _h = 0; _h < 2; _h++, _a += 4) {\n"
  "  unsigned _l[4], _u[4]; for (int _i = 0; _i < 4; _i++) { long long _x = (long long)_a[_i]+_d; _l[_i] = (unsigned)_x; _u[_i] = _x>>32 & 0xffu; }\n"
  "  _o[4*_h] = _l[0]; _o[4*_h+1] = _u[0] | _l[1]<<8; _o[4*_h+2] = _l[1]>>24 | _u[1]<<8 | _l[2]<<16;\n"
  "  _o[4*_h+3] = _l[2]>>16 | _u[2]<<16 | _l[3]<<24; _o[8+_h] = _l[3]>>8 | _u[3]<<24; }}\n#endif")
_QPACK16_FN = (
  "#ifndef __MIN_QPACK16_DEF\n#define __MIN_QPACK16_DEF\n"
  "static __attribute__((noinline)) void __min_qpack16(unsigned *_o, const int *_a, int _d) { for (int _h = 0; _h < 2; _h++, _a += 8) {\n"
  "  unsigned _v0=_a[0]+_d,_v1=_a[1]+_d,_v2=_a[2]+_d,_v3=_a[3]+_d,_v4=_a[4]+_d,_v5=_a[5]+_d,_v6=_a[6]+_d,_v7=_a[7]+_d;\n"
  "  _o[4*_h] = (_v0&0xfffffu)|_v1<<20; _o[4*_h+1] = (_v1>>12&0xffu)|(_v2&0xfffffu)<<8|_v3<<28;\n"
  "  _o[4*_h+2] = (_v3>>4&0xffffu)|_v4<<16; _o[4*_h+3] = (_v4>>16&0xfu)|(_v5&0xfffffu)<<4|_v6<<24; _o[8+_h] = (_v6>>8&0xfffu)|_v7<<12; }}\n#endif")

def _qpack_asm(u:UOp, a:dict[int, str]) -> str:
  call = f"{'__min_qpack8' if unwrap(_cval(u.src[4])) == 8 else '__min_qpack16'}({a[0]}, {a[1]}, {a[2]});"
  return f"if ({a[4]}) {call}" if 4 in a else call
def _vld_asm(u:UOp, a:dict[int, str]) -> str:
  ld = _asm(f"ee.vld.128.ip {_q(u)}, %0, 0", f'"r"({a[0]})')
  if 1 not in a: return ld
  els = _asm(f"ee.orq {_q(u)}, {_q(u.src[3])}, {_q(u.src[3])}") if len(u.src) > 3 and u.src[3].dtype != dtypes.void else _asm(f"ee.zero.q {_q(u)}")
  return f'if ({a[1]}) {{{{ {ld} }}}} else {{{{ {els} }}}}'
def _vldu_asm(u:UOp, a:dict[int, str]) -> str:
  qd, qt = _q(u), _q(u.src[3]) if _q(u.src[3]) != _q(u) else _q(u.src[2])
  end_i, extra = ("add %[e], %[p], %[n]", f', [n]"r"({a[3]})') if 3 in a else ("addi %[e], %[p], 15", "")
  ins = f"{end_i}\\nee.ld.128.usar.ip {qd}, %[p], 0\\nee.vld.128.ip {qt}, %[e], 0\\nee.src.q {qd}, {qd}, {qt}"
  return f'{{{{ const void *_p = {a[0]}; void *_e; __asm__ volatile("{ins}" : [e]"=&r"(_e) : [p]"r"(_p){extra} : "memory"); }}}}'
def _qmac_asm(u:UOp, a:dict[int, str]) -> str:
  st = _s(u.src[2].dtype if len(u.src) <= 4 else u.src[5].dtype)
  if len(u.src) <= 4: return _asm(f"ee.vmulas.{st}.qacc {_q(u.src[2])}, {_q(u.src[3])}")
  qw, qa, md = _q(u.src[5]), _q(u.src[6]), unwrap(_cval(u.src[7]))
  if md == 2:
    ins = (f"addi %[e], %[a], 15\\nee.ld.128.usar.ip {qa}, %[a], 0\\nee.vld.128.ip {qw}, %[e], 0\\n"
           f"ee.src.q {qa}, {qa}, {qw}\\nee.vld.128.ip {qw}, %[w], 0\\nee.vmulas.{st}.qacc {qw}, {qa}")
    return f'if ({a[3]}) {{{{ void *_e; __asm__ volatile("{ins}" : [e]"=&r"(_e) : [w]"r"({a[1]}), [a]"r"({a[2]}) : "memory"); }}}}'
  al = f"ee.vld.128.ip {qa}, %1, 0" if md else f"ee.vldbc.{16 if st == 's16' else 8}.ip {qa}, %1, 0"
  ins, ops = f"ee.vld.128.ip {qw}, %0, 0\\n{al}\\nee.vmulas.{st}.qacc {qw}, {qa}", f'"r"({a[1]}), "r"({a[2]})'
  return f'if ({a[3]}) {{{{ {_asm(ins, ops)} }}}}'
def _vsmulas_asm(u:UOp, a:dict[int, str]) -> str:
  qa, w0, w1, cfg, dt = _q(u.src[4]), _q(u.src[5]), _q(u.src[6]), unwrap(_cval(u.src[7])), u.src[4].dtype
  g_mode, g, n_reps, st, ws = cfg >> 24, (cfg >> 16) & 0xff, cfg & 0xffff, _s(dt), (w0, w1)
  a_ld = ([f"addi %[e], %[a], {g * dt.itemsize - 1}", f"ee.ld.128.usar.ip {qa}, %[a], {16 if n_reps > 1 else 0}",
           f"ee.vld.128.ip {w0}, %[e], 0", f"ee.src.q {qa}, {qa}, {w0}"] if g_mode == 2 else
          [f"ee.vld.l.64.ip {qa}, %[a], 8"] if g_mode == 1 else [f"ee.vld.128.ip {qa}, %[a], 16"])
  vsm = [*a_ld, f"ee.vld.128.ip {w0}, %[w], 16", f"ee.vld.128.ip {w1}, %[w], 16",
         *[f"ee.vsmulas.{st}.qacc.ld.incp {ws[i % 2]}, %[w], {ws[i % 2]}, {qa}, {i}" for i in range(g - 2)],
         f"ee.vsmulas.{st}.qacc {ws[(g - 2) % 2]}, {qa}, {g - 2}", f"ee.vsmulas.{st}.qacc {ws[(g - 1) % 2]}, {qa}, {g - 1}"]
  def _plain(lines:list[str], cnt:int=0) -> str:
    e_d, e_o = (' void *_e;', ', [e]"=&r"(_e)') if g_mode == 2 else ("", "")
    c_op = f': [cnt]"r"({cnt})' if cnt else ":"
    ins = "\\n".join(lines)
    return f'{{{{ const void *_w = {a[1]}, *_a = {a[2]};{e_d} __asm__ volatile("{ins}" : [w]"+r"(_w), [a]"+r"(_a){e_o} {c_op} : "memory"); }}}}'
  if len(u.src) < 12:
    body = _plain(["loopgtz %[cnt], 1f", *vsm, "1:"] if n_reps > 1 else vsm, n_reps if n_reps > 1 else 0)
    return f'if ({a[7]}) {body}' if 7 in a else body
  cut_c, saved_cuts, qsp = _cval(u.src[10]), unwrap(_cval(u.src[11])), _qsp_lines(qa, w0, w1, 16)
  def _fused(lines:list[str], cnt:int=0, tail:str="") -> str:
    ins, c_op = "\\n".join(lines), f'[cnt]"r"({cnt}), ' if cnt else ""
    return (f'{{{{ const void *_w = {a[1]}, *_a = {a[2]}; void *_h = {a[7]}; unsigned _v[8] __attribute__((aligned(16))), *_p = _v; int _t0, _t1; '
            f'__asm__ volatile("{ins}" : [w]"+r"(_w), [a]"+r"(_a), [vp]"+r"(_p), [h]"+r"(_h), [t0]"=&r"(_t0), [t1]"=&r"(_t1) '
            f': {c_op}[m]"r"({a[8]}), [s12]"r"({LOW_BITS}), [mk]"r"(0xfff00f) : "memory");{tail} }}}}')
  if cut_c is not None:
    do_tail = (cut_c + n_reps - 1) < saved_cuts
    core = ((_fused([*vsm, *qsp]) if do_tail else _plain(vsm)) if n_reps == 1 else
            _fused(["loopgtz %[cnt], 1f", *vsm, *qsp, "1:", *([] if do_tail else vsm)], n_reps if do_tail else n_reps - 1))
    if 11 not in a: return core
    if (nz:=min(n_reps, saved_cuts - cut_c)) <= 0: return f'if ({a[11]}) {core}'
    z_ins = "\\n".join([f"ee.zero.q {qa}", *[f"ee.vst.128.ip {qa}, %0, {16 if i + 1 < nz else 0}" for i in range(nz)]])
    return f'if ({a[11]}) {core} else {{{{ void *_hz = {a[7]}; __asm__ volatile("{z_ins}" : "+r"(_hz) : : "memory"); }}}}'
  qsp_ins = "\\n".join(qsp)
  tail = (f' if (({a[9]} + {n_reps - 1}) < {saved_cuts}) {{{{ __asm__ volatile("{qsp_ins}" : [vp]"+r"(_p), [h]"+r"(_h), [t0]"=&r"(_t0), '
          f'[t1]"=&r"(_t1) : [m]"r"({a[8]}), [s12]"r"({LOW_BITS}), [mk]"r"(0xfff00f) : "memory"); }}}}') if n_reps - 1 < saved_cuts else ""
  core = _fused(["loopgtz %[cnt], 1f", *vsm, *qsp, "1:", *vsm], n_reps - 1, tail) if n_reps > 1 else _fused(vsm, 0, tail)
  if 11 not in a: return core
  return (f'if ({a[11]}) {core} else {{{{ signed char *_hz = (signed char*)({a[7]}); __asm__ volatile("ee.zero.q {qa}" : : : "memory"); '
          f'for (int _zi = 0; _zi < {n_reps} && ({a[9]} + _zi) < {saved_cuts}; _zi++) '
          f'__asm__ volatile("ee.vst.128.ip {qa}, %0, 16" : "+r"(_hz) : : "memory"); }}}}')
def _vldbc_asm(u:UOp, a:dict[int, str]) -> str:
  ld = _asm(f"ee.vldbc.{8 * u.dtype.itemsize}.ip {_q(u)}, %0, 0", f'"r"({a[0]})')
  return ld if 1 not in a else f'if ({a[1]}) {{{{ {ld} }}}} else {{{{ {_asm(f"ee.zero.q {_q(u)}")} }}}}'
def _vst_asm(u:UOp, a:dict[int, str]) -> str:
  qv = _q(u.src[2])
  if len(u.src) >= 6 and (u.src[4] in Q or vdef(u.src[4]) is not None):
    qt, qs = _q(u.src[4]), _q(u.src[5])
    ins = f"ee.orq {qt}, {qv}, {qv}\\nee.vunzip.8 {qt}, {qs}\\nee.vst.l.64.ip {qt}, %0, 0"
    r_o, r_t = '"r"(_o)', '"r"(_t)'
    return (f'{{{{ void *_o = {a[0]}; int _n = {a[2]}; if (_n == 8 && ((unsigned)_o & 7) == 0) {{{{ {_asm(ins, r_o)} }}}} '
            f'else {{{{ short _t[8] __attribute__((aligned(16))); {_asm(f"ee.vst.128.ip {qv}, %0, 0", r_t)} '
            f'for (int _i = 0; _i < _n; _i++) ((signed char*)_o)[_i] = (signed char)_t[_i]; }}}} }}}}')
  if 2 not in a: return _asm(f"ee.vst.128.ip {qv}, %0, 0", f'"r"({a[0]})')
  st_t = _asm(f"ee.vst.128.ip {qv}, %0, 0", '"r"(_t)')
  return (f'{{{{ void *_o = {a[0]}; int _n = ({a[2]}) * {u.src[2].dtype.itemsize}; if ((((unsigned)_o | (unsigned)_n) & 7) == 0) {{{{ '
          f'if (_n) __asm__ volatile("ee.vst.l.64.ip {qv}, %0, 8" : "+r"(_o) : : "memory"); '
          f'if (_n > 8) __asm__ volatile("ee.vst.h.64.ip {qv}, %0, 0" : "+r"(_o) : : "memory"); }}}} else {{{{ '
          f'signed char _t[16] __attribute__((aligned(16))); {st_t} __builtin_memcpy(_o, _t, _n); }}}} }}}}')
def _vwide_asm(u:UOp, a:dict[int, str]) -> str:
  s0, s1, s2, s3 = (_q(u.src[i]) for i in range(3, 7))
  ins = "\\n".join(["loopgtz %2, 1f", f"ee.vld.128.ip {s0}, %1, 16", f"ee.zero.q {s1}", f"ee.zero.q {s2}", f"ee.zero.q {s3}",
                    f"ee.vzip.8 {s0}, {s1}", f"ee.vzip.16 {s0}, {s2}", f"ee.vzip.16 {s1}, {s3}",
                    *(f"ee.vst.128.ip {q}, %0, 16" for q in (s0, s2, s1, s3)), "1:"])
  return f'{{{{ void *_o = {a[0]}; const void *_t = {a[1]}; int _n = 16; __asm__ volatile("{ins}" : "+r"(_o), "+r"(_t), "+r"(_n) : : "memory"); }}}}'
def _vlut_asm(u:UOp, a:dict[int, str]) -> str:
  qd, vx = _q(u), _q(u.src[2])
  s0, s1, s2, s3, s4 = [q for q in (_q(u.src[i]) for i in range(3, 9)) if q != qd][:5]
  dsts, idxs = (qd, s2, s3, s4), (s0, s1)
  return _asm("\\n".join([f"ee.orq {s0}, {vx}, {vx}", f"ee.zero.q {s1}", f"ee.vzip.8 {s0}, {s1}",
                          *(f"ee.ldxq.32 {dsts[i // 4]}, {idxs[i // 8]}, %0, {i % 4}, {i % 8}" for i in range(16)),
                          f"ee.vunzip.16 {qd}, {s2}", f"ee.vunzip.16 {s3}, {s4}", f"ee.vunzip.8 {qd}, {s3}"]), f'"r"({a[0]})')

def _qsums_asm(u:UOp, a:dict[int, str]) -> str:
  st_ins = "ee.st.qacc_l.l.128.ip %0, 16\\nee.st.qacc_h.l.128.ip %0, 16\\nee.st.qacc_l.h.32.ip %0, 4\\nee.st.qacc_h.h.32.ip %0, 0"
  is8 = unwrap(_cval(u.src[3])) == 8
  body = ('_s[0] = (int)_a; _s[1] = (int)((_b >> 8) | (_c << 24)); _s[2] = (int)((_c >> 16) | (_d << 16)); _s[3] = (int)((_d >> 24) | (_e << 8));'
          if is8 else '_s[0] = (int)(_a << 12) >> 12; _s[1] = (int)((_a >> 20 | _b << 12) << 12) >> 12; _s[2] = (int)(_b << 4) >> 12; '
          '_s[3] = (int)((_b >> 28 | _c << 4) << 12) >> 12; _s[4] = (int)((_c >> 16 | _d << 16) << 12) >> 12; '
          '_s[5] = (int)(_d << 8) >> 12; _s[6] = (int)((_d >> 24 | _e << 8) << 12) >> 12; _s[7] = (int)_e >> 12;')
  return (f'{{{{ unsigned _v[10] __attribute__((aligned(16))), *_o = _v; int *_s = {a[1]}; '
          f'__asm__ volatile("{st_ins}" : "+r"(_o) : : "memory"); for (int _h = 0; _h < 2; _h++, _s += {4 if is8 else 8}) '
          f'{{{{ unsigned _a = _v[4*_h], _b = _v[4*_h+1], _c = _v[4*_h+2], _d = _v[4*_h+3], _e = _v[8+_h]; {body} }}}} }}}}')

_QINIT_INS = "ee.ld.qacc_l.l.128.ip %0, 16\\nee.ld.qacc_h.l.128.ip %0, 16\\nee.ld.qacc_l.h.32.ip %0, 4\\nee.ld.qacc_h.h.32.ip %0, -36"
ASM = {
  PIEOps.VLD: _vld_asm, PIEOps.VLD_U: _vldu_asm, PIEOps.VLDBC: _vldbc_asm, PIEOps.VST: _vst_asm,
  PIEOps.VWIDE: _vwide_asm, PIEOps.VLUT: _vlut_asm, PIEOps.QSUMS: _qsums_asm,
  PIEOps.QPACK: _qpack_asm, PIEOps.QINIT: lambda u, a: _asm(_QINIT_INS, f'"a"({a[0]})'),
  PIEOps.QMAC: _qmac_asm, PIEOps.VSMULAS: _vsmulas_asm, PIEOps.QSPLIT: _qsplit_asm, PIEOps.QJOIN: _qjoin_asm,
  PIEOps.VZERO: lambda u, a: _asm(f"ee.zero.q {_q(u)}"), PIEOps.QZERO: lambda u, a: _asm("ee.zero.qacc"),
  PIEOps.AZERO: lambda u, a: _asm("ee.zero.accx"), PIEOps.VNOT: lambda u, a: _asm(f"ee.notq {_q(u)}, {_q(u.src[1])}"),
  PIEOps.QREAD: lambda u, a: _asm(f"ee.srcmb.{_s(u.dtype)}.qacc {_q(u)}, %0, 0", f'"r"({a[1]})'),
  PIEOps.AMAC: lambda u, a: _asm(f"ee.vmulas.{_s(u.src[2].dtype)}.accx {_q(u.src[2])}, {_q(u.src[3])}"),
  PIEOps.AREAD: lambda u, a: f'{{{{ int _v; __asm__ volatile("rur.accx_0 %0" : "=r"(_v) : : "memory"); *{a[1]} = _v; }}}}',
  PIEOps.IF_B: lambda u, a: f'if ({a[1]}) {{{{', PIEOps.IF_ELSE: lambda u, a: '}} else {{', PIEOps.IF_E: lambda u, a: '}}',
  **{op: (lambda mn: lambda u, a: _asm(f"{mn.format(_s(u.dtype))} {_q(u)}, {_q(u.src[1])}, {_q(u.src[2])}"))(mn)
     for op, mn in [(PIEOps.VADDS, "ee.vadds.{}"), (PIEOps.VSUBS, "ee.vsubs.{}"), (PIEOps.VMIN, "ee.vmin.{}"), (PIEOps.VMAX, "ee.vmax.{}"),
                    (PIEOps.VCMPLT, "ee.vcmp.lt.{}"), (PIEOps.VCMPEQ, "ee.vcmp.eq.{}"),
                    (PIEOps.VAND, "ee.andq"), (PIEOps.VOR, "ee.orq"), (PIEOps.VXOR, "ee.xorq")]},
}

def _missing(cur:set[UOp], srcs) -> list[UOp]:
  gate = lambda v: v not in cur and v.op not in {Ops.AFTER, Ops.END, Ops.RANGE, Ops.STORE, Ops.CALL, Ops.NATIVE}  # noqa: E731
  extra = list(dict.fromkeys(u for s in srcs if s not in cur for u in s.toposort(gate=gate)))
  cur.update(extra)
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
  if x.op is Ops.END:
    for r in x.src[1:]:
      if r.op is Ops.RANGE and len(ctx) > 1: ctx.pop()
  ex = _missing(ctx[-1], x.src) if len(ctx) > 1 and x.op not in {Ops.END, Ops.RANGE} else []
  ctx[-1].add(x)
  if x.op is Ops.RANGE: ctx.append(ctx[-1].copy())
  return (x, ex + [x]) if ex else None

pm_post_regalloc = PatternMatcher([(UPat(Ops.CALL, name="x"), _emit_pie), (UPat(tuple(Ops), name="x"), _sync_scope)])

# ***** 5. Thin Scheduler + Renderer *****

def _nbytes(x:UOp) -> int: return x.src[0].max_numel() * x.src[0].dtype.itemsize
def _out_step(k, r:UOp) -> int: return abs(_index_step(k.ast.src[0].src[0].src[0].src[1].get_idx(), r) or 0)

def _outermost(k, key:Callable[[UOp], int]):
  for i, x in enumerate(loops:=k.upcastable_dims()):
    if (y:=max(loops[i:], key=lambda j: key(k.rngs[j]))) != x: k.apply_opt(Opt(OptOps.SWAP, x, y))
  return k

def _tile_dcache(k):
  if len(axes:=k.upcastable_dims()) < 2: return k
  outer, own = [k.rngs[i] for i in axes], dict[int, int]()
  for x in k.bufs:
    if outer[0] not in x.src[1].ranges and (first:=next((i for i, r in enumerate(outer) if r in x.src[1].ranges), None)) is not None:
      own[first] = own.get(first, 0) + _nbytes(x)
  if not own or own[at:=max(own, key=lambda i: own[i])] <= DCACHE_BYTES: return k
  sizes, tk, few = [_rlen(r) for r in outer], k.copy(), own[at] <= DCACHE_BYTES * 5 // 4
  steps = [[d for d in range(1, n + 1) if n % d == 0] for n in sizes]
  def used(block:Sequence[int], out:bool=False) -> float:
    return sum(_nbytes(x) * prod(n / _rlen(r) for n, r in zip(block, outer) if r in x.src[1].ranges) for x in k.bufs
               if outer[0] in x.src[1].ranges and (out or outer[at] not in x.src[1].ranges))
  fit = [b for b in itertools.product(*steps[:at]) if used(b, few) <= (own[at] if few else 2 * DCACHE_BYTES) and used(sizes) > 4 * DCACHE_BYTES]
  block, tile = max(fit, key=lambda b: (prod(b), b[-1]), default=()), max(d for d in steps[at] if d == 1 or own[at] * d <= DCACHE_BYTES * sizes[at])
  try:
    for r, n in [*zip(outer, block), *(zip(outer[at+1:], sizes[at+1:]) if block else ()), (outer[at], tile)]:
      if n > 1: tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(r), (n, AxisType.LOOP)))
    if not block:
      for aa, bb in reversed(list(itertools.pairwise(axes[:at+1]))): tk.apply_opt(Opt(OptOps.SWAP, aa, bb))
  except KernelOptError: return k
  return tk

def _is_narrow_i16(dt:DType, uops) -> bool:
  return (bool(uops) and dt in (dtypes.int8, dtypes.uint8) and not any(u.op is Ops.REDUCE for u in uops)
          and any(u.op is Ops.INDEX and u.dtype == dtypes.int16 for u in uops)
          and not any(u.op is Ops.INDEX and u.dtype in (dtypes.int8, dtypes.uint8) for u in uops))

def _red_vdt(x:UOp) -> DType|None:
  return next((f.dtype for u in x.toposort() if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD for b in (_strip(u.src[0]),)
               for s in (b.src if b.op is Ops.MUL else (b,)) if (f:=_strip(s)).op is Ops.INDEX and f.dtype in _I_OP), None)

def _optimize_min(k):
  k, st = k.copy(), next((u for u in k.ast.toposort() if u.op is Ops.STORE), None)
  if st is not None and st.src[0].dtype in (*_V_OP, dtypes.int32, dtypes.float32):
    vdt = st.src[0].dtype if st.src[0].dtype in _V_OP else (_red_vdt(st.src[1]) if st.src[0].dtype == dtypes.float32 else None)
    st_uops = st.src[1].toposort() if vdt is not None and st.src[0].dtype in _V_OP else ()
    if _is_narrow_i16(st.src[0].dtype, st_uops): vdt = dtypes.int16
    if (st_uops and (any(u.op is Ops.REDUCE and dtypes.is_float(u.dtype) for u in st_uops)
                     or (st.src[0].dtype == dtypes.int16 and any(dtypes.is_float(u.dtype) for u in st_uops)
                         and not any(u.op is Ops.REDUCE and u.dtype in (dtypes.int32, dtypes.int64) for u in st_uops)))):
      vdt = None
    if vdt is not None:
      lanes, out_idx = LANES // vdt.itemsize, st.src[0].src[1].get_idx()
      w_idxs = [f.src[1].get_idx() for u in st.src[1].toposort() if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD
                and (b:=_strip(u.src[0])).op is Ops.MUL for s in b.src if (f:=_strip(s)).op is Ops.INDEX and f.dtype == vdt]
      up_dims = [i for i in k.upcastable_dims() if _is_const_rng(k.rngs[i])]
      preds = (lambda r: _rlen(r) % lanes == 0 and _index_step(out_idx, r) == 1,
               lambda r: _rlen(r) % lanes == 0 and any(_index_step(wi, r) == 1 for wi in w_idxs),
               lambda r: _rlen(r) > lanes // 4 and _index_step(out_idx, r) == 1)
      if (pick:=next((i for p in preds for i in up_dims if p(k.rngs[i])), None)) is not None:
        if _rlen(k.rngs[pick]) % lanes != 0: k.apply_opt(Opt(OptOps.PADTO, pick, lanes))
        k.apply_opt(Opt(OptOps.SPLIT, pick, (lanes, AxisType.UPCAST)))
    has_up = any(r.arg[0] is AxisType.UPCAST for r in k.rngs)
    has_dot = any(u.op is Ops.REDUCE and u.arg[0] is Ops.ADD and u.dtype == dtypes.int32
                  and any(_is_const_rng(r) and _rlen(r) % 8 == 0 for r in u.src[1:]) for u in k.ast.toposort())
    if has_up or has_dot:
      if has_up and len(k.ast.src) == 1: k = _tile_dcache(_outermost(k, functools.partial(_out_step, k)))
      if (nc:=k.ren.global_max[0]) > 1 and prod(s for s in k.full_shape if isinstance(s, int)) >= MULTICORE_MIN_WORK:
        cands = [i for i in k.upcastable_dims() if k.rngs[i].arg[0] is not AxisType.UPCAST and _rlen(k.rngs[i]) >= nc]
        if cands: k.apply_opt(Opt(OptOps.SPLIT, max(cands, key=lambda i: _rlen(k.rngs[i])), (nc, AxisType.GLOBAL, True)))
      return k
  return hand_coded_optimizations(k)

def _emit_accx_dot(ctx:dict, end:UOp, o:UOp, x_raw:UOp, lane:UOp|None) -> UOp|None:
  reduces = [u for u in x_raw.toposort() if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD]
  if len(reduces) != 1 or (r:=reduces[0]).dtype != dtypes.int32 or (mul:=_strip(r.src[0])).op is not Ops.MUL: return None
  if not all(map(_is_const_rng, ks:=list(r.src[1:]))): return None
  f0, f1 = (_strip(s) for s in mul.src)
  if f0.op is not Ops.INDEX or f1.op is not Ops.INDEX or (dt:=f0.dtype) not in _I_OP or f1.dtype != dt: return None
  lanes = LANES // dt.itemsize
  k_in = next((k for k in ks if _rlen(k) % lanes == 0 and _index_step(f0.src[1].get_idx(), k) == 1
               and _index_step(f1.src[1].get_idx(), k) == 1), None)
  if k_in is None: return None
  c0, c1 = (v if (v:=f.src[1].get_valid()) is not UOp.const(True) else None for f in (f0, f1))
  if (c0 is not None and k_in in c0.ranges) or (c1 is not None and k_in in c1.ranges): return None
  loop_lane = UOp.range(_rlen(lane), next(ctx["axis"])) if lane is not None else None
  outer_ks, kv = [k for k in ks if k is not k_in], UOp.range(_rlen(k_in) // lanes, next(ctx["axis"]))
  sub_l: dict[UOp, UOp] = {lane: loop_lane} if lane is not None and loop_lane is not None else {}
  acc_buf = UOp.alloc((1,), dtypes.int32, next(ctx["slot"]), AddrSpace.REG)
  sub: dict[UOp, UOp] = {**sub_l, **{k: UOp.range(_rlen(k), next(ctx["axis"])) for k in outer_ks}, k_in: kv * lanes}
  def _vld(f:UOp, c:UOp|None) -> UOp|None:
    idx = graph_rewrite(f.src[1].get_idx().substitute(sub), sym, name="accx_idx")
    if idx.divides(lanes) is not None: return _at(f.src[0], idx).ins(PIEOps.VLD, *([c.substitute(sub)] if c is not None else []), dtype=dt)
    return None if c is not None else _at(f.src[0], idx).ins(PIEOps.VLD_U, *_scratch(2, idx, dt=dt), dtype=dt)
  if (va:=_vld(f0, c0)) is None or (vb:=_vld(f1, c1)) is None: return None
  end_rngs = (*([loop_lane] if loop_lane is not None else []), *(rr for rr in end.src[1:] if rr is not lane))
  mac = UOp(Ops.NOOP).ins(PIEOps.AZERO, *end_rngs, dtype=dtypes.void).ins(PIEOps.AMAC, va, vb, dtype=dtypes.void).end(kv, *(sub[k] for k in outer_ks))
  aread = mac.ins(PIEOps.AREAD, _at(acc_buf), dtype=dtypes.void)
  return o.substitute(sub_l).store(x_raw.substitute({r: _at(acc_buf.after(aread)), **sub_l})).end(*end_rngs)

def _lower_store(ctx:dict, end:UOp, o:UOp, x:UOp) -> UOp|None:
  narrow_i16 = _is_narrow_i16(o.dtype, x.toposort() if o.dtype in (dtypes.int8, dtypes.uint8) else ())
  vdt = dtypes.int16 if narrow_i16 else (o.dtype if o.dtype in _V_OP else (_red_vdt(x) if o.dtype == dtypes.float32 else None))
  if vdt is not None:
    lanes = LANES // vdt.itemsize
    ups = [r for r in end.src[1:] if r.op is Ops.RANGE and r.arg[0] == AxisType.UPCAST and r.src[0].op is Ops.CONST and _rlen(r) == lanes]
    if len(ups) == 1:
      lane, idx, ov = ups[0], graph_rewrite(o.src[1].get_idx(), sym, name="idx"), o.src[1].get_valid()
      rem, canon = [r for r in end.src[1:] if r is not lane], lambda v: graph_rewrite(graph_rewrite(v, pm_canon, name="canon"), sym, name="fc")
      xc = canon(x)
      if o.dtype in _V_OP and _index_step(idx, lane) == 1:
        if ov is UOp.const(True): n_val: UOp|None = _c32(lanes)
        elif ov.op is Ops.CMPLT and _index_step(ov.src[0], lane) == 1 and lane not in ov.src[1].ranges:
          n_val = graph_rewrite((ov.src[1] - ov.src[0].substitute({lane: lane.const_like(0)})).minimum(lanes), sym)
        else: n_val = None
        if n_val is not None:
          idx0 = graph_rewrite(idx.substitute({lane: lane.const_like(0)}), sym, name="o_idx0")
          def _emit_val(val:UOp, guards:tuple[UOp, ...]=(), gd:UOp|None=None) -> UOp|None:
            mctx = MinCtx(lane, vdt, ctx["axis"], ctx["slot"], ov, guards, gd, n_val)
            if (vx:=_sel_vec(mctx, _unwrap_clamp(mctx, canon(val)))) is None: return None
            if narrow_i16: return _at(o.src[0], idx0).ins(PIEOps.VST, vx, n_val, *_scratch(2, vx, dt=dtypes.int16), *mctx.gd, dtype=dtypes.void)
            tail = [n_val] if ov is not UOp.const(True) or idx0.divides(lanes) is None else []
            return _at(o.src[0], idx0).ins(PIEOps.VST, vx, *tail, *mctx.gd, dtype=dtypes.void)
          def _emit_split(val:UOp, guards:tuple[UOp, ...]=(), gd:UOp|None=None, depth:int=0) -> UOp|None:
            if (st:=_emit_val(val, guards, gd)) is not None: return st
            if depth >= 3: return None
            vc = canon(val)
            red_rngs = {r for u in vc.toposort() if u.op is Ops.REDUCE for r in u.src[1:]}
            w = next((u for u in reversed(vc.toposort()) if u.op is Ops.WHERE
                      and (_cval(u.src[2]) not in (0, o.dtype.min) or (_cval(u.src[2]) == 0 and lane in u.src[1].ranges and bool(red_rngs)))
                      and lane not in u.src[0].ranges and not (u.src[0].ranges.keys() & red_rngs)), None)
            if w is None: return None
            if_b = UOp(Ops.NOOP).ins(PIEOps.IF_B, w.src[0], *([gd] if gd is not None else rem), dtype=dtypes.void)
            ws = [u for u in vc.toposort() if u.op is Ops.WHERE and u.src[0] is w.src[0]]
            if (st0:=_emit_split(vc.substitute({u: u.src[1] for u in ws}), (*guards, w.src[0]), if_b, depth + 1)) is None: return None
            if_e = if_b.ins(PIEOps.IF_ELSE, st0, dtype=dtypes.void)
            if (st1:=_emit_split(vc.substitute({u: u.src[2] for u in ws}), (*guards, w.src[0].logical_not()), if_e, depth + 1)) is None: return None
            return if_e.ins(PIEOps.IF_E, st1, dtype=dtypes.void)
          if (st:=_emit_split(x)) is not None: return st.end(*rem) if rem else st
      if vdt in _I_OP and any(u.op is Ops.REDUCE and u.arg[0] is Ops.ADD and lane in u.ranges for u in xc.toposort()):
        mctx, loop_lane = MinCtx(lane, vdt, ctx["axis"], ctx["slot"], ov), UOp.range(lanes, next(ctx["axis"]))
        red_rngs, repl = {r for w in xc.toposort() if w.op is Ops.REDUCE for r in w.src[1:]}, dict[UOp, UOp]()
        for u in reversed(xc.toposort()):
          if any(u in r.toposort() for r in repl) or (u.ranges.keys() & red_rngs): continue
          if (u.dtype in _W_OP and mctx.fits(u) and lane in u.ranges and any(x.op is Ops.REDUCE and x.arg[0] is Ops.ADD for x in u.toposort())
              and (vx:=_emit_qacc_op(mctx, _unwrap_clamp(mctx, u))) is not None):
            t = UOp.alloc((lanes,), vdt, next(ctx["slot"]), AddrSpace.REG)
            repl[u] = t.after(_at(t).ins(PIEOps.VST, vx, dtype=dtypes.void)).index(loop_lane).cast(u.dtype)
        for r in [u for u in xc.toposort() if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD
                  and u.dtype == dtypes.int32 and lane in u.ranges and not (u.ranges.keys() & red_rngs)]:
          if any(r in k.toposort() for k in repl): continue
          t = UOp.alloc((lanes,), dtypes.int32, next(ctx["slot"]), AddrSpace.REG)
          if (done:=_emit_qacc_op(mctx, r, raw_buf=t)) is not None: repl[r] = t.after(done).index(loop_lane)
        if repl: return o.substitute(sub_l:={lane: loop_lane}).store(xc.substitute(repl).substitute(sub_l)).end(loop_lane, *rem)
      return _emit_accx_dot(ctx, end, o, x, lane)
  return _emit_accx_dot(ctx, end, o, x, None)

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

def _turns(uops:list[UOp]) -> list[UOp]:
  nest, ret, uses = list[UOp](), list[UOp](), dict[UOp, set[UOp]]()
  sums = {r for u in uops if u.op is Ops.AFTER and dtypes.is_float(u.dtype) and any(x.op is Ops.STORE for x in u.src) for r in u.src}
  if any(u.op is Ops.PARAM and u.addrspace is AddrSpace.ALU for u in uops): return ret
  for u in uops:
    if u.op is Ops.INDEX and u.src[0].buf_uop.op is Ops.PARAM:
      rngs = {r for x in UOp.sink(u.src[1]).toposort(lambda x: x.op not in {Ops.RANGE, Ops.LOAD}) for r in x.src if r.op is Ops.RANGE}
      uses[u.src[0].buf_uop] = uses.get(u.src[0].buf_uop, set()) | rngs
  for u in uops:
    if u.op in {Ops.END, Ops.BACKEDGE}: nest.pop()
    if u.op is not Ops.RANGE: continue
    if (_rlen(u) <= TURN_MAX and u not in sums and all(r.src[0].vmin == r.src[0].vmax for r in (u, *nest))
        and any(u in ls and not ls & {*nest[-1:]} for ls in uses.values())
        and sum(b.max_numel() * b.dtype.itemsize // prod(_rlen(r) for r in nest if r in ls)
                for b, ls in uses.items() if ls & {u, *nest}) > DCACHE_BYTES):
      ret = [*[r for r in ret if r not in nest[:1]], u]
    nest.append(u)
  return ret

_X = UOp.variable("x", dtypes.float32.min, dtypes.float32.max, dtypes.float32)
_ROUNDED = {"floor": graph_rewrite(_X.floor(), sym), "round": graph_rewrite(_X.round(), sym)}
_AT_LEAST = ((v:=UPat.var("v", dtypes.float32)) < UPat.cvar("lo")).where(UPat.cvar("lo"), v)
def _clamped_int(v:UOp, lo:UOp, hi:UOp, out:UOp) -> UOp|None:
  v, c = v.pop_const()
  if not all(float(x).is_integer() for x in (lo.val, hi.val, c)) or not out.dtype.min <= lo.val <= hi.val <= out.dtype.max: return None
  for x, (kind, rounded) in itertools.product([u.src[0] for u in v.toposort() if u.op is Ops.TRUNC], _ROUNDED.items()):
    if rounded.substitute({_X: x}) is not v: continue
    lo_i, hi_i = int(lo.val - c), int(hi.val - c)
    bits = {(-128, 127): 7, (-32768, 32767): 15}.get((lo_i, hi_i))
    clamp = f'__asm__("clamps %0, %0, {bits}" : "+r"(_r));' if bits else f"if (_r < {lo_i}) _r = {lo_i}; if (_r > {hi_i}) _r = {hi_i};"
    expr = f'({{{{ int _r; __asm__("{kind}.s %0, %1, 0" : "=r"(_r) : "f"({{0}})); {clamp} _r; }}}})'
    ret = UOp.native((expr,), dtype=dtypes.int32, fmt=True).call(x)
    return (ret + int(c) if c else ret).cast(out.dtype)
  return None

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
    if (sz:=x.max_numel() * x.dtype.itemsize) >= 1024: return f"{self._render_dtype(x.dtype)} *{self[x]} = __builtin_alloca_with_align({sz}, 128);"
    return super().render_buffer(x)[:-1] + " __attribute__((aligned(16)));"
  def _render(self, uops:list[UOp]):
    self.turns, self.core = _turns(uops), "__gidx0" if any(u.op is Ops.SPECIAL for u in uops) else "0"
    return super()._render(uops)
  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None) -> str:
    hdr = [*(prefix or []), *(["static int __turn[2];"] if self.turns else []),
           *([_QPACK8_FN] if any("__min_qpack8(" in ln for ln in kernel) else []),
           *([_QPACK16_FN] if any("__min_qpack16(" in ln for ln in kernel) else [])]
    self.extra_args = ["int __gidx0"] if self.core == "__gidx0" else []
    uops = [u for u in uops if not (u.op is Ops.NATIVE and isinstance(u.arg.code, tuple))]
    return super().render_kernel(function_name, kernel, bufs, uops, hdr or None)
  def __init__(self, target:Target=Target("NULL", "ESP32S3", "xtensa-lx7-pie,1c")):  # pylint: disable=super-init-not-called
    from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler
    self.target, self.global_max = target, (1, 0, 0) if ",1c" in (target.arch or "") else (2, 0, 0)
    self.turns, self.core, self.suffix = list[UOp](), "0", f"{'MOCK_' if target.interface == 'MOCK' else ''}{self.global_max[0]}c"
    self.compiler = Compiler() if target.device == "NULL" else ESP32S3Compiler(mock=target.interface == "MOCK")
  def _render_entry(self, function_name:str, bufs:list[tuple[str, tuple[UOp, bool]]]) -> str:
    if self.target.device == "NULL": return ""
    args = [f"*(const {self.render_dtype(u.dtype)}*)&a[{i}]" if u.addrspace is AddrSpace.ALU else f"(void*)a[{i}]"
            for i, (_, (u, _)) in enumerate(bufs)] + ["gidx0"] * len(self.extra_args)
    call = f"{function_name}({', '.join(args)})"
    return f'__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int gidx0) {{ {call}; }}'
  def optimize(self, k): return _optimize_min(k)
  def prepare_model(self, linear, inputs):
    from tinygrad.renderer.esp32s3_model import prepare_model
    return prepare_model(self, linear, inputs)  # type: ignore[arg-type]
  def is_two_address(self, x:UOp) -> bool: return False
  def spill(self, s:int, x:UOp) -> UOp: return self._lin_ctx.spill_buf.index(UOp.cconst(s, dtypes.int32)).ins(PIEOps.VST, x, dtype=dtypes.void)
  def fill(self, s:int, x:UOp, reg:UOp) -> UOp:
    return self._lin_ctx.spill_buf.index(UOp.cconst(s, dtypes.int32)).ins(PIEOps.VLD, dtype=x.dtype, regs=(reg,))
  def render(self, uops:list[UOp]) -> str:
    if any(_is_pie(u) for u in uops):
      self._lin_ctx = lin_ctx = MinLinearContext(self, uops)
      uops = line_rewrite(uops, pm_pre_regalloc, lin_ctx)
      rc = LinearScanRegallocContext(lin_ctx, [u for u in uops if u.op is not Ops.BUFFER], self)  # type: ignore[arg-type]
      uops = line_rewrite(uops, pm_regalloc, rc)
      uops = line_rewrite(lin_ctx.insert_linearized(uops), pm_post_regalloc, [set()])
    return super().render(uops)

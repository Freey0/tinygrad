"""Minimal orthogonal ESP32-S3 PIE renderer (3 layers: thin UPCAST+2c scheduler, PIEOps + QACC, LinearScanRegalloc)."""
from collections import namedtuple
from dataclasses import replace
from functools import partial, reduce
from itertools import count, pairwise, product
import operator
from tinygrad.codegen import line_rewrite
from tinygrad.codegen.late.regalloc import LinearScanRegallocContext, regalloc_rewrite
from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import Target, dedup, partition, prod
from tinygrad.renderer import Compiler, Estimates, Renderer
from tinygrad.renderer.cstyle import ClangRenderer, TCCRenderer, pm_narrow_uint
from tinygrad.renderer.x86 import LinearContext, rdef, vdef, vreg
from tinygrad.uop import FastEnum, Ops
from tinygrad.uop.ops import AxisType, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.symbolic import sym, uop_given_valid

LANES, LANE_BITS, LOW_BITS, DCACHE_BYTES, REG, GRP = 16, 20, 12, 32768, AddrSpace.REG, UOp.group
LANE_MAX, PIECE_MAX = (1 << (LANE_BITS - 1)) - 1, (1 << (LANE_BITS - 1)) - (1 << LOW_BITS)
Helper = namedtuple('Helper', 'kind name code')
I8, I16, I32, I64, U8, U32, F32, VOID, SINTS, WI, IS_F = (
  getattr(dtypes, k) for k in "int8 int16 int32 int64 uint8 uint32 float32 void sints weakint is_float".split())
_I_OP, _V_OP = (I8, I16), (I8, U8, I16)
_W_OP, _S_OP = (*_V_OP, I32, I64), (*_V_OP, I32, F32)
(ADD, MUL, MAX, SHR, WHERE, RANGE, REDUCE, CALL, NATIVE, INDEX, CAST, CONST, STORE, PARAM, END, NOOP, AND, XOR, CMPLT, CMPEQ, BUFFER, AFTER, TRUNC
 ) = map(Ops.__getitem__,
         "ADD MUL MAX SHR WHERE RANGE REDUCE CALL NATIVE INDEX CAST CONST STORE PARAM END NOOP AND XOR CMPLT CMPEQ BUFFER AFTER TRUNC".split())
_A, _B, _C, _K, _TRUE, _FALSE, _NOOP = (*map(UPat.var, "abc"), UPat.cvar("c"), UOp.const(True), UOp.const(False), UOp(NOOP))
_CALL = UPat(CALL, name="x")
_ALU = "ee.vadds.%s ee.vsubs.%s ee.vmin.%s ee.vmax.%s ee.vcmp.lt.%s ee.vcmp.eq.%s ee.andq ee.orq ee.xorq ee.notq".split()

# ***** 1. Orthogonal PIEOps & physical registers *****

class PIEOps(FastEnum):
  (VLD, VLD_U, VLDBC, VEXT, VZERO, VSCRATCH, VALU, QREAD, QJOIN, VLUT,  # Q-defining ops (0..9)
   QZERO, QINIT, QMAC, VSMULAS, QTAP, QSPLIT, QSUMS, AMAC, AREAD,  # QACC-defining ops (10..18)
   VST, VWIDE, QPACK, IF_B, IF_ELSE, IF_E) = range(25)  # side-effect / control ops

(VLD, VLD_U, VLDBC, VEXT, VZERO, VSCRATCH, VALU, QREAD, QJOIN, VLUT, QZERO, QINIT, QMAC, VSMULAS, QTAP, QSPLIT, QSUMS, AMAC, AREAD,
 VST, VWIDE, QPACK, IF_B, IF_ELSE, IF_E) = PIEOps
_R = tuple(UOp.placeholder((1,), dtypes.uint64, i, REG) for i in range(9))
Q, QACC = _R[:8], _R[8]

def _s0(u): return u.src[0]
def _s1(u): return u.src[1]
def _ts(u): return u.toposort()
def _rs(u): return u.src[1:]
def _first(it): return next(it, None)
def _ok(x): return x is not None
def _pm(*r): return PatternMatcher(list(r))
def _kv(k, v): return {k: k.const_like(v)}
def _c(v, dt=I32): return UOp.const(v, dt) if type(v) is int else v
def _at(b, i=0): return (_s0(b) if b.op is INDEX else b).index(_c(i, WI) if type(i) is int else i.cast(I32))
def _void(u, op, *s): return u.ins(op, *map(_c, s), dtype=VOID)
def _sym(u): return graph_rewrite(u, sym, name="esp32s3_sym")
def _s(dt): return "s16" if dt == I16 else "s8"
def _q(u): return "q%d" % (u if u in Q else rdef(u)).arg.slot
def _sq(u, qd, lo, hi): return [q for s in u.src[lo:hi] if (q:=_q(s)) != qd]
def _idx(u): return _s1(u).get_idx()
def _val(u): return _s1(u).get_valid()
def _div(u, n): return u.divides(n) is not None
def _crng(u): return u.op is RANGE and _s0(u).op is CONST
def _crngs(ks): return all(map(_crng, ks))
def _sub_v(u, sub=None, ins=None):
  if sub: u = u.substitute(sub)
  return _sym(u if ins is None else uop_given_valid(ins, u))
def _rlen(u): return int(u.vmax) + 1
def _prod(ks): return prod(map(_rlen, ks))
def _nbytes(b): return b.max_numel() * b.dtype.itemsize
def _largest(u): return max(abs(int(u.vmin)), abs(int(u.vmax)))
def _nat(u): return u.body.arg.code if u.op is CALL and u.body.op is NATIVE else None
def _is_pie(u): return isinstance(_nat(u), PIEOps)
def _fits(u):
  if isinstance(c:=_nat(u), tuple) and c[0] == "fits": return c[1]
def _is_red(u, op=ADD): return u.op is REDUCE and u.arg[0] is op
def _is_idx(u, d=None): return u is not None and u.op is INDEX and (not d or u.dtype == d)
def _and_all(ps):
  if ps: return reduce(operator.and_, ps)
def _sub_cond(c, sub):
  if c is not None and (r:=_sub_v(c, sub)) is not _TRUE: return r
def _zeros(*ks): return {k: k.const_like(0) for k in ks if k is not None}
def _z0(u, *rs): return u.substitute(_zeros(*rs))
def _grid(ks): return ({k: k.const_like(v) for k, v in zip(ks, vs)} for vs in product(*map(range, map(_rlen, ks))))
def _drop(ks, x): return [k for k in ks if k is not x]
def _next_slot(uops): return max((u.arg.slot for u in uops if u.op in {BUFFER, PARAM}), default=-1) + 1
def _cval(u): return _cval(_s0(u)) if u.op is CAST else int(u.val) if u.op is CONST and isinstance(u.val, int) else None
def _strip(u):
  while (u.op is CAST and (d:=u.dtype) in SINTS and (s:=_s0(u)).dtype in SINTS
         and d.min <= s.vmin and s.vmax <= d.max): u = s
  return u
def _lin(ks, sub=None, dt=WI):
  return sum(((sub[k] if sub else k).cast(dt) * _prod(ks[i+1:]) for i, k in enumerate(ks)), _c(0, dt))
def _step(idx, r, sym_ok=False):
  terms = [u.pop_const(MUL) for u in idx.split_uop(ADD) if r in u.ranges]
  if all(u is r for u, _ in terms): return sum(by for _, by in terms)
  if sym_ok and _ok(s:=_cval(_sym(idx.substitute(_kv(r, 1)) - (i0:=_z0(idx, r))))) and _cval((idx - i0 - r * s).simplify()) == 0:
    return s
def _wrap_if(dep, cond, ft, ff, *pin):
  if (t:=ft(ib:=_void(dep, IF_B, cond, *pin))) is None: return
  return _void(ib, IF_E, t) if not ff else None if (f:=ff(ie:=_void(ib, IF_ELSE, t))) is None else _void(ie, IF_E, f)

# ***** 2. Canonicalization & lowering context *****

def _fround_shr(x, s):
  if ((c:=s.arg) > 0 and (inv:=round(1.0 / c)) > 1 and not inv & inv - 1 and c * inv == 1.0
      and (_largest(_s0(x)) * _prod(_rs(x)) if _is_red(x) and _crngs(_rs(x)) else _largest(x)) < 8388608):
    return ((x + (inv >> 1)) >> (inv.bit_length() - 1)).cast(F32)
_FY = UPat.var("x", SINTS).cast(F32) * UPat.cvar("s") + UPat.cvar("h")
_FT = UPat(TRUNC, None, (_FY,), name="t")
pm_canon = _pm(
  ((_A ^ -1) ^ -1, lambda a: a),
  ((_A < _FT).where(UPat.var("t") + UPat.cvar("m1"), UPat.var("t")),
   lambda a, t, x, s, h, m1: _fround_shr(x, s) if a is _s0(t) and h.arg == 0.5 and m1.arg == -1.0 else None),
  (UPat(WHERE, SINTS, (_A < _B, _A, _B)), lambda a, b: (a ^ -1).maximum(b ^ -1) ^ -1),
)

class MinCtx:
  def __init__(self, lane, dt, c, valid=_TRUE, guards=(), gd=(), n_val=None):
    self.lane, self.dt, (self.axis, self.slot), self.valid, self.guards, self.gd, self.n_val = lane, dt, c, valid, guards, gd, n_val
    self.lanes, self.consts, self.last_qread = LANES // dt.itemsize, {}, ()
    self.lane_bits, self.lane_max = (40, 0x7fffffffff) if dt == I16 else (20, 0x7ffff)
  def rng(self, n): return UOp.range(n, next(self.axis))
  def rngs(self, ks): return {k: self.rng(_rlen(k)) for k in ks}
  def alloc(self, n, dt=None): return UOp.alloc((n,), dt or self.dt, next(self.slot), REG)
  def ins(self, u, op, *s, dt=None): return u.ins(op, *map(_c, s), *self.gd, dtype=dt or self.dt)
  def alu(self, x, op, *s, dt=None): return self.ins(x, VALU, op, *s, dt=dt)
  def scr(self, n, *deps, dt=None): return [self.ins(_NOOP, VSCRATCH, j, *deps, dt=dt) for j in range(n)]
  def vldu(self, p, *ex, dt=None): return self.ins(p, VLD_U, *self.scr(2, p, dt=dt), *ex, dt=dt)
  def fits(self, u, dt=None): return (d:=dt or self.dt).min <= u.vmin and u.vmax <= d.max
  def _memo(self, k, fn):
    if k not in (c:=self.consts): c[k] = fn()
    return c[k]
  def strip_valid(self, v, drop=False):
    if v not in (None, _TRUE): return _and_all([p for p in v.split_uop(AND) if p not in self.guards + (self.valid,) * drop])
  def safe_valid(self, u):
    return ((v:=self.strip_valid(_val(u))) is None or v is self.valid and _s0(u).op is PARAM
            and _z0(_idx(u), self.lane).vmax + self.lanes <= (_cval(_s0(_s0(u))) or 0))
  def _u32(self, key, words):
    return self._memo(key, lambda: (b:=self.alloc(len(words), U32)).after(
      GRP(*(_at(b, i).store(_c(w, U32)) for i, w in enumerate(words)))))
  def const_vec(self, val, dt=None):
    if not val: return self.ins(_NOOP, VZERO, dt=dt)
    return self.ins(_at(self._u32(("c", d:=dt or self.dt, val),
      [(val & 0xffff) * 0x00010001 if d == I16 else (val & 0xff) * 0x01010101] * 4)), VLD, dt=d)
  def alloc_pieces(self, sc, shift):
    return self.alloc(sc * LANES, I8), self._u32(("qwide", shift), [
      0xfff00fff, 0xf00fff00, 0x0fff00ff, 0xff00fff0] + [(1 << min(12 - min(shift, 12), 6)) * 0x01010101] * 4), sc
  def qinit(self, bias, b_load, qdep):
    gd = self.gd
    qdep = GRP(qdep, *self.last_qread, *gd)
    if b_load is None:
      if not bias: return _void(qdep, QZERO, 0)
      b = self.lane_bits
      v = sum((bias & (1 << b) - 1) << b * i for i in range(160 // b))
      w = [v >> 32 * i & 0xffffffff for i in range(5)]
      return _void(_at(self._u32(("bias", self.dt, bias), w[:4] * 2 + [w[4], w[4], 0, 0])), QINIT, qdep)
    bi, gc = _sym(_z0(_idx(b_load), self.lane)), _and_all(self.guards)
    rs = br if _crngs(br:=sorted(bi.ranges, key=lambda r: r.arg[1])) and _prod(br) <= 64 and (gc is None or set(gc.ranges) <= set(br)) else []
    sb, buf = self.rngs(rs), self.alloc(_prod(rs) * 12, U32)
    return _void(_at(buf.after(_void(_at(buf, _lin(rs, sb) * 12), QPACK, _at(b_load, bi.substitute(sb)), bias, self.lanes,
      *(gd if not rs else () if (c:=_sub_cond(gc, sb)) is None else (c,))).end(*sb.values())), _lin(rs) * 12), QINIT, qdep)

def _loop_emit(ctx, cur, oks, fn, unroll=9):
  if _prod(oks) > unroll: return fn(cur, sub:=ctx.rngs(oks)).end(*sub.values())
  for sub in _grid(oks): cur = fn(cur, sub)
  return cur
def _inside_cond(cond, oks):
  if cond is None or not (cks:=[k for k in oks if k in cond.ranges]): return
  ps = [(p, [k for k in cks if k in p.ranges]) for p in cond.split_uop(AND)]
  if any(_prod(pks) > 25 for _, pks in ps): return
  if (ins:=_sym(_and_all([p.substitute(sub) for p, pks in ps for sub in _grid(pks)]))) not in (_TRUE, _FALSE): return ins

# ***** 3. Clamp legalization + orthogonal UPat -> PIEOps *****

def _inv(b): return _s0(b) if b.op is XOR and _cval(_s1(b)) == -1 else _c(~c) if _ok(c:=_cval(b)) else None
pm_clamp = _pm(
  (UPat.var("x", SINTS).cast(F32).cast(_W_OP), lambda x: x),
  (UPat.var("x", _W_OP).cast(_W_OP), lambda x: x),
  ((_K < _A).where(_K, _A), lambda ctx, a, c: a if a.dtype == F32 and c.arg >= ctx[1] else None),
  (UPat(MAX, (F32, *SINTS), [_A, _B]), lambda ctx, a, b: a if _ok(
    c:=b.arg if b.op is CONST and b.dtype == F32 else _cval(b)) and c <= ctx[0] else None),
  (UPat(MAX, None, [_A ^ -1, _B]).or_casted() ^ -1,
   lambda ctx, a, b: a if _ok(v:=_inv(b)) and _ok(c:=_cval(v)) and c >= ctx[1] else None),
)
def _unwrap_clamp(ctx, u, dt=None):
  lh = ((d:=dt or ctx.dt).min, d.max)
  while True:
    if _ok(nu:=pm_clamp.rewrite(u, lh)): u = nu
    elif u.op is CAST and u.dtype in _W_OP and _s0(u).dtype == F32 and _ok(ns:=pm_clamp.rewrite(_s0(u), lh)):
      u = ns.cast(u.dtype)
    else: return u
def _sel_vlut(ctx, u, d, idx):
  if (s0:=_s0(u)).op is not PARAM or _step(idx, ctx.lane) is not None or not (tlen:=_cval(_s0(s0))): return
  scr = ctx.scr
  if d.itemsize == 1 and tlen == 256:
    if idx.op in (CAST, Ops.BITCAST) and _s0(idx).dtype.itemsize == 1: idx = _s0(idx)
    if (vx:=_sel_vec(ctx, idx, U8 if idx.dtype == U8 else d)) is None: return
    return ctx.ins(ctx._memo(("vwide", s0), lambda: _at((w:=ctx.alloc(256, U32)).after(_void(_at(w), VWIDE, _at(s0), *scr(4, dt=I8))))),
                   VLUT, vx, *scr(6, vx, dt=d), dt=d)
  if d != I16 or (ix:=_strip(idx)).op not in (SHR, Ops.DIV) or not (dc:=_cval(_s1(ix))): return
  sh = dc if ix.op is SHR else dc.bit_length() - 1 if dc > 0 and not dc & dc - 1 else 0
  a0, bias = _strip(_s0(ix)).pop_const()
  if (not 2 <= sh <= 15 or type(bias) is not int or bias % (1 << (s:=sh - 1))
      or not 32768 >> s <= (co:=bias >> s) < min(32768, 2 * tlen - (32767 >> s)) or (vx:=_sel_vec(ctx, a0)) is None): return
  return ctx.ins(_at(s0), VLUT, vx, ctx.const_vec(1), ctx.const_vec(co), *scr(4, vx), s)
def _sel_index(ctx, u, d):
  idx, lane, safe, ins = _idx(u), ctx.lane, ctx.safe_valid(u), ctx.ins
  if u.dtype != d:
    return (ins(_at(u, idx0), VEXT, *ctx.scr(3, idx0, dt=d), dt=d)
            if d == I16 and u.dtype == I8 and safe and _step(idx, lane) == 1 and _div(idx0:=_sym(_z0(idx, lane)), 8) else None)
  if safe and lane not in idx.ranges: return ins(_at(u, idx), VLDBC, dt=d)
  if (safe or _ok(ctx.n_val) and ctx.strip_valid(_val(u)) is ctx.valid) and _step(idx, lane) == 1:
    p = _at(u, idx0:=_sym(_z0(idx, lane)))
    return ins(p, VLD, dt=d) if safe and _div(idx0, ctx.lanes) else ctx.vldu(p, *(() if safe else (_sym(ctx.n_val * d.itemsize - 1),)), dt=d)
  return _sel_vlut(ctx, u, d, idx)
def _sel_vec(ctx, u, dt=None):
  d, u = dt or ctx.dt, _strip(_unwrap_clamp(ctx, u, dt))
  if _is_pie(u): return u if u.dtype == d else None
  if _ok(c:=_cval(u)) and ctx.fits(u, d): return ctx.const_vec(c, d)
  if _is_idx(u): return _sel_index(ctx, u, d)
  if d == ctx.dt and _ok(v:=pm_emit.rewrite(u, ctx)) and _is_pie(v) and v.dtype == d: return v

# ***** 4. QACC reduction & streaming MAC lowering *****

def _has_vec(ctx, *xs): return any(ctx.lane in x.ranges or _is_pie(x) for x in xs)
class QAccSpec(namedtuple("QAccSpec", "ctx w a w_i0 a_i0 a_cond a_vec k_g g_mode g_len")):
  def mac(self, qacc, sub, cond, n_reps=0, a_i0=None, gm=None, gl=0):
    c, w, a, wi, ai0, _, av, _, gm0, gl0 = self
    cg, a_i = () if cond is None else (cond,), _sub_v(ai0 if a_i0 is None else a_i0, sub, cond)
    wp, ap = None if wi is None else _at(w, wi.substitute(sub)), _at(a, a_i)
    if n_reps:
      return _void(qacc, VSMULAS, wp, ap, *c.scr(3, qacc), (gm0 if gm is None else gm) << 24 | (gl or gl0) << 16 | n_reps, *cg)
    a_u = av and not _div(a_i, c.lanes)
    if cg and wp is not None: return _void(qacc, QMAC, wp, ap, cond, *c.scr(2, qacc), a_u + av)
    return _void(qacc, QMAC, w if wp is None else c.ins(wp, VLD), c.vldu(ap) if a_u else c.ins(ap, VLD if av else VLDBC, *cg))
  def tail(self, m, sub, cond, off, rem):
    for ti in range(1 if (r3:=rem >= 3) else rem): m = self.mac(m, sub | _kv(self.k_g, off + ti), cond, r3, gm=2, gl=rem)
    return m
  def step(self, m, sub, cond):
    if (kg:=self.k_g) is None: return self.mac(m, sub, cond)
    nf, rem = divmod(_rlen(kg), gl:=self.g_len)
    return self.tail(self.mac(m, sub, cond, nf), sub, cond, nf * gl, rem)

def _unwrap_a(x):
  if x.op is WHERE and _cval(x.src[2]) == 0 and _is_idx(ix:=_strip(_s1(x))): return _s0(x), ix
  return (None if (v:=_val(x)) is _TRUE else v, x) if _is_idx(x) else (None, None)
def _find_kg(ctx, bks, wi, ai, ac, small=False):
  lanes = ctx.lanes
  cands = [k for k in bks if _step(ai, k) == 1 and _step(wi, k) == lanes and (ac is None or k not in ac.ranges) and _div(_z0(wi, k), lanes)]
  for m_id, gl in enumerate((lanes, lanes // 2)[:1 + small]):
    if _ok(km:=_first(k for k in cands if not _rlen(k) % gl and _div(_z0(ai, k), gl))): return km, m_id, gl
  if small and _ok(km:=_first(k for k in cands if _rlen(k) >= 3)): return km, 2, min(_rlen(km), lanes)
  return None, 0, lanes
def _coalesce(ctx, oks, n_reps, ai, wi, ac, u=0):
  oks, coal, u = [*oks], [], u or ctx.lanes
  while _ok(kc:=_first(k for k in oks if _step(ai, k, True) == n_reps * u
                       and _step(wi, k, True) == n_reps * u * ctx.lanes and (ac is None or k not in ac.ranges))):
    n_reps *= _rlen(kc)
    coal.append(kc)
    oks.remove(kc)
  return oks, n_reps, coal
def _mat_a(ctx, expr, bks, max_n=256):
  if ctx.lane in expr.ranges or not ctx.fits(expr) or (tot:=_prod(bks)) > max_n: return
  ln, tmp, stms = ctx.lanes, ctx.alloc(tot), list[UOp]()
  if bks and not (n_in:=_rlen(ki:=bks[-1])) % ln and _prod(bks[:-1]) <= 8:
    for oi, sub in enumerate(_grid(bks[:-1])):
      lr, blk = ctx.rng(ln), ctx.rng(n_in // ln)
      if (vm:=_sel_vec(MinCtx(lr, ctx.dt, (ctx.axis, ctx.slot), ctx.valid, ctx.guards, ctx.gd),
                       _sub_v(expr, sub | {ki: blk * ln + lr}))) is None:
        stms.clear()
        break
      stms.append(_void(_at(tmp, oi * n_in + blk * ln), VST, vm).end(blk))
  stm = GRP(*stms) if stms else tmp.index(_lin(bks, sm:=ctx.rngs(bks))).store(expr.substitute(sm).cast(ctx.dt)).end(*sm.values())
  ctx.last_qread = (stm,)
  return tmp.after(stm).index(_lin(bks))
def _qsplit_op(c, m, pw, cut): return _void(m, QSPLIT, _at(pw[0], cut * LANES), _at(pw[1]), cut, pw[2], *c.scr(3, m, dt=I8))
def _qacc_branches(ctx, ks, w, w_i0, a_raw, bias, b_load, shift, split):
  (c0, t0, f0), lanes = a_raw.src, ctx.lanes
  if _ok(ksel:=_first(k for k in ks if k in c0.ranges and _rlen(k) <= 4)):
    specs = [(_drop(ks, ksel), _sub_v(w_i0, sv:=_kv(ksel, v)), _sub_v(a_raw, sv)) for v in range(_rlen(ksel))]
  elif (len(ks) == 1 and c0.op is CMPLT and _s0(c0) is (k0:=ks[0]) and (sp:=_cval(_s1(c0)))
        and 0 < sp < (kl:=_rlen(k0)) and not (sp | kl) % lanes):
    specs = [([r:=ctx.rng(n)], _sub_v(w_i0, s:={k0: r + o}), _sub_v(ex, s)) for n, o, ex in (
      (sp, 0, t0), (kl - sp, sp, uop_given_valid(k0 >= sp, f0)))]
  else: return
  brs = []
  for bks, wi, ex in specs:
    ac, av = _unwrap_a(ex)
    if not _is_idx(av, ctx.dt): ac, av = None, _mat_a(ctx, ex, bks, 256 if len(bks) == 1 else 64)
    if av is None or ctx.lane in av.ranges: return
    ai, ac = _idx(av), ctx.strip_valid(ac)
    kg = _find_kg(ctx, bks, wi, ai, ac)[0]
    brs.append((_drop(bks, kg), QAccSpec(ctx, w, av, wi, ai, ac, False, kg, 0, lanes), 0 if kg is None else _rlen(kg) // lanes))
  nrs = [_prod(o) * nr for o, _, nr in brs]
  if split and (0 in nrs or not 0 < (sc:=sum(nrs) - 1) <= 62): return
  pw = ctx.alloc_pieces(sc, shift) if split else None
  mac, cut_off = ctx.qinit(bias, b_load, GRP(*(_z0(i, *oks, sp.k_g) for oks, sp, _ in brs for i in (sp.w_i0, sp.a_i0)))), 0
  for (oks, sp, nr), n_tot in zip(brs, nrs):
    kg, sub_o = sp.k_g, ctx.rngs(oks)
    m = sp.mac(mac, sub_o | ({kg: (rk:=ctx.rng(nr)) * lanes} if split else _zeros(kg)), _sub_cond(sp.a_cond, sub_o), 1 if split else nr)
    mac = (_qsplit_op(ctx, m, pw, cut_off + _lin(oks, sub_o, I32) * nr + rk).end(rk) if split else m).end(*sub_o.values())
    cut_off += n_tot
  return mac, pw
def _qacc_fast(sp, m_in, oks, ins=None):
  c, w, a, wi, ai, _, av, kg, gm, gl = sp
  ln, ai_u = c.lanes, _sub_v(ai, None, ins)
  pair = ((w, wi), (a, ai_u))
  if kg is None:
    if not av or wi is None or not (pick:=_first(
        (k, w0, wi0, a0, ai0, sa) for (w0, wi0), (a0, ai0) in (pair, pair[::-1])
        for k in oks if _rlen(k) >= 2 and _step(wi0, k, True) == ln and _ok(sa:=_step(ai0, k, True))
        and not sa % ln and _div(_z0(ai0, k), ln))): return
    kt, w0, wi0, a0, ai0, sa = pick
    z = _zeros(kt)
    return _loop_emit(c, m_in, _drop(oks, kt), lambda cur, sub: _void(
      cur, QTAP, _at(w0, _sub_v(wi0, sub | z)), _at(a0, _sub_v(ai0, sub | z)), *c.scr(4, cur), _rlen(kt), sa * c.dt.itemsize))
  if gm != 1 and (o2_nr:=_coalesce(c, oks, _rlen(kg) // (u:=1 if _rlen(kg) % gl else gl), ai_u, wi, None, u))[2]:
    return _loop_emit(c, m_in, o2_nr[0], lambda cur, sub: sp.mac(cur, sub | _zeros(kg, *o2_nr[2]), None, o2_nr[1], ai_u, gl=u))
def _qacc_guarded(sp, oks, sub_b, cond_c, m_in):
  if not oks: return m_in if cond_c is _FALSE else sp.step(m_in, sub_b, cond_c)
  if _prod(oks) > 25:
    sub = sub_b | (sr:=sp.ctx.rngs(oks))
    return sp.step(m_in, sub, _sub_cond(cond_c, sub)).end(*sr.values())
  ko = max(oks, key=lambda k: (_step(sp.a_i0, k, True) is None, 0 if sp.w_i0 is None else abs(_step(sp.w_i0, k, True) or 0)))
  rem = _drop(oks, ko)
  for v in range(_rlen(ko)):
    if (c1:=_sub_cond(cond_c, sv:=_kv(ko, v))) is _FALSE: continue
    ph, pr = partition(() if c1 is None else c1.split_uop(AND), lambda q: q.ranges.keys().isdisjoint(rem))
    fn = partial(_qacc_guarded, sp, rem, sub_b | sv, _and_all(pr))
    m_in = fn(m_in) if (c_h:=_and_all(ph)) is None else _wrap_if(m_in, c_h, fn, None)
  return m_in
def _qacc_split(sp, qacc, oks, shift, cuts, chunk_len):
  c, _, _, wi, ai, ac, _, kg, gm, _ = sp
  mac = sp.mac
  if kg is None or gm == 1 or (n_in:=_rlen(kg)) < LANES: return
  oks, ap = sorted(oks, key=lambda k: -abs(_step(wi, k) or 0)), c.alloc_pieces
  if cuts and not (gm or n_in & 15) and _prod(oks) <= 9 and 0 < (sc:=len(cuts)) <= 62 and not any(v & 15 for v in cuts):
    cm, pw = {v: i for i, v in enumerate(cuts)}, ap(sc, shift)
    def _run(m, ins=None):
      pend, ai_b = None, _sub_v(ai, None, ins)
      def flush(cur, p): return mac(cur, p[0], None, p[3] >> 4, p[1]) if p else cur
      for oi, sub_o in enumerate(_grid(oks)):
        pos, cond = oi * n_in, _sub_cond(ac, sub_o) if ins is None else None
        for s0, s1 in pairwise([0, *(v - pos for v in cuts if pos < v < pos + n_in), n_in]):
          sub, d = sub_o | _kv(kg, s0), s1 - s0
          if cond is None:
            wi_s, ai_s = _sub_v(wi, sub), _sub_v(ai_b, sub, ins)
            if pend and _cval((ai_s - pend[1]).simplify()) == (p3:=pend[3]) and _cval((wi_s - pend[2]).simplify()) == p3 * c.lanes:
              pend = (*pend[:3], p3 + d)
            else: m, pend = flush(m, pend), (sub, ai_s, wi_s, d)
          elif cond is not _FALSE: m, pend = mac(flush(m, pend), sub, cond, d >> 4, ai_b), None
          if _ok(ci:=cm.get(pos + s1)): m, pend = _qsplit_op(c, flush(m, pend), pw, ci), None
      return flush(m, pend)
    return _run(qacc) if (ins:=_inside_cond(ac, oks)) is None else _wrap_if(qacc, ins, lambda ib: _run(ib, ins), _run), pw
  if chunk_len < LANES: return
  if n_in & 15:
    if gm != 2 or oks or not 0 < (sc:=-(-(n_full:=n_in & -16) // (step:=chunk_len & -16))) <= 62: return
    pw = ap(sc, shift)
    for ci, pos in enumerate(range(0, n_full, step)):
      qacc = _qsplit_op(c, mac(qacc, _kv(kg, pos), ac, min(step, n_full - pos) >> 4), pw, ci)
    return sp.tail(qacc, {}, ac, n_full, n_in & 15), pw
  step = max(d for d in range(LANES, min(n_in, chunk_len) + 1, LANES) if not n_in % d)
  oks, n_reps, coal = _coalesce(c, oks, n_in // step, ai, wi, ac, step)
  if not 0 < (sc:=_prod(oks) * n_reps - 1) <= 62: return
  pw = ap(sc, shift)
  return _loop_emit(c, qacc, oks, lambda cur, sub_o: _qsplit_op(
    c, mac(cur, sub:=sub_o | _zeros(*coal) | {kg: (rk:=c.rng(n_reps)) * step}, _sub_cond(ac, sub), step >> 4),
    pw, _sym(_lin(oks, sub_o, I32) * n_reps + rk)).end(rk), 0 if ac is None else 9), pw
def _emit_qacc_op(ctx, u, raw_buf=None):
  lane, dt, ln, lm, fits, cm, cv = ctx.lane, ctx.dt, ctx.lanes, ctx.lane_max, ctx.fits, ctx.consts, ctx.const_vec
  dkey, raw = ("qacc", u), raw_buf is not None
  if dt not in _I_OP: return
  if not raw and dkey in cm: return cm[dkey]
  acc, shift = (_s0(u), _cval(_s1(u))) if u.op is SHR and not raw else (u, 0)
  if shift not in range(ctx.lane_bits): return
  def fin(mac, pw=None):
    ctx.last_qread = (ret:=ctx.ins(mac, QJOIN, _at(pw[0]), _at(pw[1], 4), shift, pw[2], *ctx.scr(2, mac)) if pw
                      else _void(mac, QSUMS, _at(raw_buf), ln) if raw else ctx.ins(mac, QREAD, shift),)
    if not raw: cm[dkey] = ret
    return ret
  def sp_add(x): return map(_strip, x.split_uop(ADD))
  raw_p = [*sp_add(_sym(acc if (cuts:=_fits(acc)) is None else _s1(acc)))]
  if cuts is None: cuts = _first(c for p in raw_p if _ok(c:=_fits(p)))
  sums, rest = partition((q for p in raw_p for q in ((p,) if _fits(p) is None else sp_add(_s1(p)))), lambda x: x.op is REDUCE)
  ts, cs = partition((_s0(t) if t.op is CAST and t.dtype == I64 else t for t in rest), lambda t: _cval(t) is None)
  add = abs(bias:=sum(map(_cval, cs)))
  if not sums:
    if raw or len(ts) != 1: return
    ss = ts[0].src if ts[0].op is MUL else ts
    vs = [_sel_vec(ctx, s) for s in ss if fits(s) or s.op is SHR or ("qacc", s) in cm]
    if len(vs) != len(ss) or None in vs or not (two:=len(vs) == 2) and not shift: return
    va, vb = vs if two else (vs[0], cv(1))
    if _largest(va) * (_largest(vb) if two else 1) + add > lm: return
    return fin(_void(ctx.qinit(bias, None, GRP(va, vb)), QMAC, va, vb))
  def is_v(f, d): return _is_idx(f, d) and ctx.safe_valid(f) and _step(_idx(f), lane) == 1
  if len(sums) != 1 or not _is_red(r0:=sums[0]) or not _crngs(ks:=_rs(r0)) or ts and (len(ts) != 1 or not is_v(ts[0], I32)): return
  b_load, body = ts[0] if ts else None, _strip(_s0(r0))
  if body.op is MUL:
    f0, f1 = map(_strip, body.src)
    if not (wa:=(f0, f1) if is_v(f0, dt) else (f1, f0) if is_v(f1, dt) else None): return
    w, a_raw = wa
    if not all(map(fits, body.src)) or not _div(w_i0:=_z0(_idx(w), lane), ln): return
    one, (a_cond, a) = max(1, _largest(f0) * _largest(f1)), _unwrap_a(a_raw)
    if a is None and a_raw.op is WHERE and _cval(a_raw.src[2]) != 0: a_cond, a = "br", a_raw
    elif not _is_idx(a, dt): a_cond, a = None, _mat_a(ctx, a_raw, ks)
  elif fits(body) and (ua:=_unwrap_a(body))[1] is not None: w, w_i0, (a_cond, a), one = cv(1), None, ua, max(1, _largest(body))
  elif (tot:=_prod(ks)) <= 128 and (lane in body.ranges or any(map(_is_red, _ts(body)))) and _ok(
      vb:=_sel_vec(ctx, body.substitute(sm:=ctx.rngs(ks)))):
    tmp = ctx.alloc(tot * ln)
    ctx.last_qread = (stm:=_void(_at(tmp, _lin(ks, sm) * ln), VST, vb).end(*sm.values()),)
    w, w_i0, a_cond, a, one = cv(1), None, None, tmp.after(stm).index(_lin(ks) * ln + lane), -dt.min
  else: return
  split = (_prod(ks) * one + add > (lm if raw or add > lm else max(lm, 2 * lm - (dt.max << shift)))) if cuts is None else bool(cuts)
  if raw and split: return
  if split and (raw or dt != I8 or not 4 <= shift <= 18): return
  if a_cond == "br":
    if (br:=_qacc_branches(ctx, ks, w, w_i0, a, bias, b_load, shift, split)): return fin(*br)
    a_cond, a = None, _mat_a(ctx, a, ks)
  if not _is_idx(a, dt): return
  a_vec, a_idx = lane in a.ranges, _idx(a)
  a_cond = ctx.strip_valid(a_cond, a_vec)
  if a_vec and (_step(a_idx, lane) != 1 or a_cond is not None and lane in a_cond.ranges): return
  a_i0 = _z0(a_idx, lane)
  qacc = ctx.qinit(bias, b_load, GRP(w if w_i0 is None else _z0(w_i0, *ks), _z0(a_i0, *ks)))
  sp = QAccSpec(ctx, w, a, w_i0, a_i0, a_cond, a_vec, *((None, 0, ln) if a_vec or w_i0 is None else _find_kg(ctx, ks, w_i0, a_i0, a_cond, True)))
  k_g, oks = sp.k_g, _drop(ks, sp.k_g)
  if split:
    return fin(*res) if (res:=_qacc_split(sp, qacc, oks, shift, cuts, (lm - max(add, 4096, 0 if b_load is None else lm >> 1)) // one)) else None
  ins, z_g = _inside_cond(a_cond, oks), _zeros(k_g)
  mac = ((_qacc_fast(sp, qacc, oks) if oks and a_cond is None else None) if ins is None
         else _wrap_if(qacc, ins, lambda ib: _qacc_fast(sp, ib, oks, ins), partial(_qacc_guarded, sp, oks, z_g, a_cond)))
  return fin(_loop_emit(ctx, qacc, oks, lambda cur, sub: cur if (c:=_sub_cond(a_cond, s:=sub | z_g)) is _FALSE
                        else sp.step(cur, s, c), 25 if k_g is None else 9) if mac is None else mac)
def _emit_max_reduce(ctx, r):
  lane, dt, ln = ctx.lane, ctx.dt, ctx.lanes
  if dt not in _I_OP or not _is_red(r, MAX) or lane not in r.ranges: return
  x, ks, cs = _strip(_s0(r)), _rs(r), []
  while x.op is WHERE and _cval(x.src[2]) in (dt.min, 0):
    cs.append(_s0(x))
    x = _strip(_s1(x))
  if not _is_idx(x, dt) or not _crngs(ks) or _prod(ks) > 25 or _step(_idx(x), lane) != 1: return
  if (v:=_val(x)) is not _TRUE: cs.append(v)
  cond = _and_all(dict.fromkeys(cs))
  if cond is not None and lane in cond.ranges or not _div(idx0:=_z0(_idx(x), lane), ln): return
  vlo, ins = ctx.const_vec(dt.min), _inside_cond(cond, ks)
  def _unroll(dep=None, g=True):
    acc_u, sb = None, _s0(x) if dep is None else _s0(x).after(dep)
    for sub in _grid(ks):
      if (c:=_sub_cond(cond, sub) if g else None) is _FALSE: continue
      vx = ctx.ins(_at(sb, _sub_v(idx0, sub, None if g else ins)), VLD, *(() if c is None else (c, vlo)))
      acc_u = vx if acc_u is None else ctx.alu(acc_u, 3, vx)
    return vlo if acc_u is None else acc_u
  if ins is None: return _unroll()
  acc = ctx.alloc(ln)
  def _st(g, d): return _void(_at(acc.after(d)), VST, _unroll(d, g))
  return ctx.ins(_at(acc.after(_wrap_if(_NOOP, ins, partial(_st, False), partial(_st, True), _z0(idx0, *ks)))), VLD)
def _bin(ctx, alu, a, b):
  if (not _has_vec(ctx, a, b) or alu < 6 and (ctx.dt not in _I_OP
      or not all(ctx.fits(s) or s.op in (SHR, WHERE) or _is_pie(s) for s in (a, b)))): return
  if _ok(va:=_sel_vec(ctx, a)) and _ok(vb:=_sel_vec(ctx, b)): return ctx.alu(va, alu, vb)
def _emit_where(ctx, c, a, b):
  if not _has_vec(ctx, *c.src, a, b): return
  cdt = I8 if ctx.dt == U8 else ctx.dt
  if None in (vs:=[_sel_vec(ctx, x, cdt if i < 2 else None) for i, x in enumerate((*c.src, a, b))]): return
  (v0, v1, v2, v3), al = vs, ctx.alu
  m = al(v0, 4 + (c.op is CMPEQ), v1, dt=cdt)
  return al(al(v2, 6, m), 7, al(v3, 6, al(m, 9, dt=cdt)))
_BIN_OP = {ADD: 0, MAX: 3, AND: 6, Ops.OR: 7, XOR: 8}
pm_emit = _pm(
  (UPat((CMPLT, CMPEQ), name="c").where(_A, _B), _emit_where),
  (UPat(REDUCE, _W_OP, name="r"), _emit_max_reduce),
  (UPat((SHR, ADD, MUL), _W_OP, name="u"),
   lambda ctx, u: _emit_qacc_op(ctx, u) if ctx.lane in u.ranges or any(map(_is_pie, _ts(u))) else None),
  (UPat(ADD, _W_OP, [_A, _B * _C]), lambda ctx, a, b, c: _bin(ctx, 1, a, b) if _cval(c) == -1 else None),
  (UPat(MAX, _W_OP, [_A ^ -1, _B]).or_casted() ^ -1, lambda ctx, a, b: _bin(ctx, 2, a, v) if _ok(v:=_inv(b)) else None),
  (UPat(tuple(_BIN_OP), _W_OP, name="u"), lambda ctx, u: _bin(ctx, _BIN_OP[u.op], *u.src)),
  (UPat(Ops.SHL, _W_OP, (_A, _B)), lambda ctx, a, b: reduce(lambda v, _: ctx.alu(v, 0, v), range(c), v)
   if ctx.dt in _I_OP and (c:=_cval(b)) in range(9) and _has_vec(ctx, a) and _ok(v:=_sel_vec(ctx, a)) else None),
)

# ***** 5. LinearScanRegallocContext + Xtensa LX7 PIE ASM table *****

class MinLinearContext(LinearContext):
  def __init__(self, ren, uops):
    super().__init__(ren, uops)
    self.spill_buf = UOp._buffer(0, I8, _next_slot(uops), REG)
  def assign_spill_slot(self, r):
    self.stack_size += LANES
    return self.stack_size - LANES
  def insert_linearized(self, uops):
    if not self.stack_size: return uops
    buf = UOp._buffer(self.stack_size, I8, self.spill_buf.arg.slot, REG)
    return [buf, *(u.substitute({self.spill_buf: buf}) for u in uops)]

def _alloc_vreg(ctx, x):
  if not isinstance(c:=_nat(x), PIEOps): return
  r = ((vreg(next(ctx.vregs), x.dtype, Q),) if c.value < 10 else
       (QACC, *Q[5:]) if c is QSPLIT else (QACC,) if c.value < 19 else None)
  if r: return (nx:=_s1(x).ins(c, *x.src[2:], dtype=x.dtype, regs=r)), [nx]
pm_pre_regalloc = _pm((_CALL, _alloc_vreg))
pm_regalloc = _pm((UPat({CALL, RANGE, END}, name="x"), regalloc_rewrite))
def _asm(ins, inp="", out="", mem=0): return '__asm__ volatile("%s" : %s : %s%s);' % (ins, out, inp, ' : "memory"' * mem)
def _am(ins, inp="", out=""): return _asm(ins, inp, out, 1)
def _rep_asm(body, n): return ([], 0) if n <= 0 else (body, 0) if n == 1 else (["loopgtz %[cnt], 1f", *body, "1:"], n)
def _unld(ei, p, qd, qt, adv=0):
  return r"{0}\nee.ld.128.usar.ip {1}, {2}, {4}\nee.vld.128.ip {3}, %[e], 0\nee.src.q {1}, {1}, {3}".format(ei, qd, p, qt, adv)

_HELPERS = (
  ("__min_qpack8(", r"""#ifndef __MIN_QPACK8_DEF
#define __MIN_QPACK8_DEF
static __attribute__((noinline)) void __min_qpack8(unsigned *_o, const int *_a, int _d) { for (int _h = 0; _h < 2; _h++, _a += 4) {
  unsigned _l[4], _u[4]; for (int _i = 0; _i < 4; _i++) { long long _x = (long long)_a[_i]+_d; _l[_i]=(unsigned)_x; _u[_i]=_x>>32&0xffu; }
  _o[4*_h]=_l[0]; _o[4*_h+1]=_u[0]|_l[1]<<8; _o[4*_h+2]=_l[1]>>24|_u[1]<<8|_l[2]<<16;
  _o[4*_h+3]=_l[2]>>16|_u[2]<<16|_l[3]<<24; _o[8+_h]=_l[3]>>8|_u[3]<<24; }}
#endif"""),
  ("__min_qpack16(", r"""#ifndef __MIN_QPACK16_DEF
#define __MIN_QPACK16_DEF
static __attribute__((noinline)) void __min_qpack16(unsigned *_o, const int *_a, int _d) { for (int _h = 0; _h < 2; _h++, _a += 8) {
  unsigned _v0=_a[0]+_d,_v1=_a[1]+_d,_v2=_a[2]+_d,_v3=_a[3]+_d,_v4=_a[4]+_d,_v5=_a[5]+_d,_v6=_a[6]+_d,_v7=_a[7]+_d;
  _o[4*_h]=(_v0&0xfffffu)|_v1<<20; _o[4*_h+1]=(_v1>>12&0xffu)|(_v2&0xfffffu)<<8|_v3<<28;
  _o[4*_h+2]=(_v3>>4&0xffffu)|_v4<<16; _o[4*_h+3]=(_v4>>16&0xfu)|(_v5&0xfffffu)<<4|_v6<<24; _o[8+_h]=(_v6>>8&0xfffu)|_v7<<12; }}
#endif"""),
  ("__min_qsplit(", r"""#ifndef __MIN_QSPLIT_DEF
#define __MIN_QSPLIT_DEF
static inline void __min_qsplit(void *_h, const void *_m) {
  unsigned _v[8] __attribute__((aligned(16))), *_p = _v; int _a, _b;
  __asm__ volatile("ee.st.qacc_l.l.128.ip %[vp], 16\nee.st.qacc_h.l.128.ip %[vp], -16\nrur.qacc_l_4 %[t0]\nrur.qacc_h_4 %[t1]\n"
  "ee.srcmb.s8.qacc q5, %[s12], 0\nee.vst.128.ip q5, %[h], 0\nand %[t0], %[t0], %[mk]\nand %[t1], %[t1], %[mk]\n"
  "ee.vld.128.ip q7, %[m], 0\nee.vld.128.ip q5, %[vp], 16\nee.vld.128.ip q6, %[vp], -16\nee.andq q5, q5, q7\nee.andq q6, q6, q7\n"
  "ee.vst.128.ip q5, %[vp], 16\nee.vst.128.ip q6, %[vp], -16\nee.ld.qacc_l.l.128.ip %[vp], 16\nee.ld.qacc_h.l.128.ip %[vp], -16\n"
  "wur.qacc_l_4 %[t0]\nwur.qacc_h_4 %[t1]" : [vp]"+r"(_p), [t0]"=&r"(_a), [t1]"=&r"(_b)
  : [h]"r"(_h), [m]"r"(_m), [s12]"r"(12), [mk]"r"(0xfff00f) : "memory"); }
#endif"""),
)
def _wa(a, lines, inp="", eo=""):
  return '{{ const void *_w = %s, *_a = %s;%s %s }}' % (
    a[1], a[2], ' void *_e;' if eo else '',
    _asm("\\n".join(lines), '[cnt]"r"(%d)' % inp if type(inp) is int and inp else inp or "", '[w]"+r"(_w), [a]"+r"(_a)' + eo))
def _asm_op(c, u, a):
  us, dt, jn, (a0, a1, a2, a3) = u.src, u.dtype, "\\n".join, map(a.get, range(4))
  def ci(i): return _cval(us[i])
  def qs(*ix): return [_q(us[i]) for i in ix]
  def ifc(i, s): return 'if (%s) %s' % (a[i], s) if i in a else s
  if c in (IF_B, IF_ELSE, IF_E): return ('if (%s) {{' % a1, '}} else {{', '}}')[c.value - 22]
  if c in (VZERO, QZERO): return _asm("ee.zero.%s" % ("q " + _q(u) if c is VZERO else "accx" if ci(2) else "qacc"))
  if c is QREAD: return _asm("ee.srcmb.%s.qacc %s, %%0, 0" % (_s(dt), _q(u)), '"r"(%s)' % a1)
  if c is AREAD: return '{{ int _v; %s *%s = _v; }}' % (_asm("rur.accx_0 %0", "", '"=r"(_v)'), a1)
  if c is QSPLIT: return 'if (%s < %d) __min_qsplit(%s, %s);' % (a3, ci(5), a1, a2)
  if c is QPACK: return ifc(4, "__min_qpack%d(%s, %s, %s);" % (ci(4), a0, a1, a2))
  if c is QINIT: return _asm(r"ee.ld.qacc_l.l.128.ip %0, 16\nee.ld.qacc_h.l.128.ip %0, 16\nee.ld.qacc_l.h.32.ip %0, 4\nee.ld.qacc_h.h.32.ip %0, -36",
                             '"a"({0}), "m"(*(const unsigned(*)[12])({0}))'.format(a0))
  u3 = len(us) > 3 and us[3].dtype != VOID
  if c is VALU: return _asm("%s %s, %s" % (_ALU[ci(2)].replace("%s", _s(dt)), _q(u), ", ".join(qs(1, 3) if u3 else qs(1))))
  if c in (VLD, VLDBC):
    v = c is VLD
    ld = _asm("ee.%s.ip %s, %%0, 0" % ("vld.128" if v else "vldbc.%d" % (8 * dt.itemsize), qd:=_q(u)),
              '"r"({0}), "m"(*(const char(*)[{1}])({0}))'.format(a0, 16 if v else 2))
    return ld if not a1 else 'if (%s) {{ %s }} else {{ %s }}' % (
      a1, ld, _asm("ee.orq {0}, {1}, {1}".format(qd, _q(us[3])) if v and u3 else "ee.zero.q " + qd))
  if c is VEXT:
    return ('{{ const signed char *_p = (const signed char*)(%s); if (!((unsigned)_p & 7)) {{ %s }} else {{ \
short _t[8] __attribute__((aligned(16))); for (int _i = 0; _i < 8; _i++) _t[_i] = _p[_i]; %s }} }}' % (
      a0, _am(r"ee.vld.l.64.ip {0}, %0, 0\nee.zero.q {2}\nee.vcmp.lt.s8 {1}, {0}, {2}\nee.vzip.8 {0}, {1}"
              .format(qd:=_q(u), *_sq(u, qd, 2, 5)), '"r"(_p)'),
      _am("ee.vld.128.ip %s, %%0, 0" % qd, '"r"(_t)')))
  if c is VLD_U:
    return '{{ const void *_p = %s; void *_e; %s }}' % (a0, _asm(
      _unld("add %[e], %[p], %[n]" if a3 else "addi %[e], %[p], 15", "%[p]", qd:=_q(u), _sq(u, qd, 2, 4)[0]),
      '[p]"r"(_p), "m"(*(const char(*)[16])_p)' + (', [n]"r"(%s)' % a3 if a3 else ""), '[e]"=&r"(_e)'))
  if c is VST:
    st_t = _am(st128:="ee.vst.128.ip %s, %%0, 0" % (qv:=_q(us[2])), '"r"(_t)')
    if len(us) > 5 and us[4].dtype == I16:
      return ('{{ signed char *_o = (signed char*)(%s); int _n = %s; if (_n == 8 && !((unsigned)_o & 7)) {{ %s }} else {{ \
short _t[8] __attribute__((aligned(16))); %s for (int _i = 0; _i < _n; _i++) _o[_i] = (signed char)_t[_i]; }} }}' % (
        a0, a2, _am(r"ee.orq {1}, {0}, {0}\nee.vunzip.8 {1}, {2}\nee.vst.l.64.ip {1}, %0, 0".format(qv, *qs(4, 5)), '"r"(_o)'), st_t))
    if not a2: return _am(st128, '"r"(%s)' % a0)
    return ('{{ void *_o = %s; int _n = (%s) * %d; if (!(((unsigned)_o | (unsigned)_n) & 7)) {{ if (_n) %s if (_n > 8) %s }} else {{ \
signed char _t[16] __attribute__((aligned(16))); %s __builtin_memcpy(_o, _t, _n); }} }}' % (
      a0, a2, us[2].dtype.itemsize, *(_am("ee.vst.%s.64.ip %s, %%0, %s" % (h, qv, o), "", '"+r"(_o)') for h, o in ("l8", "h0")), st_t))
  if c is VWIDE:
    return '{{ void *_o = %s; const void *_t = %s; int _n = 16; %s }}' % (a0, a1, _am(
      "loopgtz %2, 1f\\nee.vld.128.ip {0}, %1, 16\\nee.zero.q {1}\\nee.zero.q {2}\\nee.zero.q {3}\\nee.vzip.8 {0}, {1}\\n\
ee.vzip.16 {0}, {2}\\nee.vzip.16 {1}, {3}\\nee.vst.128.ip {0}, %0, 16\\nee.vst.128.ip {2}, %0, 16\\n\
ee.vst.128.ip {1}, %0, 16\\nee.vst.128.ip {3}, %0, 16\\n1:".format(*qs(*range(3, 7))), "", '"+r"(_o), "+r"(_t), "+r"(_n)'))
  if c is VLUT:
    qd, vx = _q(u), _q(us[2])
    if dt == I16:
      s = _sq(u, qd, 5, 9)
      return _am(r"ssr %[sh]\nee.vmul.s16 {5}, {1}, {3}\nee.vadds.s16 {6}, {3}, {3}\nee.vadds.s16 {5}, {5}, {4}\nssai 2\n\
ee.vmul.s16 {7}, {5}, {3}\nee.andq {5}, {5}, {6}\nee.vcmp.eq.s16 {5}, {5}, {6}\n{2}\nee.vunzip.16 {0}, {6}\n\
ee.xorq {6}, {6}, {0}\nee.andq {6}, {6}, {5}\nee.xorq {0}, {0}, {6}".format(
                   qd, vx, jn("ee.ldxq.32 %s, %s, %%[t], %d, %d" % ((qd, s[1])[i >> 2], s[2], i & 3, i) for i in range(8)), *qs(3, 4), *s),
                 '[t]"r"(%s), [sh]"r"(%d)' % (a0, ci(9)))
    s = _sq(u, qd, 3, 9)
    return _am(r"ee.orq {3}, {1}, {1}\nee.zero.q {4}\nee.vzip.8 {3}, {4}\n{2}\nee.vunzip.16 {0}, {5}\nee.vunzip.16 {6}, {7}\nee.vunzip.8 {0}, {6}"
               .format(qd, vx, jn("ee.ldxq.32 %s, %s, %%0, %d, %d" % ((qd, *s[2:5])[i >> 2], s[i >> 3], i & 3, i & 7)
                                  for i in range(16)), *s), '"r"(%s)' % a0)
  if c is QSUMS:
    return ('{{ unsigned _v[10] __attribute__((aligned(16))), *_o = _v; int *_s = %s; %s \
for (int _h = 0; _h < 2; _h++, _s += %d) {{ unsigned _a=_v[4*_h],_b=_v[4*_h+1],_c=_v[4*_h+2],_d=_v[4*_h+3],_e=_v[8+_h]; %s }} }}' % (
      a1, _am(r"ee.st.qacc_l.l.128.ip %0, 16\nee.st.qacc_h.l.128.ip %0, 16\nee.st.qacc_l.h.32.ip %0, 4\nee.st.qacc_h.h.32.ip %0, 0",
              "", '"+r"(_o)'), (n:=ci(3)) >> 1,
      '_s[0]=(int)_a; _s[1]=(int)((_b>>8)|(_c<<24)); _s[2]=(int)((_c>>16)|(_d<<16)); _s[3]=(int)((_d>>24)|(_e<<8));' if n == 8 else
      '_s[0]=(int)(_a<<12)>>12; _s[1]=(int)((_a>>20|_b<<12)<<12)>>12; _s[2]=(int)(_b<<4)>>12; \
_s[3]=(int)((_b>>28|_c<<4)<<12)>>12; _s[4]=(int)((_c>>16|_d<<16)<<12)>>12; _s[5]=(int)(_d<<8)>>12; \
_s[6]=(int)((_d>>24|_e<<8)<<12)>>12; _s[7]=(int)_e>>12;'))
  if c is QJOIN:
    (w0, w1), shift, cuts = qs(6, 7), ci(4), ci(5)
    ms = ["ee.vmulas.s8.qacc %s, %s" % (w0, w1)] * (1 << max(0, 6 - (low:=min(shift, 12))))
    return '{{ const void *_h = %s; %s }}' % (a1, _am(jn([
      r"ee.srcmb.s8.qacc {0}, %1, 0\nee.vld.128.ip {1}, %2, 0\nee.vld.128.ip {0}, %0, 16".format(w0, w1),
      *(["loopgtz %3, 1f", *(["ee.vmulas.s8.qacc.ld.ip {0}, %0, 16, {0}, {1}".format(w0, w1)] if len(ms) == 1 else
                             ms + ["ee.vld.128.ip %s, %%0, 16" % w0]), "1:"] * (cuts > 1)),
      *ms, "ee.srcmb.s8.qacc %s, %%4, 0" % _q(u)]), '"r"(%d), "r"(%s), "r"(%d), "r"(%d)' % (low, a2, cuts - 1, shift - low), '"+r"(_h)'))
  if c in (QMAC, AMAC):
    if len(us) == 4: return _asm("ee.vmulas.%s.%s %s, %s" % (_s(us[2].dtype), "accx" if c is AMAC else "qacc", *qs(2, 3)))
    if c is AMAC:
      (q0, q1), st = qs(4, 5), _s(us[4].dtype)
      mid, cnt = _rep_asm([r"ee.vmulas.{0}.accx.ld.ip {1}, %[w], 16, {1}, {2}\nee.vld.128.ip {2}, %[a], 16".format(st, q0, q1)], ci(6) - 1)
      return _wa(a, [r"ee.vld.128.ip %s, %%[w], 16\nee.vld.128.ip %s, %%[a], 16" % (q0, q1),
                     *mid, "ee.vmulas.%s.accx %s, %s" % (st, q0, q1)], cnt)
    (qw, qa), kind, d = qs(5, 6), ci(7), us[5].dtype
    k2 = kind == 2
    return 'if (%s) {{ %s%s }}' % (a3, 'void *_e; ' * k2, _asm(
      r"{0}\nee.vld.128.ip {1}, %[w], 0\nee.vmulas.{3}.qacc {1}, {2}".format(
        ("ee.vldbc.%d.ip %s, %%[a], 0" % (8 * d.itemsize, qa), "ee.vld.128.ip %s, %%[a], 0" % qa,
         _unld("addi %[e], %[a], 15", "%[a]", qa, qw))[kind], qw, qa, _s(d)),
      ('[w]"r"({0}), [a]"r"({1}), "m"(*(const char(*)[16])({0}))' + ', "m"(*(const char(*)[16])({1}))' * k2).format(a1, a2),
      '[e]"=&r"(_e)' * k2))
  if c is QTAP:
    qp, n_t, sb, st = (qs(4, 6), qs(5, 7)), ci(8), ci(9), _s(us[4].dtype)
    sfx, stp, s_op = ("ip", sb, "") if abs(sb) <= 496 and not sb & 15 else ("xp", "%[s]", '[s]"r"(%d)' % sb)
    return _wa(a, [r"ee.vld.128.{0} {2}, %[a], {1}\nee.vld.128.ip {3}, %[w], 16".format(sfx, stp, *p) for p in qp]
               + [r"ee.vmulas.{0}.qacc.ld.{1} {3}, %[a], {2}, {3}, {4}\nee.vld.128.ip {4}, %[w], 16".format(st, sfx, stp, *qp[i & 1])
                  for i in range(n_t - 2)] + ["ee.vmulas.%s.qacc %s, %s" % (st, *qp[i & 1]) for i in (n_t, n_t + 1)], s_op)
  (qa, *ws), cfg, d = qs(4, 5, 6), ci(7), us[4].dtype
  gm, g, n_reps, st, ds = cfg >> 24, cfg >> 16 & 255, cfg & 65535, _s(d), d.itemsize
  w_ld = ["ee.vld.128.ip %s, %%[w], 16" % w for w in ws]
  def macs(k, ll=0):
    return ["ee.vsmulas.%s.qacc%s%s, %s, %d" % (st, ".ld.incp %s, %%[w], " % w if ll or i + 2 < k else " ", w, qa, i)
            for i in range(k) for w in (ws[i & 1],)]
  if (gm2:=gm == 2):
    nf, rem = divmod(g * n_reps, lanes:=LANES // ds)
    def ub(k, adv): return [_unld("addi %%[e], %%[a], %d" % (k * ds - 1), "%[a]", qa, ws[0], adv), *w_ld[:k], *macs(k)]
    lp, cnt = _rep_asm(ub(lanes, 16 if nf > 1 or rem else 0), nf)
    lines = lp + ub(rem, 0) if rem else lp
  else:
    ld_a, m1 = ("ee.vld.128.ip %s, %%[a], 16", "ee.vld.l.64.ip %s, %%[a], 8")[gm] % qa, macs(g, 1)
    lp, cnt = _rep_asm([*m1, ld_a] if gm else [*m1[:-1], "ee.vsmulas.{0}.qacc.ld.incp {1}, %[a], {2}, {1}, {3}"
                       .format(st, qa, ws[1], g - 1), w_ld[1]], n_reps - 1)
    lines = [ld_a, *w_ld, *lp, *macs(g)]
  return ifc(7, _wa(a, lines, cnt, ', [e]"=&r"(_e)' * gm2))
def _missing(cur, srcs):
  cur.update(extra:=[*dict.fromkeys(u for s in srcs if s not in cur for u in s.toposort(
    lambda v: v not in cur and v.op not in {AFTER, END, RANGE, STORE, CALL, NATIVE}))])
  return extra
def _emit_pie(ctx, x):
  if not isinstance(code:=_nat(x), PIEOps): return
  if code is VSCRATCH: return vdef(x), []
  if code in (IF_ELSE, IF_E) and len(ctx) > 1: ctx.pop()
  sargs = [(i, s) for i, s in enumerate(_rs(x)) if s.dtype != VOID and s.op not in {NOOP, END} and s not in Q and vdef(s) is None]
  extra = _missing(ctx[-1], ss:=[s for _, s in sargs])
  if code in (IF_B, IF_ELSE): ctx.append(ctx[-1].copy())
  stmt = UOp.native((_asm_op(code, x, {i: "{%d}" % k for k, (i, _) in enumerate(sargs)}),), dtype=VOID, fmt=True).call(*ss)
  return r if (r:=vdef(x)) in Q else stmt, extra + [stmt]
def _sync_scope(ctx, x):
  if x.op is END: del ctx[max(1, len(ctx) - sum(r.op is RANGE for r in _rs(x))):]
  ex = _missing(ctx[-1], x.src) if len(ctx) > 1 and x.op not in {END, RANGE} else []
  ctx[-1].add(x)
  if x.op is RANGE: ctx.append(ctx[-1].copy())
  if ex: return x, ex + [x]
pm_post_regalloc = _pm((_CALL, _emit_pie), (UPat(tuple(Ops), name="x"), _sync_scope))

# ***** 6. Thin Scheduler + D-cache locality + Renderer *****

def _opt(k, op, a, b): k.apply_opt(Opt(OptOps[op], a, b))
def _tile_dcache(k):
  if len(axes:=k.upcastable_dims()) < 2: return k
  outer, bufs, own = [k.rngs[i] for i in axes], [(_nbytes(_s0(x).base), _s1(x).ranges) for x in k.bufs], dict[int, int]()
  for nb, rs in bufs:
    if outer[0] not in rs and _ok(fi:=_first(i for i, r in enumerate(outer) if r in rs)): own[fi] = own.get(fi, 0) + nb
  if not own or (oa_b:=own[at:=max(own, key=own.__getitem__)]) <= DCACHE_BYTES: return k
  sizes, tk, few, oa = [*map(_rlen, outer)], k.copy(), oa_b <= 40960, outer[at]
  steps = [[d for d in range(1, n + 1) if not n % d] for n in sizes]
  def used(blk, out=False):
    return sum(nb * prod(n / s for n, r, s in zip(blk, outer, sizes) if r in rs) for nb, rs in bufs if outer[0] in rs and (out or oa not in rs))
  block = max([b for b in product(*steps[:at]) if used(b, few) <= (oa_b if few else 65536)]
              if used(sizes) > 131072 else (), key=lambda b: (prod(b), b[-1]), default=())
  try:
    for r, n in [*zip(outer, block), *(zip(outer[at+1:], sizes[at+1:]) if block else ()),
                 (oa, max(d for d in steps[at] if d == 1 or oa_b * d <= DCACHE_BYTES * sizes[at]))]:
      if n > 1: _opt(tk, "SPLIT", tk.rngs.index(r), (n, AxisType.LOOP))
    if not block:
      for p in pairwise(axes[at::-1]): _opt(tk, "SWAP", *p)
  except KernelOptError: return k
  return tk
def _turns(uops):
  if any(u.op is PARAM and u.addrspace is AddrSpace.ALU for u in uops): return []
  nest, ret, uses = list[UOp](), list[UOp](), dict[UOp, set[UOp]]()
  sums = {r for u in uops if u.op is AFTER and IS_F(u.dtype) and any(x.op is STORE for x in u.src) for r in u.src}
  for u in uops:
    if _is_idx(u) and (b:=_s0(u).buf_uop).op is PARAM:
      uses.setdefault(b, set()).update(
        r for x in UOp.sink(_s1(u)).toposort(lambda x: x.op not in {RANGE, Ops.LOAD}) for r in x.src if r.op is RANGE)
  for u in uops:
    if (op:=u.op) in {END, Ops.BACKEDGE}: nest.pop()
    if op is not RANGE: continue
    if (_rlen(u) <= 4096 and u not in sums and all(_s0(r).vmin == _s0(r).vmax for r in (u, *nest))
        and any(u in ls and ls.isdisjoint(nest[-1:]) for ls in uses.values())
        and sum(_nbytes(b) // _prod(r for r in nest if r in ls) for b, ls in uses.items() if ls & {u, *nest}) > DCACHE_BYTES):
      ret = [r for r in ret if r not in nest[:1]] + [u]
    nest.append(u)
  return ret
def _vdt_for(dt, x):
  if dt in _V_OP:
    if (dt.itemsize == 1 and (ts:=_ts(x)) and not any(u.op is REDUCE for u in ts)
        and {u.dtype for u in ts if u.op is INDEX} & {I16, I8, U8} == {I16}): return I16
    return dt
  if dt not in (F32, I32): return
  return _first(f.dtype for u in _ts(x) if _is_red(u) for b in (_strip(_s0(u)),)
               for s in (b.src if b.op is MUL else (b,)) if _is_idx(f:=_strip(s)) and f.dtype in _I_OP)
def _emit_accx_dot(ctx, end, o, x_raw, lane):
  if len(reds:=[*filter(_is_red, _ts(x_raw))]) != 1 or (r:=reds[0]).dtype != I32 or (mul:=_strip(_s0(r))).op is not MUL: return
  fs, ks = [*map(_strip, mul.src)], _rs(r)
  if not _crngs(ks) or (dt:=fs[0].dtype) not in _I_OP or any(not _is_idx(f, dt) for f in fs): return
  m, c_all = MinCtx(end if lane is None else lane, dt, ctx), _and_all(dict.fromkeys(v for f in fs if (v:=_val(f)) is not _TRUE))
  if ((k_in:=_first(k for k in ks if not _rlen(k) % (ln:=m.lanes) and all(_step(_idx(f), k) == 1 for f in fs))) is None
      or c_all is not None and k_in in c_all.ranges): return
  n_v = _rlen(k_in) // ln
  sub_l, sub_k, acc_buf = m.rngs(() if lane is None else (lane,)), m.rngs(_drop(ks, k_in)), m.alloc(1, I32)
  end_in = _rs(end) if end.op is END else ()
  sub_o, end_rngs, o_rngs = sub_l | sub_k, [sub_l.get(rr, rr) for rr in end_in], sub_k.values()
  az = _void(_NOOP, QZERO, 1, *end_rngs)
  def _body(base, gd=()):
    fi = [(f, _sub_v(_idx(f), sub_o | _zeros(k_in))) for f in fs]
    if n_v >= 2 and all(_div(i, ln) for _, i in fi): return _void(base, AMAC, *(_at(f, i) for f, i in fi), *m.scr(2, base), n_v)
    kv = m.rng(n_v)
    return _void(base, AMAC, *(m.ins(p, VLD) if _div(i, ln) else m.vldu(p, *gd)
                               for f, i in fi for p in (_at(_s0(f).after(*gd), i + kv * ln),))).end(kv)
  return o.substitute(sub_l).store(x_raw.substitute(sub_l | {r: _at(acc_buf.after(_void(
    (_body(az) if c_all is None else _wrap_if(az, c_all.substitute(sub_o), lambda ib: _body(ib, (ib,)), None, *o_rngs)).end(*o_rngs),
    AREAD, _at(acc_buf))))})).end(*end_rngs)
def _lower_vec_store(ctx, o, x, lane, vdt, rem):
  od, idx, ov, lanes = o.dtype, _sym(_idx(o)), _val(o), LANES // vdt.itemsize
  n_val = (_c(lanes) if ov is _TRUE else _sym((_s1(ov) - _z0(_s0(ov), lane)).minimum(lanes))
           if ov.op is CMPLT and _step(_s0(ov), lane) == 1 and lane not in _s1(ov).ranges else None)
  if od not in _V_OP or _step(idx, lane) != 1 or n_val is None: return
  idx0 = _sym(_z0(idx, lane))
  def _emit_split(val, guards=(), gd=(), depth=0):
    m = MinCtx(lane, vdt, ctx, ov, guards, gd, n_val)
    if _ok(vx:=_sel_vec(m, _unwrap_clamp(m, vc:=_sym(graph_rewrite(val, pm_canon, name="esp32s3_canon"))))):
      tail = (n_val, *m.scr(2, vx)) if od.itemsize == 1 and vdt == I16 else [n_val] * (ov is not _TRUE or not _div(idx0, lanes))
      return _void(_at(o, idx0), VST, vx, *tail, *gd)
    if depth >= 3: return
    reds = _reds(ts:=_ts(vc))
    if (w:=_first(u for u in reversed(ts) if u.op is WHERE and lane not in (rs:=_s0(u).ranges) and not (rs.keys() & reds)
                 and ((c2:=_cval(u.src[2])) not in (0, od.min) or c2 == 0 and lane in _s1(u).ranges and reds))) is None: return
    ws = [u for u in ts if u.op is WHERE and _s0(u) is (w0:=_s0(w))]
    def br(i, g): return lambda dep: _emit_split(vc.substitute({u: u.src[i] for u in ws}), (*guards, g), (dep,), depth + 1)
    return _wrap_if(_NOOP, w0, br(1, w0), br(2, w0.logical_not()), *(gd or rem))
  if _ok(st:=_emit_split(x)): return st.end(*rem)
def _reds(ts): return {r for u in ts if u.op is REDUCE for r in _rs(u)}
def _lower_qacc_scalar(ctx, o, xc, lane, vdt, rem):
  m, ts = MinCtx(lane, vdt, ctx, _val(o)), _ts(xc)
  ln, reds, repl = m.lanes, _reds(ts), dict[UOp, UOp]()
  ll = m.rng(ln)
  for raw in (False, True):
    for u in ts if raw else reversed(ts):
      if lane not in u.ranges or u.ranges.keys() & reds or any(u in _ts(r) for r in repl): continue
      if not raw and u.dtype in _W_OP and m.fits(u) and any(map(_is_red, _ts(u))) and _ok(vx:=_emit_qacc_op(m, _unwrap_clamp(m, u))):
        repl[u] = (t:=m.alloc(ln)).after(_void(_at(t), VST, vx)).index(ll).cast(u.dtype)
      elif raw and _is_red(u) and u.dtype == I32 and _ok(dn:=_emit_qacc_op(m, u, t:=m.alloc(ln, I32))):
        repl[u] = t.after(dn).index(ll)
  if repl: return o.substitute(sl:={lane: ll}).store(xc.substitute(repl | sl)).end(ll, *rem)
def _lower_store(ctx, end, o, x):
  vdt, er = _vdt_for(o.dtype, x), _rs(end)
  ups = [r for r in er if vdt and _crng(r) and r.arg[0] == AxisType.UPCAST and _rlen(r) == LANES // vdt.itemsize]
  if len(ups) != 1: return _emit_accx_dot(ctx, end, o, x, None)
  lane, rem = ups[0], _drop(er, ups[0])
  if _ok(st:=_lower_vec_store(ctx, o, x, lane, vdt, rem)): return st
  if vdt in _I_OP and _ok(st:=_lower_qacc_scalar(ctx, o, _sym(graph_rewrite(x, pm_canon, name="esp32s3_canon")), lane, vdt, rem)): return st
  return _emit_accx_dot(ctx, end, o, x, lane)
pm_store = _pm((UPat(END, None, (UPat(INDEX, _S_OP, name="o").store(UPat.var("x")),), allow_any_len=True, name="end"), _lower_store),
               (UPat(INDEX, _S_OP, name="o").store(UPat.var("x"), name="st"),
                lambda ctx, st, o, x: _emit_accx_dot(ctx, st, o, x, None) if not o.ranges else None))
def _lower_min(sink):
  if sink.arg.estimates: return
  uops = _ts(sink)
  ret = graph_rewrite(graph_rewrite(sink, pm_store, (count(max((u.arg[1] for u in uops if u.op is RANGE), default=-1) + 1),
                      count(_next_slot(uops))), bottom_up=True, name="esp32s3_pie"),
                      _pm((_CALL, lambda x: None if _fits(x) is None else _s1(x))), name="esp32s3_fits")
  if ret is not sink: return ret.replace(arg=replace(sink.arg, estimates=Estimates()))
_X = UOp.variable("x", F32.min, F32.max, F32)
_ROUNDED = {"floor": _sym(_X.floor()), "round": _sym(_X.round())}
_CLAMP_PAT = ((_H:=UPat.cvar("hi")) < (_L:=((v:=UPat.var("v", F32)) < (lo:=UPat.cvar("lo"))).where(lo, v))).where(_H, _L)
def _clamped_int(v, lo, hi, out):
  (v, c), dt, lv, hv = v.pop_const(), out.dtype, lo.val, hi.val
  if not all(float(x).is_integer() for x in (lv, hv, c)) or not dt.min <= lv <= hv <= dt.max: return
  for x, (k, r) in product([_s0(u) for u in _ts(v) if u.op is TRUNC], _ROUNDED.items()):
    if r.substitute({_X: x}) is not v: continue
    b = {(-128, 127): 7, (-32768, 32767): 15}.get((lo_i:=int(lv - c), hi_i:=int(hv - c)))
    ret = UOp.native(('({{ int _r; __asm__("%s.s %%0, %%1, 0" : "=r"(_r) : "f"({0})); %s _r; }})' % (
      k, '__asm__("clamps %%0, %%0, %d" : "+r"(_r));' % b if b else 'if (_r < {0}) _r = {0}; if (_r > {1}) _r = {1};'.format(lo_i, hi_i)),),
      dtype=I32, fmt=True).call(x)
    return (ret + int(c) if c else ret).cast(dt)
class ESP32S3Renderer(ClangRenderer):
  has_shared = packed_args = supports_float4 = False
  code_for_workitem = {"g": "__gidx{}".format}
  code_for_op = {k: v for k, v in ClangRenderer.code_for_op.items() if k is not Ops.SQRT} | {
    TRUNC: lambda x, dtype: "({ float _x = %s; __builtin_fabsf(_x) < 8388608.0f ? __builtin_copysignf((float)(int)_x, _x) : _x; })" % x}
  string_rewrite = _pm(
    (UPat(RANGE, name="x"), lambda ctx, x: None if x not in ctx.turns else
     "for (int {0}_by = (__turn[{1}] ^= 1) ? 1 : -1, {0} = {0}_by > 0 ? 0 : {2}; (unsigned){0} < {3}; {0} += {0}_by) {{".format(
       ctx[x], ctx.core, (n:=_rlen(x)) - 1, n)),
    (UPat(CALL, None, (UPat(NATIVE, name="f"),), allow_any_len=True, name="x"),
     lambda ctx, x, f: f.arg.code[0].format(*map(ctx.__getitem__, _rs(x))) if isinstance(f.arg.code, tuple) else None),
  ) + TCCRenderer.string_rewrite
  pre_expand_matcher = _pm((UPat(Ops.SINK, name="sink"), _lower_min))
  extra_matcher = pm_narrow_uint + _pm((_CLAMP_PAT.cast(_V_OP, name="out"), _clamped_int))
  def render_buffer(self, x):
    return ("%s *%s = __builtin_alloca_with_align(%d, 128);" % (self._render_dtype(x.dtype), self[x], sz)
            if (sz:=_nbytes(x)) >= 1024 else super().render_buffer(x)[:-1] + " __attribute__((aligned(16)));")
  def _render(self, uops):
    self.turns, self.core = _turns(uops), "__gidx0" if any(u.op is Ops.SPECIAL for u in uops) else "0"
    return super()._render(uops)
  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None):
    self.extra_args = ["int __gidx0"] * (self.core != "0")
    return super().render_kernel(function_name, kernel, bufs,
      [u for u in uops if u.op is not NATIVE or not isinstance(u.arg.code, tuple)],
      [*(prefix or ()), *["static int __turn[2];"] * bool(self.turns), *(fn for tok, fn in _HELPERS if any(tok in ln for ln in kernel))] or None)
  def __init__(self, target=Target("NULL", "ESP32S3", "xtensa-lx7-pie,1c")):  # pylint: disable=super-init-not-called
    from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler
    if (nc:={"": 2, "xtensa-lx7-pie": 2, "xtensa-lx7-pie,1c": 1}.get(target.arch)) is None:
      raise RuntimeError(f"ESP32S3Renderer only supports xtensa-lx7-pie, or xtensa-lx7-pie,1c for one core, got {target.arch}")
    self.target, self.global_max, self.turns, self.core, self.suffix = target, (nc, 0, 0), [], "0", f"{nc}c"
    self.compiler = Compiler() if target.device == "NULL" else ESP32S3Compiler()
    if target.device == "NULL": self.kernel_typedef = "static __attribute__((noinline)) void"
  def supported_dtypes(self):
    return Renderer.supported_dtypes(self) - {*dtypes.fp8s, dtypes.bfloat16, dtypes.half, dtypes.double, dtypes.long, dtypes.ulong}
  def _render_entry(self, function_name, bufs):
    return ("" if self.target.device == "NULL" else '__attribute__((section(".text.entry"), used)) '
            'void __tiny_entry(const unsigned int *a, int gidx0) { %s(%s); }' % (function_name, ", ".join(
              ["*(const %s*)&a[%d]" % (self.render_dtype(u.dtype), i) if u.addrspace is AddrSpace.ALU else "(void*)a[%d]" % i
               for i, (_, (u, _)) in enumerate(bufs)] + ["gidx0"] * len(self.extra_args))))
  def optimize(self, k):
    k, st = k.copy(), _first(u for u in _ts(k.ast) if u.op is STORE)
    if st is None or (sdt:=(so:=_s0(st)).dtype) not in _S_OP: return hand_coded_optimizations(k)
    vdt, uops, has_up, ups = _vdt_for(sdt, sv:=_s1(st)), _ts(sv), False, k.upcastable_dims
    rs = {u.dtype for u in uops if u.op is REDUCE}
    def _fin_scalar():
      if len(k.ast.src) == 1 and not rs and (st0:=_s0(k.ast)).op is END and _s0(st0).op is STORE:
        oi0 = _idx(_s0(_s0(st0)))
        for i, x in enumerate(loops:=ups()):
          if (y:=max(loops[i:], key=lambda j: abs(_step(oi0, k.rngs[j]) or 0))) != x: _opt(k, "SWAP", x, y)
        if (nc:=self.global_max[0]) > 1 and prod(s for s in k.full_shape if isinstance(s, int)) >= 8192 and (
            cands:=[(rl, i) for i in ups() if (rl:=_rlen(k.rngs[i])) >= nc]):
          _opt(k, "SPLIT", max(cands)[1], (nc, AxisType.GLOBAL, True))
        return k
      return hand_coded_optimizations(k)
    if not vdt or sdt in _V_OP and any(IS_F(u.dtype) for u in uops) and (any(map(IS_F, rs)) or not rs & {I32, I64}):
      return _fin_scalar()
    lanes, oi = LANES // vdt.itemsize, _idx(so)
    def ixs(xs): return [_idx(u) for u in xs if _is_idx(u, vdt)]
    reds = [(u, ixs(map(_strip, b.src))) for u in uops if _is_red(u) and (b:=_strip(_s0(u))).op is MUL]
    has_accx = any(u.dtype == I32 and len(ix) == 2 and any(_crng(r) and not _rlen(r) % lanes and all(_step(i, r) == 1 for i in ix)
                   for r in _rs(u)) for u, ix in reds)
    wi, ei = [i for _, ix in reds for i in ix], [] if reds else ixs(uops)
    for mode, (i, r) in product(range(3), [(i, r) for i in ups() if _crng(r:=k.rngs[i])]):
      rl, w1 = _rlen(r), any(_step(w, r) == 1 for w in wi)
      sw = _step(oi, r) == 1 and (not has_accx or w1)
      if (not rl % lanes and (w1 if mode else sw) if mode < 2
          else rl > lanes >> 2 and sw and (reds or all(r not in e.ranges or _step(e, r) == 1 for e in ei))):
        if rl % lanes: _opt(k, "PADTO", i, lanes)
        _opt(k, "SPLIT", i, (lanes, AxisType.UPCAST))
        has_up = True
        break
    if not (has_accx or has_up): return _fin_scalar()
    if has_up and len(k.ast.src) == 1:
      oi = _idx(_s0(_s0(_s0(k.ast))))
      for i, x in enumerate(loops:=ups()):
        if (y:=max(loops[i:], key=lambda j: abs(_step(oi, k.rngs[j]) or 0))) != x: _opt(k, "SWAP", x, y)
      k = _tile_dcache(k)
    if (nc:=self.global_max[0]) > 1 and prod(s for s in k.full_shape if isinstance(s, int)) >= 8192 and (
        cands:=[(rl, i) for i in ups() if (rl:=_rlen(k.rngs[i])) >= nc]):
      _opt(k, "SPLIT", max(cands)[1], (nc, AxisType.GLOBAL, True))
    return k
  def prepare_model(self, linear, inputs):
    from tinygrad.renderer.esp32s3_model import prepare_model
    return prepare_model(self, linear, inputs)
  def is_two_address(self, x): return False
  def spill(self, s, x): return _void(_at(self._lin_ctx.spill_buf, _c(s)), VST, x)
  def fill(self, s, x, reg): return _at(self._lin_ctx.spill_buf, _c(s)).ins(VLD, dtype=x.dtype, regs=(reg,))
  def render(self, uops):
    if any(map(_is_pie, uops)):
      self._lin_ctx = lc = MinLinearContext(self, uops)
      uops = line_rewrite(uops, pm_pre_regalloc, lc)
      uops = line_rewrite(lc.insert_linearized(line_rewrite(uops, pm_regalloc,
        LinearScanRegallocContext(lc, [u for u in uops if u.op is not BUFFER], self))), pm_post_regalloc, [set()])  # type: ignore[arg-type]
    return super().render(uops)
_is_const_rng, index_step = _crng, _step
def fits_lanes(acc:UOp, cuts:tuple[int, ...]=()) -> UOp: return UOp.native(("fits", cuts), dtype=acc.dtype).call(acc)
pm_narrow_gate = _pm((UPat.var("g").where(UPat.var("x", _I_OP).cast(I32), UPat.cvar("pad", I32)), lambda g, x, pad:
  g.where(x, x.const_like(pad.val)).cast(I32) if x.dtype.min <= pad.val <= x.dtype.max else None))
def lane_count(x:UOp) -> int: return 8 if any(u.op is INDEX and u.dtype == I16 for u in _ts(x)) else LANES
def lane_axes(k) -> list[UOp|None]:
  n, uops, axes = lane_count(k.ast), _ts(k.ast), list[UOp|None]()
  if len(k.ast.src) == 1 and _s0(k.ast).op is END and _s0(_s0(k.ast)).op is STORE:
    oi = _idx(_s0(_s0(_s0(k.ast))))
    axes += [r for r in _rs(_s0(k.ast)) if _crng(r) and _step(oi, r) == 1 and _rlen(r) > n // 4]
  axes += [r for u in uops if u.op is REDUCE and u.dtype in (I32, I64) for r in reversed(_rs(u)) if _crng(r) and _rlen(r) % n == 0]
  return dedup([*axes, None])
def split_lane(k, lane:UOp|None):
  tk, m = k.copy(), lane_count(k.ast)
  if lane is not None:
    i = k.rngs.index(lane)
    if _rlen(lane) % m != 0: tk.apply_opt(Opt(OptOps.PADTO, i, m))
    tk.apply_opt(Opt(OptOps.SPLIT, i, (m, AxisType.UPCAST)))
  tk.ast = _sym(tk.ast)
  return tk if _lower_min(tk.ast) is not None else None
def called_helpers(uops) -> list:
  hs = {Helper(_nat(u).name, _nat(u).name, "") for u in uops if _is_pie(u)}
  hs |= {Helper("clamp", "clamp", "") for u in uops if u.op is CALL and _s0(u).op is NATIVE and isinstance(_s0(u).arg.code, tuple)}
  return sorted(hs)

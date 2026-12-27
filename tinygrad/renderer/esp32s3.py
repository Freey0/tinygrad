"""ESP32-S3: kernels with vector code (PIE) for one or two cores, as C with inline assembly. extra/esp32s3/README.md explains it"""
from collections import namedtuple
from copy import copy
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
from tinygrad.uop import FastEnum, GroupOp, Ops
from tinygrad.uop.ops import AxisType, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.symbolic import sym, uop_given_valid

LANES, LANE_BITS, LOW_BITS, DCACHE_BYTES, REG, GRP = 16, 20, 12, 32768, AddrSpace.REG, UOp.group
LANE_MAX, PIECE_MAX = (1 << (LANE_BITS - 1)) - 1, (1 << (LANE_BITS - 1)) - (1 << LOW_BITS)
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
VADD, VSUB, VMIN, VMAX, VLT, VEQ, VAND, VOR, VXOR, VNOT = range(len(_ALU))

# ***** 1. Orthogonal PIEOps & physical registers *****

class PIEOps(FastEnum):
  (VLD, VLD_U, VLDBC, VEXT, VZERO, VSCRATCH, VALU, QREAD, QJOIN, VLUT,  # have a vector as their value
   QZERO, QINIT, QMAC, VSMULAS, QTAP, QSPLIT, QSUMS, AMAC, AREAD,  # change or read QACC or ACCX
   VST, VWIDE, QPACK, IF_B, IF_ELSE, IF_E) = range(25)  # stores and branches

(VLD, VLD_U, VLDBC, VEXT, VZERO, VSCRATCH, VALU, QREAD, QJOIN, VLUT, QZERO, QINIT, QMAC, VSMULAS, QTAP, QSPLIT, QSUMS, AMAC, AREAD,
 VST, VWIDE, QPACK, IF_B, IF_ELSE, IF_E) = PIEOps
VECTORS, SUMS = set(tuple(PIEOps)[:VLUT.value + 1]), set(tuple(PIEOps)[QZERO.value:AREAD.value + 1])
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
def _c(v, dt=I32):  # a call gets a bool from memory as its value, not as its address
  return UOp.const(v, dt) if type(v) is int else v.load() if v.op is INDEX and v.dtype == dtypes.bool else v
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
# the range of an operation is that without a wrap around: _in(u, u.dtype) says if it can have one
def _in(u, dt): return dt.min <= u.vmin and u.vmax <= dt.max
def _cval(u):
  if u.op is CAST: return c if _ok(c:=_cval(_s0(u))) and u.dtype.min <= c <= u.dtype.max else None
  return int(u.val) if u.op is CONST and isinstance(u.val, int) else None
def _strip(u):
  while u.op is CAST and u.dtype in (*SINTS, WI) and _s0(u).dtype in SINTS and (u.dtype == WI or _in(_s0(u), u.dtype)): u = _s0(u)
  return u
def _lin(ks, sub=None, dt=WI):
  return sum(((sub[k] if sub else k).cast(dt) * _prod(ks[i+1:]) for i, k in enumerate(ks)), _c(0, dt))
def _step(idx, r, sym_ok=False):
  terms = [u.pop_const(MUL) for u in idx.split_uop(ADD) if r in u.ranges]
  if all(u is r for u, _ in terms): return sum(by for _, by in terms)
  if sym_ok and _ok(s:=_cval(_sym(idx.substitute(_kv(r, 1)) - (i0:=_z0(idx, r))))) and _cval((idx - i0 - r * s).simplify()) == 0:
    return s

# ***** 2. Canonicalization & lowering context *****

def _fround_shr(x, s):
  if ((c:=s.arg) > 0 and 1 < (inv:=round(1.0 / c)) < 1 << 31 and not inv & inv - 1 and c * inv == 1.0
      and (_largest(_s0(x)) * _prod(_rs(x)) if _is_red(x) and _crngs(_rs(x)) else _largest(x)) < 8388608):
    return (((x.cast(I32) if x.dtype in _I_OP else x) + (inv >> 1)) >> (inv.bit_length() - 1)).cast(F32)
def _int_clamp(x, c, f): return f(x, int(c.arg)).cast(F32) if float(c.arg).is_integer() and max(_largest(x), abs(c.arg)) <= 1 << 24 else None
_FI = UPat.var("x", SINTS).cast(F32)
_FY = _FI * UPat.cvar("s") + UPat.cvar("h")
_FT = UPat(TRUNC, None, (_FY,), name="t")
pm_canon = _pm(
  ((_A ^ -1) ^ -1, lambda a: a),
  ((_A < _FT).where(UPat.var("t") + UPat.cvar("m1"), UPat.var("t")),
   lambda a, t, x, s, h, m1: _fround_shr(x, s) if a is _s0(t) and h.arg == 0.5 and m1.arg == -1.0 else None),
  (UPat(WHERE, SINTS, (_A < _B, _A, _B)), lambda a, b: (a ^ -1).maximum(b ^ -1) ^ -1),
  # integers that are clamped as floats
  (UPat(MAX, F32, [_FI, UPat.cvar("c")]), lambda x, c: _int_clamp(x, c, UOp.maximum)),
  ((UPat.cvar("c") < _FI).where(UPat.cvar("c"), _FI), lambda x, c: _int_clamp(x, c, lambda x, c: (x ^ -1).maximum(~c) ^ -1)),
  (_FI.cast(_W_OP, name="u"), lambda x, u: x.cast(u.dtype) if _largest(x) <= 1 << 24 else None),
)

class VectorContext:
  def __init__(self, lane, dt, c, valid=_TRUE, n_val=None):
    self.lane, self.dt, (self.axis, self.slot), self.valid, self.n_val, self.lanes = lane, dt, c, valid, n_val, LANES // dt.itemsize
    self.guards, self.gd, self.last_qread, self.consts, self.mem = tuple[UOp, ...](), tuple[UOp, ...](), (), {}, {}
    self.lane_bits, self.lane_max = (40, 0x7fffffffff) if dt == I16 else (20, 0x7ffff)
  def under(self, *gs, lane=None):
    """in a branch where gs hold, or in a loop with a lane of its own: what is calculated there is not there after it, only what is in mem"""
    (m:=copy(self)).guards, m.consts, m.lane = (*self.guards, *gs), {}, self.lane if lane is None else lane
    return m
  def rng(self, n): return UOp.range(n, next(self.axis))
  def rngs(self, ks): return {k: self.rng(_rlen(k)) for k in ks}
  def alloc(self, n, dt=None): return UOp.alloc((n,), dt or self.dt, next(self.slot), REG)
  def ins(self, u, op, *s, dt=None): return u.ins(op, *map(_c, s), *self.gd, dtype=dt or self.dt)
  def branch(self, dep, cond, then, other=None, *pin):
    """if (cond) then(marker) else other(marker), after dep. The instructions in it have the marker as a source"""
    gd, m = self.gd, _void(dep, IF_B, cond, *pin, *self.gd)
    for fn, op in ((then, IF_ELSE), (other, IF_E)) if other else ((then, IF_E),):
      self.gd = (m,)
      if (x:=fn(m)) is None: break
      m = _void(m, op, x)
    self.gd = gd
    return None if x is None else m
  def alu(self, x, op, *s, dt=None): return self.ins(x, VALU, op, *s, dt=dt)
  def scr(self, n, *deps, dt=None): return [self.ins(_NOOP, VSCRATCH, j, *deps, dt=dt) for j in range(n)]
  def vldu(self, p, *ex, dt=None): return self.ins(p, VLD_U, *self.scr(2, p, dt=dt), *ex, dt=dt)
  def fits(self, u, dt=None): return _in(u, dt or self.dt)
  def _memo(self, k, fn, c=None):
    if k not in (c:=self.consts if c is None else c): c[k] = fn()
    return c[k]
  def strip_valid(self, v, drop=False):
    """what the conditions around it do not say already"""
    if v in (None, _TRUE): return
    known = [p for g in (*self.guards, *(self.valid,) * drop) for p in g.split_uop(AND)]
    return _and_all([p for p in v.split_uop(AND) if p not in known and (not known or _sub_v(p, None, _and_all(known)) is not _TRUE)])
  def safe_valid(self, u):
    return ((v:=self.strip_valid(_val(u))) is None or v is self.valid and _s0(u).op is PARAM
            and _z0(_idx(u), self.lane).vmax + self.lanes <= (_cval(_s0(_s0(u))) or 0))
  def _u32(self, key, words):
    return self._memo(key, lambda: (b:=self.alloc(len(words), U32)).after(
      GRP(*(_at(b, i).store(_c(w, U32)) for i, w in enumerate(words)))), self.mem)
  def const_vec(self, val, dt=None):
    if not val: return self.ins(_NOOP, VZERO, dt=dt)
    return self.ins(_at(self._u32(("c", d:=dt or self.dt, val),
      [(val & 0xffff) * 0x00010001 if d == I16 else (val & 0xff) * 0x01010101] * 4)), VLD, dt=d)
  def alloc_pieces(self, sc, shift):
    """for the high bits of the sums at sc places. None if these are too many: QJOIN adds them up in the lanes, together with the low bits"""
    if not 0 < sc <= 62 or (sc << 7 + max(0, LOW_BITS - shift)) + (LANE_MAX >> min(shift, LOW_BITS)) > LANE_MAX: return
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
    pack = _void(_at(buf, _lin(rs, sb) * 12), QPACK, _at(b_load, bi.substitute(sb)), bias, self.lanes, _step(_idx(b_load), self.lane),
                 *(gd if not rs else () if (c:=_sub_cond(gc, sb)) is None else (c,)))
    return _void(_at(buf.after(pack.end(*sb.values())), _lin(rs) * 12), QINIT, qdep)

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

# A vector has the values of an expression as they are after a saturation to its type. Whoever needs the exact values has to ask fits() before

def _inv(b): return _s0(b) if b.op is XOR and _cval(_s1(b)) == -1 else _c(~c) if _ok(c:=_cval(b)) else None
def _min_args(u):  # min(a, b) is ~max(~a, ~b)
  if _cval(_s1(u)) == -1 and (m:=_strip(_s0(u))).op is MAX and None not in (ab:=[_inv(_strip(x)) for x in m.src]): return ab
def _unwrap_clamp(u, dt):
  """without clamps and casts that a saturation to dt makes unnecessary"""
  while True:
    u = _strip(u)
    ab = u.src if u.op is MAX else _min_args(u) if u.op is XOR else None
    ab = () if ab is None else (ab, ab[::-1])
    if (nu:=_first(x for x, y in ab if _ok(c:=_cval(y)) and (c <= dt.min if u.op is MAX else c >= dt.max))) is None: return u
    u = nu
def _sel_vlut(ctx, u, d, idx):
  if (s0:=_s0(u)).op is not PARAM or _step(idx, ctx.lane) is not None or not (tlen:=_cval(_s0(s0))): return
  scr = ctx.scr
  if u.dtype.itemsize == 1 and tlen == 256:
    if idx.op in (CAST, Ops.BITCAST) and _s0(idx).dtype.itemsize == 1: idx = _s0(idx)
    if (not ctx.fits(idx, vd:=I16 if d == I16 else U8 if idx.dtype == U8 else I8) or idx.vmin < 0 and d == I16
        or (vx:=_sel_vec(ctx, idx, vd)) is None): return
    v = ctx.ins(ctx._memo(("vwide", s0), lambda: _at((w:=ctx.alloc(256, U32)).after(_void(_at(w), VWIDE, _at(s0), *scr(4, dt=I8))))),
                VLUT, vx, *scr(3 if d == I16 else 6, vx, dt=d), dt=d)
    return v if d != I16 or u.dtype == U8 else ctx.alu(ctx.alu(v, VXOR, sign:=ctx.const_vec(128)), VSUB, sign)  # the words have no sign
  if d != I16 or (ix:=_strip(idx)).op not in (SHR, Ops.DIV) or not (dc:=_cval(_s1(ix))): return
  sh = dc if ix.op is SHR else dc.bit_length() - 1 if dc > 0 and not dc & dc - 1 else 0
  a0, bias = _strip(_s0(ix)).pop_const()
  if (not 2 <= sh <= 15 or type(bias) is not int or bias % (1 << (s:=sh - 1))
      or not 32768 >> s <= (co:=bias >> s) < min(32768, 2 * tlen) - (32767 >> s) or not ctx.fits(a0) or (vx:=_sel_vec(ctx, a0)) is None): return
  return ctx.ins(_at(s0), VLUT, vx, ctx.const_vec(1), ctx.const_vec(co), *scr(4, vx), s)
def _sel_index(ctx, u, d):
  idx, lane, safe, ins = _idx(u), ctx.lane, ctx.safe_valid(u), ctx.ins
  if u.dtype != d:
    if d != I16 or u.dtype not in (I8, U8) or not safe: return
    return (ins(_at(u, idx0), VEXT, *ctx.scr(3, idx0, dt=d), int(u.dtype == I8), dt=d)
            if _step(idx, lane) == 1 and _div(idx0:=_sym(_z0(idx, lane)), 8) else _sel_vlut(ctx, u, d, idx))
  if safe and lane not in idx.ranges: return ins(_at(u, idx), VLDBC, dt=d)
  if (safe or _ok(ctx.n_val) and ctx.strip_valid(_val(u)) is ctx.valid) and _step(idx, lane) == 1:
    p = _at(u, idx0:=_sym(_z0(idx, lane)))
    return ins(p, VLD, dt=d) if safe and _div(idx0, ctx.lanes) else ctx.vldu(p, *(() if safe else (_sym(ctx.n_val * d.itemsize - 1),)), dt=d)
  if ctx.strip_valid(_val(u), True) is None: return _sel_vlut(ctx, u, d, idx)
def _sel_vec(ctx, u, dt=None):
  u = _unwrap_clamp(u, d:=dt or ctx.dt)
  if _is_pie(u): return u if u.dtype == d else None
  if _ok(c:=_cval(u)): return ctx.const_vec(max(d.min, min(c, d.max)), d)
  if _is_idx(u): return _sel_index(ctx, u, d)
  old = ctx.last_qread, {**ctx.consts}
  if d == ctx.dt and _ok(v:=pm_emit.rewrite(u, ctx)) and _is_pie(v) and v.dtype == d: return v
  ctx.last_qread, ctx.consts = old  # what is not used does not have to be done before the next sum

def _store_vec(m, at, val, rem, tail=lambda m, vx: (), depth=0):
  """a condition with one value for all lanes can be a branch, with a store on each side"""
  if _ok(vx:=_sel_vec(m, vc:=_sym(graph_rewrite(val, pm_canon, name="esp32s3_canon")))): return _void(at, VST, vx, *tail(m, vx), *m.gd)
  reds = _reds(ts:=_ts(vc))
  if depth >= 3 or (w0:=_first(_s0(u) for u in reversed(ts) if u.op is WHERE and m.lane not in (rs:=_s0(u).ranges) and not (rs.keys() & reds)
      and ((c2:=_cval(u.src[2])) not in (0, m.dt.min) or c2 == 0 and m.lane in _s1(u).ranges and reds))) is None: return
  ws = [u for u in ts if u.op is WHERE and _s0(u) is w0]
  def br(i, g): return lambda _: _store_vec(m.under(g), at, vc.substitute({u: u.src[i] for u in ws}), rem, tail, depth + 1)
  return m.branch(_NOOP, w0, br(1, w0), br(2, _sym(w0.logical_not())), *rem)

# ***** 4. QACC reduction & streaming MAC lowering *****

def _has_vec(ctx, *xs): return any(ctx.lane in x.ranges or _is_pie(x) for x in xs)
class QAccSpec(namedtuple("QAccSpec", "ctx w a w_i0 a_i0 a_cond a_vec k_g g_mode g_len")):  # without w: a sum of a
  def mac(self, qacc, sub, cond, n_reps=0, a_i0=None, gm=None, gl=0):
    c, w, a, wi, ai0, _, av, _, gm0, gl0 = self
    cg, a_i = () if cond is None else (cond,), _sub_v(ai0 if a_i0 is None else a_i0, sub, cond)
    wp, ap = None if wi is None else _at(w, wi.substitute(sub)), _at(a, a_i)
    if n_reps:
      return _void(qacc, VSMULAS, wp, ap, *c.scr(3, qacc), (gm0 if gm is None else gm) << 24 | (gl or gl0) << 16 | n_reps, *cg)
    a_u = av and not _div(a_i, c.lanes)
    if cg and wp is not None: return _void(qacc, QMAC, wp, ap, cond, *c.scr(2, qacc), a_u + av)
    def one(m, *cg):
      return _void(m, QMAC, c.const_vec(1) if wp is None else c.ins(wp, VLD), c.vldu(ap) if a_u else c.ins(ap, VLD if av else VLDBC, *cg))
    return c.branch(qacc, cond, one) if cg and a_u else one(qacc, *cg)
  def tail(self, m, sub, cond, off, rem):
    for ti in range(1 if (r3:=rem >= 3) else rem): m = self.mac(m, sub | _kv(self.k_g, off + ti), cond, r3, gm=2, gl=rem)
    return m
  def step(self, m, sub, cond):
    if (kg:=self.k_g) is None: return self.mac(m, sub, cond)
    nf, rem = divmod(_rlen(kg), gl:=self.g_len)
    return self.tail(self.mac(m, sub, cond, nf), sub, cond, nf * gl, rem)

def _unwrap_a(x):
  """the condition and the load, if x is 0 where the condition does not hold"""
  cs = list[UOp]()
  while x.op is WHERE and _cval(x.src[2]) == 0: x, cs = _strip(_s1(x)), [*cs, _s0(x)]
  if not _is_idx(x): return None, None
  return _and_all(dedup([*cs, *(() if (v:=_val(x)) is _TRUE else (v,))])), x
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
def _mat_a(ctx, expr, bks, max_n=1024):
  if ctx.lane in expr.ranges or not ctx.fits(expr) or (tot:=_prod(bks)) > max_n: return
  ln, tmp, stms = ctx.lanes, ctx.alloc(tot).after(*ctx.last_qread, *ctx.gd), list[UOp]()
  if bks and not (n_in:=_rlen(ki:=bks[-1])) % ln and _prod(bks[:-1]) <= 9:
    for oi, sub in enumerate(_grid(bks[:-1])):
      lr, blk = ctx.rng(ln), ctx.rng(n_in // ln)
      if (st:=_store_vec(ctx.under(lane=lr), _at(tmp, oi * n_in + blk * ln), _sub_v(expr, sub | {ki: blk * ln + lr}), [blk])) is None:
        stms.clear()
        break
      stms.append(st.end(blk))
  stm = GRP(*stms) if stms else tmp.index(_lin(bks, sm:=ctx.rngs(bks))).store(expr.substitute(sm).cast(ctx.dt)).end(*sm.values())
  ctx.last_qread = (*ctx.last_qread, stm)
  return tmp.after(stm).index(_lin(bks))
def _qsplit_op(c, m, pw, cut): return _void(m, QSPLIT, _at(pw[0], cut * LANES), _at(pw[1]), cut, pw[2], *c.scr(3, m, dt=I8))
def _qacc_start(ctx, bias, b_load, qdep, pw=None):
  """the sum starts with the addend. If that can be large, it gets a piece of its own"""
  m = ctx.qinit(bias, b_load, qdep)
  return _qsplit_op(ctx, m, pw, 0) if pw else m
def _qacc_branches(ctx, ks, w, w_i0, a_raw, bias, b_load, shift, split, big, in_range):
  (c0, t0, f0), lanes = a_raw.src, ctx.lanes
  # that loop becomes the outermost one. In another order only a sum in pieces or one with a small range fits for sure
  if _ok(ksel:=_first(k for k in (ks if split or in_range else ks[:1]) if k in c0.ranges and _rlen(k) <= 4)):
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
  if split and (0 in nrs or (pw:=ctx.alloc_pieces(sum(nrs) - 1 + big, shift)) is None): return
  if not split: pw = None
  mac = _qacc_start(ctx, bias, b_load, GRP(*(_z0(i, *oks, sp.k_g) for oks, sp, _ in brs for i in (sp.w_i0, sp.a_i0))), pw if big else None)
  cut_off = int(big)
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
        for k in oks[-1:] if _rlen(k) >= 2 and _step(wi0, k, True) == ln and _ok(sa:=_step(ai0, k, True))
        and not sa % ln and _div(_z0(ai0, k), ln) and _div(_z0(wi0, k), ln))): return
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
  ko, *rem = oks
  for v in range(_rlen(ko)):
    if (c1:=_sub_cond(cond_c, sv:=_kv(ko, v))) is _FALSE: continue
    ph, pr = partition(() if c1 is None else c1.split_uop(AND), lambda q: q.ranges.keys().isdisjoint(rem))
    fn = partial(_qacc_guarded, sp, rem, sub_b | sv, _and_all(pr))
    m_in = fn(m_in) if (c_h:=_and_all(ph)) is None else sp.ctx.branch(m_in, c_h, fn)
  return m_in
def _qacc_split(sp, start, oks, shift, cuts, chunk_len, big):
  c, _, _, wi, ai, ac, _, kg, gm, _ = sp
  mac = sp.mac
  if kg is None or (n_in:=_rlen(kg)) < LANES or gm == 1 and not n_in & 15: return
  if cuts and not (gm or n_in & 15) and _prod(oks) <= 9 and not any(v & 15 for v in cuts) and (pw:=c.alloc_pieces(len(cuts), shift)):
    cm, qacc = {v: i for i, v in enumerate(cuts)}, start()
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
    return _run(qacc) if (ins:=_inside_cond(ac, oks)) is None else c.branch(qacc, ins, lambda ib: _run(ib, ins), _run), pw
  if chunk_len < LANES: return
  if n_in & 15:
    if not gm or oks or not (pw:=c.alloc_pieces(-(-(n_full:=n_in & -16) // (step:=chunk_len & -16)) + big, shift)): return
    qacc = start(pw)
    for ci, pos in enumerate(range(0, n_full, step), int(big)):
      qacc = _qsplit_op(c, mac(qacc, _kv(kg, pos), ac, min(step, n_full - pos) >> 4, gm=2, gl=LANES), pw, ci)
    return sp.tail(qacc, {}, ac, n_full, n_in & 15), pw
  step = max(d for d in range(LANES, min(n_in, chunk_len) + 1, LANES) if not n_in % d)
  oks, n_reps, coal = _coalesce(c, oks, n_in // step, ai, wi, ac, step)
  if not (pw:=c.alloc_pieces(_prod(oks) * n_reps - 1 + big, shift)): return
  return _loop_emit(c, start(pw), oks, lambda cur, sub_o: _qsplit_op(
    c, mac(cur, sub:=sub_o | _zeros(*coal) | {kg: (rk:=c.rng(n_reps)) * step}, _sub_cond(ac, sub), step >> 4),
    pw, _sym(_lin(oks, sub_o, I32) * n_reps + rk + int(big))).end(rk), 0 if ac is None else 9), pw
def _emit_products(ctx, terms, bias, limit, fin):
  """(a*b + c*d + .. + bias) >> shift: each product is one step"""
  most, fs = abs(bias), []
  for t in terms:
    a, b = t.src if t.op is MUL else (_s0(t), _c(1 << c)) if t.op is Ops.SHL and (c:=_cval(_s1(t))) in range(31) else (t, _c(1))
    if _ok(_cval(a)): a, b = b, a
    most += _largest(a) * _largest(b)
    n, c = 1, _cval(b)
    while _ok(c) and not ctx.fits(_c(c)) and not c & 1: n, c = n * 2, c >> 1  # a factor that is too large, in up to 4 steps
    if n > 4 or not ctx.fits(a) or not ctx.fits(b:=b if c is None else _c(c)): return
    fs += [(a, b)] * n
  if most > limit or None in (vs:=[_sel_vec(ctx, x) for ab in fs for x in ab]): return
  mac = ctx.qinit(bias, None, GRP(*vs))
  for ab in zip(vs[::2], vs[1::2]): mac = _void(mac, QMAC, *ab)
  return fin(mac)
def _emit_qacc_op(ctx, u, raw_buf=None):
  """(sum(a*w) + addend) >> shift, saturated. With raw_buf the exact sums as int32. The chip saturates the lanes at every step"""
  lane, dt, ln, lm, fits = ctx.lane, ctx.dt, ctx.lanes, ctx.lane_max, ctx.fits
  dkey, raw = ("qacc", u), raw_buf is not None
  if dt not in _I_OP: return
  if not raw and dkey in ctx.consts: return ctx.consts[dkey]
  acc, shift = (_s0(u), _cval(_s1(u))) if u.op is SHR and not raw else (u, 0)
  if shift not in range(ctx.lane_bits): return
  def fin(mac, pw=None):
    ctx.last_qread = (ret:=ctx.ins(mac, QJOIN, _at(pw[0]), _at(pw[1], 4), shift, pw[2], *ctx.scr(2, mac)) if pw
                      else _void(mac, QSUMS, _at(raw_buf), ln) if raw else ctx.ins(mac, QREAD, shift),)
    if not raw: ctx.consts[dkey] = ret
    return ret
  def sp_add(x): return map(_strip, x.split_uop(ADD))
  raw_p = [*sp_add(_sym(acc if (cuts:=_fits(acc)) is None else _s1(acc)))]
  if cuts is None: cuts = _first(c for p in raw_p if _ok(c:=_fits(p)))
  sums, rest = partition((q for p in raw_p for q in ((p,) if _fits(p) is None else sp_add(_s1(p)))), lambda x: x.op is REDUCE)
  ts, cs = partition((_s0(t) if t.op is CAST and t.dtype == I64 else t for t in rest), lambda t: _cval(t) is None)
  bias, lim = sum(map(_cval, cs)), lm if raw else min(lm, acc.dtype.max)  # the sum has a type too, and wraps around there
  if not sums: return None if raw or not shift and len(ts) == 1 and ts[0].op is not MUL else _emit_products(ctx, ts, bias, lim, fin)
  def is_v(f, d, steps=(1,)): return _is_idx(f, d) and ctx.safe_valid(f) and _step(_idx(f), lane) in steps
  if len(sums) != 1 or not _is_red(r0:=sums[0]) or not _crngs(_rs(r0)) or ts and (len(ts) != 1 or not is_v(ts[0], I32, (0, 1))): return
  b_load, body, ks = ts[0] if ts else None, _strip(_s0(r0)), [*_rs(r0)]
  if (add:=abs(bias) + (_largest(b_load) if ts else 0)) > lim and cuts is None: return  # else who says that the sum fits knows the addend too
  w = w_i0 = a_cond = None
  if body.op is MUL:
    f0, f1 = map(_strip, body.src)
    wa = min(((f, g) for f, g in ((f0, f1), (f1, f0)) if is_v(f, dt) and _div(_z0(_idx(f), lane), ln)), default=None,  # the weights have no gaps
             key=lambda fg: (i:=_z0(_idx(fg[0]), *[r for r in fg[0].ranges if r not in ks])).vmax - i.vmin)
    if wa is None or not all(map(fits, body.src)): return
    (w, a_raw), w_i0 = wa, _z0(_idx(wa[0]), lane)
    ks.sort(key=lambda k: -abs(_step(w_i0, k) or 0))  # fits_lanes counts the steps in this order
    one, (a_cond, a) = max(1, _largest(f0) * _largest(f1)), _unwrap_a(a_raw)
  elif fits(body) and _ok((ua:=_unwrap_a(body))[1]): (a_cond, a), one = ua, max(1, _largest(body))
  elif fits(body) and (tot:=_prod(ks)) <= 128 and (lane in body.ranges or any(map(_is_red, _ts(body)))):
    old, tmp = ctx.last_qread, ctx.alloc(tot * ln).after(*ctx.last_qread, *ctx.gd)
    if (vb:=_sel_vec(ctx, body.substitute(sm:=ctx.rngs(ks)))) is None: return
    ctx.last_qread = (*old, stm:=_void(_at(tmp, _lin(ks, sm) * ln), VST, vb).end(*sm.values()))
    a, one = tmp.after(stm).index(_lin(ks) * ln + lane), _largest(body)
  else: return
  # a lane that has reached its limit stays there. If the rest cannot bring it back into the range of the result, that is the same
  in_range = _prod(ks) * one + add <= (lim if raw or lim < lm else max(lm, 2 * lm - (dt.max << shift)))
  split = bool(cuts) if _ok(cuts) else not in_range
  if split and (raw or dt != I8 or not 4 <= shift <= 18): return
  big = split and add > lm >> 1
  if a is None and a_raw.op is WHERE and _cval(a_raw.src[2]) != 0:  # like a concat
    if br:=_qacc_branches(ctx, ks, w, w_i0, a_raw, bias, b_load, shift, split, big, in_range): return fin(*br)
  for stored in (False, True):  # the data as they are in memory, else as a row in the order of the weights
    if stored:
      if w is None or (a:=_mat_a(ctx, a_raw, ks)) is None: return
      a_cond = None
      if all(_step(w_i0, k) == ln * _prod(ks[i+1:]) for i, k in enumerate(ks)):  # the weights are one row too
        w_i0, ks, a = _z0(w_i0, *ks) + (row:=ctx.rng(_prod(ks))) * ln, [row], _s0(a).index(row)
    if not _is_idx(a, dt): continue
    a_vec, a_i0 = lane in a.ranges, _z0(_idx(a), lane)
    a_cond = ctx.strip_valid(a_cond, a_vec)
    if a_vec and (_step(_idx(a), lane) != 1 or a_cond is not None and lane in a_cond.ranges): continue
    k_g, g_mode, g_len = (None, 0, ln) if a_vec or w is None else _find_kg(ctx, ks, w_i0, a_i0, a_cond, True)
    sp, oks = QAccSpec(ctx, w, a, w_i0, a_i0, a_cond, a_vec, k_g, g_mode, g_len), _drop(ks, k_g)
    start = partial(_qacc_start, ctx, bias, b_load, GRP(_z0(a_i0 if w is None else w_i0, *ks), _z0(a_i0, *ks)))
    if split:
      if res:=_qacc_split(sp, start, oks, shift, cuts, (lm - max(0 if big else add, 1 << LOW_BITS)) // one, big): return fin(*res)
      continue
    qacc, ins, z_g = start(), _inside_cond(a_cond, oks), _zeros(k_g)
    mac = ((_qacc_fast(sp, qacc, oks) if oks and a_cond is None else None) if ins is None
           else ctx.branch(qacc, ins, lambda ib: _qacc_fast(sp, ib, oks, ins), partial(_qacc_guarded, sp, oks, z_g, a_cond)))
    return fin(_loop_emit(ctx, qacc, oks, lambda cur, sub: cur if (c:=_sub_cond(a_cond, s:=sub | z_g)) is _FALSE
                          else sp.step(cur, s, c), 25 if k_g is None else 9) if mac is None else mac)
def _emit_max_reduce(ctx, r):
  """the maximum of a window: in registers where all of its loads are valid, else in memory, step by step. A step can have any condition and value"""
  lane, ks, x, cs, ins = ctx.lane, _rs(r), _strip(_s0(r)), list[UOp](), None
  if ctx.dt not in _I_OP or not _is_red(r, MAX) or lane not in r.ranges or not _crngs(ks): return
  def step(c, m, x):
    g, a, b = x.src if x.op is WHERE else (c.strip_valid(_val(x), True), x, _c(0)) if _is_idx(x) else (None,) * 3  # 0 if it is not valid
    if g is not None and lane not in g.ranges:
      return c.branch(m, g, lambda d: step(c.under(g), d, _sub_v(a, None, g)), lambda d: step(c.under(_sym(g.logical_not())), d, b))
    return store(c.alu(c.ins(_at(acc.after(m)), VLD), VMAX, v)) if _ok(v:=_sel_vec(c, x)) else None
  def steps(_):
    m = step(ctx, store(ctx.const_vec(ctx.dt.min)), _sub_v(_s0(r), sub:=ctx.rngs(ks)))
    return None if m is None else m.end(*sub.values())
  while x.op is WHERE: x, cs = _strip(_s1(x)), [*cs, _s0(x)]
  acc = ctx.alloc(ctx.lanes).after(*_drop(r.ranges, lane))  # it starts again in every step of the loops around it
  def store(v): return ctx.ins(_at(acc), VST, v, dt=VOID)
  if _is_idx(x, ctx.dt) and _step(_idx(x), lane) == 1 and _div(idx0:=_z0(_idx(x), lane), ctx.lanes) and _prod(ks) <= 25:
    def regs(i=None):
      return reduce(lambda a, b: ctx.alu(a, VMAX, b), (ctx.ins(_at(_s0(x), _sub_v(idx0, sub, i)), VLD) for sub in _grid(ks)))
    if (cond:=ctx.strip_valid(_and_all([*cs, _val(x)]))) is None: return regs()
    if lane not in cond.ranges: ins = _inside_cond(cond, ks)
  if (m:=steps(_NOOP) if ins is None else ctx.branch(_NOOP, ins, lambda _: store(regs(ins)), steps, _z0(idx0, *ks))) is None: return
  ctx.last_qread = (*ctx.last_qread, m)
  return ctx.ins(_at(acc.after(m)), VLD)
def _bin(ctx, u, alu, a, b):
  # the maximum and the minimum are the same if their operands are saturated first. The others are not, and a sum must not wrap around
  if (not _has_vec(ctx, a, b) or alu < VAND and ctx.dt not in _I_OP or alu not in (VMIN, VMAX) and not (ctx.fits(a) and ctx.fits(b))
      or alu in (VADD, VSUB) and not _in(u, u.dtype)): return
  if _ok(va:=_sel_vec(ctx, a)) and _ok(vb:=_sel_vec(ctx, b)): return ctx.alu(va, alu, vb)
def _emit_where(ctx, c, a, b):
  if not _has_vec(ctx, *c.src, a, b): return
  cdt = I8 if ctx.dt == U8 else ctx.dt
  if not all(ctx.fits(x, cdt) for x in c.src): return
  if None in (vs:=[_sel_vec(ctx, x, cdt if i < 2 else None) for i, x in enumerate((*c.src, a, b))]): return
  (v0, v1, v2, v3), al = vs, ctx.alu
  m = al(v0, VEQ if c.op is CMPEQ else VLT, v1, dt=cdt)
  return al(al(v2, VAND, m), VOR, al(v3, VAND, al(m, VNOT, dt=cdt)))
_BIN_OP = {ADD: VADD, MAX: VMAX, AND: VAND, Ops.OR: VOR, XOR: VXOR}
pm_emit = _pm(
  (UPat((CMPLT, CMPEQ), name="c").where(_A, _B), _emit_where),
  (UPat(REDUCE, _W_OP, name="r"), _emit_max_reduce),
  (UPat(ADD, _W_OP, [_A, _B * _C], name="u"), lambda ctx, u, a, b, c: _bin(ctx, u, VSUB, a, b) if _cval(c) == -1 else None),
  (UPat(XOR, _W_OP, name="u"), lambda ctx, u: _bin(ctx, u, VMIN, *ab) if (ab:=_min_args(u)) else None),
  (UPat(tuple(_BIN_OP), _W_OP, name="u"), lambda ctx, u: _bin(ctx, u, _BIN_OP[u.op], *u.src)),
  (UPat((SHR, ADD, MUL), _W_OP, name="u"),
   lambda ctx, u: _emit_qacc_op(ctx, u) if ctx.lane in u.ranges or any(map(_is_pie, _ts(u))) else None),
  (UPat(Ops.SHL, _W_OP, (_A, _B), name="u"), lambda ctx, u, a, b: reduce(lambda v, _: ctx.alu(v, VADD, v), range(c), v) if ctx.dt in _I_OP
   and (c:=_cval(b)) in range(9) and _has_vec(ctx, a) and ctx.fits(a) and _in(u, u.dtype) and _ok(v:=_sel_vec(ctx, a)) else None),
)

# ***** 5. LinearScanRegallocContext + Xtensa LX7 PIE ASM table *****

class VectorLinearContext(LinearContext):
  def __init__(self, ren, uops):
    super().__init__(ren, uops)
    self.first, self.slots = _next_slot(uops), []  # each slot is a buffer of its own
  def assign_spill_slot(self, r):
    self.slots.append(slot:=UOp._buffer(LANES, I8, self.first + len(self.slots), REG).index(_c(0)))
    return slot

def _sort_branches(uops):
  """The linearizer does not know that what is between IF_B and IF_E is not always done. What does not need the marker goes before the branch, and
  what the branch does not need goes behind it"""
  for end in [u for u in uops if _nat(u) is IF_E]:
    marks = [end]
    while _nat(marks[0]) is not IF_B: marks.insert(0, _s1(marks[0]))
    at, to = uops.index(marks[0]), uops.index(end)
    region, needs, inside, n = [u for u in uops[at:to] if u not in marks], [set(_ts(m)) for m in marks[1:]], {*marks}, 0
    while n != (n:=len(inside)):  # a loop is in the branch if its END is
      for u in region:
        if not inside.isdisjoint(u.src): inside.update((u, _s1(u)) if u.op is END else (u,))
    before, parts = [u for u in region if u not in inside and u in needs[-1]], [[u for u in region if u in inside and u in x] for x in needs]
    if len(parts) > 1: parts[1] = [u for u in parts[1] if u not in needs[0]]
    done = {*before, *(u for x in parts for u in x)}
    uops = [*uops[:at], *before, *(u for m, x in zip(marks, parts) for u in (m, *x)), end, *(u for u in region if u not in done), *uops[to+1:]]
  return uops

def _alloc_vreg(ctx, x):
  if not isinstance(c:=_nat(x), PIEOps): return
  def used(qs): return (QACC, *(vreg(next(ctx.vregs), I8, (q,)) for q in qs))
  # both ways through a branch have to end with the same registers: none is kept, the values are loaded from the stack again if they are needed
  r = ((vreg(next(ctx.vregs), x.dtype, Q),) if c in VECTORS else
       used(Q[5:]) if c is QSPLIT else used(Q) if c in (IF_ELSE, IF_E) else (QACC,) if c in SUMS else None)
  if r: return (nx:=_s1(x).ins(c, *x.src[2:], dtype=x.dtype, regs=r)), [nx]
pm_pre_regalloc = _pm((_CALL, _alloc_vreg))
pm_regalloc = _pm((UPat({CALL, RANGE, END}, name="x"), regalloc_rewrite))
def _asm(ins, inp="", out="", mem=0): return '__asm__ volatile("%s" : %s : %s%s);' % (ins, out, inp, ' : "memory"' * mem)
def _am(ins, inp="", out=""): return _asm(ins, inp, out, 1)
def _rep_asm(body, n): return ([], 0) if n <= 0 else (body, 0) if n == 1 else (["loopgtz %[cnt], 1f", *body, "1:"], n)
def _unld(ei, p, qd, qt, adv=0):
  return r"{0}\nee.ld.128.usar.ip {1}, {2}, {4}\nee.vld.128.ip {3}, %[e], 0\nee.src.q {1}, {1}, {3}".format(ei, qd, p, qt, adv)

_HELPERS = (
  ("__esp32s3_qpack(", r"""#ifndef __ESP32S3_QPACK_DEF
#define __ESP32S3_QPACK_DEF
/* the _n values _a[_i*_s] + _d as the lanes of QACC, of 20 or 40 bits */
static __attribute__((noinline)) void __esp32s3_qpack(unsigned *_o, const int *_a, int _d, int _n, int _s) {
  for (int _h = 0; _h < 2; _h++, _o += 4) { unsigned _p[8];  /* parts of 20 bits, a lane of 40 has two */
    for (int _i = 0; _i < 8; _a += _s) { long long _v = (long long)*_a + _d; _p[_i++] = _v & 0xfffff; if (_n == 8) _p[_i++] = _v >> 20 & 0xfffff; }
    _o[0] = _p[0] | _p[1] << 20; _o[1] = _p[1] >> 12 | _p[2] << 8 | _p[3] << 28; _o[2] = _p[3] >> 4 | _p[4] << 16;
    _o[3] = _p[4] >> 16 | _p[5] << 4 | _p[6] << 24; _o[8-3*_h] = _p[6] >> 8 | _p[7] << 12; }}
#endif"""),
  ("__esp32s3_qsplit(", r"""#ifndef __ESP32S3_QSPLIT_DEF
#define __ESP32S3_QSPLIT_DEF
static inline void __esp32s3_qsplit(void *_h, const void *_m) {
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
    _am("\\n".join(lines), '[cnt]"r"(%d)' % inp if type(inp) is int and inp else inp or "", '[w]"+r"(_w), [a]"+r"(_a)' + eo))
def _asm_op(c, u, a):
  us, dt, jn, (a0, a1, a2, a3) = u.src, u.dtype, "\\n".join, map(a.get, range(4))
  def ci(i): return _cval(us[i])
  def qs(*ix): return [_q(us[i]) for i in ix]
  def ifc(i, s): return 'if (%s) %s' % (a[i], s) if i in a else s
  if c in (IF_B, IF_ELSE, IF_E): return {IF_B: 'if (%s) {{' % a1, IF_ELSE: '}} else {{', IF_E: '}}'}[c]
  if c in (VZERO, QZERO): return _asm("ee.zero.%s" % ("q " + _q(u) if c is VZERO else "accx" if ci(2) else "qacc"))
  if c is QREAD: return _asm("ee.srcmb.%s.qacc %s, %%0, 0" % (_s(dt), _q(u)), '"r"(%s)' % a1)
  if c is AREAD: return '{{ int _v; %s *%s = _v; }}' % (_asm("rur.accx_0 %0", "", '"=r"(_v)'), a1)
  if c is QSPLIT: return 'if (%s < %d) __esp32s3_qsplit(%s, %s);' % (a3, ci(5), a1, a2)
  if c is QPACK: return ifc(5, "__esp32s3_qpack(%s, %s, %s, %d, %s);" % (a0, a1, a2, ci(4), a[4]))
  if c is QINIT: return _asm(r"ee.ld.qacc_l.l.128.ip %0, 16\nee.ld.qacc_h.l.128.ip %0, 16\nee.ld.qacc_l.h.32.ip %0, 4\nee.ld.qacc_h.h.32.ip %0, -36",
                             '"a"({0}), "m"(*(const unsigned(*)[10])({0}))'.format(a0))  # "r" can be the stack pointer
  u3 = len(us) > 3 and us[3].dtype != VOID
  if c is VALU: return _asm("%s %s, %s" % (_ALU[ci(2)].replace("%s", _s(dt)), _q(u), ", ".join(qs(1, 3) if u3 else qs(1))))
  if c in (VLD, VLDBC):
    v = c is VLD
    ld = _asm("ee.%s.ip %s, %%0, 0" % ("vld.128" if v else "vldbc.%d" % (8 * dt.itemsize), qd:=_q(u)),
              '"r"({0}), "m"(*(const char(*)[{1}])({0}))'.format(a0, 16 if v else 2))
    return ld if not a1 else 'if (%s) {{ %s }} else {{ %s }}' % (a1, ld, _asm("ee.zero.q " + qd))
  if c is VEXT:
    high = r"ee.zero.q {2}\nee.vcmp.lt.s8 {1}, {0}, {2}" if (signed:=ci(5)) else "ee.zero.q {1}"
    return ('{{ const %s char *_p = (const void*)(%s); if (!((unsigned)_p & 7)) {{ %s }} else {{ \
short _t[8] __attribute__((aligned(16))); for (int _i = 0; _i < 8; _i++) _t[_i] = _p[_i]; %s }} }}' % (
      "signed" if signed else "unsigned", a0, _am((r"ee.vld.l.64.ip {0}, %%0, 0\n%s\nee.vzip.8 {0}, {1}" % high).format(
        qd:=_q(u), *_sq(u, qd, 2, 5)), '"r"(_p)'), _am("ee.vld.128.ip %s, %%0, 0" % qd, '"r"(_t)')))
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
    def words(q0, q1, ix):  # the low halves of the words at 8 indices
      return jn([*("ee.ldxq.32 %s, %s, %%0, %d, %d" % ((q0, q1)[i >> 2], ix, i & 3, i) for i in range(8)), "ee.vunzip.16 %s, %s" % (q0, q1)])
    if dt == I16 and len(us) < 10:
      s = _sq(u, qd, 3, 6)
      return _am(jn(["ee.orq {0}, {1}, {1}".format(s[0], vx), words(qd, s[1], s[0])]), '"r"(%s)' % a0)
    if dt == I16:
      s = _sq(u, qd, 5, 9)
      return _am(r"ssr %[sh]\nee.vmul.s16 {5}, {1}, {3}\nee.vadds.s16 {6}, {3}, {3}\nee.vadds.s16 {5}, {5}, {4}\nssai 2\n\
ee.vmul.s16 {7}, {5}, {3}\nee.andq {5}, {5}, {6}\nee.vcmp.eq.s16 {5}, {5}, {6}\n{2}\n\
ee.xorq {6}, {6}, {0}\nee.andq {6}, {6}, {5}\nee.xorq {0}, {0}, {6}".format(
                   qd, vx, words(qd, s[1], s[2]), *qs(3, 4), *s), '"r"(%s), [sh]"r"(%d)' % (a0, ci(9)))
    s = _sq(u, qd, 3, 9)
    return _am(jn([r"ee.orq {0}, {2}, {2}\nee.zero.q {1}\nee.vzip.8 {0}, {1}".format(*s[:2], vx), words(qd, s[2], s[0]), words(s[3], s[4], s[1]),
                   "ee.vunzip.8 %s, %s" % (qd, s[3])]), '"r"(%s)' % a0)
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
    return 'if (%s) {{ %s%s }}' % (a3, 'void *_e; ' * k2, _am(
      r"{0}\nee.vld.128.ip {1}, %[w], 0\nee.vmulas.{3}.qacc {1}, {2}".format(
        ("ee.vldbc.%d.ip %s, %%[a], 0" % (8 * d.itemsize, qa), "ee.vld.128.ip %s, %%[a], 0" % qa,
         _unld("addi %[e], %[a], 15", "%[a]", qa, qw))[kind], qw, qa, _s(d)),
      '[w]"r"(%s), [a]"r"(%s)' % (a1, a2), '[e]"=&r"(_e)' * k2))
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
def _emit_pie(ctx, x):
  if not isinstance(code:=_nat(x), PIEOps): return
  if code is VSCRATCH: return vdef(x), []
  args = [(i, s) for i, s in enumerate(_rs(x)) if s.dtype != VOID and s.op not in {NOOP, END} and s not in Q and vdef(s) is None]
  stmt = UOp.native((_asm_op(code, x, {i: "{%d}" % k for k, (i, _) in enumerate(args)}),), dtype=VOID, fmt=True).call(*[s for _, s in args])
  return r if (r:=vdef(x)) in Q else stmt, [stmt]
pm_post_regalloc = _pm((_CALL, _emit_pie))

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
def _sum_loops(uops):
  """the loops over the steps of a sum in the lanes. They saturate at each step, so the proof that they do not is for one order"""
  def start(u):
    while _nat(u) not in (QZERO, QINIT): u = _s0(u) if u.op is END else _s1(u)
    return u
  return {r.arg for u in uops if _nat(u) in (QMAC, VSMULAS, QTAP, QSPLIT) for r in u.ranges if r not in start(u).ranges}
def _turns(uops, in_order):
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
    if (_rlen(u) <= 4096 and u not in sums and u.arg not in in_order and all(_s0(r).vmin == _s0(r).vmax for r in (u, *nest))
        and any(u in ls and ls.isdisjoint(nest[-1:]) for ls in uses.values())
        and sum(_nbytes(b) // _prod(r for r in nest if r in ls) for b, ls in uses.items() if ls & {u, *nest}) > DCACHE_BYTES):
      ret = [r for r in ret if r not in nest[:1]] + [u]
    nest.append(u)
  return ret
def lane_count(x:UOp) -> int:
  """with an int16 value anywhere, also as the output, all are int16"""
  return 8 if any(u.op is INDEX and u.dtype == I16 for u in _ts(x)) else LANES
def _dot_rows(r, outer):
  """For an exact sum of products: if the first factor has to be stored, the factors, their condition, and the loops over rows that are consecutive in
  both. A factor is stored in the order of the other one if there are no such rows, and if a loop reads it again"""
  if not _is_red(r) or r.dtype != I32 or (mul:=_strip(_s0(r))).op is not MUL or not _crngs(ks:=_rs(r)): return
  (c0, f0), (c1, f1) = un = [*map(_unwrap_a, raw:=[*map(_strip, mul.src)])]
  def rows(rs, *fs):
    return fs[0].dtype in _I_OP and not _prod(rs) % (LANES // fs[0].dtype.itemsize) and all(
      f.dtype == fs[0].dtype and _step(_idx(f), k) == _prod(rs[i+1:]) for i, k in enumerate(rs) for f in fs)
  cond = _and_all(dedup(c for c in (c0, c1) if _ok(c)))
  if None not in (f0, f1) and _ok(k:=_first(k for k in ks if rows([k], f0, f1) and (cond is None or k not in cond.ranges))):
    return False, f0, f1, cond, [k]
  for (c, w), a in zip(un[::-1], raw):
    if w is None or _ok(c) or not _in(a, w.dtype) or all(o in ks or o in a.ranges for o in outer): continue
    if rows(rs:=sorted(ks, key=lambda k: -(_step(_idx(w), k) or 0)), w): return True, a, w, None, rs
def _emit_accx_dot(ctx, end, o, x):
  outer = _rs(end) if end.op is END else ()
  if len(reds:=[*filter(_is_red, _ts(x))]) != 1 or (dot:=_dot_rows(r:=reds[0], outer)) is None: return
  store, a, w, cond, inner = dot
  m = VectorContext(end, w.dtype, ctx)
  if store and (a:=_mat_a(m, a, inner)) is None: return
  n_v, sub, acc, ln = _prod(inner) // m.lanes, m.rngs([k for k in _rs(r) if k not in inner]), m.alloc(1, I32), m.lanes
  def rows(base):
    fi = [(f, _sub_v(_idx(f), sub | _zeros(*inner))) for f in (a, w)]
    if n_v >= 2 and all(_div(i, ln) for _, i in fi): return _void(base, AMAC, *(_at(f, i) for f, i in fi), *m.scr(2, base), n_v)
    kv = m.rng(n_v)
    return _void(base, AMAC, *(m.ins(p, VLD) if _div(i, ln) else m.vldu(p) for f, i in fi for p in (_at(f, i + kv * ln),))).end(kv)
  zero = _void(_NOOP, QZERO, 1, *outer)
  total = rows(zero) if cond is None else m.branch(zero, cond.substitute(sub), rows, None, *sub.values())
  return o.store(x.substitute({r: _at(acc.after(_void(total.end(*sub.values()), AREAD, _at(acc))))})).end(*outer)
def _lower_vec_store(ctx, o, x, lane, vdt, rem):
  od, idx, ov, lanes = o.dtype, _sym(_idx(o)), _val(o), LANES // vdt.itemsize
  n_val = (_c(lanes) if ov is _TRUE else _sym((_s1(ov) - _z0(_s0(ov), lane)).minimum(lanes))
           if ov.op is CMPLT and _step(_s0(ov), lane) == 1 and lane not in _s1(ov).ranges else None)
  if od not in _V_OP or _step(idx, lane) != 1 or n_val is None: return
  idx0 = _sym(_z0(idx, lane))
  def tail(m, vx): return (n_val, *m.scr(2, vx)) if od.itemsize == 1 and vdt == I16 else [n_val] * (ov is not _TRUE or not _div(idx0, lanes))
  m, store = VectorContext(lane, vdt, ctx, ov, n_val), lambda _: _store_vec(m, _at(o, idx0), x, rem, tail)
  if _ok(st:=store(m) if n_val.vmin > 0 else m.branch(_NOOP, _c(0) < n_val, store, None, *rem)): return st.end(*rem)
def _reds(ts): return {r for u in ts if u.op is REDUCE for r in _rs(u)}
def _lower_qacc_scalar(ctx, o, xc, lane, vdt, rem):
  m, ts = VectorContext(lane, vdt, ctx, _val(o)), _ts(xc)
  ln, reds, repl = m.lanes, _reds(ts), dict[UOp, UOp]()
  ll = m.rng(ln)
  for raw in (False, True):
    for u in ts if raw else reversed(ts):
      if lane not in u.ranges or u.ranges.keys() & reds or any(u in _ts(r) for r in repl): continue
      if not raw and u.dtype in _W_OP and m.fits(u) and any(map(_is_red, _ts(u))) and _ok(vx:=_emit_qacc_op(m, _unwrap_clamp(u, vdt))):
        repl[u] = (t:=m.alloc(ln)).after(_void(_at(t), VST, vx)).index(ll).cast(u.dtype)
      elif raw and _is_red(u) and u.dtype == I32 and _ok(dn:=_emit_qacc_op(m, u, t:=m.alloc(ln, I32))):
        repl[u] = t.after(dn).index(ll)
  if repl: return o.substitute(sl:={lane: ll}).store(xc.substitute(repl | sl)).end(ll, *rem)
def _lower_store(ctx, end, o, x):
  vdt = I16 if (n:=lane_count(end)) == 8 else U8 if o.dtype == U8 else I8
  ups = [r for r in _rs(end) if _crng(r) and r.arg[0] == AxisType.UPCAST]
  if not ups: return _emit_accx_dot(ctx, end, o, x)
  if len(ups) != 1 or _rlen(lane:=ups[0]) != n: return  # a loop of BEAM: what is stored on the way would be the same memory for all of its steps
  if _ok(st:=_lower_vec_store(ctx, o, x, lane, vdt, rem:=_drop(_rs(end), lane))): return st
  if vdt in _I_OP: return _lower_qacc_scalar(ctx, o, _sym(graph_rewrite(x, pm_canon, name="esp32s3_canon")), lane, vdt, rem)
pm_store = _pm((UPat(END, None, (UPat(INDEX, _S_OP, name="o").store(UPat.var("x")),), allow_any_len=True, name="end"), _lower_store),
               (UPat(INDEX, _S_OP, name="o").store(UPat.var("x"), name="st"),
                lambda ctx, st, o, x: _emit_accx_dot(ctx, st, o, x) if not o.ranges else None))
pm_forget_fits = _pm((_CALL, lambda x: None if _fits(x) is None else _s1(x)))
def _estimates(uops):  # what is in the instructions can not be counted afterwards
  mem = [u for u in uops if _is_idx(u)]
  idxs = UOp.sink(*map(_s1, mem)).toposort()
  return Estimates(sum(_prod((_s0(u) if u.op is REDUCE else u).ranges) for u in uops if u.op in GroupOp.ALU | {REDUCE} and u not in idxs),
                   sum(_prod(u.ranges) * u.dtype.itemsize for u in mem), sum(map(_nbytes, dedup(map(_s0, mem)))))
def _lower_sink(sink):
  # there is one QACC and one ACCX: with more than one store their sums could be mixed
  uops = _ts(sink)
  if sink.arg.estimates is not None or sum(u.op is Ops.STORE for u in uops) != 1: return
  ret = graph_rewrite(sink, pm_store, (count(max((u.arg[1] for u in uops if u.op is RANGE), default=-1) + 1), count(_next_slot(uops))),
                      bottom_up=True, name="esp32s3_pie")
  if (ret:=graph_rewrite(ret, pm_forget_fits, name="esp32s3_fits")) is not sink: return ret.replace(arg=replace(sink.arg, estimates=_estimates(uops)))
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
  pre_expand_matcher = _pm((UPat(Ops.SINK, name="sink"), _lower_sink))
  extra_matcher = pm_narrow_uint + _pm((_CLAMP_PAT.cast(_V_OP, name="out"), _clamped_int))
  def render_buffer(self, x):
    return ("%s *%s = __builtin_alloca_with_align(%d, 128);" % (self._render_dtype(x.dtype), self[x], sz)
            if (sz:=_nbytes(x)) >= 1024 else super().render_buffer(x)[:-1] + " __attribute__((aligned(16)));")
  def _render(self, uops):
    self.turns, self.core = _turns(uops, self.in_order), "__gidx0" if any(u.op is Ops.SPECIAL for u in uops) else "0"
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
    k = k.copy()
    k.ast = graph_rewrite(k.ast, pm_narrow_gate, name="narrow gates")
    if (tk:=_first(x for lane in lane_axes(k) if _ok(x:=split_lane(k, lane)))) is not None: return self._share(_tile_dcache(_order(tk)))
    k.ast = graph_rewrite(k.ast, pm_forget_fits, name="no lanes")
    return self._share(hand_coded_optimizations(k if k.reduceops else _order(k)))
  def _share(self, k):
    """The cores share the outermost loop, if all stores are in it. It takes 20 us to start the second core, and of 3 steps one core would do 2"""
    i = _first(i for i in k.upcastable_dims() if k.full_shape[i] not in (1, 3) and all(k.rngs[i] in _rs(s) for s in k.ast.src))
    if (nc:=self.global_max[0]) > 1 and _ok(i) and prod(s for s in k.full_shape if isinstance(s, int)) >= 8192:
      _opt(k, "SPLIT", i, (nc, AxisType.GLOBAL, True))
    return k
  def prepare_model(self, linear, inputs):
    from tinygrad.renderer.esp32s3_model import prepare_model
    return prepare_model(self, linear, inputs)
  def is_two_address(self, x): return False
  def spill(self, s, x): return _void(s, VST, x)
  def fill(self, s, x, reg): return s.ins(VLD, dtype=x.dtype, regs=(reg,))
  def render(self, uops):
    self.in_order = _sum_loops(uops)
    if any(map(_is_pie, uops)):
      lc = VectorLinearContext(self, uops)
      uops = line_rewrite(_sort_branches(uops), pm_pre_regalloc, lc)
      uops = line_rewrite(uops, pm_regalloc, LinearScanRegallocContext(lc, [u for u in uops if u.op is not BUFFER], self))  # type: ignore[arg-type]
      uops = line_rewrite([*dedup(u for x in lc.slots for u in _ts(x)), *uops], pm_post_regalloc)
    return super().render(uops)
def fits_lanes(acc:UOp, cuts:tuple[int, ...]=()) -> UOp: return UOp.native(("fits", cuts), dtype=acc.dtype).call(acc)
pm_narrow_gate = _pm(
  (UPat.var("g").where(UPat.var("x", _I_OP).cast(I32), UPat.cvar("pad", I32)), lambda g, x, pad:
   g.where(x, x.const_like(pad.val)).cast(I32) if x.dtype.min <= pad.val <= x.dtype.max else None),
  # a condition around a product belongs to the factor with its axes. The other one is the weights
  (UPat.var("g").where(UPat(MUL, SINTS, (_A, _B)), UPat.cvar("c")), lambda g, a, b, c: _first(
    g.where(x, x.const_like(0)) * y for x, y in ((a, b), (b, a)) if c.val == 0 and g.ranges.keys() <= x.ranges.keys())),
)
def _out_idx(k): return _idx(_s0(st)) if len(k.ast.src) == 1 and (e:=_s0(k.ast)).op is END and (st:=_s0(e)).op is STORE else None
def _order(k):
  """the output is written consecutively: the loop with the largest step is outermost. But a factor that is stored first is not stored again"""
  if _ok(oi:=_out_idx(k)):
    first = _first(d[1].ranges for u in _ts(k.ast) if _ok(d:=_dot_rows(u, k.rngs)) and d[0] and all(r.arg[0] is not AxisType.UPCAST for r in k.rngs))
    for i, x in enumerate(loops:=k.upcastable_dims()):
      if (y:=max(loops[i:], key=lambda j: (k.rngs[j] in (first or ()), abs(_step(oi, k.rngs[j]) or 0)))) != x: _opt(k, "SWAP", x, y)
  return k
def lane_axes(k) -> list[UOp|None]:
  """The axes that can have the vectors, the best one first: that of the output, or those of a sum. An exact sum of products has none"""
  n, oi = lane_count(k.ast), _out_idx(k)
  def axes(rs): return [r for r in sorted(rs, key=lambda r: r.arg) if _crng(r) and r.arg[0] is AxisType.WEAK]
  return dedup([*([r for r in axes(_rs(_s0(k.ast))) if _step(oi, r) == 1 and _rlen(r) > n // 4] if _ok(oi) else ()), *(
    r for u in _ts(k.ast) if u.op is REDUCE and u.dtype in (I32, I64) for r in reversed(axes(u.ranges)) if not _rlen(r) % n), None])
def split_lane(k, lane:UOp|None):
  """k with the steps for a vector as an axis of their own, None if there is no vector code for it"""
  tk, m = k.copy(), lane_count(k.ast)
  if lane is not None:
    i = k.rngs.index(lane)
    if _rlen(lane) % m: _opt(tk, "PADTO", i, m)
    _opt(tk, "SPLIT", i, (m, AxisType.UPCAST))
  tk.ast = _sym(tk.ast)
  return tk if _ok(low:=_lower_sink(tk.ast)) and any(map(_is_pie, _ts(low))) else None
def called_helpers(uops) -> set[str]:
  return {_nat(u).name if _is_pie(u) else "clamp" for u in uops if u.op is CALL and _ok(_nat(u))}

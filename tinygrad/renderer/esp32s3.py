# True ESP32-S3 PIE SIMD compiler backend for tinygrad.
from dataclasses import replace
import itertools, re
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import Target, dedup
from tinygrad.renderer import Renderer
from tinygrad.renderer.cstyle import ClangRenderer, TCCRenderer, pm_narrow_uint
from tinygrad.renderer.x86 import ISARenderer, LinearContext, vdef, vreg, regs
from tinygrad.uop import FastEnum, Ops
from tinygrad.uop.ops import AxisType
from tinygrad.uop.ops import PatternMatcher, UOp, UPat, graph_rewrite

I8, U8, I16, U16, I32, F32, VOID = dtypes.int8, dtypes.uint8, dtypes.int16, dtypes.uint16, dtypes.int32, dtypes.float32, dtypes.void
SMALL_INTS = {I8, U8, I16, U16}
SIMD_INTS = {I8, U8, I16, U16, I32}
LANES_BYTES = 16
NOTHING = UOp(Ops.NOOP)

Q = tuple(UOp.placeholder((1,), dtypes.uint64, i, AddrSpace.REG) for i in range(8))

class PIEOps(FastEnum):
  VLD, VLD_U, VLD_G, VLD_GU, VLD_P, VLD_PU, VLDBC, VST, VST_U, VST_P, VST_PU, \
  VZERO, VMOV, VADDS, VSUBS, VMUL, VMIN, VMAX, VCMP_LT, VCMP_EQ, ANDQ, ORQ, XORQ, VSL32, VSR32, \
  AZERO, AMAC, AMAC_LD, AREAD, \
  QZERO, QMAC, QMAC_LD, QSMAC, QSMAC_LD, QREAD, QREAD_I32, \
  VALU_LD = range(37)

Q_DEF_OPS = {
  PIEOps.VLD, PIEOps.VLD_U, PIEOps.VLD_G, PIEOps.VLD_GU, PIEOps.VLD_P, PIEOps.VLD_PU, PIEOps.VLDBC, PIEOps.VZERO, PIEOps.VMOV,
  PIEOps.VADDS, PIEOps.VSUBS, PIEOps.VMUL, PIEOps.VMIN, PIEOps.VMAX,
  PIEOps.VCMP_LT, PIEOps.VCMP_EQ, PIEOps.ANDQ, PIEOps.ORQ, PIEOps.XORQ,
  PIEOps.VSL32, PIEOps.VSR32, PIEOps.QREAD,
}

FUSABLE_ALU_OPS = {
  PIEOps.VADDS: "vadds", PIEOps.VSUBS: "vsubs", PIEOps.VMUL: "vmul",
  PIEOps.VMIN: "vmin", PIEOps.VMAX: "vmax",
}

def _native(u:UOp):
  return u.body.arg.code if u.op is Ops.CALL and u.body.op is Ops.NATIVE else None
def _is_pie(u:UOp) -> bool:
  return isinstance(_native(u), PIEOps)
def _const_val(u:UOp):
  while u.op is Ops.CAST and u.src[0].op is Ops.CONST: u = u.src[0]
  return u.arg if u.op is Ops.CONST else None
def _pie_suffix(dt:DType) -> str:
  return {I8: "s8", U8: "u8", I16: "s16", U16: "u16", I32: "s32"}[dt]
def _ptr_of(buf:UOp, off:UOp) -> UOp:
  return buf.index(off)
def _is_aligned16(buf:UOp, off:UOp, itemsize:int) -> bool:
  need = 16 // itemsize
  need_shift = {1: 4, 2: 3, 4: 2}.get(itemsize, 4)
  off_s = off.get_idx().simplify()
  def _div_n(u:UOp) -> bool:
    if u.divides(need) is not None: return True
    if u.op is Ops.SHL and _const_val(u.src[1]) is not None and _const_val(u.src[1]) >= need_shift: return True
    if u.op is Ops.MUL:
      c0, c1 = _const_val(u.src[0]), _const_val(u.src[1])
      if (c0 is not None and c0 % need == 0) or (c1 is not None and c1 % need == 0): return True
      return _div_n(u.src[0]) or _div_n(u.src[1])
    if u.op is Ops.ADD: return _div_n(u.src[0]) and _div_n(u.src[1])
    if u.op is Ops.CAST: return _div_n(u.src[0])
    return False
  return _div_n(off_s)

def _pie_ins(op:PIEOps, *operands:UOp, dtype:DType=VOID, after:tuple[UOp, ...]=()) -> UOp:
  first = operands[0] if operands else NOTHING
  rest = (*operands[1:], NOTHING, *after) if operands else (*after,)
  return first.ins(op, *rest, dtype=dtype)

def _pie_operands(x:UOp) -> list[UOp]:
  res = []
  for u in x.src[1:]:
    if u.without_after is NOTHING: break
    res.append(u)
  return res

def _split_const_offset(u:UOp) -> tuple[UOp|None, int]:
  c = _const_val(u)
  if c is not None: return None, int(c)
  if u.op is Ops.ADD:
    c0, c1 = _const_val(u.src[0]), _const_val(u.src[1])
    if c1 is not None:
      b, off = _split_const_offset(u.src[0])
      return b, off + int(c1)
    if c0 is not None:
      b, off = _split_const_offset(u.src[1])
      return b, off + int(c0)
  return u, 0

def _offset_diff(idx_a:UOp, extra_a:int, idx_b:UOp, extra_b:int) -> int|None:
  ba, ca = _split_const_offset(idx_a)
  bb, cb = _split_const_offset(idx_b)
  if ba is bb: return (ca + extra_a) - (cb + extra_b)
  d = _const_val((idx_a - idx_b).simplify())
  return (int(d) + extra_a - extra_b) if isinstance(d, int) else None

def _idx_matches_under_cond(idx_i:UOp, extra_i:int, idx0:UOp, extra0:int, lane:int, cond:UOp) -> bool:
  if _offset_diff(idx_i, extra_i, idx0, extra0) == lane: return True
  if cond.op is Ops.CMPLT and _const_val(cond.src[1]) == 1 and cond.src[0].op is Ops.RANGE:
    r = cond.src[0]
    idx0_sub = idx0.substitute({r: UOp.const(0, r.dtype)}).simplify()
    if _offset_diff(idx_i, extra_i, idx0_sub, extra0) == lane: return True
  return False

# ***** 1. General SLP Vectorizer *****

class VecContext:
  def __init__(self, slots:itertools.count, allow_qacc:bool=False):
    self.slots = slots
    self.allow_qacc = allow_qacc
    self.last_qread: dict[frozenset, UOp] = {}
    self.cache: dict[tuple[UOp, ...], UOp|None] = {}
    self.const_bufs: dict[tuple[DType, tuple[int, ...]], UOp] = {}

  def _load_const_vec(self, dt:DType, vals:tuple[int, ...]) -> UOp:
    if all(v == 0 for v in vals):
      return _pie_ins(PIEOps.VZERO, dtype=dt)
    key = (dt, vals)
    if key in self.const_bufs: return self.const_bufs[key]
    if len(set(vals)) == 1 and dt in SMALL_INTS:
      c = UOp.const(vals[0], dt)
      v = _pie_ins(PIEOps.VLDBC, c, dtype=dt)
      self.const_bufs[key] = v
      return v
    c_type = {I8: "signed char", U8: "unsigned char", I16: "short", U16: "unsigned short", I32: "int"}[dt]
    arr_lit = ",".join(str(v) for v in vals)
    ptr = UOp.native((f"({{ static const {c_type} _c[{len(vals)}] __attribute__((aligned(16))) = {{{arr_lit}}}; (const void*)_c; }})",),
                     dtype=I32, fmt=True).call()
    v = _pie_ins(PIEOps.VLD, ptr, dtype=dt)
    self.const_bufs[key] = v
    return v

  def vec(self, lanes:tuple[UOp, ...]) -> UOp|None:
    if lanes in self.cache: return self.cache[lanes]
    res = self._vec_impl(lanes)
    self.cache[lanes] = res
    return res

  def _vec_impl(self, lanes:tuple[UOp, ...]) -> UOp|None:
    n = len(lanes)
    if n == 0: return None
    dt = lanes[0].dtype
    if dt not in SIMD_INTS or n * dt.itemsize != LANES_BYTES: return None
    if any(u.dtype != dt for u in lanes): return None

    cvals = [_const_val(u) for u in lanes]
    if all(c is not None for c in cvals):
      return self._load_const_vec(dt, tuple(int(c) for c in cvals))

    def _is_zero_alt(u:UOp) -> bool:
      if _const_val(u) == 0: return True
      return u.op is Ops.STACK and all(_const_val(s) == 0 for s in u.src)
    def _combine_valid(v1:UOp, v2:UOp|None) -> UOp:
      if v2 is None or (v2.op is Ops.CONST and v2.arg is True): return v1
      if v1.op is Ops.CONST and v1.arg is True: return v2
      return v1 if v1 is v2 else (v1 & v2)
    def _extract_load_lane(u:UOp):
      if u.op is Ops.LOAD and u.src[0].op is Ops.INDEX:
        if len(u.src) > 1 and not _is_zero_alt(u.src[1]): return None
        buf, off = u.src[0].src[0], u.src[0].src[1]
        valid = _combine_valid(off.get_valid(), u.src[2] if len(u.src) > 2 else None)
        return buf, off.get_idx(), 0, valid
      if u.op is Ops.INDEX and u.src[0].op is Ops.LOAD and _const_val(u.src[1]) is not None:
        ld, k = u.src[0], int(_const_val(u.src[1]))
        if ld.src[0].op is not Ops.SHRINK: return None
        if len(ld.src) > 1 and not _is_zero_alt(ld.src[1]): return None
        sh = ld.src[0]
        buf, off = (sh.src[0].src[0], sh.src[0].src[1]) if sh.src[0].op is Ops.INDEX else (sh.src[0], sh.src[1])
        valid = _combine_valid(off.get_valid(), ld.src[2] if len(ld.src) > 2 else None)
        return buf, off.get_idx(), k, valid
      return None

    # Unified contiguous vector load (handles coalesced SHRINK, scalar INDEX, and mixed PADTO tail loads)
    ld_lanes = [_extract_load_lane(u) for u in lanes]
    if all(x is not None for x in ld_lanes):
      buf0, idx0, extra0, valid0 = ld_lanes[0]
      if all(b is buf0 for b, _, _, _ in ld_lanes):
        base_idx0 = idx0 if extra0 == 0 else (idx0 + UOp.const(extra0, idx0.dtype)).simplify()
        if all(v is valid0 and _offset_diff(idx, ext, idx0, extra0) == i for i, (_, idx, ext, v) in enumerate(ld_lanes)):
          ptr = _ptr_of(buf0, base_idx0)
          aligned = _is_aligned16(buf0, base_idx0, dt.itemsize)
          if valid0.op is Ops.CONST and valid0.arg is True:
            return _pie_ins(PIEOps.VLD if aligned else PIEOps.VLD_U, ptr, dtype=dt)
          return _pie_ins(PIEOps.VLD_G if aligned else PIEOps.VLD_GU, valid0, ptr, dtype=dt)
        # Predicated tail load from PADTO: lanes 0..rem-1 valid=True, lanes rem..n-1 valid=cond
        if valid0.op is Ops.CONST and valid0.arg is True:
          rem = 0
          while rem < n and ld_lanes[rem][3].op is Ops.CONST and ld_lanes[rem][3].arg is True: rem += 1
          if 0 < rem < n:
            cond = ld_lanes[rem][3]
            if all(_offset_diff(ld_lanes[i][1], ld_lanes[i][2], idx0, extra0) == i for i in range(rem)) and \
               all(ld_lanes[i][3] is cond and _idx_matches_under_cond(ld_lanes[i][1], ld_lanes[i][2], idx0, extra0, i, cond) for i in range(rem, n)):
              ptr = _ptr_of(buf0, base_idx0)
              aligned = _is_aligned16(buf0, base_idx0, dt.itemsize)
              return _pie_ins(PIEOps.VLD_P if aligned else PIEOps.VLD_PU, cond, ptr, UOp.const(rem * dt.itemsize, I32), dtype=dt)

    # Splat / Broadcast
    if all(u is lanes[0] for u in lanes):
      u = lanes[0]
      if dt in SMALL_INTS:
        if u.op is Ops.LOAD and u.src[0].op is Ops.INDEX:
          v = u.src[0].src[1].get_valid()
          if v.op is Ops.CONST and v.arg is True:
            return _pie_ins(PIEOps.VLDBC, u.src[0], dtype=dt)
        return _pie_ins(PIEOps.VLDBC, u, dtype=dt)
      return None

    # Saturating add/sub and fixed-point mul/shift patterns: clip(..., dt.min, dt.max).cast(dt)
    if dt in {I8, I16} and all(u.op is Ops.CAST and u.dtype == dt for u in lanes):
      sat = self._match_saturating_addsub(lanes, dt)
      if sat is not None: return sat
      if self.allow_qacc:
        qms = self._match_qmac_shift(lanes, dt)
        if qms is not None: return qms

    op0 = lanes[0].op
    if not all(u.op is op0 for u in lanes): return None

    if op0 is Ops.MAX and dt in {I8, I16, I32}:
      va = self.vec(tuple(u.src[0] for u in lanes))
      vb = self.vec(tuple(u.src[1] for u in lanes))
      if va is not None and vb is not None: return _pie_ins(PIEOps.VMAX, va, vb, dtype=dt)

    if op0 is Ops.MUL and dt in SMALL_INTS:
      va = self.vec(tuple(u.src[0] for u in lanes))
      vb = self.vec(tuple(u.src[1] for u in lanes))
      if va is not None and vb is not None: return _pie_ins(PIEOps.VMUL, va, vb, dtype=dt)

    if op0 is Ops.ADD and dt in {I8, I16, I32}:
      if all(u.src[0].vmin + u.src[1].vmin >= dt.min and u.src[0].vmax + u.src[1].vmax <= dt.max for u in lanes):
        va = self.vec(tuple(u.src[0] for u in lanes))
        vb = self.vec(tuple(u.src[1] for u in lanes))
        if va is not None and vb is not None: return _pie_ins(PIEOps.VADDS, va, vb, dtype=dt)

    if op0 is Ops.SUB and dt in {I8, I16, I32}:
      if all(u.src[0].vmin - u.src[1].vmax >= dt.min and u.src[0].vmax - u.src[1].vmin <= dt.max for u in lanes):
        va = self.vec(tuple(u.src[0] for u in lanes))
        vb = self.vec(tuple(u.src[1] for u in lanes))
        if va is not None and vb is not None: return _pie_ins(PIEOps.VSUBS, va, vb, dtype=dt)

    if op0 is Ops.XOR and dt in {I8, I16, I32}:
      def _bitnot(u:UOp) -> UOp|None:
        if u.op is Ops.XOR and _const_val(u.src[1]) == -1: return u.src[0]
        if u.op is Ops.XOR and _const_val(u.src[0]) == -1: return u.src[1]
        return None
      def _max_args(u:UOp) -> tuple[UOp, UOp]|None:
        if u.op is Ops.MAX: return u.src[0], u.src[1]
        if u.op is Ops.WHERE and u.src[0].op is Ops.CMPLT:
          c, t, f = u.src
          if (c.src[0] is f and c.src[1] is t) or (c.src[1] is t and c.src[0] is f): return t, f
        return None
      inners = [_bitnot(u) for u in lanes]
      margs = [_max_args(x) if x is not None else None for x in inners]
      if all(m is not None for m in margs):
        a_nots = [_bitnot(m[0]) for m in margs if m is not None]
        b_nots = [_bitnot(m[1]) for m in margs if m is not None]
        if all(x is not None for x in a_nots) and all(x is not None for x in b_nots):
          va, vb = self.vec(tuple(x for x in a_nots if x is not None)), self.vec(tuple(x for x in b_nots if x is not None))
          if va is not None and vb is not None: return _pie_ins(PIEOps.VMIN, va, vb, dtype=dt)

    if op0 in {Ops.AND, Ops.OR, Ops.XOR}:
      va = self.vec(tuple(u.src[0] for u in lanes))
      vb = self.vec(tuple(u.src[1] for u in lanes))
      if va is not None and vb is not None:
        pie_op = {Ops.AND: PIEOps.ANDQ, Ops.OR: PIEOps.ORQ, Ops.XOR: PIEOps.XORQ}[op0]
        return _pie_ins(pie_op, va, vb, dtype=dt)

    if op0 is Ops.WHERE and dt in {I8, I16, I32}:
      conds = tuple(u.src[0] for u in lanes)
      ts = tuple(u.src[1] for u in lanes)
      fs = tuple(u.src[2] for u in lanes)
      if all(c.op is Ops.CMPLT for c in conds):
        if all(c.src[0] is t and c.src[1] is f for c, t, f in zip(conds, ts, fs)):
          va, vb = self.vec(ts), self.vec(fs)
          if va is not None and vb is not None: return _pie_ins(PIEOps.VMIN, va, vb, dtype=dt)
        if all(c.src[0] is f and c.src[1] is t for c, t, f in zip(conds, ts, fs)):
          va, vb = self.vec(ts), self.vec(fs)
          if va is not None and vb is not None: return _pie_ins(PIEOps.VMAX, va, vb, dtype=dt)
        if all(c.src[1] is t and c.src[0] is f for c, t, f in zip(conds, ts, fs)):
          va, vb = self.vec(ts), self.vec(fs)
          if va is not None and vb is not None: return _pie_ins(PIEOps.VMAX, va, vb, dtype=dt)
        if all(c.src[1] is f and c.src[0] is t for c, t, f in zip(conds, ts, fs)):
          va, vb = self.vec(ts), self.vec(fs)
          if va is not None and vb is not None: return _pie_ins(PIEOps.VMIN, va, vb, dtype=dt)
      vmask = self._vec_mask(conds, dt)
      if vmask is not None:
        vt, vf = self.vec(ts), self.vec(fs)
        if vt is not None and vf is not None:
          diff = _pie_ins(PIEOps.XORQ, vt, vf, dtype=dt)
          sel = _pie_ins(PIEOps.ANDQ, diff, vmask, dtype=dt)
          return _pie_ins(PIEOps.XORQ, sel, vf, dtype=dt)

    if op0 in {Ops.SHL, Ops.SHR} and dt == I32:
      shifts = [_const_val(u.src[1]) for u in lanes]
      if all(s is not None and s == shifts[0] and 0 <= s < 32 for s in shifts):
        va = self.vec(tuple(u.src[0] for u in lanes))
        if va is not None:
          return _pie_ins(PIEOps.VSL32 if op0 is Ops.SHL else PIEOps.VSR32, va, UOp.const(int(shifts[0]), I32), dtype=dt)

    return None

  def _vec_mask(self, conds:tuple[UOp, ...], target_dt:DType) -> UOp|None:
    if target_dt in SMALL_INTS and all(c is conds[0] for c in conds):
      ones = target_dt.max if target_dt in {U8, U16} else -1
      return _pie_ins(PIEOps.VLDBC, conds[0].where(UOp.const(ones, target_dt), UOp.const(0, target_dt)), dtype=target_dt)
    op0 = conds[0].op
    if not all(c.op is op0 for c in conds): return None
    if op0 in {Ops.CMPLT, Ops.CMPEQ}:
      if all(c.src[0].dtype == target_dt and c.src[1].dtype == target_dt for c in conds):
        va = self.vec(tuple(c.src[0] for c in conds))
        vb = self.vec(tuple(c.src[1] for c in conds))
        if va is not None and vb is not None:
          return _pie_ins(PIEOps.VCMP_LT if op0 is Ops.CMPLT else PIEOps.VCMP_EQ, va, vb, dtype=target_dt)
    return None

  def _match_saturating_addsub(self, lanes:tuple[UOp, ...], dt:DType) -> UOp|None:
    lo, hi = dt.min, dt.max
    a_lanes, b_lanes, is_sub = [], [], None
    for u in lanes:
      x = u.src[0]
      inner = _unwrap_clamp(x, lo, hi)
      if inner is None or inner.op not in {Ops.ADD, Ops.SUB}: return None
      if is_sub is None: is_sub = (inner.op is Ops.SUB)
      elif is_sub != (inner.op is Ops.SUB): return None
      a, b = inner.src
      if not (a.op is Ops.CAST and a.src[0].dtype == dt and b.op is Ops.CAST and b.src[0].dtype == dt):
        return None
      a_lanes.append(a.src[0])
      b_lanes.append(b.src[0])
    va, vb = self.vec(tuple(a_lanes)), self.vec(tuple(b_lanes))
    if va is None or vb is None: return None
    return _pie_ins(PIEOps.VSUBS if is_sub else PIEOps.VADDS, va, vb, dtype=dt)

  def _match_qmac_shift(self, lanes:tuple[UOp, ...], dt:DType) -> UOp|None:
    lo, hi, max_sh = dt.min, dt.max, (15 if dt == I8 else 31)
    a_lanes, b_lanes, sh0, bias0 = [], [], None, None
    for u in lanes:
      x = u.src[0]
      inner = _unwrap_clamp(x, lo, hi)
      if inner is None:
        if x.vmin >= lo and x.vmax <= hi: inner = x
        else: return None
      if inner.op is Ops.SHR and _const_val(inner.src[1]) is not None:
        sh, body = int(_const_val(inner.src[1])), inner.src[0]
      else:
        sh, body = 0, inner
      if not (0 <= sh <= max_sh): return None
      if sh0 is None: sh0 = sh
      elif sh != sh0: return None
      if body.op is Ops.ADD and _const_val(body.src[1]) is not None: bias, prod = int(_const_val(body.src[1])), body.src[0]
      elif body.op is Ops.ADD and _const_val(body.src[0]) is not None: bias, prod = int(_const_val(body.src[0])), body.src[1]
      else: bias, prod = 0, body
      if bias0 is None: bias0 = bias
      elif bias != bias0: return None
      if prod.op is Ops.MUL:
        p0, p1 = prod.src
        c0, c1 = _const_val(p0), _const_val(p1)
        if p0.op is Ops.CAST and p0.src[0].dtype == dt and p1.op is Ops.CAST and p1.src[0].dtype == dt:
          a, b = p0.src[0], p1.src[0]
        elif p0.op is Ops.CAST and p0.src[0].dtype == dt and c1 is not None and lo <= int(c1) <= hi:
          a, b = p0.src[0], UOp.const(int(c1), dt)
        elif p1.op is Ops.CAST and p1.src[0].dtype == dt and c0 is not None and lo <= int(c0) <= hi:
          a, b = p1.src[0], UOp.const(int(c0), dt)
        else: return None
      elif prod.op is Ops.SHL and prod.src[0].op is Ops.CAST and prod.src[0].src[0].dtype == dt and _const_val(prod.src[1]) is not None:
        k = int(_const_val(prod.src[1]))
        if not (0 <= k < (7 if dt == I8 else 15)): return None
        a, b = prod.src[0].src[0], UOp.const(1 << k, dt)
      elif prod.op is Ops.CAST and prod.src[0].dtype == dt and (sh > 0 or bias != 0):
        a, b = prod.src[0], UOp.const(1, dt)
      else: return None
      a_lanes.append(a)
      b_lanes.append(b)
    bias_pair = None
    if bias0:
      if lo <= bias0 <= hi: bias_pair = (1, bias0)
      else:
        for c1 in (2, 4, 8, 16, 32, 64, 128 if dt == I16 else -128):
          if lo <= c1 <= hi and bias0 % c1 == 0 and lo <= bias0 // c1 <= hi:
            bias_pair = (c1, bias0 // c1)
            break
      if bias_pair is None: return None
    va, vb = self.vec(tuple(a_lanes)), self.vec(tuple(b_lanes))
    if va is None or vb is None: return None
    rkey = frozenset(lanes[0].ranges.keys())
    prev = self.last_qread.get(rkey)
    after = tuple(lanes[0].ranges.keys()) + ((prev,) if prev is not None else ())
    qzero = _pie_ins(PIEOps.QZERO, dtype=VOID, after=after)
    chain = _pie_ins(PIEOps.QMAC, va, vb, dtype=VOID, after=(qzero,))
    if bias_pair is not None:
      vc1 = self._load_const_vec(dt, (bias_pair[0],) * len(lanes))
      vc2 = self._load_const_vec(dt, (bias_pair[1],) * len(lanes))
      chain = _pie_ins(PIEOps.QMAC, vc1, vc2, dtype=VOID, after=(chain,))
    qrd = _pie_ins(PIEOps.QREAD, UOp.const(sh0, I32), dtype=dt, after=(chain,))
    self.last_qread[rkey] = qrd
    return qrd

def _unwrap_clamp(u:UOp, lo:int, hi:int) -> UOp|None:
  got_lo, got_hi = False, False
  cur = u
  for _ in range(2):
    if cur.op is Ops.MAX:
      a, b = cur.src
      if _const_val(a) == lo: got_lo, cur = True, b; continue
      if _const_val(b) == lo: got_lo, cur = True, a; continue
    if cur.op is Ops.WHERE and cur.src[0].op is Ops.CMPLT:
      c, t, f = cur.src
      if c.src[0] is t and _const_val(c.src[1]) == hi and _const_val(f) == hi:
        got_hi, cur = True, t; continue
      if c.src[1] is f and _const_val(c.src[0]) == hi and _const_val(t) == hi:
        got_hi, cur = True, f; continue
      if c.src[0] is f and _const_val(c.src[1]) == lo and _const_val(t) == lo:
        got_lo, cur = True, f; continue
    break
  if not got_lo and cur.vmin >= lo: got_lo = True
  if not got_hi and cur.vmax <= hi: got_hi = True
  return cur if (got_lo and got_hi) else None

# ***** 2. General Dot-Product (ACCX) & Vector Accumulator (QACC) Lowering *****

def _flatten_add(u:UOp) -> list[UOp]:
  out, stack = [], [u]
  while stack:
    cur = stack.pop()
    if cur.op is Ops.ADD:
      stack.append(cur.src[1])
      stack.append(cur.src[0])
    else:
      out.append(cur)
  return out

def _extract_widening_mul(u:UOp) -> tuple[UOp, UOp, DType]|None:
  if u.dtype != I32: return None
  if u.op is Ops.CAST and u.src[0].op is Ops.MUL and u.src[0].dtype in SMALL_INTS:
    a, b = u.src[0].src
    if a.dtype == b.dtype and a.dtype in SMALL_INTS: return a, b, a.dtype
  if u.op is not Ops.MUL: return None
  a, b = u.src
  if a.op is Ops.CAST and b.op is Ops.CAST:
    da, db = a.src[0].dtype, b.src[0].dtype
    if da == db and da in SMALL_INTS:
      return a.src[0], b.src[0], da
  return None

def _unwrap_buf(u:UOp) -> UOp:
  while u.op in {Ops.INDEX, Ops.AFTER, Ops.SHRINK}: u = u.src[0]
  return u

def _is_load_of_buf(u:UOp, buf:UOp) -> bool:
  return u.op is Ops.LOAD and _unwrap_buf(u.src[0]) is buf

def _store_target_buf(st:UOp) -> UOp|None:
  if st.op is not Ops.STORE: return None
  b = _unwrap_buf(st.src[0])
  return b if b.op is Ops.BUFFER else None

def _lower_accx_and_qacc(sink:UOp, vctx:VecContext, slots:itertools.count) -> UOp:
  toposort = list(sink.toposort())
  all_reg_bufs = [u for u in toposort if u.op is Ops.BUFFER and u.addrspace is AddrSpace.REG and u.dtype == I32]
  reg_bufs = [u for u in all_reg_bufs if u.max_numel() == 1]
  vec_reg_bufs = [u for u in all_reg_bufs if u.max_numel() in {8, 16}]
  if not reg_bufs and not vec_reg_bufs: return _lower_unrolled_qacc(sink, vctx, slots)

  stores_by_buf: dict[UOp, list[UOp]] = {b: [] for b in reg_bufs}
  for u in toposort:
    if u.op is Ops.STORE:
      b = _store_target_buf(u)
      if b in stores_by_buf: stores_by_buf[b].append(u)

  # --- Pass A: ACCX lowering ---
  accx_candidates = []
  for b in reg_bufs:
    sts = stores_by_buf[b]
    if len(sts) != 2: continue
    init_st, upd_st = None, None
    for st in sts:
      if any(_is_load_of_buf(x, b) for x in st.src[1].toposort()): upd_st = st
      else: init_st = st
    if init_st is None or upd_st is None: continue

    terms = _flatten_add(upd_st.src[1])
    acc_loads = [t for t in terms if _is_load_of_buf(t, b)]
    other_terms = [t for t in terms if not _is_load_of_buf(t, b)]
    if len(acc_loads) != 1 or not other_terms: continue

    muls = [_extract_widening_mul(t) for t in other_terms]
    if any(m is None for m in muls): continue
    dt = muls[0][2]
    if any(m[2] != dt for m in muls): continue
    vec_len = LANES_BYTES // dt.itemsize
    if len(muls) % vec_len != 0: continue

    # Group muls by parent vector (handles interleaved multi-axis unrolling such as 3x3 Conv2D kw*Cin)
    def _vec_parent(u:UOp):
      return u.src[0] if u.op is Ops.INDEX and _const_val(u.src[1]) is not None else None
    def _vec_lane(u:UOp) -> int:
      return int(_const_val(u.src[1])) if u.op is Ops.INDEX and _const_val(u.src[1]) is not None else 0
    groups_map: dict[tuple, list] = {}
    for m in muls:
      pa, pb = _vec_parent(m[0]), _vec_parent(m[1])
      key = (pa, pb) if (pa is not None or pb is not None) else None
      groups_map.setdefault(key, []).append(m)
    ordered_muls = []
    if None not in groups_map and all(len(g) == vec_len for g in groups_map.values()):
      for g in groups_map.values():
        g.sort(key=lambda m: _vec_lane(m[0]) if _vec_parent(m[0]) is not None else _vec_lane(m[1]))
        ordered_muls.extend(g)
    else:
      ordered_muls = muls
    chunks = []
    ok = True
    for i in range(0, len(ordered_muls), vec_len):
      a_lanes = tuple(m[0] for m in ordered_muls[i:i+vec_len])
      b_lanes = tuple(m[1] for m in ordered_muls[i:i+vec_len])
      va, vb = vctx.vec(a_lanes), vctx.vec(b_lanes)
      if va is None or vb is None: ok = False; break
      chunks.append((va, vb))
    if not ok: continue
    accx_candidates.append((b, init_st, upd_st, chunks))

  if len(accx_candidates) == 1:
    b, init_st, upd_st, chunks = accx_candidates[0]
    init_val = init_st.src[1]
    init_is_zero = (_const_val(init_val) == 0)

    # Pin AZERO inside the outer loops enclosing this reduction (all ranges of the post-loop read / non-reduce ranges of upd_st)
    # Find ranges of upd_st that are NOT reduction ranges (i.e. ranges of the store/read after END)
    upd_nodes = set(upd_st.toposort())
    post_loads = [u for u in toposort if u.op is Ops.LOAD and _unwrap_buf(u.src[0]) is b and u not in upd_nodes]
    outer_rngs = tuple(r for r in upd_st.ranges.keys() if all(r in pl.ranges for pl in post_loads)) if post_loads else tuple(init_st.ranges.keys())
    azero = _pie_ins(PIEOps.AZERO, dtype=VOID, after=outer_rngs)
    amac_chain = azero
    for va, vb in chunks:
      amac_chain = _pie_ins(PIEOps.AMAC, va, vb, dtype=VOID, after=(amac_chain,))

    subs: dict[UOp, UOp] = {init_st: azero, upd_st: amac_chain}
    sink = sink.substitute(subs)

    sink = graph_rewrite(sink, pm_lower_aread, ctx=(b, init_is_zero, init_val), name="lower aread")
    return sink

  # --- Pass B: QACC lowering (supports N scalar REG bufs & 1 N-elem REG buf, direct & chunked, QMAC & QSMAC) ---
  def _build_qmac_chain(qzero:UOp, step_muls:list[tuple[tuple[UOp, ...], tuple[UOp, ...]]], dt0:DType, vec_len:int) -> UOp|None:
    chain = qzero
    n_steps = len(step_muls)
    t = 0
    while t < n_steps:
      if t + vec_len <= n_steps:
        block = step_muls[t:t+vec_len]
        for scalar_side in (0, 1):
          vec_side = 1 - scalar_side
          if all(len(set(b[scalar_side])) == 1 for b in block):
            scalars = tuple(b[scalar_side][0] for b in block)
            q_s = vctx.vec(scalars)
            if q_s is not None:
              q_vs = [vctx.vec(b[vec_side]) for b in block]
              if all(qv is not None for qv in q_vs):
                for sel, qv in enumerate(q_vs):
                  chain = _pie_ins(PIEOps.QSMAC, qv, q_s, UOp.const(sel, I32), dtype=VOID, after=(chain,))
                t += vec_len
                break
        else:
          a_lanes, b_lanes = step_muls[t]
          va, vb = vctx.vec(a_lanes), vctx.vec(b_lanes)
          if va is None or vb is None: return None
          chain = _pie_ins(PIEOps.QMAC, va, vb, dtype=VOID, after=(chain,))
          t += 1
        continue
      a_lanes, b_lanes = step_muls[t]
      va, vb = vctx.vec(a_lanes), vctx.vec(b_lanes)
      if va is None or vb is None: return None
      chain = _pie_ins(PIEOps.QMAC, va, vb, dtype=VOID, after=(chain,))
      t += 1
    return chain

  qacc_groups: list[list[tuple[UOp, int, UOp, UOp, list, DType, UOp]]] = []

  def _buf_lane(u:UOp) -> tuple[UOp|None, int|None]:
    cur = u
    while cur.op is Ops.AFTER: cur = cur.src[0]
    if cur.op is Ops.INDEX and _const_val(cur.src[1]) is not None:
      return _unwrap_buf(cur.src[0]), int(_const_val(cur.src[1]))
    return None, None

  # B1: Single multi-element REG buffer (e.g. int buf0[16] or int buf0[8])
  for vb in vec_reg_bufs:
    vlen = vb.max_numel()
    lane_stores: dict[int, list[UOp]] = {j: [] for j in range(vlen)}
    ok_buf = True
    for u in toposort:
      if u.op is Ops.STORE and _store_target_buf(u) is vb:
        _, lane = _buf_lane(u.src[0])
        if lane is not None and 0 <= lane < vlen: lane_stores[lane].append(u)
        else: ok_buf = False; break
    if not ok_buf or any(len(lane_stores[j]) != 2 for j in range(vlen)): continue
    grp = []
    for j in range(vlen):
      sts = lane_stores[j]
      init_st, upd_st = None, None
      for st in sts:
        if any(x.op is Ops.LOAD and _buf_lane(x.src[0]) == (vb, j) for x in st.src[1].toposort()):
          upd_st = st
        else:
          init_st = st
      if init_st is None or upd_st is None: ok_buf = False; break
      terms = _flatten_add(upd_st.src[1])
      acc_loads = [t for t in terms if t.op is Ops.LOAD and _buf_lane(t.src[0]) == (vb, j)]
      other_terms = [t for t in terms if t not in acc_loads]
      if len(acc_loads) != 1 or not other_terms: ok_buf = False; break
      muls = [_extract_widening_mul(t) for t in other_terms]
      if any(m is None for m in muls): ok_buf = False; break
      dt = muls[0][2]
      if dt not in {I8, I16} or any(m[2] != dt for m in muls): ok_buf = False; break
      grp.append((vb, j, init_st, upd_st, muls, dt, acc_loads[0]))
    if ok_buf and len(grp) == vlen:
      qacc_groups.append(grp)

  # B2: Separate size-1 REG buffers
  if not qacc_groups and reg_bufs:
    grp = []
    for b in reg_bufs:
      sts = stores_by_buf[b]
      if len(sts) != 2: continue
      init_st, upd_st = None, None
      for st in sts:
        if any(_is_load_of_buf(x, b) for x in st.src[1].toposort()): upd_st = st
        else: init_st = st
      if init_st is None or upd_st is None: continue
      terms = _flatten_add(upd_st.src[1])
      acc_loads = [t for t in terms if _is_load_of_buf(t, b)]
      other_terms = [t for t in terms if not _is_load_of_buf(t, b)]
      if len(acc_loads) != 1 or not other_terms: continue
      muls = [_extract_widening_mul(t) for t in other_terms]
      if any(m is None for m in muls): continue
      dt = muls[0][2]
      if dt not in {I8, I16} or any(m[2] != dt for m in muls): continue
      grp.append((b, 0, init_st, upd_st, muls, dt, acc_loads[0]))
    if grp: qacc_groups.append(grp)

  for grp in qacc_groups:
    dt0 = grp[0][5]
    vec_len = LANES_BYTES // dt0.itemsize
    if len(grp) != vec_len or not all(x[5] == dt0 and len(x[4]) == len(grp[0][4]) for x in grp): continue
    num_steps = len(grp[0][4])
    init_rngs = set(grp[0][2].ranges.keys())
    upd_rngs = set(grp[0][3].ranges.keys())
    red_rngs = upd_rngs - init_rngs
    total_iters = num_steps
    for r in red_rngs:
      if isinstance(r.vmax, int): total_iters *= (r.vmax + 1)
      else: total_iters = 999999
    qacc_limit = 31 if dt0 == I8 else 511
    step_muls = [(tuple(x[4][t][0] for x in grp), tuple(x[4][t][1] for x in grp)) for t in range(num_steps)]

    if total_iters <= qacc_limit:
      b0, l0, init0, upd0 = grp[0][0], grp[0][1], grp[0][2], grp[0][3]
      upd0_nodes = set(upd0.toposort())
      pl0 = [u for u in toposort if u.op is Ops.LOAD and _unwrap_buf(u.src[0]) is b0 and u not in upd0_nodes]
      outer_q_rngs = tuple(r for r in upd0.ranges.keys() if all(r in pl.ranges for pl in pl0)) if pl0 else tuple(init0.ranges.keys())
      qzero = _pie_ins(PIEOps.QZERO, dtype=VOID, after=outer_q_rngs)
      qmac_chain = _build_qmac_chain(qzero, step_muls, dt0, vec_len)
      if qmac_chain is None: continue

      tmp_buf = UOp.placeholder((vec_len,), I32, next(slots), AddrSpace.LOCAL)
      subs: dict[UOp, UOp] = {}
      for j, (b, lane_idx, init_st, upd_st, _, _, _) in enumerate(grp):
        subs[init_st] = qzero if j == 0 else NOTHING
        subs[upd_st] = qmac_chain if j == 0 else NOTHING
      sink = sink.substitute(subs)

      buf_lane_map = {(x[0], x[1]): (j, x[2].src[1]) for j, x in enumerate(grp)}
      qread_cache: dict[tuple[UOp, ...], UOp] = {}
      sink = graph_rewrite(sink, pm_lower_qread, ctx=(buf_lane_map, qread_cache, tmp_buf, dt0), name="lower qread")
      return sink

    elif num_steps <= qacc_limit and num_steps >= 4:
      upd0 = grp[0][3]
      inner_rngs = tuple(upd0.ranges.keys())
      qzero = _pie_ins(PIEOps.QZERO, dtype=VOID, after=inner_rngs)
      qmac_chain = _build_qmac_chain(qzero, step_muls, dt0, vec_len)
      if qmac_chain is None: continue

      tmp_buf = UOp.placeholder((vec_len,), I32, next(slots), AddrSpace.LOCAL)
      qrd = _pie_ins(PIEOps.QREAD_I32, tmp_buf.index(UOp.const(0, I32)),
                     UOp.const(16 if dt0 == I16 else 8, I32), dtype=VOID, after=(qmac_chain,))
      subs: dict[UOp, UOp] = {}
      for j, (b, lane_idx, init_st, upd_st, _, _, acc_load) in enumerate(grp):
        qval = tmp_buf.after(qrd).index(UOp.const(j, I32)).load()
        subs[upd_st] = upd_st.replace(src=(upd_st.src[0], acc_load + qval))
      sink = sink.substitute(subs)
      return sink

  return _lower_unrolled_qacc(sink, vctx, slots)

def _lower_unrolled_qacc(sink:UOp, vctx:VecContext, slots:itertools.count) -> UOp:
  """
  Recognize completely unrolled N-lane (16 for i8, 8 for i16) widening-mul sums (e.g. 3x3/5x5 DWConv,
  small-K MatMul) where tinygrad eliminated the reduction BUFFERs.
  """
  toposort = list(sink.toposort())
  # Find all maximal i32 ADD trees whose summands are all widening muls of the same small-int dtype (i8 or i16)
  add_parents = {s for u in toposort if u.op is Ops.ADD for s in u.src}
  cand_sums: list[tuple[UOp, DType, list[tuple[UOp, UOp, DType]]]] = []
  for u in toposort:
    if u.op is Ops.ADD and u.dtype == I32 and u not in add_parents:
      terms = _flatten_add(u)
      if len(terms) < 2: continue
      muls = [_extract_widening_mul(t) for t in terms]
      if any(m is None for m in muls): continue
      dt = muls[0][2]
      if dt not in SMALL_INTS or any(m[2] != dt for m in muls): continue
      cand_sums.append((u, dt, muls))

  if not cand_sums: return sink

  # Group candidate sums by (dt, depth, enclosing_ranges)
  groups: dict[tuple, list[tuple[UOp, DType, list]]] = {}
  for item in cand_sums:
    u, dt, muls = item
    key = (dt, len(muls), frozenset(u.ranges.keys()))
    groups.setdefault(key, []).append(item)

  subs: dict[UOp, UOp] = {}
  for (dt, depth, rngs_set), items in groups.items():
    if dt not in {I8, I16}: continue
    if depth > (31 if dt == I8 else 511): continue
    vec_len = LANES_BYTES // dt.itemsize
    if len(items) != vec_len: continue
    # Sort lanes by the lane index of their first vector load (if indexed), so lane 0..N-1 matches vector order!
    def _lane_key(it):
      a0 = it[2][0][0]
      if a0.op is Ops.INDEX and _const_val(a0.src[1]) is not None: return int(_const_val(a0.src[1]))
      b0 = it[2][0][1]
      if b0.op is Ops.INDEX and _const_val(b0.src[1]) is not None: return int(_const_val(b0.src[1]))
      return 0
    items_sorted = sorted(items, key=_lane_key)
    qmac_pairs = []
    ok = True
    for t in range(depth):
      a_lanes = tuple(it[2][t][0] for it in items_sorted)
      b_lanes = tuple(it[2][t][1] for it in items_sorted)
      va, vb = vctx.vec(a_lanes), vctx.vec(b_lanes)
      if va is None or vb is None: ok = False; break
      qmac_pairs.append((va, vb))
    if not ok: continue

    outer_rngs = tuple(rngs_set)
    qzero = _pie_ins(PIEOps.QZERO, dtype=VOID, after=outer_rngs)
    chain = qzero
    for va, vb in qmac_pairs:
      chain = _pie_ins(PIEOps.QMAC, va, vb, dtype=VOID, after=(chain,))
    tmp_buf = UOp.placeholder((vec_len,), I32, next(slots), AddrSpace.LOCAL)
    qrd = _pie_ins(PIEOps.QREAD_I32, tmp_buf.index(UOp.const(0, I32)),
                   UOp.const(16 if dt == I16 else 8, I32), dtype=VOID, after=(chain,))
    for j, (u, _, _) in enumerate(items_sorted):
      subs[u] = tmp_buf.after(qrd).index(UOp.const(j, I32)).load()

  # Also lower completely unrolled widening-mul dot products (e.g. D=32 Attention Q@K^T, small-K MatMul) to ACCX.
  # Strictly serialize multiple ACCX reductions via prev_aread so hardware ACCX live ranges never overlap or CSE-merge.
  if not subs and not any(_native(x) is PIEOps.AZERO for x in toposort):
    def _vec_parent_u(u:UOp):
      return u.src[0] if u.op is Ops.INDEX and _const_val(u.src[1]) is not None else None
    def _vec_lane_u(u:UOp) -> int:
      return int(_const_val(u.src[1])) if u.op is Ops.INDEX and _const_val(u.src[1]) is not None else 0
    prev_aread: UOp | None = None
    for u, dt0, muls in cand_sums:
      vec_len = LANES_BYTES // dt0.itemsize
      if len(muls) < vec_len or len(muls) % vec_len != 0: continue
      groups_map: dict[tuple, list] = {}
      for m in muls:
        pa, pb = _vec_parent_u(m[0]), _vec_parent_u(m[1])
        key = (pa, pb) if (pa is not None or pb is not None) else None
        groups_map.setdefault(key, []).append(m)
      ordered = []
      if None not in groups_map and all(len(g) == vec_len for g in groups_map.values()):
        for g in groups_map.values():
          g.sort(key=lambda m: _vec_lane_u(m[0]) if _vec_parent_u(m[0]) is not None else _vec_lane_u(m[1]))
          ordered.extend(g)
      else:
        ordered = muls
      chunks = []
      ok = True
      for i in range(0, len(ordered), vec_len):
        va = vctx.vec(tuple(m[0] for m in ordered[i:i+vec_len]))
        vb = vctx.vec(tuple(m[1] for m in ordered[i:i+vec_len]))
        if va is None or vb is None: ok = False; break
        chunks.append((va, vb))
      if not ok: continue
      rngs = tuple(u.ranges.keys())
      azero_deps = rngs + ((prev_aread,) if prev_aread is not None else ())
      azero = _pie_ins(PIEOps.AZERO, dtype=VOID, after=azero_deps)
      chain = azero
      for va, vb in chunks:
        chain = _pie_ins(PIEOps.AMAC, va, vb, dtype=VOID, after=(chain,))
      aread = _pie_ins(PIEOps.AREAD, dtype=I32, after=(chain,))
      subs[u] = aread
      prev_aread = aread

  return sink.substitute(subs) if subs else sink

# ***** 3. Pre-ISEL Entry Point *****

def _rewrite_aread_fn(ctx, u:UOp) -> UOp|None:
  b, init_is_zero, init_val = ctx
  if _unwrap_buf(u.src[0]) is b:
    # Collect any AFTER dependencies along the chain
    deps = []
    cur = u.src[0]
    while cur.op in {Ops.INDEX, Ops.AFTER}:
      if cur.op is Ops.AFTER: deps.extend(cur.src[1:])
      cur = cur.src[0]
    rd = _pie_ins(PIEOps.AREAD, dtype=I32, after=tuple(deps))
    return rd if init_is_zero else (rd + init_val)
  return None

pm_lower_aread = PatternMatcher([(UPat(Ops.LOAD, name="u"), _rewrite_aread_fn)])

def _rewrite_qread_fn(ctx, u:UOp) -> UOp|None:
  buf_lane_map, qread_cache, tmp_buf, dt0 = ctx
  idx = u.src[0]
  base = _unwrap_buf(idx)
  lane_idx = 0
  cur_idx = idx
  while cur_idx.op is Ops.AFTER: cur_idx = cur_idx.src[0]
  if cur_idx.op is Ops.INDEX and _const_val(cur_idx.src[1]) is not None:
    lane_idx = int(_const_val(cur_idx.src[1]))
  key = (base, lane_idx)
  if key in buf_lane_map:
    j, init_val = buf_lane_map[key]
    deps = []
    cur = u.src[0]
    while cur.op in {Ops.INDEX, Ops.AFTER}:
      if cur.op is Ops.AFTER: deps.extend(cur.src[1:])
      cur = cur.src[0]
    deps_t = tuple(deps)
    if deps_t not in qread_cache:
      qread_cache[deps_t] = _pie_ins(PIEOps.QREAD_I32, tmp_buf.index(UOp.const(0, I32)),
                                     UOp.const(16 if dt0 == I16 else 8, I32), dtype=VOID, after=deps_t)
    qrd = qread_cache[deps_t]
    val = tmp_buf.after(qrd).index(UOp.const(j, I32)).load()
    return val if _const_val(init_val) == 0 else (val + init_val)
  return None

pm_lower_qread = PatternMatcher([(UPat(Ops.LOAD, name="u"), _rewrite_qread_fn)])

def _combine_valid(v1:UOp, v2:UOp|None) -> UOp:
  if v2 is None or (v2.op is Ops.CONST and v2.arg is True): return v1
  if v1.op is Ops.CONST and v1.arg is True: return v2
  return v1 if v1 is v2 else (v1 & v2)

def _vec_store_fn(ctx:VecContext, st:UOp) -> UOp|None:
  dst, val = st.src[0], st.src[1]
  if dst.op is not Ops.SHRINK or val.op is not Ops.STACK: return None
  if dst.src[0].op is Ops.INDEX:
    buf, off = dst.src[0].src[0], dst.src[0].src[1]
  else:
    buf, off = dst.src[0], dst.src[1]
  valid = _combine_valid(off.get_valid(), st.src[2] if len(st.src) > 2 else None)
  idx = off.get_idx()
  if not (valid.op is Ops.CONST and valid.arg is True): return None
  lanes = val.src
  dt = lanes[0].dtype
  if dt not in SIMD_INTS or len(lanes) * dt.itemsize != LANES_BYTES: return None
  v = ctx.vec(lanes)
  if v is None: return None
  ptr = _ptr_of(buf, idx)
  op = PIEOps.VST if _is_aligned16(buf, idx, dt.itemsize) else PIEOps.VST_U
  return _pie_ins(op, ptr, v, dtype=VOID)

pm_vec_stores = PatternMatcher([(UPat(Ops.STORE, name="st"), _vec_store_fn)])
pm_clean_noops = PatternMatcher([
  (UPat(Ops.END, name="e"), lambda e: e.replace(src=(e.src[0], *[s for s in e.src[1:] if s is not NOTHING])) if NOTHING in e.src[1:] else None),
  (UPat(Ops.SINK, name="s"), lambda s: s.replace(src=tuple(x for x in s.src if x is not NOTHING)) if NOTHING in s.src else None),
])

def _lower_predicated_vec_stores(sink:UOp, vctx:VecContext) -> UOp:
  """Vectorize contiguous scalar/mixed-SHRINK stores (including PADTO predicated tails -> VST_P/VST_PU)."""
  groups: dict[tuple, list[tuple[UOp, UOp, int, UOp, UOp, UOp]]] = {}
  for st in sink.toposort():
    if st.op is not Ops.STORE: continue
    dst, val = st.src[0], st.src[1]
    st_cond = st.src[2] if len(st.src) > 2 else None
    rngs_key = frozenset(st.ranges.keys())
    if dst.op is Ops.SHRINK and val.op is Ops.STACK:
      buf, off = (dst.src[0].src[0], dst.src[0].src[1]) if dst.src[0].op is Ops.INDEX else (dst.src[0], dst.src[1])
      if buf.op is not Ops.PARAM: continue
      dt = val.src[0].dtype
      if dt not in SIMD_INTS: continue
      valid, base_idx = _combine_valid(off.get_valid(), st_cond), off.get_idx()
      for k, v in enumerate(val.src):
        groups.setdefault((buf, dt, rngs_key), []).append((buf, base_idx, k, valid, v, st))
    elif dst.op is Ops.INDEX:
      buf, off = dst.src[0], dst.src[1]
      if buf.op is not Ops.PARAM: continue
      dt = val.dtype
      if dt not in SIMD_INTS: continue
      valid = _combine_valid(off.get_valid(), st_cond)
      groups.setdefault((buf, dt, rngs_key), []).append((buf, off.get_idx(), 0, valid, val, st))

  subs: dict[UOp, UOp] = {}
  for (buf, dt, _), entries in groups.items():
    vec_len = LANES_BYTES // dt.itemsize
    if len(entries) != vec_len: continue
    # Identify lane 0 among valid=True entries (smallest constant offset relative to others)
    true_entries = [e for e in entries if e[3].op is Ops.CONST and e[3].arg is True]
    cond_entries = [e for e in entries if not (e[3].op is Ops.CONST and e[3].arg is True)]
    if not true_entries: continue
    idx0, extra0 = None, 0
    for cand in true_entries:
      diffs = [_offset_diff(e[1], e[2], cand[1], cand[2]) for e in true_entries]
      if all(isinstance(d, int) and 0 <= d < len(true_entries) for d in diffs):
        if len(set(diffs)) == len(true_entries):
          idx0, extra0 = cand[1], cand[2]
          break
    if idx0 is None: continue
    rem = len(true_entries)
    ordered = [None] * vec_len
    for e in true_entries:
      d = _offset_diff(e[1], e[2], idx0, extra0)
      ordered[int(d)] = e
    if cond_entries:
      cond = cond_entries[0][3]
      if not all(e[3] is cond for e in cond_entries): continue
      ok_tail = True
      for e in cond_entries:
        matched = False
        for lane in range(rem, vec_len):
          if ordered[lane] is None and _idx_matches_under_cond(e[1], e[2], idx0, extra0, lane, cond):
            ordered[lane] = e
            matched = True
            break
        if not matched: ok_tail = False; break
      if not ok_tail: continue
    if any(x is None for x in ordered): continue
    val_lanes = tuple(x[4] for x in ordered)
    v = vctx.vec(val_lanes)
    if v is None: continue
    base_idx0 = idx0 if extra0 == 0 else (idx0 + UOp.const(extra0, idx0.dtype)).simplify()
    ptr = _ptr_of(buf, base_idx0)
    aligned = _is_aligned16(buf, base_idx0, dt.itemsize)
    if not cond_entries:
      pie_st = _pie_ins(PIEOps.VST if aligned else PIEOps.VST_U, ptr, v, dtype=VOID)
    else:
      pie_st = _pie_ins(PIEOps.VST_P if aligned else PIEOps.VST_PU, cond, ptr, v, UOp.const(rem * dt.itemsize, I32), dtype=VOID)
    seen_sts = []
    for x in ordered:
      if x[5] not in seen_sts: seen_sts.append(x[5])
    subs[seen_sts[0]] = pie_st
    for extra_st in seen_sts[1:]: subs[extra_st] = NOTHING
  return sink.substitute(subs) if subs else sink

def _lower_pie_sink(ctx:itertools.count, sink:UOp) -> UOp|None:
  vctx = VecContext(ctx)
  nsink = _lower_accx_and_qacc(sink, vctx, ctx)
  vctx.allow_qacc = not any(_native(u) is PIEOps.QZERO for u in nsink.toposort())
  nsink = graph_rewrite(nsink, pm_vec_stores, ctx=vctx, name="slp vec stores")
  nsink = _lower_predicated_vec_stores(nsink, vctx)
  nsink = graph_rewrite(nsink, pm_clean_noops, name="clean noops")
  return None if nsink is sink else nsink

pm_pre_isel = PatternMatcher([(UPat(Ops.SINK, name="sink"), _lower_pie_sink)])
pm_isel = PatternMatcher([])

# ***** 4. Register Allocation & Post-Regalloc Peephole Fusion *****

class VectorLinearContext(LinearContext):
  def __init__(self, ren, uops):
    super().__init__(ren, uops)
    self.first_slot = max((u.arg.slot for u in uops if u.op in {Ops.BUFFER, Ops.PARAM}), default=-1) + 1
    self.slots: list[UOp] = []
    self.needs_qread_s8 = False
    self.needs_qread_s16 = False

  def assign_spill_slot(self, r):
    slot = UOp._buffer(LANES_BYTES, I8, self.first_slot + len(self.slots), AddrSpace.LOCAL).index(UOp.const(0, I32))
    self.slots.append(slot)
    return slot

  def insert_linearized(self, uops:list[UOp]) -> list[UOp]:
    fused = self._peephole_fuse(uops)
    return [*dedup(u for slot in self.slots for u in slot.toposort()), *fused]

  def _peephole_fuse(self, uops:list[UOp]) -> list[UOp]:
    out = list(uops)
    n = len(out)
    skip = set()
    res: list[UOp] = []
    i = 0
    while i < n:
      if i in skip: i += 1; continue
      u = out[i]
      op = _native(u)

      if op in {PIEOps.AMAC, PIEOps.QMAC, PIEOps.QSMAC}:
        j = i + 1
        moved_addr = []
        vld_u = None
        while j < n:
          nxt = out[j]
          if nxt.op in {Ops.RANGE, Ops.END, Ops.STORE, Ops.IF, Ops.ENDIF, Ops.BARRIER}: break
          if _is_pie(nxt):
            if _native(nxt) is PIEOps.VLD: vld_u = nxt
            break
          moved_addr.append(nxt)
          j += 1
        if vld_u is not None:
          q_load = vdef(vld_u)
          ptr = _pie_operands(vld_u)[0]
          res.extend(moved_addr)
          if op is PIEOps.QSMAC:
            qv, qs, sel = _pie_operands(u)[:3]
            fused_inst = ptr.ins(PIEOps.QSMAC_LD, qv, qs, sel, NOTHING, dtype=vld_u.dtype, regs=(q_load,))
          else:
            qa, qb = _pie_operands(u)[:2]
            fused_op = PIEOps.AMAC_LD if op is PIEOps.AMAC else PIEOps.QMAC_LD
            fused_inst = ptr.ins(fused_op, qa, qb, NOTHING, dtype=vld_u.dtype, regs=(q_load,))
          res.append(fused_inst)
          skip.update(range(i + 1, j + 1))
          i += 1
          continue

      if op in FUSABLE_ALU_OPS and i + 1 < n:
        j = i + 1
        moved_addr = []
        vld_u = None
        while j < n:
          nxt = out[j]
          if nxt.op in {Ops.RANGE, Ops.END, Ops.STORE, Ops.IF, Ops.ENDIF, Ops.BARRIER}: break
          if _is_pie(nxt):
            if _native(nxt) is PIEOps.VLD: vld_u = nxt
            break
          moved_addr.append(nxt)
          j += 1
        if vld_u is not None:
          qd, q_load = vdef(u), vdef(vld_u)
          if q_load is not qd:
            ptr = _pie_operands(vld_u)[0]
            qa, qb = _pie_operands(u)[:2]
            res.extend(moved_addr)
            fused_inst = ptr.ins(PIEOps.VALU_LD, UOp.const(op.value, I32), qd, qa, qb, NOTHING, dtype=u.dtype, regs=(q_load,))
            res.append(fused_inst)
            skip.update(range(i + 1, j + 1))
            i += 1
            continue

      res.append(u)
      i += 1
    return res

def _virtual_register(ctx:VectorLinearContext, x:UOp):
  if not _is_pie(x): return None
  op = _native(x)
  if op not in Q_DEF_OPS: return None
  if op in {PIEOps.VLD_U, PIEOps.VLD_GU, PIEOps.VLD_PU}:
    r_dst = vreg(next(ctx.vregs), x.dtype, Q)
    r_tmp = vreg(next(ctx.vregs), x.dtype, Q)
    ret = x.src[1].ins(op, *x.src[2:], dtype=x.dtype, regs=(r_dst, r_tmp))
    return ret, [ret]
  ret = x.src[1].ins(op, *x.src[2:], dtype=x.dtype, regs=(vreg(next(ctx.vregs), x.dtype, Q),))
  return ret, [ret]

pm_pre_regalloc = PatternMatcher([
  (UPat(Ops.CALL, name="x"), _virtual_register),
  (UPat(Ops.BUFFER, name="x"), lambda x: ((ret:=x.replace(arg=replace(x.arg, addrspace=AddrSpace.LOCAL))), [ret])
   if x.addrspace is AddrSpace.REG else None),
])

# ***** 5. Atomic PIE Inline Assembly Emitter *****

def _asm(lines:list[str], inputs="", outputs="", memory=True) -> str:
  return '__asm__ volatile("%s" : %s : %s%s);' % (r"\n".join(lines), outputs, inputs, ' : "memory"' if memory else "")

def _qname(u:UOp) -> str:
  r = vdef(u)
  assert r is not None and r in Q, f"expected physical Q reg, got {u}"
  return f"q{r.arg.slot}"

def _render_pie(ctx:VectorLinearContext, x:UOp):
  if not _is_pie(x): return None
  op = _native(x)
  ops = _pie_operands(x)
  values: list[UOp] = []

  def c_arg(u:UOp) -> str:
    values.append(u)
    return f"@{len(values)-1}@"

  def ptr_arg(u:UOp) -> str:
    values.append(u)
    return f"@{len(values)-1}@"

  def finish(code:str, is_expr:bool=False):
    fmt = re.sub(r"@(\d+)@", r"{\1}", code.replace("{", "{{").replace("}", "}}"))
    stmt = UOp.native((fmt,), dtype=x.dtype if is_expr else VOID, fmt=True).call(*values)
    if is_expr: return stmt, [stmt]
    return (stmt if vdef(x) is None else vdef(x)), [stmt]

  if op is PIEOps.VLD:
    qd = _qname(x)
    p = ptr_arg(ops[0])
    return finish(_asm([f"ee.vld.128.ip {qd}, %0, 0"], f'"r"({p}), "m"(*(const char(*)[16])({p}))', memory=False))

  if op is PIEOps.VLD_U:
    r_list = regs(x)
    qd, qt = f"q{r_list[0].arg.slot}", f"q{r_list[1].arg.slot}"
    p = ptr_arg(ops[0])
    code = "{ const void *_p = %s; void *_e; %s }" % (
      p, _asm([f"addi %[e], %[p], 15", f"ee.ld.128.usar.ip {qd}, %[p], 0", f"ee.vld.128.ip {qt}, %[e], 0", f"ee.src.q {qd}, {qd}, {qt}"],
              '[p]"r"(_p), "m"(*(const char(*)[16])_p)', '[e]"=&r"(_e)', memory=False))
    return finish(code)

  if op is PIEOps.VLD_G:
    qd = _qname(x)
    cond, p = c_arg(ops[0]), ptr_arg(ops[1])
    code = "if (%s) { const void *_p = %s; %s } else { %s }" % (
      cond, p,
      _asm([f"ee.vld.128.ip {qd}, %0, 0"], '"r"(_p), "m"(*(const char(*)[16])_p)', memory=False),
      _asm([f"ee.zero.q {qd}"], memory=False))
    return finish(code)

  if op is PIEOps.VLD_GU:
    r_list = regs(x)
    qd, qt = f"q{r_list[0].arg.slot}", f"q{r_list[1].arg.slot}"
    cond, p = c_arg(ops[0]), ptr_arg(ops[1])
    code = "if (%s) { const void *_p = %s; void *_e; %s } else { %s }" % (
      cond, p,
      _asm([f"addi %[e], %[p], 15", f"ee.ld.128.usar.ip {qd}, %[p], 0", f"ee.vld.128.ip {qt}, %[e], 0", f"ee.src.q {qd}, {qd}, {qt}"],
           '[p]"r"(_p), "m"(*(const char(*)[16])_p)', '[e]"=&r"(_e)', memory=False),
      _asm([f"ee.zero.q {qd}"], memory=False))
    return finish(code)

  if op is PIEOps.VLDBC:
    qd = _qname(x)
    bits = x.dtype.itemsize * 8
    src = ops[0]
    if src.op is Ops.INDEX and src.src[0].addrspace != AddrSpace.ALU:
      p = ptr_arg(src)
      return finish(_asm([f"ee.vldbc.{bits}.ip {qd}, %0, 0"], f'"r"({p}), "m"(*(const char(*)[{bits//8}])({p}))', memory=False))
    c_type = {I8: "signed char", U8: "unsigned char", I16: "short", U16: "unsigned short"}[x.dtype]
    val = c_arg(src)
    code = "{ %s _s = %s; %s }" % (c_type, val, _asm([f"ee.vldbc.{bits}.ip {qd}, %0, 0"], '"r"(&_s), "m"(_s)', memory=False))
    return finish(code)

  if op is PIEOps.VST:
    p, qv = ptr_arg(ops[0]), _qname(ops[1])
    return finish(_asm([f"ee.vst.128.ip {qv}, %0, 0"], f'"r"({p})'))

  if op is PIEOps.VLD_P:
    qd = _qname(x)
    cond, p, rem_b = c_arg(ops[0]), ptr_arg(ops[1]), int(_const_val(ops[2]))
    code = "if (%s) { const void *_p = %s; %s } else { unsigned char _t[16] __attribute__((aligned(16))) = {0}; const unsigned char *_i = (const unsigned char*)(%s); for (int _k=0; _k<%d; _k++) _t[_k] = _i[_k]; %s }" % (
      cond, p,
      _asm([f"ee.vld.128.ip {qd}, %0, 0"], '"r"(_p), "m"(*(const char(*)[16])_p)', memory=False),
      p, rem_b,
      _asm([f"ee.vld.128.ip {qd}, %0, 0"], '"r"(_t), "m"(*(const char(*)[16])_t)', memory=False))
    return finish(code)

  if op is PIEOps.VLD_PU:
    r_list = regs(x)
    qd, qt = f"q{r_list[0].arg.slot}", f"q{r_list[1].arg.slot}"
    cond, p, rem_b = c_arg(ops[0]), ptr_arg(ops[1]), int(_const_val(ops[2]))
    code = "if (%s) { const void *_p = %s; void *_e; %s } else { unsigned char _t[16] __attribute__((aligned(16))) = {0}; const unsigned char *_i = (const unsigned char*)(%s); for (int _k=0; _k<%d; _k++) _t[_k] = _i[_k]; %s }" % (
      cond, p,
      _asm([f"addi %[e], %[p], 15", f"ee.ld.128.usar.ip {qd}, %[p], 0", f"ee.vld.128.ip {qt}, %[e], 0", f"ee.src.q {qd}, {qd}, {qt}"],
           '[p]"r"(_p), "m"(*(const char(*)[16])_p)', '[e]"=&r"(_e)', memory=False),
      p, rem_b,
      _asm([f"ee.vld.128.ip {qd}, %0, 0"], '"r"(_t), "m"(*(const char(*)[16])_t)', memory=False))
    return finish(code)

  if op is PIEOps.VST_U:
    p, qv = ptr_arg(ops[0]), _qname(ops[1])
    code = "{ unsigned char _t[16] __attribute__((aligned(16))); unsigned char *_o = (unsigned char*)(%s); %s for (int _k=0; _k<16; _k++) _o[_k] = _t[_k]; }" % (
      p, _asm([f"ee.vst.128.ip {qv}, %0, 0"], '"r"(_t)'))
    return finish(code)

  if op is PIEOps.VST_P:
    cond, p, qv, rem_b = c_arg(ops[0]), ptr_arg(ops[1]), _qname(ops[2]), int(_const_val(ops[3]))
    code = "if (%s) { %s } else { unsigned char _t[16] __attribute__((aligned(16))); unsigned char *_o = (unsigned char*)(%s); %s for (int _k=0; _k<%d; _k++) _o[_k] = _t[_k]; }" % (
      cond, _asm([f"ee.vst.128.ip {qv}, %0, 0"], f'"r"({p})'),
      p, _asm([f"ee.vst.128.ip {qv}, %0, 0"], '"r"(_t)'), rem_b)
    return finish(code)

  if op is PIEOps.VST_PU:
    cond, p, qv, rem_b = c_arg(ops[0]), ptr_arg(ops[1]), _qname(ops[2]), int(_const_val(ops[3]))
    code = "{ unsigned char _t[16] __attribute__((aligned(16))); unsigned char *_o = (unsigned char*)(%s); %s int _n = (%s) ? 16 : %d; for (int _k=0; _k<_n; _k++) _o[_k] = _t[_k]; }" % (
      p, _asm([f"ee.vst.128.ip {qv}, %0, 0"], '"r"(_t)'), cond, rem_b)
    return finish(code)

  if op is PIEOps.VZERO:
    return finish(_asm([f"ee.zero.q {_qname(x)}"], memory=False))

  if op is PIEOps.VMOV:
    return finish(_asm([f"ee.orq {_qname(x)}, {_qname(ops[0])}, {_qname(ops[0])}"], memory=False))

  if op in {PIEOps.VADDS, PIEOps.VSUBS, PIEOps.VMIN, PIEOps.VMAX, PIEOps.VCMP_LT, PIEOps.VCMP_EQ}:
    mnem = {PIEOps.VADDS: "vadds", PIEOps.VSUBS: "vsubs", PIEOps.VMIN: "vmin", PIEOps.VMAX: "vmax",
            PIEOps.VCMP_LT: "vcmp.lt", PIEOps.VCMP_EQ: "vcmp.eq"}[op]
    st = _pie_suffix(x.dtype)
    return finish(_asm([f"ee.{mnem}.{st} {_qname(x)}, {_qname(ops[0])}, {_qname(ops[1])}"], memory=False))

  if op is PIEOps.VMUL:
    st = _pie_suffix(x.dtype)
    return finish(_asm(["ssai 0", f"ee.vmul.{st} {_qname(x)}, {_qname(ops[0])}, {_qname(ops[1])}"], memory=False))

  if op in {PIEOps.ANDQ, PIEOps.ORQ, PIEOps.XORQ}:
    mnem = {PIEOps.ANDQ: "andq", PIEOps.ORQ: "orq", PIEOps.XORQ: "xorq"}[op]
    return finish(_asm([f"ee.{mnem} {_qname(x)}, {_qname(ops[0])}, {_qname(ops[1])}"], memory=False))

  if op in {PIEOps.VSL32, PIEOps.VSR32}:
    sh = int(_const_val(ops[1]))
    mnem = "vsl.32" if op is PIEOps.VSL32 else "vsr.32"
    return finish(_asm([f"ssai {sh}", f"ee.{mnem} {_qname(x)}, {_qname(ops[0])}"], memory=False))

  if op is PIEOps.AZERO:
    return finish(_asm(["ee.zero.accx"], memory=False))

  if op is PIEOps.AMAC:
    st = _pie_suffix(ops[0].dtype)
    return finish(_asm([f"ee.vmulas.{st}.accx {_qname(ops[0])}, {_qname(ops[1])}"], memory=False))

  if op is PIEOps.AMAC_LD:
    qload = _qname(x)
    p = ptr_arg(ops[0])
    qa, qb = _qname(ops[1]), _qname(ops[2])
    st = _pie_suffix(ops[1].dtype)
    return finish(_asm([f"ee.vmulas.{st}.accx.ld.ip {qload}, %0, 0, {qa}, {qb}"],
                       f'"r"({p}), "m"(*(const char(*)[16])({p}))', memory=False))

  if op is PIEOps.AREAD:
    return finish('({ int _v; __asm__ volatile("rur.accx_0 %0" : "=r"(_v)); _v; })', is_expr=True)

  if op is PIEOps.QZERO:
    return finish(_asm(["ee.zero.qacc"], memory=False))

  if op is PIEOps.QMAC:
    st = _pie_suffix(ops[0].dtype)
    return finish(_asm([f"ee.vmulas.{st}.qacc {_qname(ops[0])}, {_qname(ops[1])}"], memory=False))

  if op is PIEOps.QMAC_LD:
    qload = _qname(x)
    p = ptr_arg(ops[0])
    qa, qb = _qname(ops[1]), _qname(ops[2])
    st = _pie_suffix(ops[1].dtype)
    return finish(_asm([f"ee.vmulas.{st}.qacc.ld.ip {qload}, %0, 0, {qa}, {qb}"],
                       f'"r"({p}), "m"(*(const char(*)[16])({p}))', memory=False))

  if op is PIEOps.QSMAC:
    st = _pie_suffix(ops[0].dtype)
    sel = int(_const_val(ops[2]))
    return finish(_asm([f"ee.vsmulas.{st}.qacc {_qname(ops[0])}, {_qname(ops[1])}, {sel}"], memory=False))

  if op is PIEOps.QSMAC_LD:
    qload = _qname(x)
    p = ptr_arg(ops[0])
    qv, qs = _qname(ops[1]), _qname(ops[2])
    sel = int(_const_val(ops[3]))
    st = _pie_suffix(ops[1].dtype)
    code = "{ const void *_p = %s; %s }" % (
      p, _asm([f"ee.vsmulas.{st}.qacc.ld.incp {qload}, %[p], {qv}, {qs}, {sel}"], '"m"(*(const char(*)[16])_p)', '[p]"+r"(_p)', memory=False))
    return finish(code)

  if op is PIEOps.QREAD:
    qd = _qname(x)
    sh = c_arg(ops[0])
    st = _pie_suffix(x.dtype)
    return finish(_asm([f"ee.srcmb.{st}.qacc {qd}, %0, 0"], f'"r"({sh})', memory=False))

  if op is PIEOps.QREAD_I32:
    p = ptr_arg(ops[0])
    bits = int(_const_val(ops[1]))
    if bits == 8:
      ctx.needs_qread_s8 = True
      return finish(f"__pie_qread_s8_i32({p});")
    else:
      ctx.needs_qread_s16 = True
      return finish(f"__pie_qread_s16_i32({p});")

  if op is PIEOps.VALU_LD:
    qload = _qname(x)
    p = ptr_arg(ops[0])
    alu_op = PIEOps(int(_const_val(ops[1])))
    mnem = FUSABLE_ALU_OPS[alu_op]
    qd, qa, qb = _qname(ops[2]), _qname(ops[3]), _qname(ops[4])
    st = _pie_suffix(x.dtype)
    lines = (["ssai 0"] if alu_op is PIEOps.VMUL else []) + [f"ee.{mnem}.{st}.ld.incp {qload}, %[p], {qd}, {qa}, {qb}"]
    code = "{ const void *_p = %s; %s }" % (p, _asm(lines, '"m"(*(const char(*)[16])_p)', '[p]"+r"(_p)', memory=False))
    return finish(code)

  raise RuntimeError(f"unhandled PIEOp: {op}")

pm_post_regalloc = PatternMatcher([(UPat(Ops.CALL, name="x"), _render_pie)])

_QREAD_S8_HELPER = """static inline void __pie_qread_s8_i32(int *out) {
  unsigned int _q[16] __attribute__((aligned(16)));
  unsigned int *_p = _q;
  __asm__ volatile("ee.st.qacc_l.l.128.ip %0, 16\\nee.st.qacc_l.h.32.ip %0, 16\\nee.st.qacc_h.l.128.ip %0, 16\\nee.st.qacc_h.h.32.ip %0, 0" : "+r"(_p) : : "memory");
  for (int _h = 0; _h < 2; _h++) {
    const unsigned int *_w = _q + _h * 8;
    for (int _k = 0; _k < 8; _k++) {
      int _b = _k * 20, _wi = _b >> 5, _bi = _b & 31;
      unsigned int _v = (_w[_wi] >> _bi) | (_bi > 12 ? (_w[_wi + 1] << (32 - _bi)) : 0);
      out[_h * 8 + _k] = ((int)(_v << 12)) >> 12;
    }
  }
}"""

_QREAD_S16_HELPER = """static inline void __pie_qread_s16_i32(int *out) {
  unsigned int _q[16] __attribute__((aligned(16)));
  unsigned int *_p = _q;
  __asm__ volatile("ee.st.qacc_l.l.128.ip %0, 16\\nee.st.qacc_l.h.32.ip %0, 16\\nee.st.qacc_h.l.128.ip %0, 16\\nee.st.qacc_h.h.32.ip %0, 0" : "+r"(_p) : : "memory");
  for (int _h = 0; _h < 2; _h++) {
    const unsigned int *_w = _q + _h * 8;
    for (int _k = 0; _k < 4; _k++) {
      int _b = _k * 40, _wi = _b >> 5, _bi = _b & 31;
      unsigned int _v = _bi == 0 ? _w[_wi] : ((_w[_wi] >> _bi) | (_w[_wi + 1] << (32 - _bi)));
      out[_h * 4 + _k] = (int)_v;
    }
  }
}"""

_X = UOp.variable("x", F32.min, F32.max, F32)
_ROUNDED = {"floor": _X.floor().simplify(), "round": _X.round().simplify()}
_HIGH, _LOW = UPat.cvar("high"), ((_val:=UPat.var("value", F32)) < (_low:=UPat.cvar("low"))).where(_low, _val)
def _clamped_int(value, low, high, out):
  (value, add), dtype = value.pop_const(), out.dtype
  if not all(float(x).is_integer() for x in (low.val, high.val, add)) or not dtype.min <= low.val <= high.val <= dtype.max: return None
  for x, (name, rounded) in itertools.product([u.src[0] for u in value.toposort() if u.op is Ops.TRUNC], _ROUNDED.items()):
    if rounded.substitute({_X: x}) is not value: continue
    lo, hi = int(low.val - add), int(high.val - add)
    clamp = {(-128, 127): '__asm__("clamps %0, %0, 7" : "+r"(_r));', (-32768, 32767): '__asm__("clamps %0, %0, 15" : "+r"(_r));'}.get(
      (lo, hi), f"if (_r < {lo}) _r = {lo}; if (_r > {hi}) _r = {hi};")
    ret = UOp.native(('({{ int _r; __asm__("%s.s %%0, %%1, 0" : "=r"(_r) : "f"({0})); %s _r; }})' % (name, clamp),), dtype=I32, fmt=True).call(x)
    return (ret + int(add) if add else ret).cast(dtype)
  return None

class ESP32S3Renderer(ClangRenderer, ISARenderer):
  has_shared = packed_args = supports_float4 = False
  code_for_workitem = {"g": "__gidx{}".format}
  code_for_op = {k: v for k, v in ClangRenderer.code_for_op.items() if k is not Ops.SQRT} | {Ops.TRUNC: lambda x,dtype:
    f"({{ float _x = {x}; __builtin_fabsf(_x) < 8388608.0f ? __builtin_copysignf((float)(int)_x, _x) : _x; }})"}
  string_rewrite = PatternMatcher([
    (UPat(Ops.CALL, None, (UPat(Ops.NATIVE, name="f"),), allow_any_len=True, name="x"), lambda ctx,x,f:
     f.arg.code[0].format(*[ctx[s] for s in x.src[1:]]) if isinstance(f.arg.code, tuple) else None),
  ]) + TCCRenderer.string_rewrite

  pre_expand_matcher = PatternMatcher([])
  opt_heuristic = ("tinygrad.runtime.support.esp32s3", "optimize_esp32s3")
  model_preparer = None
  pre_isel_matcher = pm_pre_isel
  isel_matcher = pm_isel
  pre_regalloc_matcher = pm_pre_regalloc
  post_regalloc_matcher = pm_post_regalloc
  linear_ctx_type = VectorLinearContext
  extra_matcher = pm_narrow_uint + PatternMatcher([((_HIGH < _LOW).where(_HIGH, _LOW).cast(tuple(SMALL_INTS), name="out"), _clamped_int)])

  def __init__(self, target=Target("NULL", "ESP32S3", "xtensa-lx7-pie,1c")):  # pylint: disable=super-init-not-called
    from tinygrad.runtime.support.compiler_esp32s3 import ESP32S3Compiler
    if (cores:={"": 2, "xtensa-lx7-pie": 2, "xtensa-lx7-pie,1c": 1}.get(target.arch)) is None:
      raise RuntimeError(f"ESP32S3Renderer only supports xtensa-lx7-pie, or xtensa-lx7-pie,1c for one core, got {target.arch}")
    self.target, self.global_max, self.suffix = target, (cores, 0, 0), f"{cores}c"
    self.compiler = ESP32S3Compiler(only_c=target.device == "NULL")
    if target.device == "NULL": self.kernel_typedef = "static __attribute__((noinline)) void"

  def supported_dtypes(self):
    return Renderer.supported_dtypes(self) - {*dtypes.fp8s, dtypes.bfloat16, dtypes.half, dtypes.double, dtypes.long, dtypes.ulong}

  def render_vector_prefix(self, dt:DType, count:int) -> str:
    nbytes = dt.itemsize * count
    alignment = 1 << (nbytes.bit_length() - 1) if not dtypes.is_bool(dt) else 1
    vec = self._render_dtype(dt, count, AddrSpace.REG)
    return f"typedef {self.render_dtype(dt)} {vec} __attribute__((aligned({alignment}),vector_size({nbytes})));"

  def spill(self, slot, x): return _pie_ins(PIEOps.VST, slot, x, dtype=VOID)
  def fill(self, slot, x, reg): return slot.ins(PIEOps.VLD, NOTHING, dtype=x.dtype, regs=(reg,))

  def render_buffer(self, x):
    size = x.max_numel() * x.dtype.itemsize
    if size < 1024: return super().render_buffer(x)[:-1] + " __attribute__((aligned(16)));"
    return f"{self._render_dtype(x.dtype)} *{self[x]} = __builtin_alloca_with_align({size}, 128);"

  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None):
    if any(u.op is Ops.SPECIAL for u in uops):
      bufs = [*bufs, ("__gidx0", (UOp.param(len(bufs), I32, addrspace=AddrSpace.ALU), False))]
    extra_prefix = list(prefix or [])
    body_str = "\n".join(kernel)
    if "__pie_qread_s8_i32" in body_str: extra_prefix.append(_QREAD_S8_HELPER)
    if "__pie_qread_s16_i32" in body_str: extra_prefix.append(_QREAD_S16_HELPER)
    return super().render_kernel(function_name, kernel, bufs,
                                 [u for u in uops if u.op is not Ops.NATIVE or type(u.arg.code) is str], extra_prefix or None)

  def _render_entry(self, kernel, bufs):
    if self.target.device == "NULL": return ""
    args = ["gidx0" if name == "__gidx0" else f"*(const {self.render_dtype(u.dtype)}*)&a[{i}]" if u.addrspace is AddrSpace.ALU else f"(void*)a[{i}]"
            for i, (name, (u, _)) in enumerate(bufs)]
    return f'__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int gidx0) {{ {kernel}({", ".join(args)}); }}'

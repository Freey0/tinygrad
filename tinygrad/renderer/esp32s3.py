# True ESP32-S3 PIE SIMD compiler backend for tinygrad.
from dataclasses import replace
import collections, functools, itertools, math, operator, re
from typing import Any, Iterable, Iterator, Sequence
from tinygrad.dtype import AddrSpace, DType, can_lossless_cast, dtypes
from tinygrad.helpers import Target, dedup, prod
from tinygrad.renderer import Renderer
from tinygrad.renderer.cstyle import ClangRenderer, TCCRenderer, pm_narrow_uint
from tinygrad.renderer.x86 import ISARenderer, LinearContext, vdef, vreg, regs
from tinygrad.uop import FastEnum, GroupOp, Ops
from tinygrad.uop.ops import PatternMatcher, UOp, UPat, graph_rewrite

I8, U8, I16, U16, I32, U32, I64, F32, VOID = (getattr(dtypes, x) for x in "int8 uint8 int16 uint16 int32 uint32 int64 float32 void".split())
SMALL_INTS, SIMD_INTS, SUMS, LANES_BYTES, DCACHE_BYTES = {I8, U8, I16, U16}, {I8, U8, I16, U16, I32}, {I32, I64}, 16, 32768
C_TYPES = {I8: "signed char", U8: "unsigned char", I16: "short", U16: "unsigned short", I32: "int"}
SUFFIXES = {I8: "s8", U8: "u8", I16: "s16", U16: "u16", I32: "s32"}
NOTHING, C = UOp(Ops.NOOP), UOp.const
Q = tuple(UOp.placeholder((1,), dtypes.uint64, i, AddrSpace.REG) for i in range(8))
QACC, ACCX, SAR = (UOp.placeholder((1,), dtypes.uint64, i, AddrSpace.REG) for i in (8, 9, 10))
HW_STATE = {QACC, ACCX, SAR}

class PIEOps(FastEnum):
  VLD, VLD_U, VLD_G, VLD_GU, VLD_L, VLD_LU, VCONST, VGATHER, VLDBC, VST, VST_U, VZERO, VADDS, VSUBS, VMUL, VMIN, VMAX, \
  VCMP_LT, VCMP_EQ, ANDQ, ORQ, XORQ, VSL32, VSR32, SSAI, AZERO, AMAC, AREAD, ASTORE, ALOAD, QZERO, QINIT, QSTORE, QMAC, \
  QSMAC, QREAD, QREAD_I32, VLD_WITH, VST_L, VST_LU, VZIP8, VUNZIP8, VUNZIP16, VLDX = range(44)
P = PIEOps

ASM = {
  P.VZERO: "ee.zero.q {x}", P.AZERO: "ee.zero.accx", P.QZERO: "ee.zero.qacc", P.SSAI: "ssai {0}",
  P.VMUL: "ee.vmul.{t} {x}, {0}, {1}", P.VADDS: "ee.vadds.{t} {x}, {0}, {1}", P.VSUBS: "ee.vsubs.{t} {x}, {0}, {1}",
  P.VMIN: "ee.vmin.{t} {x}, {0}, {1}", P.VMAX: "ee.vmax.{t} {x}, {0}, {1}", P.VSL32: "ee.vsl.32 {x}, {0}", P.VSR32: "ee.vsr.32 {x}, {0}",
  P.VCMP_LT: "ee.vcmp.lt.{t} {x}, {0}, {1}", P.VCMP_EQ: "ee.vcmp.eq.{t} {x}, {0}, {1}", P.ANDQ: "ee.andq {x}, {0}, {1}",
  P.ORQ: "ee.orq {x}, {0}, {1}", P.XORQ: "ee.xorq {x}, {0}, {1}", P.AMAC: "ee.vmulas.{t}.accx {0}, {1}",
  P.QMAC: "ee.vmulas.{t}.qacc {0}, {1}", P.QSMAC: "ee.vsmulas.{t}.qacc {0}, {1}, {2}"}
WITH_LOAD = {**dict.fromkeys((P.VADDS, P.VSUBS, P.VMUL, P.VMIN, P.VMAX, P.QSMAC), True), P.AMAC: False, P.QMAC: False}
SAME_LANES, ACC_IN_OPS, SAR_OPS = {op for op, a in ASM.items() if "{x}, {0}" in a}, {P.AMAC, P.QMAC, P.QSMAC}, {P.VMUL, P.VSL32, P.VSR32}

def _native(u:UOp): return u.body.arg.code if u.op is Ops.CALL and u.body.op is Ops.NATIVE else None
def _is_pie(u:UOp) -> bool: return isinstance(_native(u), P)
def _const_val(u:UOp):
  while u.op is Ops.CAST and u.src[0].op is Ops.CONST: u = u.src[0]
  return u.arg if u.op is Ops.CONST else None

def _is_aligned16(off:UOp, itemsize:int, nbytes:int=16) -> bool:
  def f(u:UOp) -> int:
    if (c:=_const_val(u)) is not None: return int(c)
    if u.op is Ops.ADD: return math.gcd(*(f(x) for x in u.src))
    return f(u.src[0])*f(u.src[1]) if u.op is Ops.MUL else f(u.src[0])<<int(_const_val(u.src[1]) or 0) if u.op is Ops.SHL else \
           f(u.src[0]) if u.op is Ops.CAST else 1
  return f(off.get_idx().simplify()) % (nbytes // itemsize) == 0

def _pie_ins(op:PIEOps, *operands:UOp, dtype:DType=VOID, after:tuple[UOp, ...]=(), lanes:int|None=None) -> UOp:
  sh: Any = () if op in {P.AREAD, P.QREAD_I32, P.SSAI, P.AZERO, P.AMAC, P.ALOAD, P.QZERO, P.QINIT, P.QMAC, P.QSMAC} or dtype not in SIMD_INTS else \
            (lanes,) if lanes is not None else (1,) if op in {P.VLDBC, P.VZERO} else \
            (max((x.max_numel() for x in operands if x.shape), default=LANES_BYTES//dtype.itemsize),) if op in SAME_LANES else \
            (LANES_BYTES // dtype.itemsize,)
  return UOp.native(op, dtype=dtype, shape=sh).call(*(operands or (NOTHING,)), *((NOTHING,) if operands else ()), *after)

def _pie_operands(x:UOp) -> list[UOp]: return list(itertools.takewhile(lambda u: u.without_after is not NOTHING, x.src[1:]))
def _ssai(n:int) -> UOp: return _pie_ins(P.SSAI, C(n, I32), dtype=I32)
def _sum_op(kind:int, *args:UOp, after:tuple[UOp, ...]=(), dtype:DType=I64, shape:tuple[int, ...]=(), extra:Any=None) -> UOp:
  return UOp.native(("sum", kind, extra), dtype=dtype, shape=shape).call(*(args or (NOTHING,)), *((NOTHING,) if args else ()), *after)
def _is_zero(u:UOp) -> bool: return _const_val(u) == 0 or (u.op is Ops.STACK and all(_const_val(x) == 0 for x in u.src))

Place = tuple[tuple[UOp, frozenset[UOp], UOp], int, UOp]
Products = dict[UOp, tuple[UOp, UOp, DType]]
Work = tuple[int, list[tuple[bool, tuple[UOp, ...]]], dict[UOp, set[UOp]], DType, int]

def _flatten_add(u:UOp, inner:set[UOp]|None=None) -> list[UOp]:
  out, st = [], [u]
  while st:
    if (cur:=st.pop()).op is Ops.ADD and (cur is u or inner is None or cur in inner): st.extend((cur.src[1], cur.src[0]))
    else: out.append(cur)
  return out

def _offset(off:UOp) -> tuple[frozenset[UOp], int]:
  ts = _flatten_add(off)
  return frozenset(t for t in ts if _const_val(t) is None), sum(int(_const_val(t) or 0) for t in ts)
def _all_true(*conds:UOp) -> UOp:
  return functools.reduce(operator.and_, dedup(c for c in conds if _const_val(c) is not True) or [C(True, dtypes.bool)])

def _walk(root:UOp, stop) -> Iterator[UOp]:
  seen, st = set[UOp](), [root]
  while st:
    if (cur:=st.pop()) not in seen and not stop(cur): seen.add(cur); yield cur; st.extend(cur.src)  # noqa: E702
def _has_load(u:UOp) -> bool: return any(x.op is Ops.LOAD for x in _walk(u, lambda x: x.op is Ops.RANGE))

def _place(p:UOp, lane:int, conds:tuple[UOp, ...]) -> Place:
  buf, p_off = p.src[0].src[:2] if p.src[0].op is Ops.INDEX else p.src[:2]
  terms, const = _offset(off:=p_off.get_idx())
  return (buf, terms, _all_true(p_off.get_valid(), *conds)), const+lane, off+C(lane, I32) if lane else off

def _address(u:UOp) -> Place|None:
  if _bound_tag(u) is not None: u = u.src[1]
  lane, ld = (_const_val(u.src[1]), u.src[0]) if u.op is Ops.INDEX else (0, u)
  return _place(ld.src[0], lane, ld.src[2:]) if lane is not None and ld.op is Ops.LOAD and \
         (len(ld.src) == 1 or _is_zero(ld.src[1])) and ld.src[0].op in {Ops.INDEX, Ops.SHRINK} else None

def _in_a_row(at:list[Place]) -> tuple[UOp, int]|None:
  (buf, terms, _), first, idx = at[0]
  cond, free = at[-1][0][2], next(i for i, a in enumerate(at) if a[0][2] is at[-1][0][2])
  if any(a[0][0] is not buf or not (a[0][2] is cond if i >= free else _const_val(a[0][2]) is True) for i, a in enumerate(at)): return None
  r = cond.src[0] if cond.op is Ops.CMPLT and cond.src[0].op is Ops.RANGE and _const_val(cond.src[1]) == 1 else None
  def sub0(u:UOp) -> UOp: return u.const_like(0) if u is r else u.replace(src=tuple(sub0(s) for s in u.src)) if r in u.ranges else u
  def at_s(x:UOp) -> tuple[frozenset[UOp], int]: return _offset(sub0(x).simplify() if r is not None else x)
  start = at_s(idx)
  return (cond, free) if all(a[0][1] == terms and a[1] == first+i or i >= free and at_s(a[2]) == (start[0], start[1]+i)
                             for i, a in enumerate(at)) else None

def _inverted(u:UOp) -> UOp|None:
  if (c:=_const_val(u)) is not None: return C(~c, u.dtype) if isinstance(c, int) and u.dtype in dtypes.sints else None
  return u.src[0] if u.op is Ops.XOR and _const_val(u.src[1]) == -1 else None

def _min_max(u:UOp) -> tuple[PIEOps, tuple[UOp, ...]]|None:
  if u.op is Ops.MAX: return P.VMAX, u.src
  if u.op is Ops.XOR and (x:=_inverted(u)) is not None and (m:=_min_max(x)) is not None and m[0] is P.VMAX:
    return (P.VMIN, srcs) if len(srcs:=tuple(y for s in m[1] if (y:=_inverted(s)) is not None)) == 2 else None
  return ((P.VMIN if c.src[0] is u.src[1] else P.VMAX), u.src[1:]) if u.op is Ops.WHERE and (c:=u.src[0]).op is Ops.CMPLT and \
         set(c.src) == set(u.src[1:]) else None

def _bound_tag(u:UOp) -> tuple[int, int]|None:
  return (int(code[1]), int(code[2])) if isinstance(code:=_native(u), tuple) and code[0] == "bound" else None

@functools.lru_cache(maxsize=8192)
def _limits(u:UOp) -> tuple[int, int]:
  if (b:=_bound_tag(u)) is not None: return b
  if u.op is Ops.INDEX and u.src[0].op is Ops.LOAD: return _limits(u.src[0])
  if u.op is Ops.CAST and dtypes.is_int(u.src[0].dtype) and u.dtype.min <= (x:=_limits(u.src[0]))[0] and x[1] <= u.dtype.max: return x
  if u.op is Ops.STACK and u.dtype in SIMD_INTS: return min((ls:=[_limits(x) for x in u.src]))[0], max(x[1] for x in ls)
  if u.op is Ops.LOAD and (p:=u.src[0]).op in {Ops.INDEX, Ops.SHRINK}:
    if p.op is Ops.INDEX and p.src[0].op is Ops.AFTER:
      if _native(rd:=p.src[0].src[1]) is P.QREAD_I32: return -(bnd:=int(_const_val(_pie_operands(rd)[-1]))), bnd
      if isinstance(c:=_native(rd), tuple) and c[:2] == ("sum", 12): return -(bnd:=int(_const_val(rd.src[4]))), bnd
    if p.buf_uop.op is Ops.PARAM and (vv:=p.buf_uop.arg.vmin_vmax) is not None:
      lo, hi = int(vv[0]), int(vv[1])
      return (min(lo, (al:=_limits(u.src[1]))[0]), max(hi, al[1])) if len(u.src) > 1 else (lo, hi)
  if (m:=_min_max(u)) is not None:
    (a, ha), (c, hc), f = _limits(m[1][0]), _limits(m[1][1]), min if m[0] is P.VMIN else max
    return f(a, c), f(ha, hc)
  lo, hi = int(u.vmin), int(u.vmax)
  if u.op in {Ops.ADD, Ops.SUB, Ops.MUL} and dtypes.is_int(u.dtype):
    (la, ha), (lb, hb) = _limits(u.src[0]), _limits(u.src[1])
    xs = (la+lb, ha+hb) if u.op is Ops.ADD else (la-hb, ha-lb) if u.op is Ops.SUB else (la*lb, la*hb, ha*lb, ha*hb)
    if u.dtype.min <= min(xs) and max(xs) <= u.dtype.max: return max(lo, min(xs)), min(hi, max(xs))
  if u.op in {Ops.SHL, Ops.SHR} and dtypes.is_int(u.dtype) and isinstance(sh:=_const_val(u.src[1]), int) and 0 <= sh < u.dtype.bitsize:
    la, ha = _limits(u.src[0])
    xs = (la << sh, ha << sh) if u.op is Ops.SHL else (la >> sh, ha >> sh)
    if u.dtype.min <= xs[0] and xs[1] <= u.dtype.max: return max(lo, xs[0]), min(hi, xs[1])
  return lo, hi

def _widened(u:UOp) -> UOp:
  while _bound_tag(u) is not None or (u.op is Ops.CAST and dtypes.is_int(u.src[0].dtype) and can_lossless_cast(u.src[0].dtype, u.dtype)):
    u = u.src[1] if _bound_tag(u) is not None else u.src[0]
  return u

def _small(u:UOp) -> UOp:
  if (u:=_widened(u)).dtype not in SUMS or u.op is Ops.CONST: return u
  if u.op is Ops.WHERE:
    a, b = (_small(x) for x in u.src[1:])
    if _const_val(b) == 0 and a.dtype in SMALL_INTS: return u.src[0].alu(Ops.WHERE, a, C(0, a.dtype))
    if _const_val(a) == 0 and b.dtype in SMALL_INTS: return u.src[0].alu(Ops.WHERE, C(0, b.dtype), b)
  if not _has_load(u): return u
  ld = u.src[0] if u.op is Ops.INDEX and u.src[0].op is Ops.LOAD else u
  if ld.op is Ops.LOAD and ld.src[0].buf_uop.op is Ops.PARAM: return u
  lo, hi = _limits(u)
  return next((u.cast(t) for t in (I8, I16) if t.min <= lo and hi <= t.max), u)

def _extract_widening_mul(u:UOp) -> tuple[UOp, UOp, DType]|None:
  gate, m = (u.src[0], _widened(u.src[1])) if (u:=_widened(u)).op is Ops.WHERE and _const_val(u.src[2]) == 0 and _widened(u.src[1]).op is Ops.MUL \
            else (None, u)
  shl = _const_val(m.src[1]) if m.op is Ops.SHL else None
  if (m.op is Ops.MUL or shl is not None and shl < 15) and m.dtype in {I8, I16, I32, I64}:
    a, b = m.src if shl is None else (m.src[0], C(1 << int(shl), m.dtype))
    a, b = _small(a if gate is None else gate.alu(Ops.WHERE, a, C(0, a.dtype))), _small(b)
  else: a, b = _small(m), C(1, I32)
  consts, kinds = [c for x in (a, b) if (c:=_const_val(x)) is not None], {x.dtype for x in (a, b) if _const_val(x) is None}
  if not kinds or not kinds <= SMALL_INTS: return None
  dt = next((t for t in (I8, U8, I16, U16) if all(can_lossless_cast(k, t) for k in kinds) and all(t.min <= c <= t.max for c in consts)), None)
  return None if dt is None else (C(int(c), dt) if (c:=_const_val(a)) is not None else a.cast(dt),
                                  C(int(c), dt) if (c:=_const_val(b)) is not None else b.cast(dt), dt)

def _bound(a:UOp, b:UOp) -> int: return prod(max(abs(x) for x in _limits(u)) for u in (a, b))
# QACC lane widths (20-bit signed for int8, 40-bit signed for int16); worst product is dt.min**2 (2^14 / 2^30):
#   31 = (2^19-1)//2^14 (exact i32), 63 = (2*(2^19-1)-127)//2^14 (narrow_out saturating), 511 = (2^39-1)//2^30 (int16)
def _qacc_bound(dt:DType) -> int: return (1 << ({I8: 20, I16: 40}[dt] - 1)) - 1
def _stays_bound(dt:DType, sh:int, lo:int, hi:int, acc_dt:DType, addend:int) -> int:
  return -1 if abs(addend) > (m:=_qacc_bound(dt)) else min(2*m - (hi << sh), 2*m + 1 + ((lo+1) << sh), int(acc_dt.max)) \
         if dt == I8 and 0 <= sh <= 12 and hi << sh <= m and (-(lo+1) << sh) <= m+1 else min(m, int(acc_dt.max))

def _clamped(u:UOp) -> tuple[UOp, int, int]|None:
  if u.op is not Ops.CAST or (dt:=u.dtype) not in {I8, I16} or u.src[0].dtype not in SUMS: return None
  x, lim = u.src[0], dict[PIEOps, int]()
  while (m:=_min_max(x)) is not None and m[0] not in lim and len(c:=[y for y in m[1] if _const_val(y) is not None]) == 1:
    lim[m[0]], x = int(_const_val(c[0])), m[1][m[1][0] is c[0]]
  lo, hi = _limits(x)
  lo, hi = lim.get(P.VMAX, max(lo, dt.min) if lo >= dt.min else dt.min-1), lim.get(P.VMIN, hi)
  return (x, max(lo, dt.min) if P.VMAX not in lim else lo, min(hi, dt.max)) if dt.min <= lo and hi <= dt.max else None

def _shifted(x:UOp) -> tuple[UOp, int]:
  return (x.src[0], int(by)) if x.op is Ops.SHR and (by:=_const_val(x.src[1])) is not None else (x, 0)

def _sum_fits(s:UOp, nodes:Iterable[UOp]) -> bool:
  if (bound:=prod(r.vmax+1 for r in s.src[1:])*max(abs(x) for x in _limits(s.src[0]))) <= _qacc_bound(I8): return True
  for u in nodes:
    if (c:=_clamped(u)) is not None: (y, sh), lo, hi = _shifted(c[0]), *c[1:]
    elif u.op is Ops.MUL and u.src[0].op is Ops.CAST and isinstance(f:=_const_val(u.src[1]), float) and f > 0 and (n:=-math.log2(f)).is_integer():
      y, sh, lo, hi = u.src[0].src[0], int(n), int(I8.min), int(I8.max)
    else: continue
    if s in (ts:=_flatten_add(y)):
      addend = sum(max(abs(x) for x in _limits(t)) for t in ts if t is not s)
      return bound + addend <= _stays_bound(I8, sh, lo, hi, s.dtype, addend)
  return False
def qacc_limit(dt:DType, sums:list[UOp], nodes:Iterable[UOp]) -> int:
  """how many products a lane of QACC takes. More if the sums are known to be small, or if one instruction reads, shifts and clamps them"""
  if dt == I8 and not all(_sum_fits(s, nodes) for s in sums if s.arg[0] is Ops.ADD and s.dtype in SUMS): return _qacc_bound(dt) // int(dt.min)**2
  return _stays_bound(dt, 0, int(dt.min), int(dt.max), I64, 0) // int(dt.min)**2

def _cut(x:UOp, lo:int, hi:int) -> UOp:
  y = (x < C(lo, x.dtype)).where(C(lo, x.dtype), x) if lo > x.dtype.min else x
  return (C(hi, x.dtype) < y).where(C(hi, x.dtype), y) if hi < x.dtype.max else y
def _in_type(x:UOp, lo:int, hi:int, dt:DType) -> UOp:
  if (c:=_const_val(x)) is not None: return C(max(lo, min(hi, int(c))), dt)
  if lo <= (at:=_limits(x))[0] and at[1] <= hi: return w.cast(dt) if can_lossless_cast((w:=_widened(x)).dtype, dt) else x.cast(dt)
  return (y:=x.alu(Ops.MAX, C(lo, x.dtype))).alu(Ops.CMPLT, top:=C(hi, x.dtype)).alu(Ops.WHERE, y, top).cast(dt)

def _pack_qinit(lanes:Sequence[UOp], add:int, dt:DType, slots:itertools.count) -> tuple[UOp, ...]:
  n, is40 = LANES_BYTES//dt.itemsize, dt != I8
  padded = [*lanes, *[C(0, I32)]*(n - len(lanes))]
  if all(_const_val(x) is not None for x in padded):
    vals, words = [int(_const_val(x)) + add for x in padded], [0]*10
    for h in range(2):
      ps = [p for v in vals[h*(n//2):(h+1)*(n//2)] for p in ((v&0xfffff, (v>>20)&0xfffff) if is40 else (v&0xfffff,))]
      for i, idx in enumerate((*range(h*4, h*4+4), 8+h)):
        words[idx] = functools.reduce(operator.or_, [((x<<at) if (at:=20*j-32*i)>=0 else (x>>-at))&0xffffffff
                                                     for j, x in enumerate(ps) if -20 < 20*j-32*i < 32], 0)
    return tuple(C(w, U32) for w in words)
  buf, sts, c20, cm = UOp.placeholder((12,), U32, next(slots), AddrSpace.LOCAL), list[UOp](), C(20, I32), C(0xfffff, I32)
  for h in range(2):
    pu = [p for x in padded[h*(n//2):(h+1)*(n//2)] for xv in (x.cast(I32) if x.dtype != I32 else x,)
          for lo in ((xv & cm) + C(add & 0xfffff, I32),)
          for p in ((lo & cm).cast(U32), *((((xv >> c20) + C(add >> 20, I32) + (lo >> c20)) & cm).cast(U32),)*is40)]
    for i, idx in enumerate((*range(h*4, h*4+4), 8+h)):
      sts.append(buf.index(C(idx, I32)).store(functools.reduce(operator.or_, [
        p<<C(at, U32) if (at:=20*j-32*i)>=0 else p>>C(-at, U32) for j, p in enumerate(pu) if -20 < 20*j-32*i < 32])))
  return (buf.after(UOp.group(*sts)).index(C(0, I32)),)

# ***** 2. Pre-ISEL Pure UOp Canonicalization (0 PIEOps -> SINK rules == 0) *****

def _operand(lanes:Sequence[UOp]) -> UOp:
  return lanes[0] if all(u is lanes[0] for u in lanes) and (_const_val(lanes[0]) is not None or lanes[0].dtype == dtypes.bool) else UOp.stack(*lanes)

def _same_operation(s:UOp) -> UOp|None:
  if len(s.src) < 4 or (x:=s.src[0]).op not in GroupOp.ALU|{Ops.CAST, Ops.BITCAST} or all(u is x for u in s.src): return None
  if len({(u.op, u.dtype, u.arg, *[y.dtype for y in u.src]) for u in s.src}) > 1 or any(_const_val(u) is not None for u in s.src): return None
  return x.replace(src=tuple(_operand(xs) for xs in zip(*[u.src for u in s.src])))

pm_lanes = PatternMatcher([(UPat(Ops.STACK, name="s"), _same_operation)])
def _merged(lanes:Sequence[UOp]) -> UOp: return graph_rewrite(_operand(lanes), pm_lanes, name="lanes", bottom_up=True)
@functools.lru_cache(maxsize=8192)
def _can_vec(v:UOp) -> bool:
  return not v.shape or all(_is_pie(x) for x in _walk(_reg(graph_rewrite(v, pm_isel, name="check", bottom_up=True)),
                                                      lambda x: not x._shape or x.op is Ops.NATIVE))

def _acc_lane(u:UOp) -> tuple[UOp, int]|None:
  lane = 0
  while u.op in {Ops.AFTER, Ops.INDEX}:
    if u.op is Ops.INDEX:
      if (c:=_const_val(u.src[1])) is None: return None
      lane += int(c)
    u = u.src[0]
  return (u, lane) if u.op is Ops.BUFFER and u.addrspace is AddrSpace.REG and u.dtype in SIMD_INTS | SUMS else None

def _runs(at:Iterable[int], *sizes:int) -> Iterator[list[int]]:
  todo = sorted(at)
  while todo:
    if size:=next((c for c in sizes if todo[:c] == list(range(todo[0], todo[0]+c))), 0): yield todo[:size]
    todo = todo[max(size, 1):]

def _parts(bounds:list[int], most:int) -> list[list[int]]:
  ret, total = list[list[int]](), 0
  for i, b in enumerate(bounds):
    if not ret or (total:=total+b) > most: ret.append([]); total = b  # noqa: E702
    ret[-1].append(i)
  return ret

def _place_fn(nodes:list[UOp]):
  fixed = {c for c, k in collections.Counter(u.src[0] for u in nodes if u.op is Ops.WHERE).items() if k >= 8}
  places, numbers = dict[UOp, tuple[int, int|None]](), dict[Any, int]()
  def place(u:UOp) -> tuple[int, int|None]:
    if (ret:=places.get(u)) is not None: return ret
    what: Any = u
    where: int|None = None
    if u in fixed: pass
    elif (at:=_address(u)) is not None and not any(_has_load(t) for t in at[0][1]): what, where = at[:2]
    elif u.op is Ops.LOAD and u.src[0].op is Ops.INDEX and (nw:=place(u.src[0].src[1]))[1] is not None:
      what, where = (u.op, u.src[0].src[0], nw[0], *u.src[1:]), nw[1]
    elif u.op in GroupOp.ALU | {Ops.CAST, Ops.BITCAST}:
      srcs = sorted((place(x) for x in u.src), key=lambda x: (x[0], x[1] or 0)) if u.op in GroupOp.Commutative else [place(x) for x in u.src]
      if (where:=next((p for _, p in srcs if p is not None), None)) is not None:
        what = (u.op, u.arg, u.dtype, tuple((k, None if p is None else p-where) for k, p in srcs))
    places[u] = ret = (numbers.setdefault(what, len(numbers)), where)
    return ret
  return place

def _gather_op(lanes:Sequence[UOp], dt:DType) -> UOp: return UOp.native(("gather",), dtype=dt, shape=(len(lanes),)).call(*lanes)
def _pack_pair_stacks(products:list[tuple[UOp, UOp]], dt:DType) -> tuple[UOp, UOp]|None:
  zeros = (C(0, dt),) * (LANES_BYTES // dt.itemsize - len(products))
  sa, sb = (_merged(tuple(p[k] for p in products) + zeros) for k in (0, 1))
  ca, cb = _can_vec(sa), _can_vec(sb)
  return None if not ca and not cb else (sa if ca else _gather_op((*(p[0] for p in products), *zeros), dt),
                                         sb if cb else _gather_op((*(p[1] for p in products), *zeros), dt))

def _work_accx(place, u:UOp, products:Products) -> Iterator[Work]:
  groups: dict[tuple, dict[int, UOp]] = {}
  for t, (a, b, dt) in products.items():
    (ka, pa), (kb, pb) = place(a), place(b)
    if pa is not None and (pb is not None or _const_val(b) is not None):
      groups.setdefault((dt, ka, kb, None if pb is None else pa-pb), {}).setdefault(pa, t)
  vecs = [((False, v), [g[i] for i in run], sum(_bound(*p) for p in pairs)) for (dt, *_), g in groups.items()
          for run in _runs(g, LANES_BYTES//dt.itemsize, LANES_BYTES//dt.itemsize//2)
          if (v:=_pack_pair_stacks(pairs:=[products[g[i]][:2] for i in run], dt)) is not None]
  for part in _parts([x[2] for x in vecs], _qacc_bound(I16)):
    yield 0, [vecs[i][0] for i in part], {u: {t for i in part for t in vecs[i][1]}}, I16, sum(vecs[i][2] for i in part)

def _work_qacc(place, sums:dict[UOp, Products], dt:DType) -> Iterator[Work]:
  n, alike, used = LANES_BYTES // dt.itemsize, dict[tuple, dict[int, tuple[UOp, dict[tuple, UOp]]]](), set[UOp]()
  for u, ps in sums.items():
    products = {t: m[:2] for t, m in ps.items() if m[2] == dt}
    for moving in ((0, 1), (0,), (1,)):
      at = {t: tuple(place(x) if k in moving else (x, 0) for k, x in enumerate(m)) for t, m in products.items()}
      if not at or any(p is None for a in at.values() for _, p in a): continue
      lane = min(p for a in at.values() if (p:=a[moving[0]][1]) is not None)
      keyed = {tuple((x, (p or 0) - lane*(k in moving)) for k, (x, p) in enumerate(a)): t for t, a in at.items()}
      if len(keyed) == len(products): alike.setdefault((moving, u.dtype, frozenset(keyed)), {})[lane] = (u, keyed)
  for g in alike.values():
    for run in _runs((lane for lane, (u, _) in g.items() if u not in used), n, n//2):
      lanes, macs = {k: [sums[g[i][0]][g[i][1][k]][:2] for i in run] for k in g[run[0]][1]}, dict[tuple, tuple[bool, tuple[UOp, ...]]]()
      for side in (0, 1):
        common: dict[Any, dict[int, tuple]] = {}
        for k, pairs in lanes.items():
          if k not in macs and all(p[side] is pairs[0][side] for p in pairs) and (ww:=place(pairs[0][side]))[1] is not None:
            common.setdefault(ww[0], {})[ww[1]] = k
        for c in common.values():
          for block in _runs(c, *range(n, 4, -1)):
            sx = tuple(lanes[c[i]][0][side] for i in block)
            s_m = _merged(sx) if len(block) == n else UOp.stack(*sx)
            if len(block) < n and _isel_row(s_m) is None: continue
            scalars = s_m if _can_vec(s_m) else _gather_op((*sx, *(C(0, dt),)*(n - len(sx))), dt)
            vecs = [_merged(tuple(p[1-side] for p in lanes[c[i]]) + (C(0, dt),)*(n - len(run))) for i in block]
            if all(_can_vec(v) for v in vecs): macs |= {c[i]: (True, (v, scalars, C(sel, I32))) for sel, (i, v) in enumerate(zip(block, vecs))}
      for k, pairs in lanes.items():
        if k not in macs and (v:=_pack_pair_stacks(pairs, dt)) is not None: macs[k] = (False, v)
      if len(macs) * 2 < len(lanes): continue
      used |= {g[i][0] for i in run}
      keys, bounds = list(macs), [max(_bound(*p) for p in lanes[k]) for k in macs]
      for part in _parts(bounds, _qacc_bound(dt)):
        yield 10, [macs[keys[i]] for i in part], {g[i][0]: {g[i][1][keys[k]] for k in part} for i in run}, dt, sum(bounds[i] for i in part)

def _acc_chain(kind:int, init_u:UOp, macs:list[tuple[bool, tuple[UOp, ...]]]) -> UOp:
  return functools.reduce(lambda acc, m: _sum_op(kind + 1, acc, *m[1], extra=m[0]), macs, init_u)
def _after_deps(u:UOp) -> tuple[UOp, ...]:
  return tuple(x for c in _walk(u.src[0], lambda x: x.op not in {Ops.INDEX, Ops.AFTER}) if c.op is Ops.AFTER for x in c.src[1:])

def _make_read(work:Work, acc:UOp, slots:itertools.count, times:int=1) -> tuple[UOp, list[UOp]]:
  kind, _, done, dt, bound = work
  out = next(iter(done)).dtype
  if kind == 0: return (rd:=_sum_op(2, acc, dtype=I64 if out == I64 else I32)), [rd.cast(out)]
  buf = UOp.placeholder((LANES_BYTES//dt.itemsize,), at:=I64 if dt == I16 and out == I64 else I32, next(slots), AddrSpace.LOCAL)
  rd = _sum_op(12, acc, buf.index(C(0, I32)), C(20 if dt == I8 else 40 if at == I32 else 64, I32), C(min(int(bound*times), I64.max), I64), dtype=VOID)
  return rd, [buf.after(rd).index(C(lane, I32)).load().cast(out) for lane in range(len(done))]

def _acc_loop(u:UOp, ts:set[UOp], terms, stores, loads):
  if len(rest:=[t for t in terms[u] if t not in ts]) != 1 or rest[0].op is not Ops.LOAD or (k:=_acc_lane(rest[0].src[0])) is None: return None
  upd, ini = [x for x in stores[k] if x.src[1] is u], [x for x in stores[k] if x.src[1] is not u]
  return (k, upd[0], ini[0].src[1], [x for x in loads[k] if x is not rest[0]]) if len(upd) == len(ini) == 1 else None

def _try_qread_fuse(lane_nodes:dict[int, UOp], n:int, dt:DType, bound:int, users:dict[UOp, list[UOp]], slots:itertools.count, rem=None):
  casts: list[UOp] = []
  for l in range(n):
    cur = lane_nodes[l]
    while True:
      us = users.get(cur, [])
      if len(us) == 1 and us[0].op in {Ops.ADD, Ops.SHR, Ops.MAX, Ops.XOR}: cur = us[0]
      elif len(us) == 2 and {u.op for u in us} == {Ops.CMPLT, Ops.WHERE} and \
           (wh:=next(u for u in us if u.op is Ops.WHERE)).src[0] is next(u for u in us if u.op is Ops.CMPLT): cur = wh
      else: break
    if len(us) == 1 and us[0].op is Ops.CAST and us[0].dtype == dt: casts.append(us[0])
    else: return None
  if len(cl:=[x for c in casts if (x:=_clamped(c)) is not None]) != n: return None
  ys = [_shifted(x[0]) for x in cl]
  if not (len(shs:={y[1] for y in ys}) == len(los:={x[1] for x in cl}) == len(his:={x[2] for x in cl}) == 1): return None
  if not 0 <= (sh:=shs.pop()) <= (12 if dt == I8 else 24): return None
  def extra(y0:UOp, stop:UOp) -> list[UOp]|None:
    if y0 is stop: return []
    if y0.op is not Ops.ADD: return None
    l0, l1 = extra(y0.src[0], stop), extra(y0.src[1], stop)
    return l0 + [y0.src[1]] if l0 is not None else [y0.src[0]] + l1 if l1 is not None else None
  ex_list = [extra(y[0], lane_nodes[l]) for l, y in enumerate(ys)]
  if any(e is None for e in ex_list): return None
  adds = [(rem[l] if rem else []) + [t for t in e if not (rem and t in rem[l])] for l, e in enumerate(ex_list) if e is not None]
  c_add, v_add = [sum(int(v) for t in a if (v:=_const_val(t)) is not None) for a in adds], [[t for t in a if _const_val(t) is None] for a in adds]
  if len(set(c_add)) != 1 or any(len(v) > 1 for v in v_add): return None
  b_lanes, lo, hi, add, far = [v[0] if v else C(0, I32) for v in v_add], los.pop(), his.pop(), c_add[0], list[UOp]()
  addend = abs(add) + max(max(abs(x) for x in _limits(b)) for b in b_lanes)
  if bound + addend > _stays_bound(dt, sh, lo, hi, acc_dt:=ys[0][0].dtype, addend):
    # the addend can be any int32. Where the sum can wrap around, the lane starts with the distance to that: the sign of the result tells on which
    # side the sum is, and both sides are limits. All other lanes give the same if they start with what a lane holds. That is much to calculate for
    # a vector: if it is not outside of the innermost loop, the 32 bit sums are faster
    m, near = min(_qacc_bound(dt), int(I32.max)), bound + abs(add)
    if not (loops:=casts[0].ranges) or any(max(loops, key=lambda r: r.arg) in b.ranges for b in b_lanes): return None
    if acc_dt != I32 or max(near + abs(add), bound + (max(hi, -lo) << sh)) > m or 2*near + (max(hi, -lo) << sh) > I32.max: return None
    far = [(b < C(I32.min + near, I32)) | (C(I32.max - near, I32) < b) for b in b_lanes]
    if not _can_vec(_merged(far).cast(dt)): return None
    b_lanes = [f.where(b ^ C(I32.min, I32), _cut(b, -m - add, m - add)) for f, b in zip(far, b_lanes)]
  init_w = _pack_qinit(b_lanes, add, dt, slots) if addend or any(_const_val(b) != 0 for b in b_lanes) else ()
  def read(acc:UOp) -> tuple[UOp, dict[UOp, UOp]]:
    rd = _sum_op(13, acc, C(sh, I32), *(C(int(x), I32) for x in ((dt.min, dt.max) if far else (lo, hi))), dtype=dt, shape=(n,))
    xs = [rd.index(C(l, I32)) for l in range(n)]
    return rd, dict(zip(casts, [f.where((x < C(0, dt)).where(C(hi, dt), C(lo, dt)), _cut(x, lo, hi)) for f, x in zip(far, xs)] if far else xs))
  return init_w, read

def _try_loop_keep(stores, loads, terms, work:Work, slots:itertools.count, users:dict[UOp, list[UOp]]) -> dict[UOp, UOp]|None:
  kind, macs, done, dt, bound = work
  updates, inits, after_lds, scope = {}, {}, list[UOp](), tuple(next(iter(done)).ranges)
  for lane, (u, ts) in enumerate(done.items()):
    if (lp:=_acc_loop(u, ts, terms, stores, loads)) is None: return None
    updates[lp[1]], inits[lp[0]] = (lane, u), (lane, lp[2])
    after_lds += lp[3]
  outer = tuple(r for r in scope if all(r in x.ranges for x in after_lds))
  inner_r = tuple(r for r in scope if r not in outer)
  times = [int(r.vmax) + 1 for r in inner_r if isinstance(r.vmax, int)]
  if not after_lds or len(times) != len(inner_r): return None
  if kind == 10 and all(_const_val(inits[k][1]) == 0 for k in inits):
    by_a: dict[tuple[UOp, ...], dict[int, UOp]] = {}
    for ld in after_lds:
      if (k:=_acc_lane(ld.src[0])) is not None: by_a.setdefault(_after_deps(ld), {})[inits[k][0]] = ld
    if len(by_a) == 1 and len(lane_lds:=(item:=next(iter(by_a.items())))[1]) == len(done) and \
       (fused:=_try_qread_fuse(lane_lds, len(done), dt, bound*prod(times), users, slots)) is not None:
      init_u = _sum_op(10, *fused[0], after=outer)
      return {**{x: _acc_chain(10, init_u.after(*inner_r), macs) if lane == 0 else NOTHING for x, (lane, _) in updates.items()},
              **fused[1](init_u.after(*item[0]))[1]}
  if bound * prod(times) > _qacc_bound(dt): return None
  init_u, reads_by_a = _sum_op(kind, after=outer), dict[tuple[UOp, ...], list[UOp]]()
  subs = {x: _acc_chain(kind, init_u.after(*inner_r), macs) if lane == 0 else NOTHING for x, (lane, _) in updates.items()}
  for ld in after_lds:
    if (a_t:=_after_deps(ld)) not in reads_by_a: reads_by_a[a_t] = _make_read(work, init_u.after(*a_t), slots, prod(times))[1]
    lane, init_v = inits[_acc_lane(ld.src[0])]
    subs[ld] = reads_by_a[a_t][lane] if _const_val(init_v) == 0 else reads_by_a[a_t][lane] + init_v
  return subs

def _pre_isel_sink(ctx:itertools.count, sink:UOp) -> UOp|None:
  slots, nodes = ctx, list(sink.toposort())
  if any(isinstance(c:=_native(u), tuple) and c[0] == "sum" for u in nodes): return None
  users, stores, loads = dict[UOp, list[UOp]](), dict[tuple[UOp, int]|None, list[UOp]](), dict[tuple[UOp, int]|None, list[UOp]]()
  for u in nodes:
    if u.op is Ops.STORE: stores.setdefault(_acc_lane(u.src[0]), []).append(u)
    if u.op is Ops.LOAD: loads.setdefault(_acc_lane(u.src[0]), []).append(u)
    for x in u.src: users.setdefault(x, []).append(u)
  inner = {u for u, us in users.items() if u.op is Ops.ADD and u.dtype in SIMD_INTS | SUMS and len(us) == 1 and us[0].op is Ops.ADD}
  terms, sums_by_scope = dict[UOp, list[UOp]](), dict[frozenset[UOp], dict[UOp, Products]]()
  for u in nodes:
    if u.op is Ops.ADD and u.dtype in SIMD_INTS | SUMS and u not in inner:
      terms[u] = _flatten_add(u, inner)
      if prods:={t: m for t in terms[u] if not (t.op is Ops.LOAD and _acc_lane(t.src[0]) is not None) and (m:=_extract_widening_mul(t)) is not None}:
        sums_by_scope.setdefault(frozenset(u.ranges), {})[u] = prods
  subs, bounded = dict[UOp, UOp](), dict[tuple[UOp, int], tuple[int, tuple[UOp, ...]]]()
  if sums_by_scope:
    place = _place_fn(nodes)
    for _, sums in sorted(sums_by_scope.items(), key=lambda kv: -sum(len(ps) for ps in kv[1].values())):
      work: list[Work] = [w for u, ps in sums.items() for w in _work_accx(place, u, ps)]
      done_t = {u: {t for w in work for t in w[2].get(u, ())} for u in sums}
      left = {u: p for u, ps in sums.items() if (p:={t: m for t, m in ps.items() if t not in done_t[u]})}
      for dt in (I8, I16): work += _work_qacc(place, left, dt)
      kept_u, last_rd = set[UOp](), dict[int, UOp]()
      for w in work:
        if sum(1 for x in work if x[0] == w[0]) == 1 and not (set(w[2]) & kept_u):
          if (ls:=_try_loop_keep(stores, loads, terms, w, slots, users)) is not None: subs |= ls; kept_u |= set(w[2])  # noqa: E702
      many = [w for w in work if not (set(w[2]) & kept_u) and (w[0] == 0 or
              any(sum(1 if _const_val(sums[u][t][1]) == 1 else 2 for t in ts) >= 4 for u, ts in [next(iter(w[2].items()))]))]
      rest = {u: dict.fromkeys(terms[u]) for u in sums if u not in kept_u}
      for w in many:
        dep = (*next(iter(w[2])).ranges, *(() if w[0] not in last_rd else (last_rd[w[0]],)))
        if w[0] == 10 and (fused:=_try_qread_fuse(dict(enumerate(w[2])), len(w[2]), w[3], w[4], users, slots,
                                                  {l: [t for t in terms[u] if t not in ts] for l, (u, ts) in enumerate(w[2].items())})) is not None:
          last_rd[10], lanes_c = fused[1](_acc_chain(10, _sum_op(10, *fused[0], after=dep, extra=next(slots)), w[1]))
          subs |= lanes_c
          for u in w[2]: rest.pop(u, None)
          continue
        last_rd[w[0]], lanes = _make_read(w, _acc_chain(w[0], _sum_op(w[0], after=dep, extra=next(slots)), w[1]), slots)
        for (u, ts), val in zip(w[2].items(), lanes): rest[u] = {**{t: None for t in rest[u] if t not in ts}, val: None}
        for u in (w[2] if w[0] == 10 else ()):
          if u.dtype in SUMS and (lp:=_acc_loop(u, w[2][u], terms, stores, loads)) is not None and _const_val(lp[2]) == 0 and lp[3]:
            in_r = tuple(r for r in u.ranges if not all(r in x.ranges for x in lp[3]))
            if all(isinstance(r.vmax, int) for r in in_r):
              if (mb:=w[4]*prod(int(r.vmax)+1 for r in in_r)) <= I32.max//2: bounded[lp[0]] = (mb, in_r)
      subs |= {u: functools.reduce(operator.add, ts_u) for u, ts_u in rest.items() if list(ts_u) != terms[u]}
  nsink = sink.substitute(subs, name="group sums") if subs else sink
  if bounded and (bsubs:={ld: UOp.native(("bound", -bm[0], bm[0]), dtype=ld.dtype).call(ld) for ld in nsink.toposort()
                          if ld.op is Ops.LOAD and (k:=_acc_lane(ld.src[0])) in bounded and not (set(ld.ranges) & set((bm:=bounded[k])[1]))}):
    nsink = nsink.substitute(bsubs, walk=True, name="tag acc bounds")
  groups, st_subs = dict[Any, list[tuple[Place, UOp, UOp]]](), dict[UOp, UOp]()
  for st in (st for st in nsink.toposort() if st.op is Ops.STORE and st.src[0].op in {Ops.INDEX, Ops.SHRINK}):
    val, count = st.src[1], st.src[1].max_numel()
    vals = val.src if val.op is Ops.STACK else tuple(val.index(C(i, I32)) for i in range(count)) if count > 1 else (val,)
    lanes_s = [(_place(st.src[0], i, st.src[2:]), v, st) for i, v in enumerate(vals)]
    buf = lanes_s[0][0][0][0]
    whole = (sz:=len(vals)*vals[0].dtype.itemsize) >= LANES_BYTES//2 and sz % (LANES_BYTES//2) == 0 and \
            (sz >= LANES_BYTES or (len(st.src) > 2 and buf.op is not Ops.PARAM))
    if whole or buf.op is Ops.PARAM:
      groups.setdefault(st if whole else (buf, vals[0].dtype, frozenset(st.ranges)), []).extend(lanes_s)
  for lanes_s in groups.values():
    if (dt:=lanes_s[0][1].dtype) not in SIMD_INTS or len(lanes_s)*dt.itemsize % (LANES_BYTES//2): continue
    lanes_s.sort(key=lambda x: x[0][1])
    sts: list[UOp] = []
    for part in (lanes_s[i:i+LANES_BYTES//dt.itemsize] for i in range(0, len(lanes_s), LANES_BYTES//dt.itemsize)):
      ((buf, _, _), _, idx), at = part[0][0], [x[0] for x in part]
      if (row:=_in_a_row(at)) is None or not _can_vec(v:=_merged(tuple(x[1] for x in part))): break
      cnd = () if _const_val(row[0]) is True else (row[0], C(row[1]*dt.itemsize, I32))
      st_u = UOp.native(("vst", len(part)), dtype=VOID).call(buf.index(idx), v, *cnd)
      sts.append(st_u.after(*sts[-1:]) if sts else st_u)
    else: st_subs |= {**{x[2]: NOTHING for x in lanes_s}, lanes_s[0][2]: sts[-1]}
  if st_subs: nsink = nsink.substitute(st_subs, name="coalesce vector stores")
  if rem_st:={st: UOp.native(("vst", st.src[1].max_numel()), dtype=VOID).call(
                st.src[0].src[0].index(st.src[0].src[1].get_idx()), st.src[1],
                *(() if _const_val(c:=_all_true(st.src[0].src[1].get_valid(), *st.src[2:])) is True else (c, C(0, I32))))
              for st in nsink.toposort() if st.op is Ops.STORE and st.src[0].op in {Ops.INDEX, Ops.SHRINK} and st.src[1].shape and
              st.src[1].dtype in SIMD_INTS and st.src[1].max_numel()*st.src[1].dtype.itemsize in {LANES_BYTES, LANES_BYTES//2} and
              _can_vec(st.src[1])}:
    nsink = nsink.substitute(rem_st, name="single vector stores")
  if qr_idx:=[u for u in nsink.toposort() if u.op is Ops.INDEX and isinstance(c:=_native(u.src[0]), tuple) and c[:2] == ("sum", 13)]:
    qbufs = {q: (b:=UOp.placeholder((LANES_BYTES//q.dtype.itemsize,), q.dtype, next(slots), AddrSpace.LOCAL),
                 UOp.native(("vst", q.max_numel()), dtype=VOID).call(b.index(C(0, I32)), q)) for q in dedup(u.src[0] for u in qr_idx)}
    nsink = nsink.substitute({u: qbufs[u.src[0]][0].after(qbufs[u.src[0]][1]).index(u.src[1]).load() for u in qr_idx}, name="spill scalar qread")
  nsink = graph_rewrite(nsink, pm_clean_noops, name="clean noops")
  return None if nsink is sink else nsink

pm_clean_noops = PatternMatcher([
  (UPat(Ops.END, name="e"), lambda e: e.replace(src=(e.src[0], *[s for s in e.src[1:] if s is not NOTHING])) if NOTHING in e.src[1:] else None),
  (UPat(Ops.SINK, name="s"), lambda s: s.replace(src=tuple(x for x in s.src if x is not NOTHING)) if NOTHING in s.src else None)])
pm_pre_isel = PatternMatcher([(UPat(Ops.SINK, name="sink"), _pre_isel_sink)])

# ***** 3. Official Bottom-Up Instruction Selection (isel_matcher) *****

def _reg(x:UOp) -> UOp:
  return x if (c:=_const_val(x)) is None else _pie_ins(P.VLDBC, C(int(c), x.dtype), dtype=x.dtype) if c else _pie_ins(P.VZERO, dtype=x.dtype)
def _ins(op:PIEOps, *xs:UOp, dtype:DType|None=None) -> UOp:
  return _pie_ins(op, *map(_reg, xs), *((_ssai(0),) if op is P.VMUL else ()), dtype=dtype or xs[0].dtype)
def _shr(x:UOp, by:int) -> UOp: return _pie_ins(P.VMUL, x, _reg(C(1, x.dtype)), _ssai(by), dtype=x.dtype) if by else x
def _limit(v:UOp, lo:int, hi:int) -> UOp:
  w = _ins(P.VMAX, v, C(lo, v.dtype)) if lo != v.dtype.min else v
  return _ins(P.VMIN, w, C(hi, v.dtype)) if hi != v.dtype.max else w
def _consts(vals:Sequence[int], dt:DType) -> UOp:
  return _pie_ins(P.VCONST, *(C(c, dt) for c in (*vals, *[0]*(LANES_BYTES//dt.itemsize - len(vals)))), dtype=dt, lanes=len(vals))

def _isel_row(s:UOp) -> UOp|None:
  if (n:=len(s.src)) < 4 or (dt:=s.src[0].dtype) not in SIMD_INTS or n*dt.itemsize > LANES_BYTES: return None
  for count in dedup((n, LANES_BYTES//2//dt.itemsize)):
    if count > n or any(_const_val(u) != 0 for u in s.src[count:]): continue
    if len(at:=[a for u in s.src[:count] if (a:=_address(u)) is not None]) != count or (row:=_in_a_row(at)) is None: continue
    nb, ptr = count*dt.itemsize, at[0][0][0].index(at[0][2])
    al = nb in {LANES_BYTES, LANES_BYTES//2} and _is_aligned16(at[0][2], dt.itemsize, nb)
    if _const_val(row[0]) is True:
      return _pie_ins(P.VLD if nb == LANES_BYTES else P.VLD_L, ptr, dtype=dt, lanes=n) if al else \
             _pie_ins(P.VLD_LU if nb == LANES_BYTES//2 and n > count else P.VLD_U, ptr, C(nb-1, I32), dtype=dt, lanes=n)
    op = (P.VLD_GU, P.VLD_G)[al] if nb == LANES_BYTES else (P.VLD_LU, P.VLD_L)[al]
    return _pie_ins(op, row[0], C(row[1]*dt.itemsize, I32), ptr, dtype=dt, lanes=n)
  return None

def _isel_all_known(s:UOp) -> UOp|None:
  if len(s.src) < 4 or (dt:=(x:=s.src[0]).dtype) not in SIMD_INTS or len(s.src)*dt.itemsize > LANES_BYTES: return None
  if len(vals:=[int(c) for u in s.src if (c:=_const_val(u)) is not None]) == len(s.src): return _consts(vals, dt) if len(set(vals)) > 1 else None
  if any(u is not x for u in s.src): return None
  return _pie_ins(P.VLDBC, x.src[0] if x.op is Ops.LOAD and len(x.src) == 1 and x.src[0].op is Ops.INDEX and
                  _const_val(x.src[0].src[1].get_valid()) is True else x, dtype=dt)

def _isel_lookup(s:UOp) -> UOp|None:
  (n, dt), ps = (len(s.src), s.src[0].dtype), [u.src[0] for u in s.src if u.op is Ops.LOAD and (len(u.src) == 1 or _is_zero(u.src[1]))]
  if n < 4 or len(ps) != n or any(p.op is not Ops.INDEX or (tbl:=p.src[0]) is not ps[0].src[0] or tbl.op is not Ops.PARAM for p in ps): return None
  conds, limits = [_all_true(p.src[1].get_valid(), *u.src[2:]) for u, p in zip(s.src, ps)], [_limits(p.src[1].get_idx()) for p in ps]
  always, parts, step = all(_const_val(c) is True for c in conds), list[UOp](), 4//dt.itemsize
  if min(x[0] for x in limits) < 0 or (last:=max(x[1] for x in limits)) > I16.max or not (always or last < tbl.max_numel()): return None
  whole = w if n == 16 and last <= U8.max and _can_vec(w:=_merged(tuple(_in_type(p.src[1].get_idx(), 0, U8.max, U8) for p in ps))) else None
  for i in range(0, n, 8):
    at = _merged([_in_type(p.src[1].get_idx(), 0, I16.max, I16) for p in ps[i:i+8]]) if whole is None else \
         _pie_ins(P.VZIP8, whole, _pie_ins(P.VZERO, dtype=U8), *[C(1, I32)]*(i//8), dtype=I16)
    if whole is None and not _can_vec(at): return None
    los, his = (_pie_ins(P.VLDX, tbl.index(C(0, I32)), word:=_shr(at, step.bit_length()-1), C(k, I32), dtype=I32) for k in (0, 4))
    low = _pie_ins(P.VUNZIP16, los, his, word, dtype=I16, lanes=min(n, 8))
    high = _pie_ins(P.VUNZIP16, *(_pie_ins(P.VSR32, x, _ssai(16), dtype=I32) for x in (los, his)), dtype=I16, lanes=min(n, 8))
    half = at.alu(Ops.AND, C(step//2, I16)).alu(Ops.CMPEQ, C(step//2, I16)).alu(Ops.WHERE, high, low)
    parts.append(half if step == 2 else at.alu(Ops.AND, C(1, I16)).alu(Ops.CMPEQ, C(1, I16)).alu(Ops.WHERE, _shr(half, 8), half))
  v = parts[0] if step == 2 else _pie_ins(P.VUNZIP8, parts[0], parts[-1], dtype=dt, lanes=n)
  return v if always else _merged(conds).alu(Ops.WHERE, v, C(0, dt))

def _isel_two_kinds(s:UOp) -> UOp|None:
  if len(s.src) != 16 or s.dtype not in {I8, U8} or all(_const_val(x) is not None for x in s.src): return None
  return _pie_ins(P.VUNZIP8, *(_pie_ins(P.VZIP8, _reg(h), _reg(h), dtype=I16) for h in hs), dtype=s.dtype) \
         if all(map(_can_vec, hs:=[_merged(s.src[:8]), _merged(s.src[8:])])) else None

def _isel_limited_sum(u:UOp) -> UOp|None:
  if (dt:=u.dtype) not in {I8, I16} or not u.shape or (c:=_clamped(u)) is None or c[0].op not in {Ops.ADD, Ops.SUB}: return None
  srcs = [_in_type(x, int(dt.min), int(dt.max), dt) for x in c[0].src if dt.min <= (at:=_limits(_small(x)))[0] and at[1] <= dt.max]
  return _limit(_ins(P.VADDS if c[0].op is Ops.ADD else P.VSUBS, *srcs), *c[1:]) if len(srcs) == 2 else None

def _isel_fixed_point(u:UOp) -> UOp|None:
  if not u.shape or (found:=_clamped(u)) is None: return None
  (y, lo, hi), dt = found, u.dtype
  y, n = _shifted(y)
  if not 0 <= n <= (12 if dt == I8 else 24): return None
  if n == 0 and y.op is Ops.WHERE: return y.src[0].alu(Ops.WHERE, *(_in_type(x, lo, hi, dt) for x in y.src[1:]))
  terms, c = [t for t in _flatten_add(y) if _const_val(t) is None], sum(int(x) for t in _flatten_add(y) if (x:=_const_val(t)) is not None)
  prods = [m[:2] for t in terms if (m:=_extract_widening_mul(t)) is not None and can_lossless_cast(m[2], dt)]
  if not 0 < len(prods) == len(terms) <= 4 or (len(prods) == 1 and n == c == 0 and _const_val(prods[0][1]) == 1): return None
  if (bound:=sum(_bound(*m) for m in prods) + abs(c)) > _stays_bound(dt, n, lo, hi, y.dtype, c): return None
  args = [tuple(x.cast(dt) if (k:=_const_val(x)) is None else C(int(k), dt) for x in pr) for pr in prods]
  if not all(_can_vec(x) for pr in args for x in pr): return None
  k = n if c == 0 else min(n, (c & -c).bit_length()-1)
  if len(args) == 1 and (bound - abs(c) >> k) + 1 + abs(c >> k) <= dt.max:
    v = _pie_ins(P.VMUL, *map(_reg, args[0]), _ssai(k), dtype=dt)
    return _limit(_shr(_ins(P.VADDS, v, C(c >> k, dt)), n-k) if c else v, lo, hi)
  dep = (*u.ranges, *(x for pr in args for x in pr))
  acc = _pie_ins(P.QINIT, *_pack_qinit((), c, dt, itertools.count()), dtype=I64, after=dep) if c else _pie_ins(P.QZERO, dtype=I64, after=dep)
  for pair in args: acc = _pie_ins(P.QMAC, acc, *map(_reg, pair), dtype=I64)
  return _limit(_pie_ins(P.QREAD, acc, C(n, I32), dtype=dt), lo, hi)

def _isel_halves(u:UOp) -> UOp|None:
  dt, st, x, n = u.dtype, u.src[0].dtype, u.src[0], LANES_BYTES//2//u.dtype.itemsize
  if not dtypes.is_int(st) or st.itemsize <= dt.itemsize or not (dt.itemsize == 1 or st == I32): return None
  if u.shape not in {(n*2,), (n,)} or (u.shape == (n,) and dt.itemsize != 1): return None
  if st.itemsize > dt.itemsize*2:
    if (c:=_clamped(u)) is None: return None
    x = _in_type(c[0], *c[1:], I16)
  if u.shape == (n,): return _pie_ins(P.VUNZIP8, _reg(x), _reg(x), dtype=dt, lanes=n) if _can_vec(x) else None
  @functools.cache
  def sh(v:UOp, k:int) -> UOp:
    return v if not v._shape or v.op is Ops.CALL else _merged(v.src[k:k+n]) if v.op is Ops.STACK else v.replace(src=tuple(sh(s, k) for s in v.src))
  return _pie_ins(P.VUNZIP8 if dt.itemsize == 1 else P.VUNZIP16, *map(_reg, hs), dtype=dt) if all(map(_can_vec, hs:=(sh(x, 0), sh(x, n)))) else None

def _isel_sum(u:UOp) -> UOp|None:
  (a, b), (c, d) = (_limits(x) for x in u.src)
  if u.dtype.min <= (a+c if u.op is Ops.ADD else a-d) and (b+d if u.op is Ops.ADD else b-c) <= u.dtype.max:
    return _ins(P.VADDS if u.op is Ops.ADD else P.VSUBS, *u.src)
  if u.op is Ops.SUB or u.dtype != I32: return None
  *some, last = sorted(_flatten_add(u), key=lambda t: max(-(x:=_limits(t))[0], x[1]))
  x, y, top = _reg(functools.reduce(lambda x, y: x.alu(Ops.ADD, y), some)), _reg(last), _consts([I32.min]*4, I32)
  same = _ins(P.XORQ, _ins(P.ANDQ, _ins(P.XORQ, x, y), top), top)
  return _ins(P.XORQ, _ins(P.VADDS, _ins(P.XORQ, x, same), y), same)

def _flip(x:UOp) -> UOp:
  dt = {U8: I8, U16: I16, I8: U8, I16: U16}[x.dtype]
  return C(int(c)+dt.min, dt) if (c:=_const_val(x)) is not None else _ins(P.XORQ, x, C(min(dt.min, x.dtype.min), dt), dtype=dt)

def _mask(m:UOp, x:UOp) -> UOp:
  dt = {1: I8, 2: I16, 4: I32}[x.dtype.itemsize]
  if m.op is not Ops.STACK: return m.cast(dt) if m.shape else _pie_ins(P.VLDBC, m.where(C(-1, dt), C(0, dt)), dtype=dt)
  vals, some = [_const_val(c) for c in m.src], dedup(c for c in m.src if _const_val(c) is None)
  if len(some) > 1 or some and False in vals: return m.cast(dt)
  known = _consts([-1 if c else 0 for c in vals], dt)
  return _ins(P.ORQ, _mask(some[0], x), known) if some else known

def _isel_sum_call(c:UOp) -> UOp|None:
  if not isinstance(code:=_native(c), tuple): return None
  if code == ("gather",): return _pie_ins(P.VGATHER, *c.src[1:], dtype=c.dtype)
  if code[0] == "vst":
    ptr, val, *cond = c.src[1:]
    sz = int(code[1])*val.dtype.itemsize
    return _pie_ins(((P.VST_U, P.VST) if sz==LANES_BYTES else (P.VST_LU, P.VST_L))[_is_aligned16(ptr.src[1], val.dtype.itemsize, sz)],
                    *cond, ptr, _reg(val), dtype=VOID)
  if code[0] != "sum": return None
  kind, extra, args = code[1], code[2], _pie_operands(c)
  after = tuple(itertools.dropwhile(lambda u: u.without_after is not NOTHING, c.src[1:]))[1:]
  def ld(u:UOp, acc:UOp) -> UOp:
    if u.op is Ops.STACK and (v:=_isel_row(u) if _isel_row(u) is not None else _isel_all_known(u)) is not None and \
       _native(v) in {P.VLD, P.VLD_U, P.VLD_G, P.VLD_GU, P.VLD_L, P.VLD_LU, P.VLDBC}:
      return _pie_ins(_native(v), *_pie_operands(v), dtype=v.dtype, lanes=v.max_numel(), after=(acc,))
    return _reg(u)
  if kind == 0: return _pie_ins(P.AZERO, dtype=I64, after=after)
  if kind == 1: return _pie_ins(P.AMAC, args[0], ld(args[1], args[0]), ld(args[2], args[0]), dtype=I64, after=after)
  if kind == 2: return _pie_ins(P.AREAD, args[0], dtype=c.dtype, after=after)
  if kind == 10: return _pie_ins(P.QINIT, *args, dtype=I64, after=after) if args else _pie_ins(P.QZERO, dtype=I64, after=after)
  if kind == 11: return _pie_ins(P.QSMAC, args[0], ld(args[1], args[0]), _reg(args[2]), args[3], dtype=I64, after=after) if extra else \
                        _pie_ins(P.QMAC, args[0], ld(args[1], args[0]), ld(args[2], args[0]), dtype=I64, after=after)
  if kind == 12: return _pie_ins(P.QREAD_I32, *args[:4], dtype=VOID, after=after)
  if kind == 13:
    return _limit(_pie_ins(P.QREAD, args[0], args[1], dtype=c.dtype, lanes=c.max_numel(), after=after),
                  int(_const_val(args[2])), int(_const_val(args[3])))
  return None

_VEC, _INTS, BITS = tuple(SIMD_INTS), (I8, I16, I32), {Ops.AND: P.ANDQ, Ops.OR: P.ORQ, Ops.XOR: P.XORQ}
_A, _B, _C, _M = UPat.var("a"), UPat.var("b"), UPat.cvar("c").cast(), UPat.var("m", dtypes.bool)

pm_isel = PatternMatcher([
  (UPat(Ops.CALL, name="c"), _isel_sum_call),
  (UPat(Ops.STACK, name="s"), lambda s: s.src[0].src[0] if len(s.src) >= 4 and s.src[0].op is Ops.INDEX and
    len(s.src) == s.src[0].src[0].max_numel() and all(u.op is Ops.INDEX and u.src[0] is s.src[0].src[0] and _const_val(u.src[1]) == i and
    (isinstance(_native(u.src[0]), P) or (isinstance(c:=_native(u.src[0]), tuple) and c[:2] == ("sum", 13)))
    for i, u in enumerate(s.src)) else None),
  (UPat((Ops.WHERE, Ops.MAX, Ops.XOR), _VEC, name="u"), lambda u: None if not u.shape or (m:=_min_max(u)) is None else
   _ins(m[0], *m[1]) if u.dtype in _INTS else _flip(_ins(m[0], *map(_flip, m[1])))),
  (UPat(Ops.STACK, name="s"), _isel_all_known), (UPat(Ops.STACK, name="s"), _isel_row),
  (UPat(Ops.STACK, tuple(SMALL_INTS), name="s"), _isel_lookup), (UPat(Ops.STACK, name="s"), _isel_two_kinds),
  (UPat(Ops.CAST, (I8, I16), name="u"), _isel_limited_sum), (UPat(Ops.CAST, (I8, I16), name="u"), _isel_fixed_point),
  (UPat.var("a", _VEC).cast(name="m").cast(_VEC, name="u"), lambda u, m, a:
   a.cast(u.dtype) if u.shape and can_lossless_cast(a.dtype, m.dtype) else None),
  (UPat(Ops.CAST, _VEC, name="u"), lambda u: _isel_halves(u) if u.shape else None),
  (UPat((Ops.ADD, Ops.SUB), _INTS, name="u"), lambda u: _isel_sum(u) if u.shape else None),
  (UPat(Ops.MUL, tuple(SMALL_INTS), src=(_A, _B), name="u"), lambda u, a, b: _ins(P.VMUL, a, b) if u.shape else None),
  (UPat((Ops.SHL, Ops.SHR), I32, src=(_A, _C), name="u"), lambda u, a, c:
   _pie_ins(P.VSL32 if u.op is Ops.SHL else P.VSR32, _reg(a), _ssai(c.arg), dtype=I32) if u.shape and 0 <= c.arg < 32 else None),
  (UPat(tuple(BITS), _VEC, src=(_A, _B), name="u"), lambda u, a, b: _ins(BITS[u.op], a, b) if u.shape else None),
  (UPat(Ops.WHERE, _VEC, src=(_M, _A, UPat(Ops.CONST, arg=0).cast()), name="u"), lambda u, m, a:
   None if not u.shape else _mask(m, a) if _const_val(a) == -1 else _ins(P.ANDQ, a, _mask(m, a))),
  (UPat(Ops.WHERE, _VEC, src=(_M, _A, _B), name="u"), lambda u, m, a, b:
   _ins(P.XORQ, _ins(P.ANDQ, _ins(P.XORQ, a, b), _mask(m, a)), b) if u.shape else None),
  (UPat((Ops.AND, Ops.OR), src=(_A, _B), name="m").cast(_INTS, name="u"), lambda u, m, a, b:
   _ins(BITS[m.op], _mask(a, u), _mask(b, u)) if u.shape and a.dtype == dtypes.bool else None),
  (UPat(Ops.CMPNE, src=(_A, _B)).cast(_INTS, name="u"), lambda u, a, b:
   _ins(P.XORQ, m:=(a if _const_val(b) is True else a.alu(Ops.CMPEQ, b)).cast(u.dtype), _ins(P.VCMP_EQ, m, m)) if u.shape else None),
  (UPat((Ops.CMPLT, Ops.CMPEQ), src=(UPat.var("a", (I8, U8)), _B), name="m").cast(I16, name="u"), lambda u, m, a, b:
   _pie_ins(P.VZIP8, x:=_mask(m, a), x, dtype=I16) if u.shape else None),
  (UPat((Ops.CMPLT, Ops.CMPEQ), src=(UPat.var("a", (I16, U16, I32)), _B), name="m").cast((I8, I16), name="u"), lambda u, m, a, b:
   _isel_halves(m.cast(I16 if a.dtype.itemsize == 2 else I32).cast(u.dtype)) if u.shape and a.dtype.itemsize > u.dtype.itemsize else None),
  (UPat((Ops.CMPLT, Ops.CMPEQ), src=(_A, _B), name="m").cast(_INTS, name="u"), lambda u, m, a, b:
   _ins(P.VCMP_LT if m.op is Ops.CMPLT else P.VCMP_EQ, *((a, b) if a.dtype in _INTS else (_flip(a), _flip(b))), dtype=u.dtype)
   if u.shape and a.dtype in SIMD_INTS and a.dtype.itemsize == u.dtype.itemsize else None),
  (UPat((Ops.CAST, Ops.BITCAST), _VEC, src=(UPat.var("a", _VEC),), name="u"), lambda u, a:
   _ins(P.ORQ, a, a, dtype=u.dtype) if u.shape and a.dtype.itemsize == u.dtype.itemsize else None),
  (UPat(Ops.CAST, (I16, U16), src=(UPat.var("a", (I8, U8)),), name="u"), lambda u, a:
   _pie_ins(P.VZIP8, _reg(a), _ins(P.VCMP_LT, a, C(0, I8)) if a.dtype == I8 else _pie_ins(P.VZERO, dtype=U8), dtype=u.dtype) if u.shape else None),
])

# ***** 4. Register Allocation (Q + QACC + ACCX + SAR), SAR Dedup, Peephole Fusion & Pointer Auto-Inc *****

def _back_and_forth(uops:list[UOp]) -> dict[tuple, bool]:
  if any(u.op is Ops.PARAM and u.addrspace is AddrSpace.ALU or u.op is Ops.BACKEDGE for u in uops): return {}
  in_order = {r for u in uops if u.op is Ops.AFTER and any(x.op is Ops.STORE for x in u.src) for r in u.src[1:]}
  nest, ret, uses = list[UOp](), list[tuple[UOp, bool]](), dict[UOp, set[UOp]]()
  for u in uops:
    if u.op is Ops.INDEX and (buf:=u.src[0].buf_uop).op is Ops.PARAM:
      uses.setdefault(buf, set()).update(s for c in _walk(u.src[1], lambda x: x.op in {Ops.RANGE, Ops.LOAD}) for s in c.src if s.op is Ops.RANGE)
  for u in uops:
    if u.op is Ops.END:
      for _ in u.src[1:]:
        if nest: nest.pop()
    elif u.op is Ops.RANGE:
      sizes = [buf.max_numel()*buf.dtype.itemsize // prod(r.vmax+1 for r in nest if r in rs) for buf, rs in uses.items() if rs & {u, *nest}]
      if u.vmax < 4096 and u not in in_order and all(r.src[0].vmin == r.src[0].vmax for r in (u, *nest)) and sum(sizes) > DCACHE_BYTES and \
         any(u in rs and rs.isdisjoint(nest[-1:]) for rs in uses.values()):
        ret = [(r, inner) for r, inner in ret if r not in nest[:1]] + [(u, bool(nest))]
      nest.append(u)
  return {r.arg: inner for r, inner in ret}

MOVES = {**dict.fromkeys((P.VLD, P.VLD_U, P.VST), (-2048, 2032, 16)), **dict.fromkeys((P.VLD_L, P.VST_L), (-1024, 1016, 8))}
def _move(u:UOp, by:int) -> int:
  if (op:=_native(u)) is P.VLD_WITH:
    lo, hi, step = (16, 16, 16) if WITH_LOAD[P(int(_const_val(_pie_operands(u)[1])))] else (-512, 496, 16)
    return 16 if lo == 16 else by if lo <= by <= hi and by % step == 0 else 0
  lo, hi, step = (0, 127*u.dtype.itemsize, u.dtype.itemsize) if op is P.VLDBC else MOVES[op]
  return by if lo <= by <= hi and by % step == 0 else 0

def _move_pointers(uops:list[UOp]) -> list[UOp]:
  groups, moves, names = dict[Any, list[tuple[int, int]]](), dict[int, tuple[str, int, int, bool]](), itertools.count()
  for i, u in enumerate([*uops, NOTHING]):
    if u is NOTHING or u.op in {Ops.RANGE, Ops.END, Ops.IF, Ops.ENDIF, Ops.BARRIER}:
      for at in sorted((g for g in groups.values() if len(g) > 1), key=len)[-6:]:
        name = f"_p{next(names)}"
        for k, ((j, place), (_, then)) in enumerate(zip(at, at[1:])): moves[j] = (name, own:=_move(uops[j], then-place), then-place-own, k == 0)
        moves[at[-1][0]] = (name, _move(uops[at[-1][0]], 0), 0, False)
      groups.clear()
    if _native(u) in {*MOVES, P.VLDBC, P.VLD_WITH} and (p:=_pie_operands(u)[0]).op is Ops.INDEX and p.dtype != dtypes.bool and \
       p.src[0].addrspace is not AddrSpace.ALU:
      terms, const = _offset(p.src[1].get_idx())
      groups.setdefault((p.src[0].without_after, terms), []).append((i, const*p.dtype.itemsize))
  ret, new = list[UOp](), dict[UOp, UOp]()
  for i, u in enumerate(uops):
    if u.op is Ops.AFTER:
      x, deps = new.get(u.src[0], u.src[0]), [new[s] for s in u.src[1:] if s in new and not _is_pie(s)]
      if deps and not _is_pie(x): ret.append(x:=u.replace(src=(x, *deps)))
      new[u] = x; continue  # noqa: E702
    x, rest = u.replace(src=tuple(new.get(s, s) for s in u.src)), 0
    if i in moves:
      (name, own, rest, first), p = moves[i], _pie_operands(x)[0]
      if first: ret.append(UOp.native((f"const char *{name} = (const char*)({{0}});",), dtype=VOID, fmt=True).call(p))
      x = x.replace(src=tuple(UOp.native((name, own), dtype=VOID) if s is p else s for s in x.src))
    new[u] = x; ret += [x] if not rest else [x, UOp.native((f"{name} += {rest};",), dtype=VOID, fmt=True).call()]  # noqa: E702
  return ret

def _clobbers_sar(u:UOp) -> bool:
  if _is_pie(u): return _native(u) is P.QREAD_I32
  if u.op in {Ops.CALL, Ops.DIV, Ops.MOD, Ops.TRUNCDIV, Ops.TRUNCMOD, Ops.FDIV, Ops.RECIP, Ops.SQRT, Ops.SIN, Ops.EXP2, Ops.LOG2, Ops.POW}:
    return True
  if u.op in {Ops.SHL, Ops.SHR}:
    return not (isinstance(c:=_const_val(u.src[1]), int) and 0 <= c < 32 and u.dtype.itemsize <= 4)
  return u.op in GroupOp.ALU | {Ops.CAST, Ops.BITCAST} and any(
    x.dtype.itemsize > 4 or x.dtype in (dtypes.half, dtypes.bfloat16) for x in (u, *u.src))

def _dedup_sar(uops:list[UOp]) -> list[UOp]:
  dirty, st, clob, res, logical, hw = set[UOp](), list[UOp](), set[UOp](), list[UOp](), None, None
  for u in uops:
    if u.op is Ops.RANGE: st.append(u)
    elif u.op is Ops.END:
      for _ in u.src[1:]:
        if st: st.pop()
    else:
      c = _clobbers_sar(u) or (u.op not in {Ops.IF, Ops.ENDIF, Ops.AFTER, Ops.BARRIER} and any(s in clob for s in u.src))
      if c and not _is_pie(u) and u.op is not Ops.STORE: clob.add(u)
      if c or _native(u) in {*SAR_OPS, P.SSAI}: dirty.update(st)
  for u in uops:
    if u is NOTHING: continue
    if (op:=_native(u)) is P.SSAI: logical = int(_const_val(_pie_operands(u)[0])); continue  # noqa: E702
    if op in SAR_OPS and logical is not None and hw != logical:
      res.append(C(logical, I32).ins(P.SSAI, NOTHING, dtype=I32, regs=(SAR,))); hw = logical  # noqa: E702
    res.append(u)
    if _clobbers_sar(u) or (u.op not in {Ops.END, Ops.IF, Ops.ENDIF, Ops.AFTER, Ops.BARRIER} and any(s in clob for s in u.src)) or \
       u.op in {Ops.IF, Ops.ENDIF, Ops.BARRIER} or (u.op is Ops.RANGE and u in dirty) or (u.op is Ops.END and any(r in dirty for r in u.src[1:])):
      hw = None
  return res

def entry_args(params:Iterable[tuple[AddrSpace|None, DType, str]]) -> Iterator[str]:
  """the arguments of a program in C, from the words that the device gets: a value of 64 bits is in two, everything else in one"""
  at = 0
  for space, dt, ctype in params:
    yield f"*(const {ctype}*)&a[{at}]" if space is AddrSpace.ALU else f"(void*)a[{at}]"
    at += 2 if space is AddrSpace.ALU and dt.itemsize == 8 else 1

class VectorLinearContext(LinearContext):
  def __init__(self, ren, uops):
    super().__init__(ren, uops)
    self.first_slot, self.slots = max((u.arg.slot for u in uops if u.op in {Ops.BUFFER, Ops.PARAM}), default=-1) + 1, list[UOp]()
  def assign_spill_slot(self, r):
    if r is SAR: return 0
    cnt, dt = (12, U32) if r is QACC else (2, U32) if r is ACCX else (LANES_BYTES, I8)
    self.slots.append(slot:=UOp._buffer(cnt, dt, self.first_slot + len(self.slots), AddrSpace.LOCAL).index(C(0, I32)))
    return slot
  def insert_linearized(self, uops:list[UOp]) -> list[UOp]:
    uops, res, i = _dedup_sar(uops), list[UOp](), 0
    while i < len(uops):
      u, op, j = uops[i], _native(uops[i]), i + 1 if _native(uops[i]) in WITH_LOAD else len(uops)
      while j < len(uops) and uops[j].op not in {Ops.RANGE, Ops.END, Ops.STORE, Ops.IF, Ops.ENDIF, Ops.BARRIER} and not _is_pie(uops[j]): j += 1
      if j < len(uops) and _native(ld:=uops[j]) is P.VLD and (q:=vdef(ld)) is not None and q is not (d:=vdef(u)):
        res += [*uops[i+1:j], _pie_operands(ld)[0].ins(P.VLD_WITH, C(op.value, I32), *(() if d not in Q else (d,)), *_pie_operands(u),
                                                       NOTHING, dtype=ld.dtype, regs=(q,))]
        i = j
      else: res.append(u)
      i += 1
    return [*dedup(x for s in self.slots for x in (s.src[0], s.src[1], s)), *_move_pointers(res)]

def _virtual_register(ctx:VectorLinearContext, x:UOp):
  if not _is_pie(x): return None
  op = _native(x)
  if op is P.AREAD: return (ret:=x.replace(src=(*x.src, C(next(ctx.vregs), I32)))), [ret]
  if op in {P.SSAI, P.QZERO, P.QINIT, P.AZERO, P.ALOAD}:
    reg, dt = (SAR, I32) if op is P.SSAI else (QACC if op in {P.QZERO, P.QINIT} else ACCX, I64)
    dst: tuple[UOp, ...] = (vreg(next(ctx.vregs), dt, (reg,)),)
  elif op in ACC_IN_OPS:
    acc_v = vdef(x.src[1])
    assert acc_v is not None
    dst = (UOp.stack(QACC if op in {P.QMAC, P.QSMAC} else ACCX).after(acc_v),)
  elif op is P.QREAD: dst = (vreg(next(ctx.vregs), x.dtype, Q), vreg(next(ctx.vregs), I64, (QACC,)))
  elif op.name.startswith("VLD") or op in {P.VCONST, P.VGATHER, P.VZIP8, P.VUNZIP8, P.VUNZIP16} or "{x}" in ASM.get(op, ""):
    dst = tuple(vreg(next(ctx.vregs), x.dtype, Q) for _ in range(1 + (op in {P.VLD_U, P.VLD_GU, P.VLD_LU, P.VZIP8, P.VUNZIP8, P.VUNZIP16})))
  else: return None
  return (ret:=x.src[1].ins(op, *x.src[2:], dtype=x.dtype, regs=dst)), [ret]

pm_pre_regalloc = PatternMatcher([
  (UPat(Ops.CALL, name="x"), _virtual_register), (UPat(Ops.END, name="x"), lambda x: ((ret:=x.replace(src=(NOTHING, *x.src[1:]))), [ret])),
  (UPat(Ops.BUFFER, name="x"), lambda x: ((ret:=x.replace(arg=replace(x.arg, addrspace=AddrSpace.LOCAL))), [ret])
   if x.addrspace is AddrSpace.REG else None)])

# ***** 5. Atomic PIE Inline Assembly Emitter *****

def _asm(lines:list[str], inputs="", outputs="", memory=True) -> str:
  return '__asm__ volatile("%s" : %s : %s%s);' % (r"\n".join(lines), outputs, inputs, ' : "memory"' if memory else "")
def _qname(u:UOp) -> str:
  r = vdef(u)
  assert r is not None and r in Q, f"expected Q reg, got {u}"
  return f"q{r.arg.slot}"
def _loads(p:str, sz:int, moved:bool) -> tuple[str, str]:
  at = f'"m"(*(const char(*)[{sz}])({p}))'
  return (at, f'"+r"({p})') if moved else (f'"r"({p}), {at}', "")

def _render_pie(ctx:VectorLinearContext, x:UOp):
  if _bound_tag(x) is not None: return x.src[1], []
  if not _is_pie(x): return None
  op, ops, values = _native(x), _pie_operands(x), list[UOp]()
  def c_arg(u:UOp) -> str: values.append(u); return f"@{len(values)-1}@"  # noqa: E702
  def pointer(u:UOp) -> tuple[str, int, bool]: return (*u.arg.code, True) if u.op is Ops.NATIVE else (c_arg(u), 0, False)
  def finish(code:str, expr:bool=False):
    fmt = re.sub(r"@(\d+)@", r"{\1}", code.replace("{", "{{").replace("}", "}}"))
    st = UOp.native((fmt,), dtype=x.dtype if expr else VOID, fmt=True).call(*values)
    return (st, [st]) if expr else ((st if vdef(x) is None else vdef(x)), [st])

  if op in ASM or op is P.VLD_WITH:
    p, by, moved = pointer(ops[0]) if (fused:=op is P.VLD_WITH) else ("", 0, False)
    base, args = (P(int(_const_val(ops[1]))), [u for u in ops[2:] if vdef(u) not in HW_STATE]) if fused else \
                 (op, [u for u in ops if vdef(u) not in HW_STATE])
    names = [_qname(u) if (c:=_const_val(u)) is None else str(int(c)) for u in args]
    t = SUFFIXES.get(next((u.dtype for u in args[bool(p) and "{x}" in ASM[base]:] if _const_val(u) is None), VOID), "")
    if base in {P.VCMP_LT, P.VCMP_EQ}: t = t.replace("u", "s")
    if not p: return finish(_asm(ASM[op].format(*names, x=_qname(x) if "{x}" in ASM[op] else "", t=t).split("\n"), memory=False))
    lines = ASM[base].format(*names["{x}" in ASM[base]:], x=names[0], t=t).split("\n")
    if not WITH_LOAD[base]:
      lines[-1] = lines[-1].replace(" ", f".ld.ip {_qname(x)}, %0, {by}, ", 1)
      return finish(_asm(lines, *_loads(p, 16, moved), memory=False))
    lines[-1] = lines[-1].replace(" ", f".ld.incp {_qname(x)}, %[p], ", 1)
    code = _asm(lines, '"m"(*(const char(*)[16])%s)' % (v:=p if moved else "_p"), f'[p]"+r"({v})', memory=False)
    return finish(code if moved else "{ const void *_p = %s; %s }" % (p, code))

  if op in {P.VCONST, P.VGATHER}:
    ls = ",".join(str(c) if (c:=_const_val(u)) is not None else c_arg(u) for u in ops)
    return finish("{ %s%s _c[] __attribute__((aligned(16))) = {%s}; %s }" % ("static const "*(op is P.VCONST), C_TYPES[x.dtype], ls,
                  _asm([f"ee.vld.128.ip {_qname(x)}, %0, 0"], '"r"(_c), "m"(*(const char(*)[16])_c)', memory=False)))

  if op in {P.VLD, P.VLD_U, P.VLD_G, P.VLD_GU, P.VLD_L, P.VLD_LU}:
    qd, qt, gated = f"q{regs(x)[0].arg.slot}", f"q{regs(x)[-1].arg.slot}", op in {P.VLD_G, P.VLD_GU} or (op in {P.VLD_L, P.VLD_LU} and len(ops) == 3)
    (p, by, moved), half, zero = pointer(ops[-1] if gated else ops[0]), op in {P.VLD_L, P.VLD_LU}, _asm([f"ee.zero.q {qd}"], memory=False)
    if op in {P.VLD_U, P.VLD_GU, P.VLD_LU}:
      lu = ops[1] if not gated and len(ops) > 1 else C(7 if half else 15, I32)
      ei, ex = (f"addi %[e], %[p], {int(lc)}", "") if (lc:=_const_val(lu)) is not None else ("add %[e], %[p], %[last]", f', [last]"r"({c_arg(lu)})')
      in_m = (f'"m"(*(const char(*)[16]){p})' if moved else '[p]"r"(_p), "m"(*(const char(*)[16])_p)') + ex
      ins = [ei, f"ee.ld.128.usar.ip {qd}, %[p], {by}", f"ee.vld.128.ip {qt}, %[e], 0", f"ee.src.q {qd}, {qd}, {qt}"]
      code = "{ %svoid *_e; %s }" % ("" if moved else f"const void *_p = {p}; ", _asm(ins, in_m, '[e]"=&r"(_e)' + f', [p]"+&r"({p})'*moved, False))
      if half: code += " " + _asm([f"ee.movi.32.q {qd}, %0, {i}" for i in (2, 3)], '"r"(0)', memory=False)
    else:
      ld_i = _asm([f"ee.vld.{'l.64' if half else '128'}.ip {qd}, %0, {by}"], *_loads(p, 8 if half else 16, moved), False)
      code = (zero + " " if half else "") + ld_i
    if not gated: return finish(code)
    if free:=int(_const_val(ops[1])):
      ld_t = _asm([f"ee.vld.128.ip {qd}, %0, 0"], '"r"(_t), "m"(*(const char(*)[16])_t)', memory=False)
      zero = "unsigned char _t[16] __attribute__((aligned(16))); %s %s __pie_copy(_t, (const void*)(%s), %d); %s" % (
        zero, _asm([f"ee.vst.128.ip {qd}, %0, 0"], '"r"(_t)'), p, free, ld_t)
    return finish("if (%s) { %s } else { %s }" % (c_arg(ops[0]), code, zero))

  if op is P.VLDBC:
    bits = x.dtype.itemsize * 8
    if ops[0].op is Ops.NATIVE or (ops[0].op is Ops.INDEX and ops[0].src[0].addrspace != AddrSpace.ALU):
      p, by, moved = pointer(ops[0])
      return finish(_asm([f"ee.vldbc.{bits}.ip {_qname(x)}, %0, {by}"], *_loads(p, bits//8, moved), memory=False))
    ld_s = _asm([f"ee.vldbc.{bits}.ip {_qname(x)}, %0, 0"], '"r"(&_s), "m"(_s)', memory=False)
    return finish("{ %s _s = %s; %s }" % (C_TYPES[x.dtype], c_arg(ops[0]), ld_s))

  if op is P.VLDX:
    ins = [f"ee.ldxq.32 {_qname(x)}, {_qname(ops[1])}, %0, {i}, {int(_const_val(ops[2]))+i}" for i in range(4)]
    return finish(_asm(ins, f'"r"({c_arg(ops[0])})'))
  if op in {P.VZIP8, P.VUNZIP8, P.VUNZIP16}:
    (a, b), (qd, qt) = (_qname(u) for u in ops[:2]), (f"q{r.arg.slot}" for r in regs(x))
    nm = {P.VZIP8: "ee.vzip.8", P.VUNZIP8: "ee.vunzip.8", P.VUNZIP16: "ee.vunzip.16"}[op]
    qa, qb = (qt, qd) if op is P.VZIP8 and len(ops) == 3 else (qd, qt)
    if qa == b and qb == a != b: return finish(_asm([f"{nm} {qb}, {qa}", f"ee.orq {qd}, {qt}, {qt}"], memory=False))
    mvs = [f"ee.orq {d}, {q}, {q}" for d, q in ([(qb, b), (qa, a)] if qa == b else [(qa, a), (qb, b)]) if d != q]
    return finish(_asm([*mvs, f"{nm} {qa}, {qb}"], memory=False))

  if op in {P.VST, P.VST_U, P.VST_L, P.VST_LU}:
    (p, by, moved), qv = pointer(ops[-2]), _qname(ops[-1])
    part = "{ unsigned char _t[16] __attribute__((aligned(16))); %s __pie_copy((void*)(%s), _t, %%d); }" % (
      _asm([f"ee.vst.128.ip {qv}, %0, 0"], '"r"(_t)').replace("%", "%%"), p)
    code = part % (16 if op is P.VST_U else 8) if op in {P.VST_U, P.VST_LU} else \
           _asm([f"ee.vst.{'128' if op is P.VST else 'l.64'}.ip {qv}, %0, {by}"], "" if moved else f'"r"({p})', f'"+r"({p})'*moved)
    return finish(code if len(ops) == 2 else "if (%s) { %s }" % (c_arg(ops[0]), code) + (f" else {part % n}" if (n:=int(_const_val(ops[1]))) else ""))

  if op in {P.QINIT, P.QSTORE}:
    ls_q = [f"ee.{'ld' if op is P.QINIT else 'st'}.qacc_{h}.{w}.ip %0, {o}"
            for h, w, o in (("l", "l.128", 16), ("h", "l.128", 16), ("l", "h.32", 4), ("h", "h.32", -36*(op is P.QINIT)))]
    if op is P.QSTORE: return finish("{ void *_o = %s; %s }" % (c_arg(ops[0]), _asm(ls_q, "", '"+a"(_o)')))
    if len(ops) == 10:
      return finish("{ static const unsigned int _q[12] __attribute__((aligned(16))) = {%s,0u,0u}; %s }" % (
        ",".join(f"{int(_const_val(w))}u" for w in ops), _asm(ls_q, '"a"(_q), "m"(*(const unsigned int(*)[10])_q)', memory=False)))
    p = c_arg(ops[0])
    return finish(_asm(ls_q, f'"a"({p}), "m"(*(const unsigned int(*)[10])({p}))', memory=False))
  if op in {P.ASTORE, P.ALOAD}:
    p = c_arg(ops[0])
    if op is P.ASTORE: return finish('{ unsigned int _l; int _h; %s ((unsigned int*)(%s))[0] = _l; ((int*)(%s))[1] = _h; }' % (
      _asm(["rur.accx_0 %0", "rur.accx_1 %1"], "", '"=r"(_l), "=r"(_h)', False), p, p))
    return finish('{ unsigned int _l = ((const unsigned int*)(%s))[0]; int _h = ((const int*)(%s))[1]; %s }' % (
      p, p, _asm(["wur.accx_0 %0", "wur.accx_1 %1"], '"r"(_l), "r"(_h)', memory=False)))
  if op is P.AREAD:
    tag = f"/*a{int(_const_val(x.src[-1]))}*/"
    return finish(f'({{ {tag} unsigned int _v; int _h; __asm__ volatile("rur.accx_0 %0" : "=r"(_v)); '
                  '__asm__ volatile("rur.accx_1 %0" : "=r"(_h)); (long long)(signed char)_h << 32 | _v; })' if x.dtype == I64 else
                  f'({{ {tag} int _v; __asm__ volatile("rur.accx_0 %0" : "=r"(_v)); _v; }})', True)
  if op is P.QREAD: return finish(_asm([f"ee.srcmb.{SUFFIXES[x.dtype]}.qacc {_qname(x)}, %0, 0"], f'"r"({c_arg(ops[-1])})', memory=False))
  if op is P.QREAD_I32:
    rest = [u for u in ops if vdef(u) not in HW_STATE]
    return finish(f"__pie_qread_{int(_const_val(rest[1]))}({c_arg(rest[0])});")
  raise RuntimeError(f"unhandled PIEOp: {op}")

pm_post_regalloc = PatternMatcher([(UPat(Ops.CALL, name="x"), _render_pie)])
_COPY_HELPER = ("#ifndef PIE_COPY\n#define PIE_COPY\nstatic inline __attribute__((always_inline)) void __pie_copy(void *d, const void *s, int n) {\n"
  "  int _v; " + _asm(["loopgtz %3, 1f", "l8ui %2, %0, 0", "addi %0, %0, 1", "s8i %2, %1, 0", "addi %1, %1, 1", "1:"],
                      '"r"(n)', '"+r"(s), "+r"(d), "=&r"(_v)') + "\n}\n#endif")
def _qread_helper(bits:int) -> str:
  sz, n, T = (20 if bits == 20 else 40), 160//(20 if bits == 20 else 40), "long long" if bits == 64 else "int"
  def lane(h:int, k:int) -> str:
    w, b = h*8 + (k*sz >> 5), k*sz & 31
    lo = f"_q[{w}]" if b == 0 else f"_q[{w}]>>{b}" if b + min(sz, 32) <= 32 else f"(_q[{w}]>>{b})|(_q[{w+1}]<<{32-b})"
    if bits == 20: return f"((int)(({lo})<<12))>>12"
    return f"(int)({lo})" if bits == 40 else f"(long long)(signed char)(_q[{w+1}]>>{b})<<32|(unsigned int)({lo})"
  return (f"#ifndef PIE_QREAD_{bits}\n#define PIE_QREAD_{bits}\nstatic inline void __pie_qread_{bits}({T} *out) {{\n"
    '  unsigned int _q[16] __attribute__((aligned(16))), *_p = _q;\n'
    '  __asm__ volatile("ee.st.qacc_l.l.128.ip %0, 16\\nee.st.qacc_l.h.32.ip %0, 16\\nee.st.qacc_h.l.128.ip %0, 16\\n'
    'ee.st.qacc_h.h.32.ip %0, 0" : "+r"(_p) : : "memory");\n  '
    + " ".join(f"out[{h*n+k}] = {lane(h, k)};" for h in range(2) for k in range(n)) + "\n}\n#endif")

# ***** 6. Extra Matcher & Renderer *****

_X, _HIGH, _INT_F32 = UOp.variable("x", F32.min, F32.max, F32), UPat.cvar("high"), UPat.var("x", dtypes.sints).cast(F32)
_LOW = ((_val:=UPat.var("value", F32)) < (_low:=UPat.cvar("low"))).where(_low, _val)
_ROUNDED = {"floor": _X.floor().simplify(), "round": _X.round().simplify()}
def _int_clamp(x:UOp, c:UOp, fn):
  return fn(x, int(c.val)).cast(F32) if float(c.val).is_integer() and max(abs(int(x.vmin)), abs(int(x.vmax)), abs(int(c.val))) <= 1 << 24 else None

def _clamped_int(value, low, high, out):
  (value, add), dtype = value.pop_const(), out.dtype
  if not all(float(x).is_integer() for x in (low.val, high.val, add)) or not dtype.min <= low.val <= high.val <= dtype.max: return None
  for x, (name, rounded) in itertools.product([u.src[0] for u in value.backward_slice if u.op is Ops.TRUNC], _ROUNDED.items()):
    if rounded.substitute({_X: x}) is not value: continue
    lo, hi, ((y, half), n) = int(low.val - add), int(high.val - add), (x.pop_const(), 0)
    v, scale = y.pop_const(Ops.MUL)
    if name == "floor" and half == 0.5 and v.op is Ops.CAST and dtypes.is_int(v.src[0].dtype) and 0 < scale < 1: n = round(-math.log2(scale))
    if 0 < n < 23 and scale == 2.0**-n and max(abs(k) for k in _limits(v.src[0])) < 1 << 23:
      return (((v.src[0].cast(I32) + (1 << n-1)) >> n).maximum(lo).minimum(hi) + int(add)).cast(dtype)
    cl = {(-128, 127): '__asm__("clamps %0, %0, 7" : "+r"(_r));', (-32768, 32767): '__asm__("clamps %0, %0, 15" : "+r"(_r));'}.get(
      (lo, hi), f"if (_r < {lo}) _r = {lo}; if (_r > {hi}) _r = {hi};")
    ret = UOp.native(('({{ int _r; __asm__("%s.s %%0, %%1, 0" : "=r"(_r) : "f"({0})); %s _r; }})' % (name, cl),), dtype=I32, fmt=True).call(x)
    return (ret + int(add) if add else ret).cast(dtype)
  return None

pm_extra = pm_narrow_uint + PatternMatcher([
  (UPat.var("cond").where(UPat.var("x", (I8, I16)).cast(I32), UPat.cvar("pad", I32)), lambda cond, x, pad:
   cond.where(x, x.const_like(pad.val)).cast(I32) if x.dtype.min <= pad.val <= x.dtype.max else None),
  (UPat.var("cond").where(UPat(Ops.MUL, dtypes.sints, (UPat.var("a"), UPat.var("b"))), UPat.cvar("c")), lambda cond, a, b, c:
   next((cond.where(x, x.const_like(0))*y for x, y in ((a, b), (b, a)) if c.val == 0 and cond.ranges.keys() <= x.ranges.keys()), None)),
  (UPat(Ops.MAX, F32, (_INT_F32, UPat.cvar("c"))), lambda x, c: _int_clamp(x, c, UOp.maximum)),
  ((UPat.cvar("c") < _INT_F32).where(UPat.cvar("c"), _INT_F32), lambda x, c: _int_clamp(x, c, UOp.minimum)),
  (_INT_F32.cast(tuple(SIMD_INTS | SUMS), name="u"), lambda x, u: x.cast(u.dtype) if max(abs(int(x.vmin)), abs(int(x.vmax))) <= 1 << 24 else None),
  ((_HIGH < _LOW).where(_HIGH, _LOW).cast(tuple(SMALL_INTS), name="out"), _clamped_int)])

class ESP32S3Renderer(ClangRenderer, ISARenderer):
  has_shared = packed_args = supports_float4 = False
  vector_bytes, code_for_workitem = LANES_BYTES, {"g": "__gidx{}".format}
  code_for_op = {k: v for k, v in ClangRenderer.code_for_op.items() if k is not Ops.SQRT} | {Ops.TRUNC: lambda x, dtype:
    f"({{ double _x = {x}; __builtin_fabs(_x) < 0x1p52 ? __builtin_copysign((double)(long long)_x, _x) : _x; }})" if dtype == dtypes.float64 else
    f"({{ float _x = {x}; __builtin_fabsf(_x) < 8388608.0f ? __builtin_copysignf((float)(int)_x, _x) : _x; }})"}
  type_map = {**ClangRenderer.type_map, dtypes.int64: "long long", dtypes.uint64: "unsigned long long"}
  string_rewrite = PatternMatcher([
    (UPat(Ops.RANGE, name="x"), lambda ctx, x: None if (inner:=ctx._turns.get(x.arg)) is None else
     f"for (int {(i:=ctx[x])}_by = {f'({i}_turn ^= 1)' if inner else '__turn'} ? 1 : -1, "
     f"{i} = {i}_by > 0 ? 0 : {x.vmax}; (unsigned){i} < {x.vmax+1}; {i} += {i}_by) {{"),
    (UPat.cvar("c").cast(dtypes.int64), lambda ctx, c: f"({c.val+1}ll-1)" if c.val == dtypes.int64.min else f"{c.val}ll"),
    (UPat.cvar("c").cast(dtypes.uint64), lambda ctx, c: f"{c.val % 2**64}ull"),
    (UPat(Ops.CALL, None, (UPat(Ops.NATIVE, name="f"),), allow_any_len=True, name="x"), lambda ctx, x, f:
     f.arg.code[0].format(*[ctx[s] for s in x.src[1:]]) if isinstance(f.arg.code, tuple) else None),
  ]) + TCCRenderer.string_rewrite
  opt_heuristic, linear_ctx_type, extra_matcher = ("tinygrad.runtime.support.esp32s3", "optimize_esp32s3"), VectorLinearContext, pm_extra
  pre_isel_matcher, isel_matcher, pre_regalloc_matcher, post_regalloc_matcher = pm_pre_isel, pm_isel, pm_pre_regalloc, pm_post_regalloc

  def __init__(self, target=Target("NULL", "ESP32S3", "xtensa-lx7-pie,1c")):  # pylint: disable=super-init-not-called
    from tinygrad.runtime.support.compiler_esp32s3 import ESP32S3Compiler
    if (cores:={"": 2, "xtensa-lx7-pie": 2, "xtensa-lx7-pie,1c": 1}.get(target.arch)) is None:
      raise RuntimeError(f"ESP32S3Renderer only supports xtensa-lx7-pie, got {target.arch}")
    self.target, self.global_max, self.suffix, self.compiler = target, (cores, 0, 0), f"{cores}c", ESP32S3Compiler(only_c=target.device == "NULL")
    if target.device == "NULL": self.kernel_typedef = "static __attribute__((noinline)) void"

  def supported_dtypes(self): return Renderer.supported_dtypes(self) - {*dtypes.fp8s, dtypes.bfloat16, dtypes.half, dtypes.double}
  def render_vector_prefix(self, dt:DType, count:int) -> str:
    n, al = dt.itemsize*count, 1 << ((dt.itemsize*count).bit_length()-1) if not dtypes.is_bool(dt) else 1
    return f"typedef {self.render_dtype(dt)} {self._render_dtype(dt, count, AddrSpace.REG)} __attribute__((aligned({al}),vector_size({n})));"
  def spill(self, slot, x):
    return NOTHING if (r:=vdef(x)) is SAR else _pie_ins(P.QSTORE if r is QACC else P.ASTORE if r is ACCX else P.VST, slot, x, dtype=VOID)
  def fill(self, slot, x, reg):
    return x.src[1].ins(P.SSAI, NOTHING, dtype=I32, regs=(reg,)) if reg is SAR else slot.ins(
      P.QINIT if reg is QACC else P.ALOAD if reg is ACCX else P.VLD, NOTHING, dtype=I64 if reg in {QACC, ACCX} else x.dtype, regs=(reg,))
  def render_buffer(self, x):
    return super().render_buffer(x)[:-1] + " __attribute__((aligned(16)));" if (sz:=x.max_numel()*x.dtype.itemsize) < 1024 else \
           f"{self._render_dtype(x.dtype)} *{self[x]} = __builtin_alloca_with_align({sz}, 128);"
  def _render(self, uops):
    self._turns = _back_and_forth(uops)
    try: name, kernel, bufs = super()._render(uops)
    finally: del self._turns
    return name, [f"  int {m.group(1)}_turn = 0;" for k in kernel if (m:=re.search(r"\((\w+)_turn \^= 1\)", k))] + kernel, bufs
  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None):
    for nm, cond in (("__turn", any(" __turn " in k for k in kernel)), ("__gidx0", any(u.op is Ops.SPECIAL for u in uops))):
      if cond: bufs = [*bufs, (nm, (UOp.param(len(bufs), I32, addrspace=AddrSpace.ALU), False))]
    helpers = {"__pie_copy(": _COPY_HELPER, **{f"__pie_qread_{b}(": _qread_helper(b) for b in (20, 40, 64)}}
    pre = [*(prefix or []), *(c for n, c in helpers.items() if any(n in k for k in kernel))]
    return super().render_kernel(function_name, kernel, bufs, [u for u in uops if u.op is not Ops.NATIVE or type(u.arg.code) is str], pre or None)
  def _render_entry(self, kernel, bufs):
    if self.target.device == "NULL": return ""
    words = entry_args((u.addrspace, u.dtype, self.render_dtype(u.dtype)) for _, (u, _) in bufs)
    args = ["gidx0" if n in {"__gidx0", "__turn"} else w for (n, _), w in zip(bufs, words)]
    return f'__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int gidx0) {{ {kernel}({", ".join(args)}); }}'

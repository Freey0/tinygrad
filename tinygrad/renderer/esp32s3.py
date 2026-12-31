# True ESP32-S3 PIE SIMD compiler backend for tinygrad.
from dataclasses import replace
import collections, functools, itertools, math, operator, re
from typing import Any, Iterable, Iterator, Sequence
from tinygrad.dtype import AddrSpace, DType, can_lossless_cast, dtypes
from tinygrad.helpers import Target, dedup, prod, round_up, unwrap
from tinygrad.renderer import Renderer
from tinygrad.renderer.cstyle import ClangRenderer, TCCRenderer, pm_narrow_uint
from tinygrad.renderer.x86 import ISARenderer, LinearContext, rdef, regs, vdef, vreg
from tinygrad.uop import FastEnum, GroupOp, Ops
from tinygrad.uop.ops import AxisType, ParamArg, PatternMatcher, UOp, UPat, graph_rewrite

I8, U8, I16, U16, I32, U32, I64, F32, VOID = (getattr(dtypes, x) for x in "int8 uint8 int16 uint16 int32 uint32 int64 float32 void".split())
SMALL_INTS, SIMD_INTS, SUMS, LANES_BYTES, DCACHE_BYTES = {I8, U8, I16, U16}, {I8, U8, I16, U16, I32}, {I32, I64}, 16, 32768
C_TYPES = {I8: "signed char", U8: "unsigned char", I16: "short", U16: "unsigned short", I32: "int"}
SUFFIXES = {I8: "s8", U8: "u8", I16: "s16", U16: "u16", I32: "s32"}
NOTHING, C = UOp(Ops.NOOP), UOp.const
Q = tuple(UOp.placeholder((1,), dtypes.uint64, i, AddrSpace.REG) for i in range(8))
QACC, ACCX = (UOp.placeholder((1,), dtypes.uint64, i, AddrSpace.REG) for i in (8, 9))

class PIEOps(FastEnum):
  VLD, VLD_U, VLD_L, VLD_LU, VLDBC, VLDX, VST, VST_L, VST_H, VZERO, VADDS, VSUBS, VMUL, VMIN, VMAX, VCMP_LT, VCMP_EQ, ANDQ, ORQ, XORQ, VSL32, VSR32, \
  VZIP8, VZIP16, VUNZIP8, VUNZIP16, AZERO, ALOAD, ASTORE, AMAC, QZERO, QINIT, QSTORE, QMAC, QSMAC, QREAD = range(36)
P = PIEOps

# {x} and {y} are the vectors that an instruction writes, {0} {1} {2} its operands, {t} their type. {p} is its first operand if that is a pointer,
# which it moves by some bytes. %[e] is any register, %[r0] one with this number in it
_UNALIGNED = "addi %[e], {p}, {0}\nee.ld.128.usar.ip {x}, {p}, {by}\nee.vld.128.ip {y}, %[e], 0\nee.src.q {x}, {x}, {y}"
_QACC_PARTS = "\n".join(f"ee.%s.qacc_{part}.ip {{p}}, {by}" for part, by in (("l.l.128", 16), ("h.l.128", 16), ("l.h.32", 4), ("h.h.32", -36)))
ASM = {
  P.VLD: "ee.vld.128.ip {x}, {p}, {by}", P.VLD_L: "ee.zero.q {x}\nee.vld.l.64.ip {x}, {p}, {by}", P.VLD_U: _UNALIGNED,
  P.VLD_LU: _UNALIGNED + "\nee.movi.32.q {x}, %[r0], 2\nee.movi.32.q {x}, %[r0], 3", P.VLDBC: "ee.vldbc.{bits}.ip {x}, {p}, {by}",
  P.VLDX: "\n".join(f"ee.ldxq.32 {{x}}, {{0}}, {{p}}, {i}, {{1}}+{i}" for i in range(4)), P.VST: "ee.vst.128.ip {0}, {p}, {by}",
  P.VST_L: "ee.vst.l.64.ip {0}, {p}, {by}", P.VST_H: "ee.vst.h.64.ip {0}, {p}, {by}", P.VZERO: "ee.zero.q {x}",
  P.VMUL: "ssai {2}\nee.vmul.{t} {x}, {0}, {1}",
  **{op: f"ee.{name}.{{t}} {{x}}, {{0}}, {{1}}" for op, name in ((P.VADDS, "vadds"), (P.VSUBS, "vsubs"), (P.VMIN, "vmin"), (P.VMAX, "vmax"),
                                                                (P.VCMP_LT, "vcmp.lt"), (P.VCMP_EQ, "vcmp.eq"))},
  P.ANDQ: "ee.andq {x}, {0}, {1}", P.ORQ: "ee.orq {x}, {0}, {1}", P.XORQ: "ee.xorq {x}, {0}, {1}", P.VSL32: "ssai {1}\nee.vsl.32 {x}, {0}",
  P.VSR32: "ssai {1}\nee.vsr.32 {x}, {0}", P.VZIP8: "ee.vzip.8 {x}, {y}", P.VZIP16: "ee.vzip.16 {x}, {y}", P.VUNZIP8: "ee.vunzip.8 {x}, {y}",
  P.VUNZIP16: "ee.vunzip.16 {x}, {y}", P.AZERO: "ee.zero.accx", P.ALOAD: "l32i %[e], {p}, 0\nwur.accx_0 %[e]\nl32i %[e], {p}, 4\nwur.accx_1 %[e]",
  P.ASTORE: "rur.accx_0 %[e]\ns32i %[e], {p}, 0\nrur.accx_1 %[e]\ns32i %[e], {p}, 4", P.AMAC: "ee.vmulas.{t}.accx {0}, {1}", P.QZERO: "ee.zero.qacc",
  P.QINIT: _QACC_PARTS.replace("%s", "ld"), P.QSTORE: _QACC_PARTS.replace("%s", "st"), P.QMAC: "ee.vmulas.{t}.qacc {0}, {1}",
  P.QSMAC: "ee.vsmulas.{t}.qacc {0}, {1}, {2}", P.QREAD: "ee.srcmb.{t}.qacc {x}, %[r{0}], 0"}
# how far an instruction can move its pointer. VLDBC: up to 127 times what it loads
MOVES = {**dict.fromkeys((P.VLD, P.VLD_U, P.VST), range(-2048, 2033, 16)), **dict.fromkeys((P.VLD_L, P.VST_L, P.VST_H), range(-1024, 1017, 8)),
         P.VLDBC: range(17)}
ZIPS = {P.VZIP8, P.VZIP16, P.VUNZIP8, P.VUNZIP16}
# these can also load the 16 bytes at a pointer, and move it by
WITH_LOAD = {**dict.fromkeys((P.VADDS, P.VSUBS, P.VMUL, P.VMIN, P.VMAX, P.QSMAC), (16,)), **dict.fromkeys((P.AMAC, P.QMAC), range(-512, 497, 16))}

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
  return f(off.get_idx()) % (nbytes // itemsize) == 0

def _pie_ins(op:PIEOps, *operands:UOp, dtype:DType=VOID, after:tuple[UOp, ...]=(), lanes:int|None=None) -> UOp:
  first, *others = operands or (NOTHING,)
  sh = (lanes or min([LANES_BYTES//dtype.itemsize, *(x.max_numel() for x in operands if x.shape)]),) if dtype in SIMD_INTS else ()
  return UOp.native(op, dtype=dtype, shape=sh).call(first.after(*after) if after else first, *others)
def _pie_operands(x:UOp) -> list[UOp]: return [u for u in x.src[1:] if u.without_after is not NOTHING]
def _c(code:str, *values:UOp, dtype:DType=VOID, inline:bool=False) -> UOp:
  """a statement or a value in C, {0} is the first of the values"""
  return UOp.native(code, dtype=dtype, fmt=True).call(*values, inline=inline)
def _sum_op(kind:int, *args:UOp, after:tuple[UOp, ...]=(), dtype:DType=I64, shape:tuple[int, ...]=(), extra:Any=None) -> UOp:
  first, *others = args or (NOTHING,)
  return UOp.native(("sum", kind, extra), dtype=dtype, shape=shape).call(first.after(*after) if after else first, *others)
def _is_zero(u:UOp) -> bool: return _const_val(u) == 0 or (u.op is Ops.STACK and all(_const_val(x) == 0 for x in u.src))

Place = tuple[tuple[UOp, frozenset[UOp], UOp], int, UOp]
Products = dict[UOp, tuple[UOp, UOp, DType]]
# a part of a sum: loops, loops inside of them, the products of one step, how far the inner loops go and how far all of it goes
Part = tuple[tuple[UOp, ...], tuple[UOp, ...], Any, int, int]
Work = tuple[int, list[tuple[bool, tuple[UOp, ...]]], dict[UOp, set[UOp]], DType, int]

def _flatten_add(u:UOp, inner:set[UOp]|None=None) -> list[UOp]:
  out, st = [], [u]
  while st:
    if (cur:=st.pop()).op is Ops.ADD and (cur is u or inner is None or cur in inner): st.extend((cur.src[1], cur.src[0]))
    # a sum of smaller integers that does not wrap
    elif inner is None and cur.op is Ops.CAST and cur.dtype in SUMS and (y:=cur.src[0]).op is Ops.ADD and y.dtype in SIMD_INTS and \
         can_lossless_cast(y.dtype, cur.dtype) and _fits(y): st.extend((y.src[1].cast(cur.dtype), y.src[0].cast(cur.dtype)))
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
  if (c:=_const_val(u)) is not None: return C(~c, u.dtype) if isinstance(c, int) and u.dtype in (*dtypes.sints, dtypes.weakint) else None
  return u.src[0] if u.op is Ops.XOR and _const_val(u.src[1]) == -1 else None

def _min_max(u:UOp) -> tuple[PIEOps, tuple[UOp, ...]]|None:
  if u.op is Ops.MAX: return P.VMAX, u.src
  if u.op is Ops.XOR and (x:=_inverted(u)) is not None and (m:=_min_max(x)) is not None and m[0] is P.VMAX:
    return (P.VMIN, srcs) if len(srcs:=tuple(y for s in m[1] if (y:=_inverted(s)) is not None)) == 2 else None
  return ((P.VMIN if c.src[0] is u.src[1] else P.VMAX), u.src[1:]) if u.op is Ops.WHERE and (c:=u.src[0]).op is Ops.CMPLT and \
         set(c.src) == set(u.src[1:]) else None

@functools.lru_cache(maxsize=8192)
def _limits(u:UOp) -> tuple[int, int]:
  if u.op is Ops.INDEX and u.src[0].op is Ops.LOAD: return _limits(u.src[0])
  if u.op is Ops.CAST and dtypes.is_int(u.src[0].dtype) and u.dtype.min <= (x:=_limits(u.src[0]))[0] and x[1] <= u.dtype.max: return x
  if u.op is Ops.STACK and u.dtype in SIMD_INTS: return min((ls:=[_limits(x) for x in u.src]))[0], max(x[1] for x in ls)
  if u.op is Ops.LOAD and (p:=u.src[0]).op in {Ops.INDEX, Ops.SHRINK}:
    if p.op is Ops.INDEX and p.src[0].op is Ops.AFTER:
      if str(_native(rd:=p.src[0].src[1])).startswith("__pie_qread_"): return -(bnd:=int(_const_val(rd.src[-1]))), bnd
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

def _fits(u:UOp) -> bool:
  """this sum or difference does not wrap"""
  (a, b), (c, d) = (_limits(x) for x in u.src)
  return u.dtype.min <= (a+c if u.op is Ops.ADD else a-d) and (b+d if u.op is Ops.ADD else b-c) <= u.dtype.max
def _widened(u:UOp) -> UOp:
  while u.op is Ops.CAST and dtypes.is_int(u.src[0].dtype) and can_lossless_cast(u.src[0].dtype, u.dtype): u = u.src[0]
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
  """How large all terms and the addend may be together if the sum is read as (sum >> sh).clip(lo, hi). It is more than the accumulator holds:
  if it is full after some of the terms, what is left is too small to bring the sum back between the limits"""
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

def _narrow_clamps(u:UOp) -> UOp|None:
  # a value clamped to the limits of a small type has that type: symbolic removes the cast in a larger sum, and with it the vector of 16 values
  src = tuple(c.cast(s.dtype) if s.op is not Ops.CAST and _min_max(s) is not None and _clamped(c:=s.cast(I8)) is not None else s for s in u.src)
  return u.replace(src=src) if src != u.src else None

def _shifted(x:UOp) -> tuple[UOp, int]:
  return (x.src[0], int(by)) if x.op is Ops.SHR and (by:=_const_val(x.src[1])) is not None else (x, 0)

def qacc_limit(dt:DType) -> int:
  """how many products a lane of QACC takes, if one instruction reads, shifts and clamps their sum"""
  return _stays_bound(dt, 0, int(dt.min), int(dt.max), I64, 0) // int(dt.min)**2

def _cut(x:UOp, lo:int, hi:int) -> UOp:
  y = (x < C(lo, x.dtype)).where(C(lo, x.dtype), x) if lo > x.dtype.min else x
  return (C(hi, x.dtype) < y).where(C(hi, x.dtype), y) if hi < x.dtype.max else y
def _in_type(x:UOp, lo:int, hi:int, dt:DType) -> UOp:
  if (c:=_const_val(x)) is not None: return C(max(lo, min(hi, int(c))), dt)
  if lo <= (at:=_limits(x))[0] and at[1] <= hi: return w.cast(dt) if can_lossless_cast((w:=_widened(x)).dtype, dt) else x.cast(dt)
  return (y:=x.alu(Ops.MAX, C(lo, x.dtype))).alu(Ops.CMPLT, top:=C(hi, x.dtype)).alu(Ops.WHERE, y, top).cast(dt)

def _own_loops(vals:Sequence[UOp], loops:Iterable[UOp]) -> tuple[list[UOp], list[int]]|None:
  """the loops that these values depend on and their sizes, if other ones of the loops would calculate them again and there are not too many"""
  parts = {u for x in vals for u in _walk(x, lambda u: u.op is Ops.RANGE)}
  own = sorted({r for u in parts for r in u.src if r.op is Ops.RANGE}, key=lambda r: r.arg)
  sizes = [int(r.vmax)+1 if r.arg[0] in {AxisType.WEAK, AxisType.LOOP} and (n:=r.src[0].without_after).vmin == n.vmax else 1 << 20 for r in own]
  again = any(r not in own and (not own or r.arg < own[-1].arg) for r in loops)
  return (own, sizes) if again and prod(sizes) <= 80 and all(u.op is not Ops.AFTER for u in parts) else None
# what a buffer is named after. An export is compiled for another device than the one that runs it, and knows more about the values: same names
def _content(u:UOp) -> bytes: return u.substitute({p:p.replace(arg=ParamArg(p.arg.slot, p.dtype)) for p in u.toposort() if p.op is Ops.PARAM}).key[:6]
def _prepared(vals:Sequence[UOp], loops:Iterable[UOp]=()) -> UOp:
  """where these values are in memory. They are there for each step of the loops that they depend on before the first of the other loops begins.
  The number of the buffer is what is in it: other loops that need the same values share it"""
  own, sizes = _own_loops(vals, loops) or ([], [])
  def renamed(name:int): return {r: r.replace(src=(r.src[0].without_after,), arg=(AxisType.WEAK, name+i)) for i, r in enumerate(own)}
  name = int.from_bytes(_content(UOp.group(*vals).substitute(renamed(0))), "little")*8
  # each step has its vectors
  buf = UOp.placeholder(((n:=round_up(len(vals), LANES_BYTES//(dt:=vals[0].dtype).itemsize))*prod(sizes),), dt, -10000 - name, AddrSpace.LOCAL)
  at = functools.reduce(operator.add, [r.cast(I32)*C(n*prod(sizes[i+1:]), I32) for i, r in enumerate(own)], C(0, I32))
  sts = UOp.group(*(buf.index(at + C(i, I32) if own else C(i, I32)).store(x) for i, x in enumerate(vals)))
  return buf.after(_wrap_ends(sts.substitute(new:=renamed(100000 + name)), tuple(new.values()))).index(at)

def _pack_qinit(lanes:Sequence[UOp], add:int, dt:DType, loops:Iterable[UOp]=()) -> tuple[UOp, ...]:
  """lanes + add as the accumulator holds it"""
  n, is40, c20, cm = LANES_BYTES//dt.itemsize, dt != I8, C(20, I32), C(0xfffff, I32)
  padded, words = [*lanes, *[C(0, I32)]*(n - len(lanes))], [C(0, U32)]*10
  for h in range(2):
    pu = [p for x in padded[h*(n//2):(h+1)*(n//2)] for xv in (x.cast(I32) if x.dtype != I32 else x,)
          for lo in ((xv & cm) + C(add & 0xfffff, I32),)
          for p in ((lo & cm).cast(U32), *((((xv >> c20) + C(add >> 20, I32) + (lo >> c20)) & cm).cast(U32),)*is40)]
    for i, idx in enumerate((*range(h*4, h*4+4), 8+h)):
      words[idx] = functools.reduce(operator.or_, [p << C(by, U32) if by >= 0 else p >> C(-by, U32) for j, p in enumerate(pu)
                                                   if -20 < (by:=20*j-32*i) < 32])
  if all(_const_val(x) is not None for x in padded): return tuple(C(int(_const_val(w.simplify())), U32) for w in words)
  return (_prepared(words, loops),)

# ***** 2. Pre-ISEL Local Rules *****

def _operand(lanes:Sequence[UOp]) -> UOp:
  return lanes[0] if all(u is lanes[0] for u in lanes) and (_const_val(lanes[0]) is not None or lanes[0].dtype == dtypes.bool) else UOp.stack(*lanes)
def _same_operation(s:UOp) -> UOp|None:
  if len(s.src) < 4 or (x:=s.src[0]).op not in GroupOp.ALU|{Ops.CAST, Ops.BITCAST} or x.op is not Ops.CAST and all(u is x for u in s.src): return None
  if len({(u.op, u.dtype, u.arg, *[y.dtype for y in u.src]) for u in s.src}) > 1 or any(_const_val(u) is not None for u in s.src): return None
  return x.replace(src=tuple(_operand(xs) for xs in zip(*[u.src for u in s.src])))
def _merged(lanes:Sequence[UOp]) -> UOp:
  memo = dict[UOp, UOp]()
  def go(s:UOp) -> UOp:
    if s in memo or s.op is not Ops.STACK or (m:=_same_operation(s)) is None: return memo.get(s, s)
    return memo.setdefault(s, m.replace(src=tuple(go(x) for x in m.src)))
  return go(_operand(lanes))
def _part(v:UOp, k:int, n:int, memo:dict[UOp, UOp]) -> UOp:
  """the lanes of a vector from k to k+n"""
  if not v._shape or v in memo: return memo.get(v, v)
  if v.op in GroupOp.ALU|{Ops.CAST, Ops.BITCAST}: return memo.setdefault(v, v.replace(src=tuple(_part(s, k, n, memo) for s in v.src)))
  if n == 1: return v.src[k] if v.op is Ops.STACK else v.index(C(k, I32))
  return _merged(v.src[k:k+n]) if v.op is Ops.STACK else v if v.max_numel() <= n else UOp.stack(*(v.index(C(i, I32)) for i in range(k, k+n)))
@functools.lru_cache(maxsize=8192)
def _can_vec(v:UOp) -> bool:
  # what has to be done before is no part of the value, and all that the kernel did until then
  after = {s for u in v.toposort(gate=lambda x: x.op is not Ops.AFTER) for s in u.src if s.op is Ops.AFTER}
  v = v.substitute({s: s.without_after.after(NOTHING) for s in after})
  return not v.shape or all(_is_pie(x) for x in _walk(_reg(graph_rewrite(v, pm_isel, name="check", bottom_up=True)),
                                                      lambda x: not x._shape or x.op is Ops.NATIVE))
def _acc_lane(u:UOp) -> tuple[UOp, int]|None:
  lane = 0
  while u.op in {Ops.AFTER, Ops.INDEX}:
    if u.op is Ops.INDEX and (c:=_const_val(u.src[1])) is None: return None
    lane, u = lane + (int(c) if u.op is Ops.INDEX else 0), u.src[0]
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
def _place_fn(roots:Iterable[UOp]):
  wh = {u for r in roots for u in _walk(r, lambda x: x.op is Ops.RANGE) if u.op is Ops.WHERE}
  fixed = {c for c, k in collections.Counter(u.src[0] for u in wh).items() if k >= 8}
  places, numbers = dict[UOp, tuple[int, int|None]](), dict[Any, int]()
  def place(u:UOp) -> tuple[int, int|None]:
    if (ret:=places.get(u)) is not None: return ret
    what: Any = u
    where: int|None = None
    if u not in fixed:
      if (at:=_address(u)) is not None and not any(_has_load(t) for t in at[0][1]): what, where = at[:2]
      elif u.op is Ops.LOAD and u.src[0].op is Ops.INDEX and (nw:=place(u.src[0].src[1]))[1] is not None:
        what, where = (u.op, u.src[0].src[0], nw[0], *u.src[1:]), nw[1]
      elif u.op in GroupOp.ALU | {Ops.CAST, Ops.BITCAST}:
        srcs = sorted((place(x) for x in u.src), key=lambda x: (x[0], x[1] or 0)) if u.op in GroupOp.Commutative else [place(x) for x in u.src]
        if (where:=next((p for _, p in srcs if p is not None), None)) is not None:
          what = (u.op, u.arg, u.dtype, tuple((k, None if p is None else p-where) for k, p in srcs))
    return places.setdefault(u, (numbers.setdefault(what, len(numbers)), where))
  return place
def _pack_pair_stacks(products:list[tuple[UOp, UOp]], dt:DType) -> tuple[UOp, UOp]|None:
  # in the lanes that are left one factor is 0, so the other one can be anything there
  zeros, more = (C(0, dt),) * (rest:=LANES_BYTES // dt.itemsize - len(products)), next((k for k in (0, 1) if len({p[k] for p in products}) == 1), 2)
  sa, sb = (_merged(tuple(p[k] for p in products) + ((products[0][k],)*rest if k == more else zeros)) for k in (0, 1))
  ca, cb = _can_vec(sa), _can_vec(sb)
  return None if not ca and not cb else (sa if ca else UOp.stack(*(p[0] for p in products), *zeros),
                                         sb if cb else UOp.stack(*(p[1] for p in products), *zeros))
def _work_accx(place, u:UOp, products:Products) -> Iterator[Work]:
  groups: dict[tuple, dict[int, UOp]] = {}
  for t, (a, b, dt) in products.items():
    if (pa:=(ka:=place(a))[1]) is not None and ((pb:=(kb:=place(b))[1]) is not None or _const_val(b) is not None):
      groups.setdefault((dt, ka[0], kb[0], None if pb is None else pa-pb), {}).setdefault(pa, t)
  vecs = [((False, v), [g[i] for i in run], sum(_bound(*p) for p in pairs)) for (dt, *_), g in groups.items()
          for run in _runs(g, LANES_BYTES//dt.itemsize, LANES_BYTES//dt.itemsize//2)
          if (v:=_pack_pair_stacks(pairs:=[products[g[i]][:2] for i in run], dt)) is not None]
  for part in _parts([x[2] for x in vecs], _qacc_bound(I16)):
    yield 0, [vecs[i][0] for i in part], {u: {t for i in part for t in vecs[i][1]}}, I16, sum(vecs[i][2] for i in part)
def _work_qacc(place, sums:dict[UOp, Products], dt:DType) -> Iterator[Work]:
  n, alike, used, by_u = LANES_BYTES // dt.itemsize, dict[tuple, dict[int, tuple[UOp, dict[tuple, UOp]]]](), set[UOp](), {}
  for u, ps in sums.items():
    by_u[u] = products = {t: (m[0].cast(dt), m[1].cast(dt)) if m[2] != dt else m[:2] for t, m in ps.items() if m[2] in (dt, *(U8,)*(dt == I16))}
    for moving in ((0, 1), (0,), (1,)):
      at = {t: tuple(place(x) if k in moving else (x, 0) for k, x in enumerate(m)) for t, m in products.items()}
      if not at or any(p is None for a in at.values() for _, p in a): continue
      lane = min(p for a in at.values() if (p:=a[moving[0]][1]) is not None)
      keyed = {tuple((x, (p or 0) - lane*(k in moving)) for k, (x, p) in enumerate(a)): t for t, a in at.items()}
      if len(keyed) == len(products): alike.setdefault((moving, u.dtype, frozenset(keyed)), {})[lane] = (u, keyed)
  for g in alike.values():
    for run in _runs((lane for lane, (u, _) in g.items() if u not in used), n, n//2):
      lanes, macs = {k: [by_u[g[i][0]][g[i][1][k]] for i in run] for k in g[run[0]][1]}, dict[tuple, tuple[bool, tuple[UOp, ...]]]()
      for side in (0, 1):
        common: dict[Any, dict[int, tuple]] = {}
        for k, pairs in lanes.items():
          if k not in macs and all(p[side] is pairs[0][side] for p in pairs) and (ww:=place(pairs[0][side]))[1] is not None:
            common.setdefault(ww[0], {})[ww[1]] = k
        for c in common.values():
          for block in _runs(c, *range(n, 4, -1)):
            sx = tuple(lanes[c[i]][0][side] for i in block)
            if len(block) < n and _isel_row(UOp.stack(*sx)) is None: continue
            scalars = s_m if _can_vec(s_m:=_merged(sx) if len(block) == n else UOp.stack(*sx)) else UOp.stack(*sx, *(C(0, dt),)*(n-len(sx)))
            vecs = [_merged(tuple(p[1-side] for p in lanes[c[i]]) + (C(0, dt),)*(n - len(run))) for i in block]
            if all(_can_vec(v) for v in vecs): macs |= {c[i]: (True, (v, scalars, C(sel, I32))) for sel, (i, v) in enumerate(zip(block, vecs))}
      macs |= {k: (False, v) for k, pairs in lanes.items() if k not in macs and (v:=_pack_pair_stacks(pairs, dt)) is not None}
      if len(macs) * 2 < len(lanes): continue
      used |= {g[i][0] for i in run}
      keys, bounds = list(macs), [max(_bound(*p) for p in lanes[k]) for k in macs]
      for part in _parts(bounds, _qacc_bound(dt)):
        yield 10, [macs[keys[i]] for i in part], {g[i][0]: {g[i][1][keys[k]] for k in part} for i in run}, dt, sum(bounds[i] for i in part)
def _grp(*xs:UOp) -> UOp: return UOp.native(("g",), dtype=VOID).call(*xs)
def _macs_node(kind:int, init_u:UOp, macs) -> UOp:
  return UOp.native(("macs", kind, tuple(m[0] for m in macs)), dtype=I64).call(init_u, *(x for m in macs for x in m[1]))
def _emit_macs_step(c:UOp) -> UOp|None:
  if not (isinstance(code:=_native(c), tuple) and code[0] == "macs"): return None
  if not (flags:=code[2]): return c.src[1]
  # A register that was just loaded can be read one instruction later. So a factor of the next product is loaded before this one, and no earlier.
  # If both are loaded, the instruction of this product loads the other one: one that is aligned and has no condition, if there is one.
  # The vector with one factor for all lanes is not loaded for each product, 16 of them share it
  def soon(xs:Iterable[UOp], which:tuple[int, ...], *after:UOp) -> list[UOp]:
    return [UOp.native(("soon",), dtype=x.dtype, shape=x.shape).call(x, *after) if i in which and _loaded(x) is not None else x
            for i, x in enumerate(xs)]
  acc, srcs, n = c.src[1], c.src[2:], 3 if flags[0] else 2
  ops = [UOp.native(("gather",), dtype=x.dtype, shape=(len(x.src),)).call(*x.src) if x.op is Ops.STACK and not _can_vec(x) else x
         for x in soon(srcs[:n], (0,) if flags[0] else (0, 1), acc)]
  if len(flags) == 1: return _sum_op(code[1] + 1, acc, *ops, extra=flags[0])
  with_product = [(v:=_loaded(x)) is not None and _native(v) is P.VLD for x in srcs[n:n+2]]
  ahead = soon(srcs[n:n+2], (0,) if flags[1] or with_product == [False, True] else (1,), acc, *(x for x in ops if _native(x) == ("soon",)))
  nxt = _sum_op(code[1] + 1, acc, *ops, after=tuple(x for x in ahead if _native(x) == ("soon",)), extra=flags[0])
  return UOp.native(("macs", code[1], flags[1:]), dtype=I64).call(nxt, *ahead, *srcs[n+2:])
def _make_read(kind:int, dt:DType, bound:int, out:DType, n_lanes:int, acc:UOp, slot:int, times:int=1) -> list[UOp]:
  if kind == 0: return [_sum_op(2, acc, dtype=I64 if out == I64 else I32).cast(out)]
  buf = UOp.placeholder((LANES_BYTES//dt.itemsize,), at:=I64 if dt == I16 and out == I64 else I32, slot, AddrSpace.LOCAL)
  rd = _sum_op(12, acc, buf.index(C(0, I32)), C(20 if dt == I8 else 40 if at == I32 else 64, I32), C(min(int(bound*times), I64.max), I64), dtype=VOID)
  return [buf.after(rd).index(C(lane, I32)).load().cast(out) for lane in range(n_lanes)]
def _wrap_ends(b:UOp, rs:Sequence[UOp]): return functools.reduce(lambda x, r: x.end(r), sorted(rs, key=lambda r: r.arg, reverse=True), b)
def _run_qloop(kind:int, outer_r:tuple[UOp, ...], inner_r:tuple[UOp, ...], macs, init_args:tuple[UOp, ...]=(), slot:int|None=None,
               prev_rds:Sequence[UOp]=(), acc:UOp|None=None) -> UOp:
  iu = acc if acc is not None else _sum_op(kind, *init_args, after=(*outer_r, *prev_rds), extra=slot)
  return iu.after(_wrap_ends(_macs_node(kind, iu.after(*inner_r), macs), inner_r))
def _is_sum_read(t:UOp) -> bool:
  u = t.src[0] if t.op is Ops.CAST else t
  return (isinstance(c:=_native(u), tuple) and c[0] == "sum") or (u.op is Ops.LOAD and u.src[0].op is Ops.INDEX and
    u.src[0].src[0].op is Ops.AFTER and isinstance(c:=_native(u.src[0].src[0].src[1]), tuple) and c[:2] == ("sum", 12))
def _extract_prods(u:UOp) -> tuple[list[UOp], Products]:
  return (ts:=_flatten_add(u)), {t: m for t in ts if not _is_sum_read(t) and not (t.op is Ops.LOAD and _acc_lane(t.src[0]) is not None)
                                 and (m:=_extract_widening_mul(t))}
def _qloop_parts(ql:UOp):
  while ql.op is Ops.END: ql = ql.src[0]
  return ql.src[1].src[1:], ql.src[2].src[1:], ql.src[3].src[1:], [(len(g.src) == 4, g.src[1:]) for g in ql.src[4].src[1:]], ql.src[5]
def _acc_after_info(dst:UOp) -> tuple[UOp, UOp, int, tuple[UOp, ...], dict[int, UOp]]|None:
  if (k:=_acc_lane(dst)) is None or (a:=dst.src[0] if dst.op is Ops.INDEX else dst).op is not Ops.AFTER or a.src[0] is not k[0]: return None
  inits = {lk[1]: st.src[1] for st in a.src[1:] if st.op is Ops.STORE and (lk:=_acc_lane(st.src[0])) is not None and lk[0] is k[0]}
  return (k[0], a, k[1], r, inits) if (r:=tuple(x for x in a.src[1:] if x.op is Ops.RANGE)) and k[1] in inits else None
def _comes_later(t:UOp) -> bool:
  """a term that a loop with products has added up, and that is no sum of the accumulator yet: this rule comes to the values after a loop first"""
  if t.op is not Ops.LOAD or _acc_lane(p:=t.src[0]) is None or (a:=p.src[0] if p.op is Ops.INDEX else p).op is not Ops.AFTER: return False
  return any(st.op is Ops.STORE and st.src[1].op is Ops.ADD and _extract_prods(st.src[1])[1] for e in a.src[1:] if e.op is Ops.END
             for st in _walk(e, lambda x: x.op not in {Ops.END, Ops.AFTER, Ops.STORE}))
def _pick_qacc(sums:dict[UOp, Products], dts:tuple[DType, ...]=(I8, I16), min_cost:int=0) -> list[Work]:
  return [w for dt in dts for w in _work_qacc(_place_fn(sums), sums, dt)
          if not min_cost or sum(1 if _const_val(sums[u][t][1]) == 1 else 2 for u, ts in [next(iter(w[2].items()))] for t in ts) >= min_cost]
def _apply_work(kind:int, w:Work, terms:dict[UOp, list[UOp]], prev_rds:Sequence[UOp], slot:int) -> dict[UOp, UOp]:
  acc = _macs_node(kind, _sum_op(kind, after=(*(u0:=next(iter(w[2]))).ranges, *prev_rds), extra=slot), w[1])
  return {u: functools.reduce(operator.add, [t for t in terms[u] if t not in ts] + [val])
          for (u, ts), val in zip(w[2].items(), _make_read(kind, w[3], w[4], u0.dtype, len(w[2]), acc, slot))}
_WALK_STOP = {Ops.CALL, Ops.CONST, Ops.RANGE, Ops.BUFFER, Ops.PARAM, Ops.END, Ops.AFTER}
def _is_vst(u:UOp) -> bool: return isinstance(c:=_native(u), tuple) and c[0] == "vst"
def _sub(u:UOp, repl:dict[UOp, UOp], memo:dict[UOp, UOp]) -> UOp:
  if u in repl or u in memo or u.op in _WALK_STOP and not _is_vst(u): return repl.get(u, memo.get(u, u))
  return memo.setdefault(u, u if (ns:=tuple(_sub(s, repl, memo) for s in u.src)) == u.src else u.replace(src=ns))
def _try_qread_fuse(casts:Sequence[UOp], dt:DType, bound:int, adds:list[list[UOp]], acc_dt:DType, slots:itertools.count, sh:int, lo:int, hi:int):
  c_add, v_add = [sum(int(v) for t in a if (v:=_const_val(t)) is not None) for a in adds], [[t for t in a if _const_val(t) is None] for a in adds]
  if len(set(c_add)) != 1 or any(len(v) > 1 for v in v_add): return None
  b_lanes, add, far = [v[0] if v else C(0, I32) for v in v_add], c_add[0], list[UOp]()
  if bound + (addend:=abs(add) + max(max(abs(x) for x in _limits(b)) for b in b_lanes)) > _stays_bound(dt, sh, lo, hi, acc_dt, addend):
    m, near = min(_qacc_bound(dt), int(I32.max)), bound + abs(add)
    if not (loops:=casts[0].ranges) or acc_dt != I32 or \
       any(max(loops, key=lambda r: r.arg) in b.ranges for b in b_lanes) and not _own_loops(b_lanes, loops) or \
       max(near+abs(add), bound+(max(hi, -lo)<<sh)) > m or 2*near+(max(hi, -lo)<<sh) > I32.max or \
       not _can_vec(_merged(far:=[(b < C(I32.min+near, I32)) | (C(I32.max-near, I32) < b) for b in b_lanes]).cast(dt)): return None
    b_lanes = [f.where(b ^ C(I32.min, I32), _cut(b, -m - add, m - add)) for f, b in zip(far, b_lanes)]
  rd_slot = next(slots)
  return (_pack_qinit(b_lanes, add, dt, casts[0].ranges) if addend or any(_const_val(b) != 0 for b in b_lanes) else (),
          lambda acc: _merged(far).where(((rd:=_sum_op(13, acc, C(sh, I32), C(int(dt.min), I32), C(int(dt.max), I32), dtype=dt, shape=(len(casts),),
            extra=rd_slot)) < C(0, dt)).where(C(hi, dt), C(lo, dt)), _cut(rd, lo, hi)) if far else
            _sum_op(13, acc, C(sh, I32), C(int(lo), I32), C(int(hi), I32), dtype=dt, shape=(len(casts),), extra=rd_slot))
def _carried(sums:list[Part], outer:tuple[UOp, ...], adds:list[list[UOp]], slots:itertools.count, sh:int, lo:int, hi:int,
             prev_rds:Sequence[UOp]) -> UOp|None:
  """(sum >> sh).clip(lo, hi) as int8, for 16 sums that are too large for the accumulator, but not what one step of their loops adds to them.
  A sum is high << t plus the rest, which is less than 1 << t. After each step what the accumulator has above the rest is added to high, a vector of
  int8, and the rest is where the next step begins"""
  consts, others = [sum(int(v) for t in a if (v:=_const_val(t)) is not None) for a in adds], [[t for t in a if _const_val(t) is None] for a in adds]
  if len(adds) != LANES_BYTES or len(set(consts)) != 1 or any(len(o) > 1 for o in others): return None
  bias, dt = [o[0] if o else C(0, I32) for o in others], I8
  addend = abs(consts[0]) + max(max(abs(x) for x in _limits(b)) for b in bias)
  t = max(sh, ((sum(s[4] for s in sums) + addend)//I8.max).bit_length())
  if t - sh > 7 or max(s[3] for s in sums) + max(1 << t, addend) > _qacc_bound(I8): return None
  def row(buf:UOp, at:int, n:int) -> UOp: return UOp.stack(*(buf.index(C(at+i, I32)).load() for i in range(n)))
  def put(buf:UOp, at:int, val:UOp) -> UOp: return UOp.native(("vst", LANES_BYTES//val.dtype.itemsize), dtype=VOID).call(buf.index(C(at, I32)), val)
  rest, high = (UOp.placeholder((n,), d, next(slots), AddrSpace.LOCAL) for n, d in ((12, I32), (LANES_BYTES, I8)))
  first = _sum_op(10, *_pack_qinit(bias, consts[0], dt, outer), after=(*outer, *prev_rds), extra=next(slots))
  mask = [C(int(_const_val(w)) - ((int(_const_val(w)) >> 31) << 32), I32) for w in _pack_qinit([C((1 << t) - 1, I32)]*LANES_BYTES, 0, dt)]
  mask += [C(0, I32)]*2
  rest_at, high_at = _sum_op(14, first, rest.index(C(0, I32)), dtype=VOID), put(high.after(*outer), 0, C(0, I8))
  for loops, inner, macs, _, _ in sums:
    rest_in, high_in = rest.after(rest_at, *loops), high.after(high_at, *loops)
    acc = _run_qloop(10, (*outer, *loops), inner, macs, (rest_in.index(C(0, I32)),), next(slots)) if inner else \
          _macs_node(10, _sum_op(10, rest_in.index(C(0, I32)), after=(*outer, *loops), extra=next(slots)), macs)
    saved = rest_in.after(st:=_sum_op(14, acc, rest_in.index(C(0, I32)), dtype=VOID))
    above = _sum_op(13, acc, C(t, I32), C(int(I8.min), I32), C(int(I8.max), I32), after=(st,), dtype=I8, shape=(LANES_BYTES,), extra=next(slots))
    rest_at = high_at = end = _wrap_ends(UOp.group(
      put(high_in, 0, _cut(row(high_in, 0, LANES_BYTES).cast(I32) + above.cast(I32), int(I8.min), int(I8.max)).cast(I8)),
      *(put(saved, i, row(saved, i, 4).alu(Ops.AND, UOp.stack(*mask[i:i+4]))) for i in (0, 4, 8))), loops)
  low = _sum_op(13, _sum_op(10, rest.after(end).index(C(0, I32)), extra=next(slots)), C(sh, I32), C(int(I8.min), I32), C(int(I8.max), I32),
                dtype=I8, shape=(LANES_BYTES,), extra=next(slots))
  above = row(high.after(end), 0, LANES_BYTES).cast(I32)
  return _cut((above.alu(Ops.MUL, C(1 << t-sh, I32)) if t > sh else above) + low.cast(I32), lo, hi).cast(I8)
def _sum_of_reads(terms:Sequence[UOp]) -> tuple[UOp, UOp, tuple[UOp, ...], int, list[UOp]]|None:
  """if a term is an accumulator that adds a lane of a sum in every step of its loops: itself, that sum, the loops, the lane, the other terms"""
  accs = [t for t in terms if t.op is Ops.LOAD and _acc_lane(t.src[0]) is not None]
  if len(accs) != 1 or (at:=_acc_lane(p:=accs[0].src[0])) is None or (a:=p.src[0] if p.op is Ops.INDEX else p).op is not Ops.AFTER: return None
  if len(a.src) != 2 or (end:=a.src[1]).op is not Ops.END: return None
  body, loops = end, list[UOp]()
  while body.op is Ops.END: loops, body = [*loops, *body.src[1:]], body.src[0]
  sums = dict[int, tuple[UOp, int]]()
  for st in body.src[1:] if body.op is Ops.AFTER else (body,):
    if st.op is not Ops.STORE or st.src[1].op is not Ops.ADD or (i:=_acc_after_info(st.src[0])) is None or i[0] is not at[0] or \
       _const_val(i[4][i[2]]) != 0 or set(i[3]) != set(loops): return None
    if len(ts:=[x for x in _flatten_add(st.src[1]) if not (x.op is Ops.LOAD and _acc_lane(x.src[0]) == (at[0], i[2]))]) != 1 or \
       (qd:=_lane_of_qdone(ts[0])) is None: return None
    sums[i[2]] = qd
  if (own:=sums.get(at[1])) is None or any(q[0] is not own[0] for q in sums.values()): return None
  return a, own[0], tuple(loops), own[1], [t for t in terms if t is not accs[0]]
def _lane_of_qdone(t:UOp) -> tuple[UOp, int]|None:
  return (t.src[0], int(pos)) if t.op is Ops.INDEX and isinstance(c:=_native(t.src[0]), tuple) and c[:2] == ("qdone", 10) and \
         (pos:=_const_val(t.src[1])) is not None else None
def _lower_reg_items(ctx:itertools.count, buf:UOp, items:list, kind:int, prev_rds:Sequence[UOp]) -> tuple[UOp|None, dict[UOp, UOp]|None]:
  after_b, inner_r, inits, ex = items[0][1], items[0][3], items[0][4], {st.src[1]: (*_extract_prods(st.src[1]), st, l) for st, _, l, _, _ in items}
  if not (sums:={u: v[1] for u, v in ex.items() if v[1]}) or \
     not (work:=list(_work_accx(_place_fn(sums), *next(iter(sums.items())))) if kind == 0 else _pick_qacc(sums)): return None, None
  (_, macs, done, dt, bnd), times, lo = work[0], [int(r.vmax)+1 for r in inner_r if isinstance(r.vmax, int)], tuple(ex[u][3] for u in work[0][2])
  max_b = _stays_bound(dt, 0, int(dt.min), int(dt.max), I64, 0) if kind and all(_const_val(inits[l]) == 0 for l in lo) else _qacc_bound(dt)
  if len(work) == 1 and len(done) == len(items) and len(times) == len(inner_r) and (bnd * prod(times) <= max_b or kind == 10 and dt == I8) and all(
      len(r:=[t for t in ex[u][0] if t not in ts]) == 1 and r[0].op is Ops.LOAD and _acc_lane(r[0].src[0]) == (buf, ex[u][3])
      for u, ts in done.items()):
    return UOp.native(("qloop", kind, dt, bnd, prod(times), buf.arg.slot, lo, next(iter(done)).dtype, next(ctx)), dtype=VOID).call(
      _grp(*(r for r in next(iter(done)).ranges if r not in inner_r)), _grp(*inner_r), _grp(*(inits[l] for l in lo)),
      _grp(*(_grp(*m[1]) for m in macs)), after_b), None
  return None, {ex[u][2]: ex[u][2].replace(src=(ex[u][2].src[0], nv, *ex[u][2].src[2:]))
                for u, nv in _apply_work(kind, work[0], {u: v[0] for u, v in ex.items()}, prev_rds, next(ctx)).items()}
def _lower_acc_loop_store(ctx:itertools.count, st:UOp) -> UOp|None:
  if st.src[1].op is not Ops.ADD or st.src[1].dtype not in SIMD_INTS|SUMS or not (i:=_acc_after_info(st.src[0])) or i[0].max_numel() != 1: return None
  return r[0] if (r:=_lower_reg_items(ctx, i[0], [(st, *i[1:])], 0, ()))[0] is not None else (r[1][st] if r[1] else None)
def _lower_store_group(ctx:itertools.count, a:UOp) -> UOp|None:
  if (off:=int(a.op is Ops.AFTER)) and not (a.src[0].op is Ops.STACK and a.src[0].dtype == VOID) or len(a.src) <= off: return None
  def made(rs:Iterable[UOp], *kinds:tuple) -> list[UOp]:
    return dedup(u for r in rs for u in _walk(r, lambda x: x.op in {Ops.CONST, Ops.RANGE, Ops.BUFFER, Ops.PARAM})
                 if isinstance(c:=_native(u), tuple) and c[:2] in kinds)
  # a sum in a loop of its own is not one of them, loops have an order already
  before = [[u for u in made(a.src[off:], ("sum", k)) if all(r in a.ranges for r in u.ranges)] for k in (12, 13)]
  prev_rds = [*before[0], *before[1][-1:]]
  by_buf: dict[UOp, list] = {}
  for s in a.src[off:]:
    if s.op is Ops.STORE and s.src[1].op is Ops.ADD and s.src[1].dtype in SIMD_INTS|SUMS and (i:=_acc_after_info(s.src[0])):
      by_buf.setdefault(i[0], []).append((s, *i[1:]))
  for buf, items in by_buf.items():
    if len(items) < 4 or any(x[1] is not items[0][1] for x in items): continue
    ql, ns = _lower_reg_items(ctx, buf, items, 10, prev_rds)
    if ql is not None:
      return ql if off and not (k:=[s for s in a.src[off:] if s not in {x[0] for x in items}]) else a.replace(src=(*a.src[:off], *k, ql))
    if ns: return a.replace(src=(*a.src[:off], *(ns.get(s, s) for s in a.src[off:])))
  stored = [(s, s.src[1 if s.op is Ops.STORE else 2]) for s in a.src[off:] if s.op is Ops.STORE or _is_vst(s)]
  for s, val in stored:
    if s.op is not Ops.STORE or _acc_after_info(s.src[0]) is None:
      # what is stored, or a sum somewhere in it: the instruction that reads it also shifts and clamps it
      for u in dedup([val, *(x for x in _walk(val, lambda x: x.op in _WALK_STOP) if x.op is Ops.CAST and x.shape and _clamped(x) is not None)]):
        if u.op not in {Ops.CAST, Ops.STACK} or (qr:=_lower_qread(ctx, u, prev_rds, uq:=list[UOp]())) is None: continue
        same = {u: qr} if u.op is Ops.STACK or not u.shape else {u: qr, u.src[0]: qr.cast(u.src[0].dtype)}  # it is the same before the cast
        nsrc = tuple(_sub(x, same, {}) for x in a.src[off:])
        if not any(q in uq for q in made(nsrc, ("qdone", 10))): return a.replace(src=(*a.src[:off], *nsrc))
  by_cl: dict[tuple, list[tuple[int, UOp]]] = {}  # what one instruction can read: one type, one shift, the same limits
  for _, val in stored:
    for u in _walk(val, lambda x: x.op in _WALK_STOP):
      if u.op is Ops.CAST and not u.shape and (cl:=_clamped(u)) is not None:
        qhit = next((q for x in _walk(u, lambda x: x.op in _WALK_STOP | {Ops.LOAD}) for y in (x, *x.src)
                     if (q:=_acc_lane(y.src[0]) if y.op is Ops.LOAD else _lane_of_qdone(y)) is not None), None)
        key = (qhit[0] if qhit else None, u.dtype, frozenset(u.ranges), _shifted(cl[0])[1], *cl[1:])
        by_cl.setdefault(key, []).append((qhit[1] if qhit else 0, u))
  for (qref, *_), items_cl in by_cl.items():
    cs = dedup([u for _, u in (sorted(items_cl, key=lambda x: x[0]) if qref is not None else items_cl)])
    if len(cs) >= 4 and (qr:=_lower_qread(ctx, UOp.stack(*cs), prev_rds, uq:=list[UOp]())) is not None:
      repl = {k: v for i, k in enumerate(cs) if k is not (v:=qr.index(C(i, I32)) if qr.op is not Ops.STACK else qr.src[i])}
      nsrc = tuple(_sub(s, repl, {}) for s in a.src[off:])
      if repl and not any(q in uq for q in made(nsrc, ("qdone", 10))): return a.replace(src=(*a.src[:off], *nsrc))
  found = {u: p for s in a.src[off:] if s.op is Ops.STORE for is_acc in (_acc_after_info(s.src[0]) is not None,)
           for u in _walk(s.src[1], lambda x: x.op in _WALK_STOP or not is_acc and x.op is Ops.ADD and any(map(_comes_later, _flatten_add(x))))
           if not (is_acc and u is s.src[1]) and u.op is Ops.ADD and u.dtype in SIMD_INTS|SUMS and (p:=_extract_prods(u))[1]}
  if len(found) < 4 or not (works:=_pick_qacc({u: ps for u, (_, ps) in found.items()}, min_cost=4)): return None
  repl = _apply_work(10, works[0], {u: ts for u, (ts, _) in found.items()}, prev_rds, next(ctx))
  return a.replace(src=(*a.src[:off], *(_sub(s, repl, {}) for s in a.src[off:])))
def _lower_post_loop_after(a:UOp) -> UOp|None:
  if a.src[0].op is not Ops.BUFFER or a.src[0].addrspace is not AddrSpace.REG: return None
  for end in (e for e in a.src[1:] if e.op is Ops.END):
    b, rs = end, list[UOp]()
    while b.op is Ops.END: rs, b = [*rs, *b.src[1:]], b.src[0]
    for u in (b.src[1:] if b.op is Ops.AFTER and b.src[0].op is Ops.STACK else (b,)):
      if isinstance(c:=_native(u), tuple) and c[0] == "qloop" and c[5] == a.src[0].arg.slot:
        return UOp.native(("qdone", *c[1:]), dtype=c[7], shape=() if c[1] == 0 else (len(c[6]),)).call(_wrap_ends(u, rs), end)
  return None
def _lower_post_loop_load(ld:UOp) -> UOp|None:
  qd, l = (ld.src[0].src[0], _const_val(ld.src[0].src[1])) if ld.src[0].op is Ops.INDEX else (ld.src[0], 0)
  if not (isinstance(c:=_native(qd), tuple) and c[0] == "qdone") or l is None or int(l) not in c[6]: return None
  if c[1] != 0: return qd.index(C(c[6].index(int(l)), I32))
  return qd if _const_val(first:=_qloop_parts(qd.src[1])[2][0]) == 0 else qd + first
def _isel_qdone(u:UOp) -> UOp|None:
  if not (isinstance(c:=_native(u.src[0]), tuple) and c[:2] == ("qdone", 10)) or (pos:=_const_val(u.src[1])) is None: return None
  (_, _, dt, bnd, times, _, lo, odt, slot), (o, r, ins, m, ab), i = c, _qloop_parts(u.src[0].src[1]), int(pos)
  # the accumulator takes as many of the inner loops as it has room for, the loops around them add up what it has
  r, k = tuple(sorted(r, key=lambda x: x.arg)), 0
  while bnd * times > _qacc_bound(dt) and k < len(r): times, k = times//(int(r[k].vmax)+1), k+1
  lns = _make_read(10, dt, bnd, odt, len(lo), _run_qloop(10, (*o, *r[:k]), r[k:], m, slot=slot), slot, times)
  if k == 0: return lns[i] if _const_val(ins[i]) == 0 else lns[i] + ins[i]
  sts = [ab.index(C(l, I32)).store(ab.index(C(l, I32)).load() + lns[j]) for j, l in enumerate(lo)]
  return ab.src[0].after(_wrap_ends(UOp.group(*sts), r[:k])).index(C(lo[i], I32)).load()
def _lower_qread(ctx:itertools.count, u:UOp, prev_rds:Sequence[UOp]=(), used_qd:list[UOp]|None=None) -> UOp|None:
  if (dt:=u.dtype) not in {I8, I16}: return None
  if u.op is Ops.CAST and u.shape and (cl:=_clamped(u)) and \
     (n:=u.max_numel()) in {len(t.src) for t in _flatten_add(_shifted(cl[0])[0]) if t.op is Ops.STACK}:
    casts, cls = (u,)*n, [(_part(cl[0], i, 1, {}), *cl[1:]) for i in range(n)]
  else: casts, cls = u.src, [c for x in u.src if (c:=_clamped(x))]
  if not 4 <= len(casts) == len(cls) or len({(_shifted(x)[1], *lims) for x, *lims in cls}) != 1: return None
  ys, sh, (lo, hi) = [_shifted(x[0])[0] for x in cls], _shifted(cls[0][0])[1], cls[0][1:]
  if not 0 <= sh <= 12+12*(dt == I16): return None
  def _as_qd(t:UOp) -> tuple[UOp, int]|None:
    if (qd:=_lane_of_qdone(w:=_widened(t))) is None or w is t: return qd
    return qd if (c:=_native(qd[0]))[3]*c[4] <= min(int(c[7].max), -int(c[7].min)) else None
  # sums that are added up, like those of a loop that was cut, stay in the accumulator: the next loop goes on where the one before it has ended
  traced, carry = [([q for t in ts if (q:=_as_qd(t)) is not None], [t for t in ts if _as_qd(t) is None]) for ts in map(_flatten_add, ys)], None
  qds = dedup(q[0] for q in traced[0][0])
  if (used_qd is not None or not qds) and all(len(t[0]) == len(qds) and set(t[0]) == {(qd, i) for qd in qds} for i, t in enumerate(traced)):
    cs, loops, adds = [_native(qd) for qd in qds], [_qloop_parts(qd.src[1]) for qd in qds], [t[1] for t in traced]
    if all(c[2] == dt and len(c[6]) == len(casts) for c in cs) and all(_const_val(v) == 0 for x in loops for v in x[2]):
      # products that are in no loop come after them
      prods = {y: ps for y, ts in zip(ys, adds) if (ps:={t: m for t, m in _extract_prods(y)[1].items() if t in ts})}
      flat = [w for w in _pick_qacc(prods, (dt,), 0 if qds else 4) if list(w[2]) == ys] if prods else []
      adds = [[t for t in ts if not any(t in w[2][y] for w in flat)] for y, ts in zip(ys, adds)]
      parts: list[Part] = [(x[1], (), x[3], c[3], c[3]*c[4]) for c, x in zip(cs, loops)]
      parts += [((), (), w[1], w[4], w[4]) for w in flat]
      outer, bnd = loops[0][0] if loops else tuple(u.ranges), sum(p[4] for p in parts)
      if parts and (f:=_try_qread_fuse(casts, dt, bnd, adds, ys[0].dtype, ctx, sh, lo, hi)):
        if used_qd is not None: used_qd += qds
        acc = None if loops else _sum_op(10, *f[0], after=(*outer, *prev_rds), extra=next(ctx))
        for c, (o, r, _, m, _) in zip(cs, loops): acc = _run_qloop(10, o, r, m, f[0], slot=c[8], prev_rds=prev_rds, acc=acc)
        return f[1](functools.reduce(lambda acc, w: _macs_node(10, acc, w[1]), flat, acc))
      if parts: carry = qds, parts, outer, adds
  if carry is None and used_qd is not None and (reads:=[_sum_of_reads(_flatten_add(y)) for y in ys])[0] is not None and \
     all(x is not None and x[0] is reads[0][0] and x[3] == i for i, x in enumerate(reads)):
    (_, qd, rs, *_), adds = reads[0], [x[4] for x in reads if x]
    c, (o, r, ins, m, _) = _native(qd), _qloop_parts(qd.src[1])
    if c[2] == dt and len(c[6]) == len(casts) and all(_const_val(v) == 0 for v in ins):
      step = c[3]*c[4]
      whole = step*prod(int(r.vmax)+1 if isinstance(r.vmax, int) else I64.max for r in rs)
      carry = [qd], [(rs, r, m, step, whole)], tuple(x for x in o if x not in rs), adds
  if used_qd is not None and dt == I8 and carry is not None and (ret:=_carried(*carry[1:], ctx, sh, lo, hi, prev_rds)) is not None:
    used_qd += carry[0]
    return ret
  if any(_comes_later(t) for y in ys for t in _flatten_add(y)): return None
  ex = {y: _extract_prods(y) for y in ys if y.op is Ops.ADD and y.dtype in SIMD_INTS|SUMS}
  if (sums:={y: v[1] for y, v in ex.items() if v[1]}) and (works:=_pick_qacc(sums, (dt,), 4)):
    w, idx_map = works[0], {y: i for i, y in enumerate(ys)}
    if all(x in idx_map for x in w[2]):
      wi, adds = [idx_map[x] for x in w[2]], [[t for t in ex[x][0] if t not in w[2][x]] for x in w[2]]
      if (f:=_try_qread_fuse([casts[i] for i in wi], dt, w[4], adds, ys[0].dtype, ctx, sh, lo, hi)):
        rd = f[1](_macs_node(10, _sum_op(10, *f[0], after=(*u.ranges, *prev_rds), extra=next(ctx)), w[1]))
        return rd if wi == list(range(len(casts))) else u.replace(src=tuple({wi[i]: rd.index(C(i, I32)) for i in range(len(wi))}.get(i, x)
                                                                            for i, x in enumerate(u.src))) if u.op is Ops.STACK else None
  return None
def _lower_factor(ctx:itertools.count, c:UOp) -> UOp|None:
  """a factor of a product that is a clamped sum itself: one instruction reads, shifts and clamps it, as if it was stored"""
  if _native(c) != ("g",): return None
  for u in dedup(u for x in c.src[1:] if x.shape for u in _walk(x, lambda x: x.op in _WALK_STOP) if u.op is Ops.CAST and u.shape and _clamped(u)):
    if (qr:=_lower_qread(ctx, u, (), uq:=list[UOp]())) is None: continue
    new = tuple(_sub(x, {u: qr, u.src[0]: qr.cast(u.src[0].dtype)}, {}) for x in c.src[1:])
    # what else reads this sum would compute it once more
    if not any(q in uq for x in new for q in _walk(x, lambda x: x.op in _WALK_STOP)): return c.replace(src=(c.src[0], *new))
  return None
def _isel_accx(s:UOp) -> UOp|None:
  """a sum with dot products, those of loops first: each goes on with what the one before it has left in the accumulator"""
  if s.dtype not in SIMD_INTS|SUMS or s.op not in {Ops.ADD, Ops.CALL}: return None
  ts, acc, bound, slot = _flatten_add(s), None, 0, int.from_bytes(s.key[:4], "little") >> 1
  todo: list = [t for t in ts if isinstance(c:=_native(t), tuple) and c[:2] == ("qdone", 0)]
  if s.op is Ops.ADD: todo += _work_accx(_place_fn([s]), s, _extract_prods(s)[1])
  for x in todo:
    b = (c:=_native(x))[3]*c[4] if isinstance(x, UOp) else x[4]
    if acc is not None and bound + b > _qacc_bound(I16): break
    bound += b
    if isinstance(x, UOp):
      outer, inner, _, macs, _ = _qloop_parts(x.src[1])
      acc = _run_qloop(0, outer, inner, macs, slot=c[8], acc=acc)
    else: acc = _macs_node(0, _sum_op(0, after=(*s.ranges,), extra=slot) if acc is None else acc, x[1])
    ts = [t for t in ts if t is not x and (isinstance(x, UOp) or t not in x[2][s])]
  return functools.reduce(operator.add, [*ts, *_make_read(0, I16, bound, s.dtype, 1, acc, 0)]) if acc is not None else None
def _lower_nonloop_accx(u:UOp) -> UOp|None:
  return next((u.replace(src=(*u.src[:i], new, *u.src[i+1:])) for i, s in enumerate(u.src) if (new:=_isel_accx(s)) is not None), None)
def _coalesce_param_stores(u:UOp) -> UOp|None:
  if (off:=int(u.op is Ops.AFTER)) and not (u.src[0].op is Ops.STACK and u.src[0].dtype == VOID): return None
  groups: dict[Any, list[tuple[Place, UOp, UOp]]] = {}
  for st in u.src[off:]:
    if st.op is Ops.STORE and st.src[0].op in {Ops.INDEX, Ops.SHRINK} and (val:=st.src[1]).dtype in SIMD_INTS and st.src[0].buf_uop.op is Ops.PARAM:
      vals = val.src if val.op is Ops.STACK else tuple(val.index(C(i, I32)) for i in range(val.max_numel())) if val.shape else (val,)
      ls = groups.setdefault((st.src[0].buf_uop, val.dtype, frozenset(st.ranges)), [])
      ls.extend((_place(st.src[0], i, st.src[2:]), v, st) for i, v in enumerate(vals))
  st_subs: dict[UOp, UOp] = {}
  for ls in groups.values():
    dt, step = ls[0][1].dtype, LANES_BYTES // ls[0][1].dtype.itemsize
    if len(ls)*dt.itemsize % (LANES_BYTES//2) or len({x[2] for x in ls}) < 2 or len(ls) == step*len({x[2] for x in ls}): continue
    ls.sort(key=lambda x: x[0][1])
    parts = [ls[i:i+step] for i in range(0, len(ls), step)]
    rows = [(r, tuple(x[1] for x in p), p[0][0]) for p in parts if (r:=_in_a_row([x[0] for x in p]))]
    if len(rows) == len(parts) and all(_can_vec(_merged(vt)) or all(_clamped(v.src[0] if v.op is Ops.INDEX else v) for v in vt) for _, vt, _ in rows):
      nst = [UOp.native(("vst", len(vt)), dtype=VOID).call(p0[0][0].index(p0[2]), UOp.stack(*vt),
             *(() if _const_val(r[0]) is True else (r[0], C(r[1]*dt.itemsize, I32)))) for r, vt, p0 in rows]
      st_subs |= {**{x[2]: NOTHING for x in ls}, ls[0][2]: UOp.group(*nst) if len(nst) > 1 else nst[0]}
  return u.replace(src=(*u.src[:off], *(st_subs.get(s, s) for s in u.src[off:]))) if st_subs else None
def _lower_single_vst(st:UOp) -> UOp|None:
  if st.src[0].op not in {Ops.INDEX, Ops.SHRINK} or not (val:=st.src[1]).shape or val.dtype not in SIMD_INTS or \
     (n:=val.max_numel())*val.dtype.itemsize not in {LANES_BYTES, LANES_BYTES//2}: return None
  val = _merged(val.src) if val.op is Ops.STACK else UOp.stack(*(val.index(C(i, I32)) for i in range(n))) if val.op is Ops.LOAD else val
  if not _can_vec(val): return None
  at = [_place(st.src[0], i, st.src[2:]) for i in range(n)]
  ptr, c, nb = ((at[0][0][0].index(at[0][2]), r[0], r[1]*val.dtype.itemsize) if (r:=_in_a_row(at)) else
                (st.src[0].src[0].index(st.src[0].src[1].get_idx()), _all_true(st.src[0].src[1].get_valid(), *st.src[2:]), 0))
  return UOp.native(("vst", n), dtype=VOID).call(ptr, val, *(() if _const_val(c) is True else (c, C(nb, I32))))
def _drop_qloop_end(u:UOp) -> UOp|None:
  if (o:=int(u.op is Ops.AFTER)) and u.src[0].op is Ops.BUFFER and u.src[0].addrspace is AddrSpace.REG: return None
  def is_ql(x:UOp) -> bool:
    while x.op is Ops.END: x = x.src[0]
    return (isinstance(c:=_native(x), tuple) and c[0] == "qloop") or (
      x.op is Ops.AFTER and x.src[0].op is Ops.STACK and x.src[0].dtype == VOID and all(is_ql(s) for s in x.src[1:]))
  if not any(is_ql(s) for s in u.src[o:]): return None
  kept = tuple(dedup(r for s in u.src[o:] for r in ((s.ranges if o else ()) if is_ql(s) else (s,))))
  return u.src[0] if o and not kept else u.replace(src=(*u.src[:o], *kept))
def _is_vector(u:UOp) -> bool: return isinstance(c:=_native(u), P) or isinstance(c, tuple) and c[:2] == ("sum", 13)
def _spill_qread(u:UOp) -> UOp|None:
  # if a part of it is no instruction, _can_vec would not see that behind the buffer
  if not _is_vector(q:=u.src[0]) or not _can_vec(q): return None
  # there is no counter in the instruction selection: the content of the vector is the number of its buffer, two vectors never share one
  slot = c[2] if isinstance(c:=_native(q), tuple) and isinstance(c[2], int) else -10000 - int.from_bytes(_content(q), "little")
  b = UOp.placeholder((LANES_BYTES//q.dtype.itemsize,), q.dtype, slot, AddrSpace.LOCAL)
  return b.after(UOp.native(("vst", q.max_numel()), dtype=VOID).call(b.index(C(0, I32)), q)).index(u.src[1]).load()
def _collapse_idx_stack(s:UOp) -> UOp|None:
  return v if len(s.src) >= 4 and s.src[0].op is Ops.INDEX and _is_vector(v:=s.src[0].src[0]) and len(s.src) == v.max_numel() and \
              all(u.op is Ops.INDEX and u.src[0] is v and _const_val(u.src[1]) == i for i, u in enumerate(s.src)) else None
_NON_ADD_USERS = (Ops.STORE, Ops.CAST, Ops.SHR, Ops.SHL, Ops.MAX, Ops.WHERE, Ops.MUL, Ops.SUB, Ops.CMPLT, Ops.CMPEQ, Ops.STACK)
pm_pre_isel = PatternMatcher([
  (UPat(Ops.CALL, name="c"), _emit_macs_step), (UPat(Ops.CALL, name="c"), _lower_factor), (UPat(Ops.STORE, name="st"), _lower_acc_loop_store),
  (UPat((Ops.AFTER, Ops.SINK), name="u"), _coalesce_param_stores), (UPat((Ops.AFTER, Ops.SINK), name="a"), _lower_store_group),
  (UPat(Ops.AFTER, name="a"), _lower_post_loop_after), (UPat(Ops.LOAD, name="ld"), _lower_post_loop_load), (UPat(Ops.STORE, name="st"),
  _lower_single_vst), (UPat((Ops.CAST, Ops.STACK), name="u"), _lower_qread), (UPat(Ops.STACK, name="s"), _collapse_idx_stack)])

# ***** 3. Official Bottom-Up Instruction Selection (isel_matcher) *****

def _reg(x:UOp) -> UOp:
  return x if (c:=_const_val(x)) is None else _pie_ins(P.VLDBC, C(int(c), x.dtype), dtype=x.dtype) if c else _pie_ins(P.VZERO, dtype=x.dtype)
def _ins(op:PIEOps, *xs:UOp, dtype:DType|None=None) -> UOp:
  return _pie_ins(op, *map(_reg, xs), *((C(0, I32),) if op is P.VMUL else ()), dtype=dtype or xs[0].dtype)
def _shr(x:UOp, by:int) -> UOp: return _pie_ins(P.VMUL, x, _reg(C(1, x.dtype)), C(by, I32), dtype=x.dtype) if by else x
def _limit(v:UOp, lo:int, hi:int) -> UOp:
  w = _ins(P.VMAX, v, C(lo, v.dtype)) if lo != v.dtype.min else v
  return _ins(P.VMIN, w, C(hi, v.dtype)) if hi != v.dtype.max else w
def _consts(vals:Sequence[int], dt:DType) -> UOp:
  return _pie_ins(P.VLD, *(C(c, dt) for c in (*vals, *[0]*(LANES_BYTES//dt.itemsize - len(vals)))), dtype=dt, lanes=len(vals))
def _temporary(what:UOp) -> UOp:
  slot = -10000 - int.from_bytes(_content(what), "little")
  return UOp.placeholder((LANES_BYTES//what.dtype.itemsize,), what.dtype, slot, AddrSpace.LOCAL).index(C(0, I32))

def _isel_row(s:UOp) -> UOp|None:
  if (n:=len(s.src)) < 4 or (dt:=s.src[0].dtype) not in SIMD_INTS or n*dt.itemsize > LANES_BYTES: return None
  for count in dedup((n, LANES_BYTES//2//dt.itemsize)):
    if count > n or any(_const_val(u) != 0 for u in s.src[count:]): continue
    if len(at:=[a for u in s.src[:count] if (a:=_address(u)) is not None]) != count or (row:=_in_a_row(at)) is None: continue
    nb, ptr = count*dt.itemsize, at[0][0][0].index(at[0][2])
    # without the condition there are the first bytes only, if any, and zeros
    if (free:=row[1]*dt.itemsize): ptr = _c(f"__pie_part({{0}}, {{1}}, {free}, {{2}})", row[0], ptr, _temporary(ptr), dtype=dt, inline=True)
    cond = () if free or _const_val(row[0]) is True else row[:1]
    if nb in {LANES_BYTES, LANES_BYTES//2} and _is_aligned16(at[0][2], dt.itemsize, nb):
      return _pie_ins(P.VLD if nb == LANES_BYTES else P.VLD_L, ptr, *cond, dtype=dt, lanes=n)
    return _pie_ins(P.VLD_LU if nb == LANES_BYTES//2 and n > count else P.VLD_U, ptr, C(nb-1, I32), *cond, dtype=dt, lanes=n)
  return None

def _isel_all_known(s:UOp) -> UOp|None:
  if len(s.src) < 4 or (dt:=(x:=s.src[0]).dtype) not in SIMD_INTS or len(s.src)*dt.itemsize > LANES_BYTES: return None
  if len(vals:=[int(c) for u in s.src if (c:=_const_val(u)) is not None]) == len(s.src): return _consts(vals, dt) if len(set(vals)) > 1 else None
  if any(u is not x for u in s.src): return None
  return _pie_ins(P.VLDBC, x.src[0] if x.op is Ops.LOAD and len(x.src) == 1 and x.src[0].op is Ops.INDEX and
                  _const_val(x.src[0].src[1].get_valid()) is True else x, dtype=dt, lanes=1)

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
    high = _pie_ins(P.VUNZIP16, *(_pie_ins(P.VSR32, x, C(16, I32), dtype=I32) for x in (los, his)), dtype=I16, lanes=min(n, 8))
    half = at.alu(Ops.AND, C(step//2, I16)).alu(Ops.CMPEQ, C(step//2, I16)).alu(Ops.WHERE, high, low)
    parts.append(half if step == 2 else at.alu(Ops.AND, C(1, I16)).alu(Ops.CMPEQ, C(1, I16)).alu(Ops.WHERE, _shr(half, 8), half))
  v = parts[0] if step == 2 else _pie_ins(P.VUNZIP8, parts[0], parts[-1], dtype=dt, lanes=n)
  return v if always else _merged(conds).alu(Ops.WHERE, v, C(0, dt))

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
    v = _pie_ins(P.VMUL, *map(_reg, args[0]), C(k, I32), dtype=dt)
    return _limit(_shr(_ins(P.VADDS, v, C(c >> k, dt)), n-k) if c else v, lo, hi)
  dep = (*u.ranges, *(x for pr in args for x in pr))
  acc = _pie_ins(P.QINIT, *_pack_qinit((), c, dt), dtype=I64, after=dep) if c else _pie_ins(P.QZERO, dtype=I64, after=dep)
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
  return _pie_ins(P.VUNZIP8 if dt.itemsize == 1 else P.VUNZIP16, *map(_reg, hs), dtype=dt, lanes=n*2) \
    if all(map(_can_vec, hs:=(_part(x, 0, n, {}), _part(x, n, n, {})))) else None

def _whole(vs:list[UOp], size:int) -> tuple[list[UOp], int]:
  """the vectors that these lanes are a part of, and which part of them they are"""
  alu, to, at = GroupOp.ALU|{Ops.CAST, Ops.BITCAST}, dict[UOp, UOp](), list[int]()
  for u in dedup(u for v in vs for x in [v.sink(), *_walk(v, lambda x: x.op not in alu)] for u in x.src if u.op not in alu and u._shape):
    x, c = (y.src[0], _const_val(y.src[1])) if u.op is Ops.STACK and (y:=u.src[0]).op is Ops.INDEX else (u, None)
    if u.op is Ops.STACK and all(y is u.src[0] for y in u.src): to[u] = UOp.stack(*u.src[:1]*size)
    elif c is None or len(u.src)*2 != size or c % len(u.src) != 0 or not c-c%size+size <= x.max_numel() or u.dtype.itemsize*size > LANES_BYTES or \
         any(y is not x.index(C(c+i, I32)) for i, y in enumerate(u.src)): return vs, 0
    else: to[u], at = UOp.stack(*(x.index(C(c-c%size+i, I32)) for i in range(size))), [*at, c%size//len(u.src)]
  return ([_sub(v, to, {}) for v in vs], at[0]) if len(set(at)) == 1 else (vs, 0)

def _isel_wide(u:UOp) -> UOp|None:
  """a value or a product in a type of twice the size: its lower and its upper half are calculated and put side by side"""
  if u.op is Ops.CAST and (x:=u.src[0]).op is Ops.STACK and all(y is x.src[0] for y in x.src): return UOp.stack(*[x.src[0].cast(u.dtype)]*len(x.src))
  # a product in the type of its factors that is cast is the whole product, as in C
  value = (m:=_extract_widening_mul(u)) is None or u.op is Ops.CAST and (_const_val(m[1]) == 1 or m[2].itemsize < u.src[0].dtype.itemsize)
  if not _fits_q(u) or u.max_numel() == 1 or value and u.op is Ops.MUL: return None
  *xs, dt = (u.src[0], u.src[0].dtype) if m is None or value else m
  if (size:=dt.itemsize*2) > u.dtype.itemsize: return None
  if size < u.dtype.itemsize: return functools.reduce(operator.mul, [x.cast(I16 if dt == I8 else U16) for x in xs]).cast(u.dtype)
  xs, part = _whole(xs, LANES_BYTES//dt.itemsize)
  if not all(map(_can_vec, xs)): return None
  lo, hi = [_pie_ins(P.VMUL, *map(_reg, xs), C(k, I32), dtype=dt) for k in (0, size*4)] if len(xs) == 2 else \
           (_reg(*xs), _ins(P.VCMP_LT, *xs, C(0, dt)) if dt in _INTS else _pie_ins(P.VZERO, dtype=dt))
  return _pie_ins(P.VZIP8 if size == 2 else P.VZIP16, lo, hi, *[C(1, I32)]*part, dtype=u.dtype)

def _isel_sum(u:UOp) -> UOp|None:
  if _fits_q(u) and _fits(u): return _ins(P.VADDS if u.op is Ops.ADD else P.VSUBS, *u.src)
  if not _fits_q(u) or u.op is Ops.SUB or u.dtype != I32: return None
  *some, last = sorted(_flatten_add(u), key=lambda t: max(-(x:=_limits(t))[0], x[1]))
  # the instruction saturates. It can not if the signs are different, and then a flipped sign of one of them is the same flip in the result
  x, top = functools.reduce(lambda x, y: x.alu(Ops.ADD, y), some), C(I32.min, I32)
  same = x.alu(Ops.XOR, last).alu(Ops.AND, top).alu(Ops.XOR, top)
  return _ins(P.VADDS, x.alu(Ops.XOR, same), last).alu(Ops.XOR, same)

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

def _loaded(u:UOp) -> UOp|None:
  """the instruction for a vector that is loaded, not calculated"""
  if u.op is not Ops.STACK or (v:=_isel_row(u) if _isel_row(u) is not None else _isel_all_known(u)) is None: return None
  return v if _is_pointer(_pie_operands(v)[0]) else None
def _isel_sum_call(c:UOp) -> UOp|None:
  if not isinstance(code:=_native(c), tuple): return None
  if code == ("gather",): return _pie_ins(P.VLD, *c.src[1:], dtype=c.dtype, lanes=len(c.src)-1)
  if code == ("soon",) and (v:=_loaded(c.src[1])) is not None:
    return _pie_ins(_native(v), *_pie_operands(v), dtype=v.dtype, lanes=v.max_numel(), after=c.src[2:])
  if code[0] == "vst":
    ptr, val, *cond = c.src[1:]
    val = v if _can_vec(v:=_merged(val.src) if val.op is Ops.STACK else val) else _pie_ins(P.VLD, *val.src, dtype=val.dtype, lanes=len(val.src))
    size, at, q = int(code[1])*(sz:=val.dtype.itemsize), ptr.src[1], _reg(val)
    if not cond and size == LANES_BYTES and _is_aligned16(at, sz, 8) and not _is_aligned16(at, sz):
      return UOp.group(_pie_ins(P.VST_L, ptr, q), _pie_ins(P.VST_H, ptr.src[0].index(at+C(8//sz, I32)), q))
    st, tmp, free = P.VST if size == LANES_BYTES else P.VST_L, _temporary(ptr), int(_const_val(cond[1])) if cond else 0
    if _is_aligned16(at, sz, size):
      if not free: return _pie_ins(st, ptr, q, *cond[:1])
      done = _pie_ins(st, _c("({0}?{1}:{2})", cond[0], ptr, tmp, dtype=ptr.dtype, inline=True), q)
      return _c(f"if (!{{2}}) __pie_copy({{0}}, {{1}}, {free});", ptr, tmp.after(done), cond[0])
    return _c(f"__pie_copy({{0}}, {{1}}, {f'{{2}}?{size}:{free}' if cond else size});", ptr, tmp.after(_pie_ins(st, tmp, q)), *cond[:1])
  if code[0] != "sum": return None
  (_, kind, extra), (acc, *args) = code, c.src[1:]
  if isinstance(extra, int): acc = acc.after(C(extra, I32))
  if kind in {0, 10}: return _pie_ins(P.QINIT if acc.without_after is not NOTHING else P.QZERO if kind else P.AZERO, acc, *args, dtype=I64)
  if kind in {1, 11}: return _pie_ins(P.AMAC if kind == 1 else P.QSMAC if extra else P.QMAC, acc, *map(_reg, args[:2]), *args[2:], dtype=I64)
  if kind == 14: return _pie_ins(P.QSTORE, args[0], acc)
  if kind == 2: return _c(_READ_ACCX[c.dtype], acc, dtype=c.dtype)
  if kind == 12: return _c(f"__pie_qread_{_const_val(args[1])}({{0}});", args[0], acc, args[2])
  return _limit(_pie_ins(P.QREAD, acc, args[0], dtype=c.dtype, lanes=c.max_numel()), *(int(_const_val(x)) for x in args[1:]))

_READ_ACCX = {I32: '({{ int _v; __asm__ volatile("rur.accx_0 %0" : "=r"(_v)); _v; }})', I64: '({{ unsigned int _v; int _h; '
              '__asm__ volatile("rur.accx_0 %0\\nrur.accx_1 %1" : "=r"(_v), "=r"(_h)); (long long)(signed char)_h << 32 | _v; }})'}
def _fits_q(u:UOp) -> bool: return bool(u.shape) and u.max_numel() * u.dtype.itemsize <= LANES_BYTES
_VEC, _INTS, BITS = tuple(SIMD_INTS), (I8, I16, I32), {Ops.AND: P.ANDQ, Ops.OR: P.ORQ, Ops.XOR: P.XORQ}
_A, _B, _C, _M = UPat.var("a"), UPat.var("b"), UPat.cvar("c").cast(), UPat.var("m", dtypes.bool)

pm_isel = PatternMatcher([
  (UPat(Ops.INDEX, name="u"), _isel_qdone), (UPat((Ops.AFTER, Ops.SINK), name="u"), _drop_qloop_end),
  (UPat(Ops.CALL, name="c"), _emit_macs_step), (UPat(Ops.CALL, name="c"), _isel_sum_call), (UPat(Ops.INDEX, name="u"), _spill_qread),
  (UPat(_NON_ADD_USERS, name="u"), _lower_nonloop_accx), (UPat(Ops.CALL, name="s"), _isel_accx), (UPat(Ops.STACK, name="s"), _collapse_idx_stack),
  (UPat(Ops.STACK, _VEC, name="s"), lambda s: None if not _fits_q(s) or s.src[0].op is not Ops.CAST or s.src[0] is s.src[-1] or
   (m:=_same_operation(s)) is None or not _can_vec(m) else m),
  (UPat((Ops.WHERE, Ops.MAX, Ops.XOR), _VEC, name="u"), lambda u: None if not _fits_q(u) or (m:=_min_max(u)) is None else
   _ins(m[0], *m[1]) if u.dtype in _INTS else _flip(_ins(m[0], *map(_flip, m[1])))),
  (UPat(Ops.STACK, name="s"), _isel_all_known), (UPat(Ops.STACK, name="s"), _isel_row), (UPat((Ops.ADD, Ops.SUB), _INTS, name="u"), _isel_sum),
  (UPat(Ops.STACK, tuple(SMALL_INTS), name="s"), _isel_lookup), (UPat(Ops.CAST, (I8, I16), name="u"), _isel_limited_sum),
  (UPat(Ops.CAST, (I8, I16), name="u"), _isel_fixed_point), (UPat(Ops.CAST, _VEC, name="u"), _isel_halves),
  (UPat(Ops.CAST, (I16, U16, I32), src=(UPat(dtype=tuple(SMALL_INTS)),), name="u"), _isel_wide),
  (UPat(Ops.MUL, (I16, U16, I32), name="u"), _isel_wide),
  (UPat(Ops.MUL, tuple(SMALL_INTS), src=(_A, _B), name="u"), lambda u, a, b: _ins(P.VMUL, a, b) if _fits_q(u) else None),
  (UPat((Ops.SHL, Ops.SHR), I32, src=(_A, _C), name="u"), lambda u, a, c:
   _pie_ins(P.VSL32 if u.op is Ops.SHL else P.VSR32, _reg(a), C(c.arg, I32), dtype=I32) if _fits_q(u) and 0 <= c.arg < 32 else None),
  (UPat(tuple(BITS), _VEC, src=(_A, _B), name="u"), lambda u, a, b: _ins(BITS[u.op], a, b) if _fits_q(u) else None),
  (UPat(Ops.WHERE, _VEC, src=(_M, _A, UPat(Ops.CONST, arg=0).cast()), name="u"), lambda u, m, a:
   None if not _fits_q(u) else _mask(m, a) if _const_val(a) == -1 else _ins(P.ANDQ, a, _mask(m, a))),
  (UPat(Ops.WHERE, _VEC, src=(_M, _A, _B), name="u"), lambda u, m, a, b:
   _ins(P.XORQ, _ins(P.ANDQ, _ins(P.XORQ, a, b), _mask(m, a)), b) if _fits_q(u) else None),
  (UPat((Ops.AND, Ops.OR), src=(_A, _B), name="m").cast(_INTS, name="u"), lambda u, m, a, b:
   _ins(BITS[m.op], _mask(a, u), _mask(b, u)) if _fits_q(u) and a.dtype == dtypes.bool else None),
  (UPat((Ops.CMPLT, Ops.CMPEQ), src=(UPat.var("a", (I8, U8)), _B), name="m").cast(I16, name="u"), lambda u, m, a, b:
   _pie_ins(P.VZIP8, x:=_mask(m, a), x, dtype=I16) if _fits_q(u) else None),
  (UPat((Ops.CMPLT, Ops.CMPEQ), src=(UPat.var("a", (I16, U16, I32)), _B), name="m").cast((I8, I16), name="u"), lambda u, m, a, b:
   _isel_halves(m.cast(I16 if a.dtype.itemsize == 2 else I32).cast(u.dtype)) if _fits_q(u) and a.dtype.itemsize > u.dtype.itemsize else None),
  (UPat((Ops.CMPLT, Ops.CMPEQ), src=(_A, _B), name="m").cast(_INTS, name="u"), lambda u, m, a, b:
   _ins(P.VCMP_LT if m.op is Ops.CMPLT else P.VCMP_EQ, *((a, b) if a.dtype in _INTS else (_flip(a), _flip(b))), dtype=u.dtype)
   if _fits_q(u) and a.dtype in SIMD_INTS and a.dtype.itemsize == u.dtype.itemsize else None),
  (UPat((Ops.CAST, Ops.BITCAST), _VEC, src=(UPat.var("a", _VEC),), name="u"), lambda u, a:
   _ins(P.ORQ, a, a, dtype=u.dtype) if _fits_q(u) and a.dtype.itemsize == u.dtype.itemsize else None),
])

# ***** 4. Register Allocation (Q + QACC + ACCX + SAR), SAR Dedup, Peephole Fusion & Pointer Auto-Inc *****

_LOOP_DONE = "{0} = {1};"  # the hardware has done all steps of this loop
def _back_and_forth(uops:list[UOp], in_order:set[UOp]) -> dict[UOp, bool]:
  if any(u.op is Ops.PARAM and u.addrspace is AddrSpace.ALU or u.op is Ops.BACKEDGE for u in uops): return {}
  nest, ret, uses = list[UOp](), list[tuple[UOp, bool]](), dict[UOp, set[UOp]]()
  in_order = in_order | {u.src[1] for u in uops if _native(u) == _LOOP_DONE}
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
  return dict(ret)

def _is_pointer(u:UOp) -> bool:
  if (u:=u.without_after).op is Ops.CALL: return u.arg.inline
  return u.op is Ops.INDEX and u.dtype != dtypes.bool and u.src[0].addrspace is not AddrSpace.ALU
def _step(t:UOp, r:UOp|None) -> int|None:
  """what one step of the loop adds to a term of an address"""
  if r is None or r not in t.ranges or t is r: return int(t is r)
  if t.op not in {Ops.MUL, Ops.SHL} or t.src[0] is not r or (c:=_const_val(t.src[1])) is None: return None
  return int(c) if t.op is Ops.MUL else 1 << int(c)
def _memory(u:UOp, r:UOp|None) -> tuple[tuple, int]|None:
  """where an instruction reads or writes: what is the same in all steps of the loop and the bytes that a step adds, the bytes after that"""
  if (p:=(ops:=_pie_operands(u))[0]).op is not Ops.INDEX or not _is_pointer(p):
    return None if r is not None and any(r in x.ranges for x in ops) else ((tuple(ops[:1] if _is_pointer(p) else ops), u.dtype, 0), 0)
  terms, const = _offset(p.src[1].get_idx())
  if None in (steps:={t: _step(t, r) for t in terms}).values(): return None
  size = p.dtype.itemsize
  return (p.src[0], (frozenset(t for t in terms if not steps[t]), const*size >> 15), sum(n or 0 for n in steps.values())*size), const*size
def _zipped(name:str, x:str, y:str, a:str, b:str, high:str="") -> str:
  """both operands change to one half of the result each, x is the lower one or the upper one"""
  lo, hi = (y, x) if high else (x, y)
  if (a, b) == (hi, lo): return f"{name} {a}, {b}\nee.orq {x}, {y}, {y}"
  return "\n".join([*(f"ee.orq {to}, {q}, {q}" for to, q in sorted(((lo, a), (hi, b)), key=lambda m: m[0] == b) if to != q), f"{name} {lo}, {hi}"])

def entry_args(params:Iterable[tuple[AddrSpace|None, DType, str]]) -> Iterator[str]:
  """the arguments of a program in C, from the words that the device gets: a value of 64 bits is in two, everything else in one"""
  at = 0
  for space, dt, ctype in params:
    yield f"*(const {ctype}*)&a[{at}]" if space is AddrSpace.ALU else f"(void*)a[{at}]"
    at += 2 if space is AddrSpace.ALU and dt.itemsize == 8 else 1

def _without_dead_stores(uops:list[UOp], slots:list[UOp]) -> list[UOp]:
  """regalloc stores a spilled value after every write, an accumulator in each step of its loop. A store that no fill can read is left out"""
  at = [next((s for s in u.src if s in known), None) for known in [set(slots)] for u in uops]
  writes = [_native(u) in {P.QSTORE, P.ASTORE, P.VST} for u in uops]
  jumps, opened, live = dict[int, int](), list[int](), [frozenset[UOp]()]*(len(uops)+1)
  for i, u in enumerate(uops):  # a loop or a condition can be skipped, and the end of a loop goes back to its first step
    if u.op in {Ops.RANGE, Ops.IF}: opened.append(i)
    elif u.op in {Ops.END, Ops.BACKEDGE, Ops.ENDIF}:
      jumps[start:=opened.pop()] = i+1
      if u.op is not Ops.ENDIF: jumps[i] = start+1
  while True:  # the slots that are read later, before each instruction
    now = live.copy()
    for i in reversed(range(len(uops))):
      now[i] = now[i+1] | now[jumps.get(i, i+1)]
      if (s:=at[i]) is not None: now[i] = now[i] - {s} if writes[i] else now[i] | {s}
    if now == live: return [u for i, u in enumerate(uops) if not writes[i] or (s:=at[i]) is None or s in live[i+1]]
    live = now

class VectorLinearContext(LinearContext):
  ren: "ESP32S3Renderer"
  def __init__(self, ren, uops):
    super().__init__(ren, uops)
    # the loops of a sum in C
    self.in_order = {r.arg for u in uops if u.op is Ops.AFTER and any(x.op is Ops.STORE for x in u.src) for r in u.src[1:] if r.op is Ops.RANGE}
    self.slots, self.spilled = list[UOp](), 0
  def assign_spill_slot(self, r):  # all are in one array: one pointer can move from one to the next
    self.slots.append(slot:=_c("_spilled", dtype=I8, inline=True).index(C(self.spilled, I32)))
    self.spilled += 48 if r is QACC else 16
    return slot
  def assembly(self, block:list[UOp], r:UOp|None=None) -> list[UOp]|None:
    """These instructions as one statement. What they load and store near each other has one pointer, that they move along.
    With r they are all that is in this loop, and the hardware counts it without a branch: if a step moves an address by the same number of bytes"""
    ret, uses, moves, lines, known = [_c("{{")], dict[tuple, list[tuple[int, int]]](), dict[int, tuple[str, int]](), list[str](), ""
    # without its condition an instruction is skipped, and a vector that it loads is 0
    conds = [next((x for x in _pie_operands(u) if x.dtype == dtypes.bool), None) for u in block]
    tests = dedup(c for c in conds if c is not None)
    if r is not None and any(r in c.ranges for c in tests): return None
    for i, u in enumerate(block):
      if "{p}" not in ASM[_native(u)]: continue
      if (at:=_memory(u, r)) is None: return None
      # an address that is only used under one condition can be anything without it
      uses.setdefault((*at[0], conds[i]), []).append((i, at[1]))
      if len(uses) > 6: return None if r is not None else [*(self.assembly(block[:i]) or []), *(self.assembly(block[i:]) or [])]
    for k, ((_, _, step, _), places) in enumerate(uses.items()):
      ops, name = _pie_operands(block[places[0][0]]), f"_p{k}"
      if _is_pointer(ops[0]): ret.append(_c(f"const char *{name} = (const char*)({{0}});", ops[0]))
      else:  # values, they are written to memory first
        vals = ", ".join(f"{{{i}}}" if (c:=_const_val(x)) is None else str(int(c)) for i, x in enumerate(ops))
        ctype = "static const "*("{" not in vals) + self.ren.render_dtype(ops[0].dtype)
        ret.append(_c(f"{ctype} {name}_{'[] __attribute__((aligned(16)))'*(len(ops) > 1)} = {{{{{vals}}}}}; "
                      f"const char *{name} = (const char*)&{name}_;", *ops))
      end = places[0][1] + step if r is not None else places[-1][1] + 16*(len(places) > 1 and _native(block[places[-1][0]]) in MOVES)
      for (i, here), then in zip(places, [*(at for _, at in places[1:]), end]): moves[i] = (name, then-here)
    for i, u in enumerate(block):
      op, ops, (name, by) = P(_native(u)), _pie_operands(u), moves.get(i, ("", 0))
      x, y = [*(f"q{q.arg.slot}" for q in regs(u) if q in Q), "", ""][:2]
      args = [q for q in (ops if not name else ops[1:] if _is_pointer(ops[0]) else []) if vdef(q) not in {QACC, ACCX} and q.dtype != dtypes.bool]
      names = [str(int(c)) if (c:=_const_val(q)) is not None else f"q{rdef(q).arg.slot}" for q in args]
      size, t, p = u.dtype.itemsize, SUFFIXES.get(args[0].dtype if args and op is not P.QREAD else u.dtype, ""), f"%[{name}]"
      (what, _, rest), last = lines[-1].partition(" ") if lines else ("", "", ""), P(_native(block[i-1]) if i else P.VZERO)
      own, with_load = by if by in (range(0, 128*size, size) if op is P.VLDBC else MOVES.get(op, ())) else 0, WITH_LOAD.get(last, ())
      if op is P.VLD and with_load and conds[i] is None and not ("{x}" in ASM[last] and rest.startswith(x)) and (own != by or by in with_load):
        own = by if by in with_load else 16 if len(with_load) == 1 else 0
        lines[-1] = f"{what}.ld.{f'incp {x}, {p}' if len(with_load) == 1 else f'ip {x}, {p}, {own}'}, {rest}"
      else:
        text = ASM[op].format(*names, x=x, y=y, p=p, by=own, t=t, bits=size*8)
        if op in ZIPS: text = _zipped(text.split(" ")[0], x, y, *names[:3 if "vzip" in text else 2])
        if conds[i] is not None: text = (zero:=f"ee.zero.q {x}\n"*(x != "")) + f"beqz %[c{tests.index(conds[i])}], 2f\n{text.removeprefix(zero)}\n2:"
        lines += [line for line in text.split("\n") if line != known]
        known = next((line for line in reversed(lines) if line.startswith("ssai")), "")
      low = (by - own + 128) % 256 - 128
      lines += [f"addmi {p}, {p}, {by-own-low}"]*(by-own != low) + [f"addi {p}, {p}, {low}"]*(low != 0)
    if r is not None and (len(lines) > 75 or any(not -32768 <= by < 32512 for _, by in moves.values())): return None
    if r is not None: lines = ["loopgtz %[n], 1f", *lines, *["nop"]*(lines[-1] == "2:"), "1:"]  # a branch to the end would leave the loop
    text, moved = '\\n"\n  "'.join(lines), dedup(name for name, by in moves.values() if by)
    # a: not the stack pointer, that some instructions would move, if only to come back
    outs = [f'[{name}]"+&a"({name})' for name in moved] + ['[e]"=&r"(_e)']*(any_e:="%[e]" in text)
    ins = [f'[{name}]"a"({name})' for name in dedup(name for name, _ in moves.values()) if name not in moved]
    ins += [f'[r{n}]"r"({n})' for n in dedup(re.findall(r"%\[r(\d+)\]", text))] + [f'[c{i}]"r"({{{i}}})' for i in range(len(tests))]
    if r is not None: ins.append(f'[n]"r"({{{len(tests)}}})')
    ret.append(_c(f'{"int _e; "*any_e}__asm__ volatile(\n  "{text}" : {", ".join(outs)} : {", ".join(ins)} : "memory");',
                  *tests, *([] if r is None else r.src)))
    return [*ret, _c("}}"), *([_c(_LOOP_DONE, r, r.src[0])] if r is not None else [])]
  def insert_linearized(self, uops:list[UOp]) -> list[UOp]:
    ret, block = [_c(f"char _spilled[{self.spilled}] __attribute__((aligned(16)));")]*(self.spilled > 0), list[UOp]()
    loop: UOp|None = None
    ret += [x for s in self.slots for x in (s.src[0], s.src[1].src[0], s.src[1], s)]
    for u in _without_dead_stores(uops, self.slots):
      if _is_pie(u): block.append(u)
      elif u.op in {Ops.RANGE, Ops.END, Ops.BACKEDGE, Ops.IF, Ops.ENDIF, Ops.BARRIER, Ops.STORE, Ops.SINK} or \
           u.op is Ops.CALL and not u.arg.inline or \
           u.op is Ops.LOAD and any(_native(x) in {P.VST, P.VST_L, P.VST_H, P.QSTORE, P.ASTORE} for x in block):
        code = self.assembly(block, loop) if u.op is Ops.END and loop is not None and block and len(u.src) == 2 else None
        ret += [*(code or (self.assembly(block) if block else None) or []), u]
        block, loop = [], u if u.op is Ops.RANGE else None
      else: ret.append(u)
    # the first of the loops that go back and forth is for the caller to turn, each of the others turns every time
    turned = _back_and_forth(ret, {u for u in ret if u.op is Ops.RANGE and u.arg in self.in_order})
    self.turns = {r: i*inner for i, (r, inner) in enumerate(turned.items(), 1)}
    return [_c(f"int _turn{i} = 0;") for i in self.turns.values() if i] + ret

def _virtual_registers(ctx:VectorLinearContext, x:UOp):
  if not _is_pie(x):  # two reads of an accumulator are not the same
    return ((ret:=x.replace(src=(*x.src, C(next(ctx.vregs), I32)))), [ret]) if any(vdef(s) is not None for s in x.src[1:]) else None
  op, acc = _native(x), QACC if _native(x).name[0] == "Q" else ACCX
  if op in {P.QMAC, P.QSMAC, P.AMAC}: dst = [UOp.stack(acc).after(unwrap(vdef(x.src[1])))]
  else:
    dst = [vreg(next(ctx.vregs), x.dtype, Q) for name in ("{x}", "{y}") if name in ASM[op]]
    if op in {P.QZERO, P.QINIT, P.QREAD, P.AZERO, P.ALOAD}: dst.append(vreg(next(ctx.vregs), I64, (acc,)))
  return (ret:=x.src[1].ins(op, *x.src[2:], dtype=x.dtype, regs=tuple(dst)) if dst else x), [ret]

# the instructions are in order now: what only had to come before is no value that an instruction reads, it would be kept in a register until there
pm_pre_regalloc = PatternMatcher([
  (UPat(Ops.CALL, name="x"), _virtual_registers), (UPat(Ops.AFTER, name="x"), lambda x: (x.src[0], [])),
  (UPat((Ops.STACK, Ops.SINK), dtypes.void, name="x"), lambda x: ((ret:=x.replace(src=())), [ret])),
  (UPat(Ops.END, name="x"), lambda x: ((ret:=x.replace(src=(NOTHING, *x.src[1:]))), [ret])),
  (UPat(Ops.BUFFER, name="x"), lambda x:
   ((y:=x.replace(arg=replace(x.arg, addrspace=AddrSpace.LOCAL))), [y]) if x.addrspace is AddrSpace.REG else None)])

pm_turns = PatternMatcher([
  (UPat(Ops.RANGE, name="x"), lambda ctx, x: ((ret:=x.replace(arg=(*x.arg, -1-i))), [ret]) if (i:=ctx.turns.get(x)) is not None else None)])

_HELPERS = {"__pie_copy": """
static inline __attribute__((always_inline)) void __pie_copy(void *d, const void *s, int n) {
  int _v;
  __asm__ volatile("loopgtz %3, 1f\\nl8ui %2, %0, 0\\naddi %0, %0, 1\\ns8i %2, %1, 0\\naddi %1, %1, 1\\n1:"
                   : "+r"(s), "+r"(d), "=&r"(_v) : "r"(n) : "memory");
}""", "__pie_part": """
static inline __attribute__((always_inline)) const void *__pie_part(int all, const void *p, int n, void *t) {
  if (all) return p;
  ((int*)t)[0] = ((int*)t)[1] = ((int*)t)[2] = ((int*)t)[3] = 0;
  __pie_copy(t, p, n);
  return t;
}"""}
def _qread_helper(bits:int) -> str:
  sz, n, T = (20 if bits == 20 else 40), 160//(20 if bits == 20 else 40), "long long" if bits == 64 else "int"
  def lane(h:int, k:int) -> str:
    w, b = h*8 + (k*sz >> 5), k*sz & 31
    lo = f"_q[{w}]" if b == 0 else f"_q[{w}]>>{b}" if b + min(sz, 32) <= 32 else f"(_q[{w}]>>{b})|(_q[{w+1}]<<{32-b})"
    if bits == 20: return f"((int)(({lo})<<12))>>12"
    return f"(int)({lo})" if bits == 40 else f"(long long)(signed char)(_q[{w+1}]>>{b})<<32|(unsigned int)({lo})"
  return (f"static inline void __pie_qread_{bits}({T} *out) {{\n"
    '  unsigned int _q[16] __attribute__((aligned(16))), *_p = _q;\n'
    '  __asm__ volatile("ee.st.qacc_l.l.128.ip %0, 16\\nee.st.qacc_l.h.32.ip %0, 16\\nee.st.qacc_h.l.128.ip %0, 16\\n'
    'ee.st.qacc_h.h.32.ip %0, 0" : "+r"(_p) : : "memory");\n  '
    + " ".join(f"out[{h*n+k}] = {lane(h, k)};" for h in range(2) for k in range(n)) + "\n}")

# ***** 6. Extra Matcher & Renderer *****

_X, _HIGH = UOp.variable("x", F32.min, F32.max, F32), UPat.cvar("high")
_LOW = ((_val:=UPat.var("value", F32)) < (_low:=UPat.cvar("low"))).where(_low, _val)
_ROUNDED = {"floor": _X.floor().simplify(), "round": _X.round().simplify()}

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
    ret = _c('({{ int _r; __asm__("%s.s %%0, %%1, 0" : "=r"(_r) : "f"({0})); %s _r; }})' % (name, cl), x, dtype=I32)
    return (ret + int(add) if add else ret).cast(dtype)
  return None

pm_extra = pm_narrow_uint + PatternMatcher([
  (UPat((Ops.ADD, Ops.MUL), I32, name="u"), _narrow_clamps),
  ((_HIGH < _LOW).where(_HIGH, _LOW).cast(tuple(SMALL_INTS), name="out"), _clamped_int)])

class ESP32S3Renderer(ClangRenderer, ISARenderer):
  has_shared = packed_args = supports_float4 = False
  vector_bytes, code_for_workitem = LANES_BYTES, {"g": "__gidx{}".format}
  code_for_op = {k: v for k, v in ClangRenderer.code_for_op.items() if k is not Ops.SQRT} | {Ops.TRUNC: lambda x, dtype:
    f"({{ double _x = {x}; __builtin_fabs(_x) < 0x1p52 ? __builtin_copysign((double)(long long)_x, _x) : _x; }})" if dtype == dtypes.float64 else
    f"({{ float _x = {x}; __builtin_fabsf(_x) < 8388608.0f ? __builtin_copysignf((float)(int)_x, _x) : _x; }})"}
  type_map = {**ClangRenderer.type_map, dtypes.int64: "long long", dtypes.uint64: "unsigned long long"}
  string_rewrite = PatternMatcher([
    (UPat(Ops.RANGE, name="x"), lambda ctx, x: None if (turn:=-1-x.axis_id[-1]) < 0 else
     f"for (int {(i:=ctx[x])}_by = {f'(_turn{turn} ^= 1)' if turn else '__turn'} ? 1 : -1, "
     f"{i} = {i}_by > 0 ? 0 : {x.vmax}; (unsigned){i} < {x.vmax+1}; {i} += {i}_by) {{"),
    (UPat.cvar("c").cast(dtypes.int64), lambda ctx, c: f"({c.val+1}ll-1)" if c.val == dtypes.int64.min else f"{c.val}ll"),
    (UPat.cvar("c").cast(dtypes.uint64), lambda ctx, c: f"{c.val % 2**64}ull"),
    # an accumulator that is read has no name
    (UPat(Ops.CALL, None, (UPat(Ops.NATIVE, name="f"),), allow_any_len=True, name="x"), lambda ctx, x, f:
     f.arg.code.format(*[ctx.r.get(s, "") for s in x.src[1:]]) if f.arg.fmt else None),
  ]) + TCCRenderer.string_rewrite
  opt_heuristic, linear_ctx_type, extra_matcher = ("tinygrad.runtime.support.esp32s3", "optimize_esp32s3"), VectorLinearContext, pm_extra
  pre_isel_matcher, isel_matcher, pre_regalloc_matcher, post_regalloc_matcher = pm_pre_isel, pm_isel, pm_pre_regalloc, pm_turns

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
  def spill(self, slot, x): return _pie_ins(P.QSTORE if (r:=vdef(x)) is QACC else P.ASTORE if r is ACCX else P.VST, slot, x)
  def fill(self, slot, x):
    return slot.ins(P.QINIT if (r:=x.src[0]) is QACC else P.ALOAD if r is ACCX else P.VLD, dtype=I64 if r in {QACC, ACCX} else x.dtype, regs=(r,))
  def render_buffer(self, x):
    return super().render_buffer(x)[:-1] + " __attribute__((aligned(16)));" if (sz:=x.max_numel()*x.dtype.itemsize) < 1024 else \
           f"{self._render_dtype(x.dtype)} *{self[x]} = __builtin_alloca_with_align({sz}, 128);"
  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None):
    for nm, cond in (("__turn", any(" __turn " in k for k in kernel)), ("__gidx0", any(u.op is Ops.SPECIAL for u in uops))):
      if cond: bufs = [*bufs, (nm, (UOp.param(len(bufs), I32, addrspace=AddrSpace.ALU), False))]
    used, helpers = "\n".join(kernel), {**{f"__pie_qread_{b}": _qread_helper(b) for b in (20, 40, 64)}, **_HELPERS}
    pre = [*(prefix or []), *(f"#ifndef {n.upper()}\n#define {n.upper()}\n{c}\n#endif" for n, c in helpers.items()
                              if n in used or n == "__pie_copy" and "__pie_part" in used)]
    return super().render_kernel(function_name, kernel, bufs, uops, pre or None) + self._render_entry(function_name, bufs)
  def _render_entry(self, kernel, bufs):
    if self.target.device == "NULL": return ""
    words = entry_args((u.addrspace, u.dtype, self.render_dtype(u.dtype)) for _, (u, _) in bufs)
    args = ["gidx0" if n in {"__gidx0", "__turn"} else w for (n, _), w in zip(bufs, words)]
    return f'__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int gidx0) {{ {kernel}({", ".join(args)}); }}'

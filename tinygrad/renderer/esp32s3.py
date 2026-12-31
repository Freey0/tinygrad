# True ESP32-S3 PIE SIMD compiler backend for tinygrad.
from dataclasses import replace
import functools, itertools, math, operator, re
from typing import Iterable, Iterator, Sequence
from tinygrad.dtype import AddrSpace, DType, can_lossless_cast, dtypes
from tinygrad.helpers import Target, dedup, prod, round_up, unwrap
from tinygrad.renderer import Renderer
from tinygrad.renderer.cstyle import ClangRenderer, TCCRenderer, pm_narrow_uint
from tinygrad.renderer.x86 import ISARenderer, LinearContext, rdef, regs, vdef, vreg
from tinygrad.uop import FastEnum, GroupOp, Ops
from tinygrad.uop.ops import AxisType, ParamArg, PatternMatcher, UOp, UPat, graph_rewrite

I8, U8, I16, U16, I32, U32, I64, F32, VOID = (getattr(dtypes, x) for x in "int8 uint8 int16 uint16 int32 uint32 int64 float32 void".split())
_INTS, SMALL_INTS, SIMD_INTS, LANES_BYTES, DCACHE_BYTES = (I8, I16, I32), {I8, U8, I16, U16}, {I8, U8, I16, U16, I32}, 16, 32768
C_TYPES = {I8: "signed char", U8: "unsigned char", I16: "short", U16: "unsigned short", I32: "int"}
SUFFIXES = {I8: "s8", U8: "u8", I16: "s16", U16: "u16", I32: "s32"}
NOTHING, C = UOp(Ops.NOOP), UOp.const
Q = tuple(UOp.placeholder((1,), dtypes.uint64, i, AddrSpace.REG) for i in range(8))
QACC, ACCX = (UOp.placeholder((1,), dtypes.uint64, i, AddrSpace.REG) for i in (8, 9))

class PIEOps(FastEnum):
  VLD, VLD_U, VLD_L, VLDBC, VLDX, VST, VST_L, VST_H, VZERO, VADDS, VSUBS, VMUL, VMIN, VMAX, VCMP_LT, VCMP_EQ, ANDQ, ORQ, XORQ, VSL32, VSR32, \
  VZIP8, VZIP16, VUNZIP8, VUNZIP16, AZERO, ALOAD, ASTORE, AMAC, QZERO, QINIT, QSTORE, QMAC, QSMAC, QREAD = range(35)
P = PIEOps

# {x} and {y} are the vectors that an instruction writes, {0} {1} {2} its operands, {t} their type. {p} is its first operand if that is a pointer,
# which it moves by some bytes. %[e] is any register, %[r0] one with this number in it
_UNALIGNED = "addi %[e], {p}, {0}\nee.ld.128.usar.ip {x}, {p}, {by}\nee.vld.128.ip {y}, %[e], 0\nee.src.q {x}, {x}, {y}"
_QACC_PARTS = "\n".join(f"ee.%s.qacc_{part}.ip {{p}}, {by}" for part, by in (("l.l.128", 16), ("h.l.128", 16), ("l.h.32", 4), ("h.h.32", -36)))
ASM = {
  P.VLD: "ee.vld.128.ip {x}, {p}, {by}", P.VLD_L: "ee.zero.q {x}\nee.vld.l.64.ip {x}, {p}, {by}", P.VLD_U: _UNALIGNED,
  P.VLDBC: "ee.vldbc.{bits}.ip {x}, {p}, {by}",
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
def _broadcast(u:UOp) -> UOp|None:
  """the value that is in all lanes of a vector"""
  return u.src[0] if u.op is Ops.STACK and u.src and all(x is u.src[0] for x in u.src) else None
def _is_lane(u:UOp) -> bool:
  """a lane or some lanes of a vector, not a place in memory"""
  return u.op in {Ops.INDEX, Ops.SHRINK} and u.src[0].addrspace in {AddrSpace.ALU, None}
def _const_val(u:UOp):
  while u.op is Ops.CAST or _broadcast(u) is not None: u = u.src[0]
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

def _flatten_add(u:UOp) -> list[UOp]:
  """the terms of a sum, each in its own type: a sum in it wraps as this one does, or it is of another type and does not wrap"""
  out, st = list[UOp](), [u]
  while st:
    if (x:=_exact(st.pop())).op is Ops.ADD and (x.dtype == u.dtype or _fits(x)): st.extend(x.src[::-1])
    else: out.append(x)
  return out
def _added(ts:Iterable[UOp], dt:DType) -> UOp: return functools.reduce(operator.add, [t if t.dtype == dt else t.cast(dt) for t in ts])
def _offset(off:UOp) -> tuple[frozenset[UOp], int]:
  ts = _flatten_add(off)
  return frozenset(t for t in ts if _const_val(t) is None), sum(int(_const_val(t) or 0) for t in ts)
def _walk(root:UOp, stop) -> Iterator[UOp]:
  seen, st = set[UOp](), [root]
  while st:
    if (cur:=st.pop()) not in seen and not stop(cur): seen.add(cur); yield cur; st.extend(cur.src)  # noqa: E702

# ***** 1. What Is Known About a Value *****

def _extreme(op:PIEOps, a:UOp, b:UOp) -> UOp: return (a < b).where(*((a, b) if op is P.VMIN else (b, a)))
def _min_max(u:UOp) -> tuple[PIEOps, tuple[UOp, ...]]|None:
  return ((P.VMIN if c.src[0] is u.src[1] else P.VMAX), u.src[1:]) if u.op is Ops.WHERE and (c:=u.src[0]).op is Ops.CMPLT and \
         set(c.src) == set(u.src[1:]) else None

@functools.lru_cache(maxsize=8192)
def _limits(u:UOp) -> tuple[int, int]:
  if (c:=_const_val(u)) is not None: return int(c), int(c)
  if _is_lane(u): return _limits(u.src[0])
  if u.op is Ops.CAST and dtypes.is_int(u.src[0].dtype) and u.dtype.min <= (x:=_limits(u.src[0]))[0] and x[1] <= u.dtype.max: return x
  if u.op is Ops.STACK and u.dtype in SIMD_INTS: return min((ls:=[_limits(x) for x in u.src]))[0], max(x[1] for x in ls)
  if u.op is Ops.LOAD and (p:=u.src[0]).op in {Ops.INDEX, Ops.SHRINK}:
    if p.src[0].op is Ops.AFTER and str(_native(rd:=p.src[0].src[1])).startswith("__pie_qread_"): return -(b:=int(_const_val(rd.src[-1]))), b
    if p.buf_uop.op is Ops.PARAM and (vv:=p.buf_uop.arg.vmin_vmax) is not None:
      lo, hi = int(vv[0]), int(vv[1])
      return (min(lo, (al:=_limits(u.src[1]))[0]), max(hi, al[1])) if len(u.src) > 1 else (lo, hi)
  if (a:=_after_loop(u)) is not None:
    (lo, hi), lims, n = _limits(a[2]), [_limits(t) for t in a[1]], _steps(a[0])
    return max(lo + min(0, sum(x[0] for x in lims)*n), u.dtype.min), min(hi + max(0, sum(x[1] for x in lims)*n), u.dtype.max)
  if u.op is Ops.REDUCE and u.arg[0] is Ops.ADD:
    (lo, hi), n = _limits(u.src[0]), _steps(u.src[1:])
    return min(lo*n, lo), max(hi*n, hi)
  if (m:=_min_max(u)) is not None:
    (la, ha), (lb, hb), f = _limits(m[1][0]), _limits(m[1][1]), min if m[0] is P.VMIN else max
    return f(la, lb), f(ha, hb)
  lo, hi = int(u.vmin), int(u.vmax)
  if u.op in {Ops.ADD, Ops.MUL, Ops.SHL, Ops.SHR} and dtypes.is_int(u.dtype):
    (la, ha), (lb, hb) = _limits(u.src[0]), _limits(u.src[1])
    if u.op in {Ops.SHL, Ops.SHR} and not 0 <= lb == hb < u.dtype.bitsize: return lo, hi
    f2 = {Ops.ADD: operator.add, Ops.MUL: operator.mul, Ops.SHL: operator.lshift, Ops.SHR: operator.rshift}[u.op]
    xs = [f2(a, b) for a in (la, ha) for b in (lb, hb)]
    if u.dtype.min <= min(xs) and max(xs) <= u.dtype.max: return max(lo, min(xs)), min(hi, max(xs))
  return lo, hi

def _fits(u:UOp) -> bool:
  """this sum does not wrap"""
  (a, b), (c, d) = (_limits(x) for x in u.src)
  return u.dtype.min <= a+c and b+d <= u.dtype.max

# ***** 2. The Type of a Value *****

def _exact(u:UOp) -> UOp:
  """without the casts that do not change its value"""
  while u.op is Ops.CAST and dtypes.is_int((x:=u.src[0]).dtype) and dtypes.is_int(u.dtype) and \
        (can_lossless_cast(x.dtype, u.dtype) or u.dtype.min <= (at:=_limits(x))[0] and at[1] <= u.dtype.max): u = x
  return u
def _cast(u:UOp, dt:DType) -> UOp:
  """u in a type that has its value: a cast to a smaller type is done first, one to a larger type last"""
  while u.op is Ops.CAST and can_lossless_cast(u.src[0].dtype, u.dtype): u = u.src[0]
  if (c:=_const_val(u)) is not None: return C(int(c), dt)
  if u.dtype == dt: return u
  if (x:=_broadcast(u)) is not None and dt.itemsize < u.dtype.itemsize: return UOp.stack(*[_cast(x, dt)]*len(u.src))
  return u.src[0].cast(dt).index(u.src[1]) if u.op is Ops.INDEX and _is_lane(u) and dt.itemsize < u.dtype.itemsize else u.cast(dt)
def _type_of(lims:Iterable[tuple[int, int]], among:Iterable[DType]=(I8, U8, I16, U16, I32)) -> DType|None:
  """the first of the types that has these values"""
  lo, hi = map(min, zip(*((a, -b) for a, b in lims)))
  return next((t for t in among if t.min <= lo and -hi <= t.max), None)
def _small(u:UOp) -> UOp:
  """in the smallest type that has its value, but a load does not change the type"""
  if _const_val(u) is not None or not dtypes.is_int((u:=_exact(u)).dtype) or u.op is Ops.LOAD: return u
  return _cast(u, dt) if (dt:=_type_of([_limits(u)])) is not None and dt.itemsize < u.dtype.itemsize else u

def _in_small_type(u:UOp) -> UOp|None:
  """an operation is done in the smallest type that has its operands and its result, or its operands if a cast asks for no more of the result"""
  asked, u = (u.dtype, u.src[0]) if u.op is Ops.CAST else (None, u)
  if not u.shape or u.op not in _SIGNED|_ANY_SIGN: return None
  m, n = _min_max(u), int(u.op is Ops.WHERE)
  xs = m[1] if m is not None else u.src[:1] if u.op is Ops.SHR else u.src[n:]
  if not dtypes.is_int(xs[0].dtype) or asked is not None and (m is not None or u.op not in _RING): return None
  lims = [_limits(x) for x in xs] + ([_limits(u)] if asked is None and dtypes.is_int(u.dtype) else [])
  dt = _type_of(lims, *[_INTS]*(m is not None or u.op in _SIGNED))
  if asked is not None: dt = asked if dt is not None and can_lossless_cast(dt, asked) else None
  if dt is None or dt.itemsize >= xs[0].dtype.itemsize: return None
  vals = [_cast(_small(x), dt) for x in xs]
  if m is not None: ret = _extreme(m[0], *vals)
  else: ret = u.replace(src=(*u.src[:n], *vals, *([C(int(_const_val(u.src[1])), dt)] if u.op is Ops.SHR else [])))
  return ret if asked is not None or not dtypes.is_int(u.dtype) else ret.cast(u.dtype)
# sums, limits and comparisons have instructions for signed integers only. The lower bits of a result of _RING depend on those of the operands only
_RING = {Ops.ADD, Ops.MUL, Ops.AND, Ops.OR, Ops.XOR, Ops.WHERE}
_SIGNED, _ANY_SIGN = {Ops.ADD, Ops.CMPLT}, {Ops.MUL, Ops.AND, Ops.OR, Ops.XOR, Ops.WHERE, Ops.SHR, Ops.CMPEQ}

def _product(u:UOp) -> tuple[UOp, UOp, DType]|None:
  """the factors of a product in the smallest type that has both, a value is a product with 1"""
  m = _exact(u)
  a, b = map(_small, m.src if m.op is Ops.MUL else (m, C(1, I32)))
  sizes = [x.dtype.itemsize for x in (a, b) if _const_val(x) is None]
  dt = _type_of(map(_limits, (a, b)), [t for t in (I8, U8, I16, U16) if t.itemsize >= max(sizes, default=4)])
  return None if dt is None else (_cast(a, dt), _cast(b, dt), dt)

# An accumulator: the types of the factors it takes, which alone choose it, and the bits of a lane.
# VOID is the one for all lanes of its operands together
ACCS = {I8: ({I8}, 20), I16: ({U8, I16}, 40), VOID: (SMALL_INTS, 40)}
def _room(kind:DType, needed:float=math.inf) -> int:
  """how large all terms may be together, if values above needed are all the same to the one who reads the sum. An accumulator that is full stays at
  its limit: the terms that are left can not bring it back below needed then"""
  return 2*(most:=(1 << ACCS[kind][1]-1) - 1) - int(min(most, needed))
def qacc_limit(dt:DType) -> int:
  """how many products of any two values fit in a lane"""
  return _room(dt, -int(dt.min)) // int(dt.min)**2

def _clamped(u:UOp) -> tuple[DType, UOp, int, int, int]|None:
  """the smallest type that has u, x, by, low and high if u is (x >> by).clip(low, high): a limit before the shift is one after it"""
  if not dtypes.is_int(u.dtype) or (dt:=u.dtype if u.dtype in {I8, I16} else _type_of([_limits(u)], _INTS)) not in {I8, I16}: return None
  # the last cast can change the value, if the limits before it do not leave the type
  x, by, lo, hi = u.src[0] if u.op is Ops.CAST and dtypes.is_int(u.src[0].dtype) else u, 0, -math.inf, math.inf
  while True:
    x = _exact(x)
    if x.op is Ops.SHR and (c:=_const_val(x.src[1])) is not None and by+c < 32: x, by = x.src[0], by+int(c)
    elif (m:=_min_max(x)) is not None and len(cs:=[y for y in m[1] if _const_val(y) is not None]) == 1:
      x, at = m[1][m[1][0] is cs[0]], max(lo, min(hi, int(_const_val(cs[0])) >> by))
      lo, hi = (at, hi) if m[0] is P.VMAX else (lo, at)
    else: break
  least, most = _limits(x)
  if max(lo, least >> by) < dt.min or min(hi, most >> by) > dt.max: return None
  return dt, x, by, int(max(lo, dt.min)), int(min(hi, dt.max))
def _cut(x:UOp, lo:int, hi:int) -> UOp:
  y = _extreme(P.VMAX, x, C(lo, x.dtype)) if lo > (at:=_limits(x))[0] else x
  return _extreme(P.VMIN, y, C(hi, x.dtype)) if hi < at[1] else y
# ***** 3. Parts of Vectors, Buffers *****

def _fits_q(u:UOp) -> bool: return bool(u.shape) and u.max_numel() * u.dtype.itemsize <= LANES_BYTES
_CALCULATED = GroupOp.ALU|{Ops.CAST, Ops.BITCAST}
def _load_part(v:UOp, k:int, n:int) -> UOp: return v.replace(src=(_moved(v.src[0], k, n), *(_part(x, k, n) for x in v.src[1:])))
@functools.lru_cache(maxsize=65536)
def _part(v:UOp, k:int, n:int) -> UOp:
  """the lanes of a vector from k to k+n, one lane is no vector"""
  if not v.shape or (v.max_numel() == n and n > 1): return v
  if v.op is Ops.STACK: return UOp.stack(*v.src[k:k+n]) if n > 1 else v.src[k]
  if v.op is Ops.SHRINK: return _part(v.src[0], k+int(_const_val(v.src[1])), n)
  # less than a register is a part of what is in it, that is loaded or calculated once
  if 1 < n < (q:=LANES_BYTES//v.dtype.itemsize) and v.dtype in SIMD_INTS and (_fits_q(v) or v.max_numel() % q == 0):
    return UOp(Ops.SHRINK, src=(v, C(k), C(n))) if _fits_q(v) else _part(_part(v, k//q*q, q), k%q, n)
  if v.op is Ops.LOAD: return _load_part(v, k, n)
  if v.op not in _CALCULATED: return v.index(C(k, I32))
  ret = v.replace(src=tuple(_part(x, k, n) for x in v.src))
  return ret if n > 1 or (wrapped:=pm_narrow_uint.rewrite(ret)) is None else wrapped  # C calculates a single lane as int
def _registers(xs:Sequence[UOp]) -> tuple[list[UOp], int]|None:
  """if these are the same part of some registers, the registers and where it begins. A value for all lanes is in every part"""
  at = {(x.src[0].max_numel(), int(_const_val(x.src[1]))) for x in xs if x.op is Ops.SHRINK}
  if len(at) != 1 or any(x.shape and x.op is not Ops.SHRINK and _broadcast(x) is None for x in xs): return None
  (n, k), = at
  return [x.src[0] if x.op is Ops.SHRINK else UOp.stack(*[unwrap(_broadcast(x))]*n) if x.shape else x for x in xs], k
def _moved(p:UOp, k:int, n:int=1) -> UOp:
  at, c = (at.src[0], int(c)) if (at:=p.src[1]).op is Ops.ADD and (c:=_const_val(at.src[1])) is not None else (at, 0)
  idx = C(int(v)+c+k, at.dtype) if (v:=_const_val(at)) is not None else at+C(c+k, at.dtype) if c+k else at
  return UOp(Ops.SHRINK, src=(p.src[0], idx, C(n))) if n > 1 else p.src[0].index(idx)
def _place(x:UOp) -> tuple[tuple, int]|None:
  """what a lane is a part of, a vector or memory, and where it is in it"""
  if x.op is Ops.INDEX and _is_lane(x) and (k:=_const_val(x.src[1])) is not None: return (x.src[0],), int(k)
  if x.op is not Ops.LOAD or x.src[0].op is not Ops.INDEX: return None
  return (x.src[0].src[0], x.src[1:], (off:=_offset(x.src[0].src[1]))[0]), off[1]
def _lanes(v:UOp) -> list[UOp]: return [_part(v, i, 1) for i in range(v.max_numel())]

def _own_loops(vals:Sequence[UOp], loops:Iterable[UOp]) -> tuple[list[UOp], list[int]]|None:
  """the loops that these values depend on and their sizes, if other ones of the loops would calculate them again and there are not too many"""
  parts = {u for x in vals for u in _walk(x, lambda u: u.op is Ops.RANGE)}
  own = sorted({r for u in parts for r in u.src if r.op is Ops.RANGE}, key=lambda r: r.arg)
  sizes = [int(r.vmax)+1 if r.arg[0] in {AxisType.WEAK, AxisType.LOOP} and (n:=r.src[0].without_after).vmin == n.vmax else 1 << 20 for r in own]
  again = any(r not in own and (not own or r.arg < own[-1].arg) for r in loops)
  return (own, sizes) if again and prod(sizes) <= 80 and all(u.op is not Ops.AFTER for u in parts) else None
# what a buffer is named after. An export is compiled for another device than the one that runs it, and knows more about the values: same names
def _content(u:UOp) -> int:
  return int.from_bytes(u.substitute({p:p.replace(arg=ParamArg(p.arg.slot, p.dtype)) for p in u.toposort() if p.op is Ops.PARAM}).key[:6], "little")
def _buffer(what:UOp, n:int, dt:DType) -> UOp: return UOp.placeholder((n,), dt, -10000 - _content(what)*8, AddrSpace.LOCAL)
def _prepared(vals:Sequence[UOp], loops:Iterable[UOp]=()) -> UOp:
  """where these values are in memory. They are there for each step of the loops that they depend on before the first of the other loops begins.
  The number of the buffer is what is in it: other loops that need the same values share it"""
  own, sizes = _own_loops(vals, loops) or ([], [])
  def renamed(name:int): return {r: r.replace(src=(r.src[0].without_after,), arg=(AxisType.WEAK, name+i)) for i, r in enumerate(own)}
  # each step has its vectors
  n, what = round_up(len(vals), LANES_BYTES//(dt:=vals[0].dtype).itemsize), UOp.group(*vals).substitute(renamed(0))
  buf, steps = _buffer(what, n*prod(sizes), dt), [r.cast(I32)*C(n*prod(sizes[i+1:]), I32) for i, r in enumerate(own)]
  at = functools.reduce(operator.add, steps, C(0, I32))
  sts = UOp.group(*(buf.index(at + C(i, I32) if own else C(i, I32)).store(x) for i, x in enumerate(vals)))
  return buf.after(_wrap_ends(sts.substitute(new:=renamed(100000 + _content(what)*8)), tuple(new.values()))).index(at)
def _wrap_ends(b:UOp, rs:Sequence[UOp]): return functools.reduce(lambda x, r: x.end(r), sorted(rs, key=lambda r: r.arg, reverse=True), b)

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

# ***** 4. Sums of Products *****

def _steps(rs:Iterable[UOp]) -> int: return prod(int(r.vmax)+1 if isinstance(r.vmax, int) else I64.max for r in rs)

def _after_loop(t:UOp) -> tuple[tuple[UOp, ...], list[UOp], UOp, UOp]|None:
  """if loops add up this value: the loops, what one of their steps adds, what they begin with, the accumulator"""
  if t.op is not Ops.LOAD or (p:=t.src[0]).op not in {Ops.INDEX, Ops.SHRINK} or (a:=p.src[0]).op is not Ops.AFTER or \
     a.src[0].addrspace is not AddrSpace.REG or [x.op for x in a.src[1:]] != [Ops.END]: return None
  k, n, body, loops = int(_const_val(p.src[1])), t.max_numel(), a.src[1], list[UOp]()
  while body.op is Ops.END: loops, body = [*loops, *body.src[1:]], body.src[0]
  def stored(sts:Iterable[UOp]) -> Iterator[tuple[UOp, UOp]]:
    for s in sts:
      if s.op is Ops.STORE and s.src[0].buf_uop is a.src[0] and 0 <= (at:=k-int(_const_val(s.src[0].src[1]))) <= s.src[1].max_numel()-n:
        yield _part(s.src[1], at, n), s.src[0].src[0]
  if (st:=next(stored((body, *body.src)), None)) is None or (init:=next(stored(st[1].src[1:]), None)) is None: return None
  ts = [x for x in _flatten_add(st[0]) if x.op is not Ops.LOAD or x.src[0].src[0] is not st[1]]
  if len(ts) != len(_flatten_add(st[0]))-1 or any(st[1] in x.backward_slice for x in ts): return None
  return tuple(loops), ts, init[0], a.src[0]

def _terms(ts:Iterable[UOp]) -> list[UOp]:
  """what a sum adds up. Products next to each other are one term of a sum that is no vector: a product of vectors"""
  ret, rows, hows = list[UOp](), dict[int, dict[int, UOp]](), dict[tuple, int]()
  @functools.cache
  def place(x:UOp) -> tuple[int, int|None]:  # how a lane is calculated, and the place in memory or in a vector of the first value that it needs
    how, at = p if (p:=_place(x)) is not None else ((x,), None)
    if p is None and x.op in _CALCULATED:
      at = next((p for _, p in map(place, x.src) if p is not None), None)
      how = (x.op, x.dtype, *((h, None if p is None or at is None else p-at) for h, p in map(place, x.src)))
    return hows.setdefault(how, len(hows)), at
  for t in ts:
    how, at = (0, None) if t.shape else place(t)
    if at is None or at in rows.setdefault(how, {}): ret.append(_typed(t) if t.shape else t)
    else: rows[how][at] = t
  for row in rows.values():
    while row:
      k = min(row)
      for n in (16, 8, 1):
        xs = tuple(row[i] for i in range(k, k+n) if i in row)
        if n == 1 or len(xs) == n and (m:=_product(v:=_typed(UOp.stack(*xs)))) is not None and m[2].itemsize*n in {8, 16}: break
      ret.append(v if n > 1 else xs[0])
      for i in range(k, k+n): del row[i]
  return ret

@functools.lru_cache(maxsize=65536)
def _is_vector(v:UOp) -> bool:
  """is there an instruction for each step to this value: do the rules that select them, one after the other, take all of it"""
  if v.op is Ops.AFTER: return _is_vector(v.src[0])
  if not v.shape or v.addrspace not in {AddrSpace.ALU, None}: return True
  if v.op is Ops.SHRINK: return (_const_val(v.src[1]) == 0 or v.max_numel()*v.dtype.itemsize == 8) and _is_vector(v.src[0])
  if (r:=pm_isel.rewrite(v)) is not None: return _is_vector(r)
  return _is_pie(v) and all(map(_is_vector, _pie_operands(v))) or _const_val(v) is not None and v.dtype in SIMD_INTS
def _most(t:UOp, kind:DType, dt:DType=VOID) -> float:
  """how far a term of a sum of type dt moves the accumulator at most, inf if it is neither a product of two vectors nor a loop that adds up such
  products, or if the loop wraps in another type: the accumulator does not"""
  if (a:=_after_loop(t)) is not None:
    most = _steps(a[0])*sum(_most(x, kind, t.dtype) for x in _terms(a[1])) if _const_val(a[2]) == 0 else math.inf
    return most if t.dtype == dt or most <= t.dtype.max else math.inf
  if not t.shape or (m:=_product(t)) is None or m[2] not in ACCS[kind][0] or t.max_numel()*m[2].itemsize not in {8, 16}: return math.inf
  if not all(map(_is_vector, m[:2])): return math.inf
  return prod(max(map(abs, _limits(x))) for x in m[:2]) * (t.max_numel() if kind is VOID else 1)

def _loaded(x:UOp) -> UOp|None:
  """the instruction for a vector that is loaded, not calculated"""
  dt, n, after = x.dtype, x.max_numel(), tuple[UOp, ...]()
  if x.op is Ops.SHRINK and x.src[0].op is Ops.LOAD: x = _load_part(x.src[0], int(_const_val(x.src[1])), n)
  if (v:=_broadcast(x)) is not None:
    if (v:=_part(v.src[0], int(_const_val(v.src[1])), 1) if v.op is Ops.INDEX and v.src[0].op is Ops.LOAD else v).op is not Ops.LOAD: return None
    return _pie_ins(P.VLDBC, v.src[0], dtype=dt, lanes=n) if len(v.src) == 1 and dt in SIMD_INTS else None
  if x.op is not Ops.LOAD or dt not in SIMD_INTS or (nb:=n*dt.itemsize) not in {8, 16} or (len(x.src) > 1 and _const_val(x.src[1]) != 0): return None
  ptr, cond = _moved(x.src[0], 0), x.src[2:]
  if (p:=ptr.src[0]).without_after.op is Ops.PARAM: ptr, after = ptr.replace(src=(p.without_after, *ptr.src[1:])), p.src[1:]*(p.op is Ops.AFTER)
  if _is_aligned16(ptr.src[1], dt.itemsize, nb): return _pie_ins(P.VLD if nb == 16 else P.VLD_L, ptr, *cond, dtype=dt, lanes=n, after=after)
  return _pie_ins(P.VLD_U, ptr, C(nb-1, I32), *cond, dtype=dt, lanes=n, after=after)

def _factor(x:UOp) -> UOp: return _reg(x) if (v:=_loaded(x)) is None else v
def _mac(t:UOp, kind:DType) -> tuple[PIEOps, list[UOp], tuple[UOp, ...]]:
  """the instruction for a product, its factors, and the lane of the second one that is the factor for all lanes of the first"""
  a, b, _ = unwrap(_product(t))
  if kind is VOID:  # it adds up all lanes of the register
    if t.max_numel()*a.dtype.itemsize < LANES_BYTES and P.VLD_L not in {_native(_factor(x)) for x in (a, b)}:
      a, b = sorted((a, b), key=lambda x: _const_val(x) is None)
      a = _pie_ins(P.ANDQ, _factor(a), _reg_all([-1]*8 + [0]*8, I8), dtype=a.dtype)
    return P.AMAC, [a, b], ()
  a, b, n = _cast(a, kind), _cast(b, kind), LANES_BYTES//kind.itemsize
  for x, y in ((a, b), (b, a)):  # a factor for all lanes that is a lane of a vector itself
    if (v:=_broadcast(_exact(x))) is not None and (v:=_exact(v)).op is Ops.INDEX and _is_lane(v) and _is_vector(v.src[0]):
      return P.QSMAC, [y, _part(_cast(v.src[0], kind), (k:=int(_const_val(v.src[1])))//n*n, min(n, v.src[0].max_numel()))], (C(k%n, I32),)
  return P.QMAC, [a, b], ()

def _add(acc:UOp, ts:Sequence[UOp], kind:DType) -> UOp:
  """the terms are added to an accumulator one after the other"""
  for t in ts:
    if (a:=_after_loop(t)) is not None: acc = acc.after(_wrap_ends(_add(acc.after(*a[0]), _terms(a[1]), kind), a[0]))
    else:
      op, factors, lane = _mac(t, kind)
      acc = _pie_ins(op, acc, *map(_factor, factors), *lane, dtype=I64)
  return acc

_READ_ACCX = {I32: '({{ int _v; __asm__ volatile("rur.accx_0 %0" : "=r"(_v)); _v; }})', I64: '({{ unsigned int _v; int _h; '
              '__asm__ volatile("rur.accx_0 %0\\nrur.accx_1 %1" : "=r"(_v), "=r"(_h)); (long long)(signed char)_h << 32 | _v; }})'}
def _loops(ts:Iterable[UOp]) -> set[UOp]: return {r for t in ts if (a:=_after_loop(t)) is not None for r in (*a[0], *_loops(_terms(a[1])))}
def _accumulated(u:UOp, ts:Sequence[UOp], kind:DType, *init:UOp) -> UOp:
  """an accumulator for the sum u. It has loops of its own, two accumulators in one loop would take turns in the register"""
  name = C(_content(UOp.group(u, *init)) & I32.max, I32)
  acc = _add(_pie_ins(P.AZERO if kind is VOID else P.QINIT if init else P.QZERO, *init, dtype=I64, after=(*u.ranges, name)), ts, kind)
  return acc.substitute({r: r.replace(arg=(*r.arg, _const_val(name))) for r in _loops(ts)})
def _isel_products(u:UOp) -> UOp|None:
  """a sum of products is added up in an accumulator, what is no product is added to it then"""
  if u.op is Ops.LOAD and _after_loop(u) is None: return None
  ts, n = _terms(_flatten_add(u)), u.max_numel()
  for kind in (I8, I16) if u.shape else (VOID,):
    if u.shape and n*kind.itemsize > LANES_BYTES:
      if n % 2 or (low:=_isel_products(_part(u, 0, n//2))) is None or (high:=_isel_products(_part(u, n//2, n//2))) is None: return None
      return UOp.stack(*_lanes(low), *_lanes(high))
    prods = [t for t in ts if _most(t, kind, u.dtype) < math.inf]
    # to read an accumulator as int32 takes a while: without a loop or a multiplication the values are added as vectors
    is_sum = [t for t in prods if not u.shape or _after_loop(t) is not None or len(prods) > 1 and _const_val(_mac(t, kind)[1][1]) != 1]
    if is_sum and sum(_most(t, kind, u.dtype) for t in prods) <= _room(kind): break
    if u.op is Ops.LOAD and (nu:=_nested(u, kind)) is not None: return nu
  else: return None
  # vectors in a sum that is none are added lane by lane
  acc, rest = _accumulated(u, prods, kind), [x for t in ts if t not in prods for x in (_lanes(t) if t.shape and not u.shape else [t])]
  at = I32 if u.dtype != I64 or _type_of([_limits(u)], _INTS) is not None else I64
  if kind is VOID: return _added([*rest, _c(_READ_ACCX[at], acc, dtype=at)], u.dtype)
  buf = _buffer(u, LANES_BYTES//kind.itemsize, at)
  most = C(sum(int(_most(t, kind, u.dtype)) for t in prods), I64)
  rd = _c(f"__pie_qread_{64 if at == I64 else 20 if kind == I8 else 40}({{0}});", buf.index(C(0, I32)), acc, most)
  return _added([*rest, UOp(Ops.SHRINK, src=(buf.after(rd), C(0, I32), C(n))).load()], u.dtype)

def _nested(u:UOp, kind:DType) -> UOp|None:
  """the accumulator takes as many of the inner steps as it has room for, the loops around them add up what it has"""
  if (a:=_after_loop(u)) is None or not 0 < (most:=sum(_most(t, kind, u.dtype) for t in _terms(a[1]))) <= _room(kind): return None
  outer, inner, room, n, x = sorted(a[0], key=lambda r: r.arg), list[UOp](), _room(kind)//int(most), u.max_numel(), _added(a[1], u.dtype)
  while outer and (size:=_steps(outer[-1:])) <= room: inner, room = [outer.pop(), *inner], room//size
  # some steps of a loop that is too long are a loop of their own
  if outer and (size:=_const_val((end:=(r:=outer[-1]).src[0]).without_after)) is not None and \
     (steps:=next((d for d in range(room, 1, -1) if size % d == 0), 0)):
    r0, r1 = (r.replace(src=(end.substitute({end.without_after: C(k, end.dtype)}),), arg=(*r.arg, i)) for i, k in enumerate((size//steps, steps)))
    by = {t: k for t in x.toposort() if r in (t, *t.src[:1]) and (k:=_step(t, r)) is not None}
    x = x.substitute({t: r0*C(steps*k, t.dtype) + r1*C(k, t.dtype) for t, k in by.items()})
    outer, inner = [*outer[:-1], r0], [r1, *inner]
  if not outer or not inner: return None
  def added(buf:UOp, init:UOp, rs:Sequence[UOp], x:UOp, *before:UOp) -> UOp:
    def at(b:UOp) -> UOp: return UOp(Ops.SHRINK, src=(b, C(0, I32), C(n))) if u.shape else b.index(C(0, I32))
    acc = at(buf.after(at(buf.after(*before) if before else buf).store(init), *rs))
    return at(buf.after(_wrap_ends(acc.store(acc.load()+x), rs))).load()
  few, whole = (UOp.placeholder((n,), u.dtype, -10000 - _content(u)*8 - i, AddrSpace.REG) for i in (1, 2))
  zero = UOp.stack(*[C(0, u.dtype)]*n) if u.shape else C(0, u.dtype)
  return added(whole, a[2], outer, added(few, zero, inner, x, *outer), *u.ranges)

def _isel_clamped(u:UOp) -> UOp|None:
  """a sum of products that is shifted and clamped: one instruction reads it"""
  if not u.shape or (found:=_clamped(u)) is None or u.max_numel()*(kind:=found[0]).itemsize > LANES_BYTES: return None
  _, y, sh, lo, hi = found
  ts = _terms(_flatten_add(y))
  prods, add = [t for t in ts if _most(t, kind) < math.inf], sum(int(c) for t in ts if (c:=_const_val(t)) is not None)
  bias = [t for t in ts if t not in prods and _const_val(t) is None]
  if not prods or len(ts) == 1 and _after_loop(ts[0]) is None and _const_val(_mac(ts[0], kind)[1][1]) == 1 or len(bias) > 1: return None
  most = sum(_most(t, kind) for t in prods) + abs(add) + sum(max(map(abs, _limits(b))) for b in bias)
  least, largest = map(sum, zip(*map(_limits, ts)))
  if most > _room(kind, max(-lo, hi) << sh) or least < y.dtype.min or largest > y.dtype.max: return None
  init = _pack_qinit(_lanes(bias[0]) if bias else (), add, kind, u.ranges) if bias or add else ()
  ret = _cut(_pie_ins(P.QREAD, _accumulated(y, prods, kind, *init), C(sh, I32), dtype=kind, lanes=u.max_numel()), lo, hi)
  return ret if u.dtype == kind else ret.cast(u.dtype)

# ***** 5. Instruction Selection *****

def _reg(x:UOp) -> UOp:
  if (c:=_const_val(x)) is None: return x
  return _pie_ins(P.VLDBC if c else P.VZERO, *[C(int(c), x.dtype)]*(c != 0), dtype=x.dtype, lanes=x.max_numel() if x.shape else None)
def _ins(op:PIEOps, *xs:UOp, dtype:DType|None=None) -> UOp:
  if (found:=_registers(xs)) is not None: return _part(_ins(op, *found[0], dtype=dtype), found[1], xs[0].max_numel())
  return _pie_ins(op, *map(_reg, xs), *((C(0, I32),) if op is P.VMUL else ()), dtype=dtype or xs[0].dtype)
def _shr(x:UOp, by:int) -> UOp: return _pie_ins(P.VMUL, x, _reg(C(1, x.dtype)), C(by, I32), dtype=x.dtype) if by else x

def _isel_stack(s:UOp) -> UOp|None:
  if not _fits_q(s) or (dt:=s.dtype) not in SIMD_INTS: return None
  if _const_val(s) is not None: return _reg(s)
  if all(_const_val(x) is not None for x in s.src):
    return _pie_ins(P.VLD, *(C(int(_const_val(x)), dt) for x in s.src), *[C(0, dt)]*(LANES_BYTES//dt.itemsize-len(s.src)), dtype=dt, lanes=len(s.src))
  if (x:=_broadcast(s)) is not None: return v if (v:=_loaded(s)) is not None else _pie_ins(P.VLDBC, x, dtype=dt, lanes=len(s.src))
  return None
def _stacked(s:UOp) -> UOp|None:
  """lanes that are next to each other in a vector, or in memory, are a part of it"""
  for xs in (s.src, [_part(x.src[0], int(_const_val(x.src[1])), 1) if x.op is Ops.INDEX and x.src[0].op is Ops.LOAD else x for x in s.src]):
    if len(xs) < 2 or (at:=_place(x:=xs[0])) is None or any(_place(y) != (at[0], at[1]+i) for i, y in enumerate(xs)): continue
    return _part(x.src[0], at[1], len(xs)) if x.op is Ops.INDEX else \
           x.replace(src=(_moved(x.src[0], 0, len(xs)), *(UOp.stack(*[y]*len(xs)) for y in x.src[1:2]), *x.src[2:]))
  return None
@functools.lru_cache(maxsize=8192)
def _as_vector(s:UOp) -> UOp: return s if (v:=pm_lanes.rewrite(s)) is None else v
def _calculated(s:UOp) -> UOp|None:
  """lanes that are calculated in the same way are one calculation with vectors. All of it at once: a rule for types sees no single lanes"""
  first, whats = s.src[0] if s.src else s, {(x.op, x.dtype, x.arg, *(y.dtype for y in x.src)) for x in s.src}
  if len(whats) != 1 or first.op not in _CALCULATED or _broadcast(s) is not None or \
     not all(dtypes.is_int(x.dtype) or x.dtype == dtypes.bool for x in (first, *first.src)): return None
  return first.replace(src=tuple(_as_vector(UOp.stack(*xs)) for xs in zip(*(x.src for x in s.src))))
@functools.lru_cache(maxsize=8192)
def _with_sums(v:UOp) -> UOp:
  return graph_rewrite(v, pm_sums, name="sums", bottom_up=True)

def _isel_lookup(s:UOp) -> UOp|None:
  (n, dt), ps = (len(s.src), s.dtype), [u.src[0] for u in s.src if u.op is Ops.LOAD and (len(u.src) == 1 or _const_val(u.src[1]) == 0)]
  if n < 8 or len(ps) != n or any(p.op is not Ops.INDEX or (tbl:=p.src[0]) is not ps[0].src[0] or tbl.op is not Ops.PARAM for p in ps): return None
  conds, idx = map(_typed, (UOp.stack(*(u.src[2] if len(u.src) > 2 else C(True, dtypes.bool) for u in s.src)), UOp.stack(*(p.src[1] for p in ps))))
  if not (always:=_const_val(conds) is True) and not _is_vector(_mask(conds, 1)): return None
  # each lane of an index that is not in a vector is loaded by itself
  if not any(x.op is Ops.LOAD for x in _walk(idx, lambda x: not x.shape)): return None
  (first, last), parts, step = _limits(idx), list[UOp](), 4//dt.itemsize
  if first < 0 or last > I16.max or not (always or last < tbl.max_numel()): return None
  def index(x:UOp, dt:DType) -> UOp|None: return v if _is_vector(v:=_with_sums(_typed(_cast(x, dt)))) else None
  whole = index(idx, U8) if n == 16 and last <= U8.max else None
  for i in range(0, n, 8):
    at = index(_part(idx, i, 8), I16) if whole is None else _pie_ins(P.VZIP8, whole, _pie_ins(P.VZERO, dtype=U8), *[C(1, I32)]*(i//8), dtype=I16)
    if at is None: return None
    los, his = (_pie_ins(P.VLDX, tbl.index(C(0, I32)), word:=_shr(at, step.bit_length()-1), C(k, I32), dtype=I32) for k in (0, 4))
    low = _pie_ins(P.VUNZIP16, los, his, word, dtype=I16, lanes=min(n, 8))
    high = _pie_ins(P.VUNZIP16, *(_pie_ins(P.VSR32, x, C(16, I32), dtype=I32) for x in (los, his)), dtype=I16, lanes=min(n, 8))
    def bit(c:int, a:UOp, b:UOp, at=at) -> UOp: return _ins(P.ANDQ, at, C(c, I16)).alu(Ops.CMPEQ, C(c, I16)).alu(Ops.WHERE, a, b)
    half = bit(step//2, high, low)
    parts.append(half if step == 2 else bit(1, _shr(half, 8), half))
  v = _pie_ins(P.VUNZIP8, parts[0], parts[-1], dtype=dt, lanes=n) if step == 4 else UOp.stack(*itertools.chain(*map(_lanes, parts)))
  return v if always else conds.alu(Ops.WHERE, v, C(0, dt))

def _added_once(u:UOp) -> tuple[PIEOps, UOp, UOp]:
  """the instruction for a sum of two values, what is multiplied with -1 is subtracted"""
  a, b = map(_exact, u.src)
  if a.op is Ops.MUL and _const_val(a.src[1]) == -1: a, b = b, a
  return (P.VSUBS, a, b.src[0]) if b.op is Ops.MUL and _const_val(b.src[1]) == -1 else (P.VADDS, a, b)
def _isel_limited_sum(u:UOp) -> UOp|None:
  """a sum that is limited in the type of its operands: the instruction does both"""
  if not _fits_q(u) or (c:=_clamped(u)) is None or c[2] or c[1].op is not Ops.ADD: return None
  op, *xs = _added_once(c[1])
  if _type_of(map(_limits, xs), (u.dtype,)) is None or not all(map(_is_vector, xs:=[_cast(_small(x), u.dtype) for x in xs])): return None
  return _cut(_ins(op, *xs), *c[3:])
def _isel_cast(u:UOp) -> UOp|None:
  """one instruction makes lanes of twice or of half the size, of a value or of the product of two"""
  if not _fits_q(u) or u.src[0].dtype not in SIMD_INTS: return None
  dt, n, m = u.dtype, u.max_numel(), (*u.src, u.src[0].dtype) if u.op is Ops.CAST else _product(u)
  if m is None: return None
  if u.op is Ops.CAST and (y:=_broadcast(u.src[0])) is not None: return UOp.stack(*[y.cast(dt)]*n)
  *xs, st = m
  xs, k = found if (found:=_registers(xs)) is not None else (xs, 0)
  if st.itemsize*4 == dt.itemsize: return _part(_part(xs[0], k//8*8, min(8, xs[0].max_numel())).cast(U16 if st == U8 else I16), k%8, n).cast(dt)
  if st.itemsize == 4*dt.itemsize: return u.src[0].cast(I16).cast(dt)
  if st.itemsize == 2*dt.itemsize:
    parts = [u.src[0]]*2 if n <= (half:=LANES_BYTES//st.itemsize) else [_part(u.src[0], i, half) for i in (0, half)]
    return _pie_ins(P.VUNZIP8 if dt.itemsize == 1 else P.VUNZIP16, *map(_reg, parts), dtype=dt, lanes=n)
  if st.itemsize*2 != dt.itemsize: return None
  lo, hi = [_pie_ins(P.VMUL, *map(_reg, xs), C(by, I32), dtype=st) for by in (0, st.bitsize)] if len(xs) == 2 else \
           (_reg(*xs), _ins(P.VCMP_LT, *xs, C(0, st)) if st in _INTS else _pie_ins(P.VZERO, dtype=st))
  half, size = LANES_BYTES//dt.itemsize, xs[0].max_numel()
  return _part(_pie_ins(P.VZIP8 if dt.itemsize == 2 else P.VZIP16, lo, hi, *[C(1, I32)]*(k//half), dtype=dt, lanes=min(half, size)), k%half, n)
def _isel_sum(u:UOp) -> UOp|None:
  if not _fits_q(u): return None
  if _fits(u): return _ins((sel:=_added_once(u))[0], *(_cast(x, u.dtype) for x in sel[1:]))
  *some, last = sorted((t if t.dtype == u.dtype else t.cast(u.dtype) for t in _flatten_add(u)), key=lambda t: max(-(x:=_limits(t))[0], x[1]))
  # the instruction saturates. It can not if the signs are different, and then a flipped sign of one of them is the same flip in the result
  x, top = functools.reduce(lambda x, y: x.alu(Ops.ADD, y), some), C(u.dtype.min, u.dtype)
  same = x.alu(Ops.XOR, last).alu(Ops.AND, top).alu(Ops.XOR, top)
  return _ins(P.VADDS, x.alu(Ops.XOR, same), last).alu(Ops.XOR, same)

def _flip(x:UOp) -> UOp:
  dt = {U8: I8, U16: I16, I8: U8, I16: U16}[x.dtype]
  return C(int(c)+dt.min, dt) if (c:=_const_val(x)) is not None else _ins(P.XORQ, x, C(min(dt.min, x.dtype.min), dt), dtype=dt)

def _mask(m:UOp, size:int) -> UOp:
  """all bits of a lane or none"""
  return m.alu(Ops.WHERE, C(-1, dt:={1: I8, 2: I16, 4: I32}[size]), C(0, dt))
def _isel_where(u:UOp) -> UOp|None:
  """what a mask chooses, or the mask itself: a comparison has one, in lanes of the size of its operands"""
  if not _fits_q(u): return None
  (m, a, b), dt, n, size = u.src, u.dtype, u.max_numel(), u.dtype.itemsize
  if (_const_val(a), _const_val(b)) != (-1, 0):
    return _ins(P.ANDQ, a, _mask(m, size)) if _const_val(b) == 0 else _ins(P.XORQ, _ins(P.ANDQ, _ins(P.XORQ, a, b), _mask(m, size)), b)
  if (y:=_broadcast(m) if m.shape else m) is not None: return _pie_ins(P.VLDBC, y.where(C(-1, dt), C(0, dt)), dtype=dt, lanes=n)
  if m.op is Ops.SHRINK: return _part(_mask(m.src[0], LANES_BYTES//m.src[0].max_numel()), int(_const_val(m.src[1])), n).cast(dt)
  # integers have an instruction for equal, masks have one for different
  if m.op is (Ops.CMPEQ if m.src[0].dtype == dtypes.bool else Ops.CMPNE):
    return _ins(P.XORQ, _mask(m.src[0].alu(Ops.CMPNE if m.op is Ops.CMPEQ else Ops.CMPEQ, m.src[1]), size), C(-1, dt))
  if m.op in {Ops.CMPLT, Ops.CMPEQ} and m.src[0].dtype in SIMD_INTS:
    if (of:=m.src[0].dtype.itemsize) != size: return _mask(m, of).cast(dt)
    return _ins(P.VCMP_LT if m.op is Ops.CMPLT else P.VCMP_EQ, *(x if x.dtype in _INTS else _flip(x) for x in m.src), dtype=dt)
  if m.op in BITS: return _ins(BITS[m.op], *(_mask(x, size) for x in m.src))
  # known lanes, and one condition for all others
  vals, some = [_const_val(c) for c in m.src], dedup(c for c in m.src if _const_val(c) is None)
  if m.op is not Ops.STACK or len(some) > 1 or some and False in vals: return None
  known = _reg_all([-1 if c else 0 for c in vals], dt)
  return _ins(P.ORQ, _mask(UOp.stack(*some*n), size), known) if some else known
def _reg_all(vals:Sequence[int], dt:DType) -> UOp: return unwrap(_isel_stack(UOp.stack(*(C(c, dt) for c in vals))))

def _isel_store(st:UOp) -> UOp|None:
  # all lanes of a sum are calculated together, before the value is divided
  if (val:=_with_sums(st.src[1])) is not st.src[1]: return st.replace(src=(st.src[0], val, *st.src[2:]))
  if not val.shape: return None
  ptr, n, sz, cond = _moved(st.src[0], 0), val.max_numel(), val.dtype.itemsize, st.src[2:]
  # registers and halves of them are stored at multiples of 8 bytes
  if n*sz not in {8, 16} or not _is_aligned16(ptr.src[1], sz, 8) or not _is_vector(val):
    size = LANES_BYTES//sz if n*sz > LANES_BYTES else 1
    return UOp.group(*(st.replace(src=(_moved(ptr, i, size), _part(val, i, size), *cond)) for i in range(0, n, size)))
  if _is_aligned16(ptr.src[1], sz, n*sz): return _pie_ins(P.VST if n*sz == LANES_BYTES else P.VST_L, ptr, _reg(val), *cond)
  return UOp.group(_pie_ins(P.VST_L, ptr, _reg(val), *cond), _pie_ins(P.VST_H, _moved(ptr, 8//sz), _reg(val), *cond))

def _isel_lane(u:UOp) -> UOp|None:
  """some lanes of a vector: the first ones are in its register, others come from memory if it is calculated"""
  if not _is_lane(u) or not (v:=u.src[0]).shape or (k:=_const_val(u.src[1])) is None: return None
  if u.op is Ops.SHRINK:
    if v.op is Ops.LOAD and (x:=_loaded(u)) is not None: return x
    if k == 0: return _pie_ins(_native(v), *v.src[1:], dtype=v.dtype, lanes=u.max_numel()) if _is_pie(v) else None
    if not _is_vector(u): return None
  elif not _is_pie(v) and (v.op in {Ops.LOAD, Ops.STACK, Ops.SHRINK} or not (_fits_q(v) and _is_vector(v))):
    return None if (x:=_part(v, int(k), 1)) is u else x
  b = _buffer(v, LANES_BYTES//v.dtype.itemsize, v.dtype)
  return _moved(b.after(_pie_ins(P.VST, b.index(C(0, I32)), _reg(v))).index(C(0, I32)), int(k), u.max_numel() if u.shape else 1).load()

_VEC, BITS = tuple(SIMD_INTS), {Ops.AND: P.ANDQ, Ops.OR: P.ORQ, Ops.XOR: P.XORQ, Ops.CMPNE: P.XORQ}
_A, _B = UPat.var("a"), UPat.var("b")

# one form for the lanes of a vector, before instructions are selected
pm_lanes = PatternMatcher([(UPat(Ops.STACK, name="s"), f) for f in (_stacked, _calculated)])

# one form for calculations: casts to larger types are the last, casts to smaller ones the first that is done
pm_types = PatternMatcher([
  (UPat(tuple(_SIGNED|_ANY_SIGN|{Ops.CAST}), name="u"), _in_small_type),
  (UPat(Ops.CAST, src=(UPat(Ops.CAST, src=(UPat.var("x"),), name="c"),), name="u"), lambda u, c, x: x.cast(u.dtype) if x.shape and
   all(map(dtypes.is_int, (u.dtype, c.dtype, x.dtype))) and (can_lossless_cast(x.dtype, c.dtype) or u.dtype.itemsize <= c.dtype.itemsize) else None),
  (UPat(dtype=dtypes.bool, name="m").cast(dtypes.ints, name="u"), lambda u, m: m.alu(Ops.WHERE, C(1, u.dtype), C(0, u.dtype)) if u.shape else None),
  (UPat(Ops.STACK, name="u"), lambda u: None if (x:=_broadcast(u)) is None or _const_val(x) is not None or (y:=_small(x)).dtype == x.dtype else
   UOp.stack(*[y]*len(u.src)).cast(u.dtype)),
  (UPat((Ops.INDEX, Ops.SHRINK), src=(UPat(Ops.CAST, name="c"),), allow_any_len=True, name="u"), lambda u, c:
   None if not c.shape or not dtypes.is_int(c.src[0].dtype) or not can_lossless_cast(c.src[0].dtype, c.dtype) else
   (_part(c.src[0], int(_const_val(u.src[1])), u.max_numel()) if u.shape else c.src[0].index(u.src[1])).cast(c.dtype)),
  # a shift to the left is a product
  (UPat(Ops.SHL, _VEC, src=(_A, _B), name="u"), lambda u, a, b: a*C(1 << int(c), a.dtype) if u.shape and (c:=_const_val(b)) is not None and
   0 <= c < u.dtype.bitsize-1 else None),
  # what a condition that is not true chooses
  (UPat(Ops.WHERE, src=(UPat((Ops.CMPEQ, Ops.CMPNE), src=(UPat.var("x"), UPat.var("y")), name="m"), _A, _B)), lambda m, x, y, a, b:
   None if not m.shape else x.alu(Ops.CMPEQ, y).where(b, a) if m.op is Ops.CMPNE else x.where(b, a) if _const_val(y) is False else None)])
pm_normal = pm_lanes + pm_types
def _typed(v:UOp) -> UOp: return graph_rewrite(v, pm_normal, name="types", bottom_up=True)

pm_sums = PatternMatcher([
  (UPat(Ops.STACK, tuple(SMALL_INTS), name="s"), _isel_lookup),
  (UPat(Ops.CAST, (I8, I16), name="u"), _isel_limited_sum),
  (UPat((Ops.CAST, Ops.SHR, Ops.WHERE), dtypes.ints, name="u"), _isel_clamped),
  (UPat((Ops.ADD, Ops.LOAD), dtypes.ints, name="u"), _isel_products)]) + pm_normal

pm_isel = pm_lanes + PatternMatcher([
  (UPat(Ops.STACK, name="s"), _isel_stack), (UPat((Ops.INDEX, Ops.SHRINK), name="u"), _isel_lane),
  (UPat(Ops.STORE, name="st"), _isel_store),
  (UPat(Ops.LOAD, _VEC, name="x"), lambda x: _loaded(x) if x.shape else None),
  (UPat(Ops.WHERE, _VEC, name="u"), lambda u: None if not _fits_q(u) or (m:=_min_max(u)) is None else
   _ins(m[0], *m[1]) if u.dtype in _INTS else _flip(_ins(m[0], *map(_flip, m[1])))),
  (UPat(Ops.ADD, _INTS, name="u"), _isel_sum),
  (UPat((Ops.CAST, Ops.MUL), _VEC, name="u"), _isel_cast),
  (UPat(Ops.MUL, tuple(SMALL_INTS), src=(_A, _B), name="u"), lambda u, a, b: _ins(P.VMUL, a, b) if _fits_q(u) else None),
  (UPat(Ops.MUL, I32, src=(_A, _B), name="u"), lambda u, a, b: _pie_ins(P.VSL32, _reg(a), C(int(c).bit_length()-1, I32), dtype=I32)
   if _fits_q(u) and (c:=_const_val(b)) is not None and c > 0 and c & c-1 == 0 else None),
  (UPat(Ops.SHR, _VEC, src=(_A, _B), name="u"), lambda u, a, b:
   None if not _fits_q(u) or (c:=_const_val(b)) is None or not 0 <= c < u.dtype.bitsize else
   _pie_ins(P.VSR32, _reg(a), C(c, I32), dtype=I32) if u.dtype == I32 else _shr(_reg(a), int(c))),
  (UPat((Ops.AND, Ops.OR, Ops.XOR), _VEC, src=(_A, _B), name="u"), lambda u, a, b: _ins(BITS[u.op], a, b) if _fits_q(u) else None),
  (UPat(Ops.WHERE, _VEC, name="u"), _isel_where),
  (UPat((Ops.CAST, Ops.BITCAST), _VEC, src=(UPat.var("a", _VEC),), name="u"), lambda u, a:
   _ins(P.ORQ, a, a, dtype=u.dtype) if _fits_q(u) and a.dtype.itemsize == u.dtype.itemsize else None),
])

# ***** 6. Register Allocation (Q + QACC + ACCX + SAR), SAR Dedup, Peephole Fusion & Pointer Auto-Inc *****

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

_LOADS = {P.VLD, P.VLD_L, P.VLD_U, P.VLDBC}
_EFFECTS = {P.VST, P.VST_L, P.VST_H, P.AZERO, P.AMAC, P.QZERO, P.QINIT, P.QMAC, P.QSMAC, P.QREAD}
def _in_time(uops:list[UOp]) -> list[UOp]:
  """There are 8 registers: a vector is calculated right before the first instruction that reads it, one that is loaded an instruction earlier"""
  ret, block = list[UOp](), dict[UOp, None]()
  def emit(u:UOp):
    if u not in block: return
    del block[u]
    for s in u.src: emit(s)
    ret.append(u)
    if len(ret) > 1 and _native(u) in _LOADS and _is_pie(p:=ret[-2]) and _native(p) not in _LOADS and p not in u.toposort(): ret[-2:] = [u, p]
  for u in uops:
    block[u] = None
    if u.op in {Ops.RANGE, Ops.END, Ops.BACKEDGE, Ops.IF, Ops.ENDIF, Ops.BARRIER, Ops.SINK}:
      for x in [x for x in block if x is not u and (not _is_pie(x) or _native(x) in _EFFECTS)] + list(block): emit(x)
  return ret + list(block)

class VectorLinearContext(LinearContext):
  ren: "ESP32S3Renderer"
  def __init__(self, ren, uops):
    uops[:] = _in_time(uops)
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

# ***** 7. Extra Matcher & Renderer *****

_X, _HIGH = UOp.variable("x", F32.min, F32.max, F32), UPat.cvar("high")
_LOW = UPat.any(UPat(Ops.MAX, src=(_val:=UPat.var("value", F32), _low:=UPat.cvar("low"))), (_val < _low).where(_low, _val))
_CLAMPED = (_HIGH < _LOW).where(_HIGH, _LOW).cast(tuple(SMALL_INTS), name="out")
_ROUNDED = {"floor": _X.floor().simplify(), "round": _X.round().simplify()}

def _clamped_int(value:UOp, low:UOp, high:UOp, out:UOp) -> UOp|None:
  """a float that is rounded and clamped: as a calculation of integers if it was one, or as instructions in C"""
  (value, add), dtype = value.pop_const(), out.dtype
  if not all(float(x).is_integer() for x in (low.val, high.val, add)) or not dtype.min <= low.val <= high.val <= dtype.max: return None
  for x, (name, rounded) in itertools.product([u.src[0] for u in value.backward_slice if u.op is Ops.TRUNC], _ROUNDED.items()):
    if rounded.substitute({_X: x}) is not value: continue
    lo, hi, ((y, half), n) = int(low.val - add), int(high.val - add), (x.pop_const(), 0)
    v, scale = y.pop_const(Ops.MUL)
    if name == "floor" and half == 0.5 and v.op is Ops.CAST and dtypes.is_int(v.src[0].dtype) and 0 < scale < 1: n = round(-math.log2(scale))
    if 0 < n < 23 and scale == 2.0**-n and max(abs(k) for k in _limits(v.src[0])) < 1 << 23:
      return (_cut((v.src[0].cast(I32) + (1 << n-1)) >> n, lo, hi) + int(add)).cast(dtype)
    cl = {(-128, 127): '__asm__("clamps %0, %0, 7" : "+r"(_r));', (-32768, 32767): '__asm__("clamps %0, %0, 15" : "+r"(_r));'}.get(
      (lo, hi), f"if (_r < {lo}) _r = {lo}; if (_r > {hi}) _r = {hi};")
    ret = _c('({{ int _r; __asm__("%s.s %%0, %%1, 0" : "=r"(_r) : "f"({0})); %s _r; }})' % (name, cl), x, dtype=I32)
    return (ret + int(add) if add else ret).cast(dtype)
  return None

def _inverse(u:UOp) -> UOp|None:
  if (c:=_const_val(u)) is not None: return C(~int(c), u.dtype)
  return u.src[0] if u.op is Ops.XOR and _const_val(u.src[1]) == -1 else None
def _smaller(u:UOp, m:UOp) -> UOp|None:
  """a value whose inverse is the larger one of the inverses of two values is the smaller one of the two"""
  if _const_val(u.src[1]) != -1 or (f:=_min_max(m)) is None or None in (xs:=[_inverse(x) for x in f[1]]): return None
  return _extreme(P.VMIN if f[0] is P.VMAX else P.VMAX, *map(unwrap, xs))
pm_extra = pm_narrow_uint + PatternMatcher([
  (UPat(Ops.XOR, dtypes.sints, src=(UPat(Ops.WHERE, name="m"), UPat()), name="u"), _smaller),
  (UPat(Ops.WHERE, name="u"), lambda u: None if (c:=_const_val(u.src[0])) is None else u.src[1 if c else 2]),
  # a product in the type of its factors that is cast is the whole product, as in C
  (UPat(Ops.CAST, src=(UPat(Ops.MUL, tuple(SMALL_INTS), src=(_A, _B)),), name="u"), lambda u, a, b: a.cast(u.dtype)*b.cast(u.dtype)
   if u.shape and u.dtype in SIMD_INTS and u.dtype.itemsize > a.dtype.itemsize else None),
  (_CLAMPED, _clamped_int)])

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
  pre_isel_matcher, isel_matcher, pre_regalloc_matcher, post_regalloc_matcher = pm_normal, pm_isel, pm_pre_regalloc, pm_turns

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
    pre = [*(prefix or []), *(f"#ifndef {n.upper()}\n#define {n.upper()}\n{_qread_helper(b)}\n#endif" for b in (20, 40, 64)
                              if any((n:=f"__pie_qread_{b}") in k for k in kernel))]
    return super().render_kernel(function_name, kernel, bufs, uops, pre or None) + self._render_entry(function_name, bufs)
  def _render_entry(self, kernel, bufs):
    if self.target.device == "NULL": return ""
    words = entry_args((u.addrspace, u.dtype, self.render_dtype(u.dtype)) for _, (u, _) in bufs)
    args = ["gidx0" if n in {"__gidx0", "__turn"} else w for (n, _), w in zip(bufs, words)]
    return f'__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int gidx0) {{ {kernel}({", ".join(args)}); }}'

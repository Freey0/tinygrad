# True ESP32-S3 PIE SIMD compiler backend for tinygrad.
from dataclasses import replace
import collections, functools, itertools, math, re
from typing import Any, Iterable, Iterator
from tinygrad.dtype import AddrSpace, DType, can_lossless_cast, dtypes
from tinygrad.helpers import Target, dedup, prod
from tinygrad.renderer import Renderer
from tinygrad.renderer.cstyle import ClangRenderer, TCCRenderer, pm_narrow_uint
from tinygrad.renderer.x86 import ISARenderer, LinearContext, vdef, vreg, regs
from tinygrad.uop import FastEnum, GroupOp, Ops
from tinygrad.uop.ops import PatternMatcher, UOp, UPat, graph_rewrite

I8, U8, I16, U16, I32, I64, F32, VOID = (getattr(dtypes, x) for x in "int8 uint8 int16 uint16 int32 int64 float32 void".split())
SMALL_INTS = {I8, U8, I16, U16}
SIMD_INTS = {I8, U8, I16, U16, I32}
SUMS = {I32, I64}
LANES_BYTES, DCACHE_BYTES = 16, 32768
C_TYPES = {I8: "signed char", U8: "unsigned char", I16: "short", U16: "unsigned short", I32: "int"}
SUFFIXES = {I8: "s8", U8: "u8", I16: "s16", U16: "u16", I32: "s32"}
NOTHING = UOp(Ops.NOOP)

Q = tuple(UOp.placeholder((1,), dtypes.uint64, i, AddrSpace.REG) for i in range(8))

class PIEOps(FastEnum):
  VLD, VLD_U, VLD_G, VLD_GU, VLD_L, VLD_LU, VCONST, VGATHER, VLDBC, VST, VST_U, \
  VZERO, VADDS, VSUBS, VMUL, VMIN, VMAX, VCMP_LT, VCMP_EQ, ANDQ, ORQ, XORQ, VSL32, VSR32, \
  AZERO, AMAC, AREAD, QZERO, QMAC, QSMAC, QREAD, QREAD_I32, VLD_WITH, VST_L, VST_LU, VZIP8, VUNZIP8, VUNZIP16, VLDX = range(39)

# the instructions that only use registers: {x} is the one that is written, {t} the type
ASM = {
  PIEOps.VZERO: "ee.zero.q {x}", PIEOps.AZERO: "ee.zero.accx", PIEOps.QZERO: "ee.zero.qacc", PIEOps.VMUL: "ssai {2}\nee.vmul.{t} {x}, {0}, {1}",
  PIEOps.VADDS: "ee.vadds.{t} {x}, {0}, {1}", PIEOps.VSUBS: "ee.vsubs.{t} {x}, {0}, {1}",
  PIEOps.VMIN: "ee.vmin.{t} {x}, {0}, {1}", PIEOps.VMAX: "ee.vmax.{t} {x}, {0}, {1}",
  PIEOps.VCMP_LT: "ee.vcmp.lt.{t} {x}, {0}, {1}", PIEOps.VCMP_EQ: "ee.vcmp.eq.{t} {x}, {0}, {1}",
  PIEOps.ANDQ: "ee.andq {x}, {0}, {1}", PIEOps.ORQ: "ee.orq {x}, {0}, {1}", PIEOps.XORQ: "ee.xorq {x}, {0}, {1}",
  PIEOps.VSL32: "ssai {1}\nee.vsl.32 {x}, {0}", PIEOps.VSR32: "ssai {1}\nee.vsr.32 {x}, {0}",
  PIEOps.AMAC: "ee.vmulas.{t}.accx {0}, {1}", PIEOps.QMAC: "ee.vmulas.{t}.qacc {0}, {1}", PIEOps.QSMAC: "ee.vsmulas.{t}.qacc {0}, {1}, {2}",
}
# these can load a vector for later at the same time, and add 16 to the pointer or nothing
WITH_LOAD = {**dict.fromkeys((PIEOps.VADDS, PIEOps.VSUBS, PIEOps.VMUL, PIEOps.VMIN, PIEOps.VMAX, PIEOps.QSMAC), True),
             PIEOps.AMAC: False, PIEOps.QMAC: False}

def _native(u:UOp):
  return u.body.arg.code if u.op is Ops.CALL and u.body.op is Ops.NATIVE else None
def _is_pie(u:UOp) -> bool:
  return isinstance(_native(u), PIEOps)
def _const_val(u:UOp):
  while u.op is Ops.CAST and u.src[0].op is Ops.CONST: u = u.src[0]
  return u.arg if u.op is Ops.CONST else None
def _is_aligned16(off:UOp, itemsize:int, nbytes:int=16) -> bool:
  """if an index is always a multiple of what is loaded with it"""
  def factor(u:UOp) -> int:
    if (c:=_const_val(u)) is not None: return int(c)
    if u.op is Ops.ADD: return math.gcd(*(factor(x) for x in u.src))
    if u.op is Ops.MUL: return factor(u.src[0]) * factor(u.src[1])
    if u.op is Ops.SHL: return factor(u.src[0]) << int(_const_val(u.src[1]) or 0)
    return factor(u.src[0]) if u.op is Ops.CAST else 1
  return factor(off.get_idx().simplify()) % (nbytes//itemsize) == 0

def _pie_ins(op:PIEOps, *operands:UOp, dtype:DType=VOID, after:tuple[UOp, ...]=()) -> UOp:
  first = operands[0] if operands else NOTHING
  rest = (*operands[1:], NOTHING, *after) if operands else (*after,)
  return first.ins(op, *rest, dtype=dtype)

def _pie_operands(x:UOp) -> list[UOp]:
  return list(itertools.takewhile(lambda u: u.without_after is not NOTHING, x.src[1:]))

# ***** 1. General SLP Vectorizer *****

def _is_zero(u:UOp) -> bool: return _const_val(u) == 0 or (u.op is Ops.STACK and all(_const_val(x) == 0 for x in u.src))

# the buffer, everything variable of the index, and the condition; the constant part of the index; the index
Place = tuple[tuple[UOp, frozenset[UOp], UOp], int, UOp]

def _offset(off:UOp) -> tuple[frozenset[UOp], int]:
  """the variable terms of an index, and the constant one"""
  terms = _flatten_add(off)
  return frozenset(t for t in terms if _const_val(t) is None), sum(int(_const_val(t) or 0) for t in terms)

def _all_true(*conds:UOp) -> UOp:
  return functools.reduce(lambda x,y: x & y, dedup(c for c in conds if _const_val(c) is not True) or [UOp.const(True, dtypes.bool)])

def _has_load(u:UOp) -> bool:
  """if it is calculated from something in memory. A range can have the loops before it as sources"""
  return any(x.op is Ops.LOAD for x in u.toposort(gate=lambda x: x.op is not Ops.RANGE))

def _place(p:UOp, lane:int, conds:tuple[UOp, ...]) -> Place:
  buf, p_off = p.src[0].src[:2] if p.src[0].op is Ops.INDEX else p.src[:2]
  terms, const = _offset(off:=p_off.get_idx())
  return (buf, terms, _all_true(p_off.get_valid(), *conds)), const+lane, off+UOp.const(lane, I32) if lane else off

def _address(u:UOp) -> Place|None:
  """where a value is loaded from. Without the condition it is 0"""
  lane, ld = (_const_val(u.src[1]), u.src[0]) if u.op is Ops.INDEX else (0, u)
  if lane is None or ld.op is not Ops.LOAD or (len(ld.src) > 1 and not _is_zero(ld.src[1])): return None
  return _place(ld.src[0], lane, ld.src[2:]) if ld.src[0].op in {Ops.INDEX, Ops.SHRINK} else None

def _in_a_row(at:list[Place]) -> tuple[UOp, int]|None:
  """for places next to each other: the condition for all of them, and how many of the first ones are there without it"""
  (buf, terms, _), first, idx = at[0]
  cond = at[-1][0][2]
  free = next(i for i,a in enumerate(at) if a[0][2] is cond)
  if any(a[0][0] is not buf or not (a[0][2] is cond if i >= free else _const_val(a[0][2]) is True) for i,a in enumerate(at)): return None
  # where r < 1 the index has a 0 instead of the range
  r = cond.src[0] if cond.op is Ops.CMPLT and cond.src[0].op is Ops.RANGE and _const_val(cond.src[1]) == 1 else None
  def at_start(x:UOp) -> tuple[frozenset[UOp], int]: return _offset(x.substitute({r:r.const_like(0)}).simplify() if r is not None else x)
  start = at_start(idx)
  if all(a[0][1] == terms and a[1] == first+i or i >= free and at_start(a[2]) == (start[0], start[1]+i) for i,a in enumerate(at)):
    return cond, free
  return None

def _inverted(u:UOp) -> UOp|None:
  if (c:=_const_val(u)) is not None: return u.const_like(~c) if isinstance(c, int) and u.dtype in dtypes.sints else None
  return u.src[0] if u.op is Ops.XOR and _const_val(u.src[1]) == -1 else None

def _min_max(u:UOp) -> tuple[PIEOps, tuple[UOp, ...]]|None:
  """a minimum or maximum, also as a comparison that chooses one of its sides, or as the inverted maximum of inverted values"""
  if u.op is Ops.MAX: return PIEOps.VMAX, u.src
  if u.op is Ops.XOR and (x:=_inverted(u)) is not None and (m:=_min_max(x)) is not None and m[0] is PIEOps.VMAX:
    return (PIEOps.VMIN, srcs) if len(srcs:=tuple(y for s in m[1] if (y:=_inverted(s)) is not None)) == 2 else None
  if u.op is not Ops.WHERE or (c:=u.src[0]).op is not Ops.CMPLT or set(c.src) != set(u.src[1:]): return None
  return PIEOps.VMIN if c.src[0] is u.src[1] else PIEOps.VMAX, u.src[1:]

def _limits(u:UOp) -> tuple[int, int]:
  """the smallest and the largest value"""
  if u.op is Ops.CAST and dtypes.is_int(u.src[0].dtype) and u.dtype.min <= (x:=_limits(u.src[0]))[0] and x[1] <= u.dtype.max: return x
  if u.op is Ops.LOAD and (p:=u.src[0]).op is Ops.INDEX and p.src[0].op is Ops.AFTER and _native(rd:=p.src[0].src[1]) is PIEOps.QREAD_I32:
    return -(bound:=int(_const_val(_pie_operands(rd)[2]))), bound  # a lane of QACC
  if (m:=_min_max(u)) is None: return int(u.vmin), int(u.vmax)
  (a, b), (c, d), f = _limits(m[1][0]), _limits(m[1][1]), min if m[0] is PIEOps.VMIN else max
  return f(a, c), f(b, d)

def _clamped(u:UOp) -> tuple[UOp, int, int]|None:
  """a number that is limited before it is stored in a small type, and the limits"""
  if u.op is not Ops.CAST or (dt:=u.dtype) not in {I8, I16} or u.src[0].dtype not in SUMS: return None
  x, limits = u.src[0], dict[PIEOps, int]()
  while (m:=_min_max(x)) is not None and m[0] not in limits and len(c:=[y for y in m[1] if _const_val(y) is not None]) == 1:
    limits[m[0]], x = int(_const_val(c[0])), m[1][m[1][0] is c[0]]
  lo, hi = _limits(x)
  lo, hi = limits.get(PIEOps.VMAX, max(lo, dt.min) if lo >= dt.min else dt.min-1), limits.get(PIEOps.VMIN, hi)
  return (x, max(lo, dt.min) if PIEOps.VMAX not in limits else lo, min(hi, dt.max)) if dt.min <= lo and hi <= dt.max else None

def _in_type(x:UOp, lo:int, hi:int, dt:DType) -> UOp:
  """a number limited and stored in a small type, without what is not needed for it"""
  if (c:=_const_val(x)) is not None: return UOp.const(max(lo, min(hi, int(c))), dt)
  if lo <= (at:=_limits(x))[0] and at[1] <= hi: return w.cast(dt) if can_lossless_cast((w:=_widened(x)).dtype, dt) else x.cast(dt)
  return x.maximum(x.const_like(lo)).minimum(x.const_like(hi)).cast(dt)

def _instruction(u:UOp) -> tuple[PIEOps, tuple[UOp, ...], tuple[int, int]]|None:
  """the instruction for a value that is calculated from two others of its type, and the limits of the value"""
  full = (int(u.dtype.min), int(u.dtype.max))
  if u.op in {Ops.XOR, Ops.MAX, Ops.WHERE} and u.dtype in SIMD_INTS and (m:=_min_max(u)) is not None: return *m, full
  if u.op in (bits:={Ops.AND: PIEOps.ANDQ, Ops.OR: PIEOps.ORQ, Ops.XOR: PIEOps.XORQ}): return bits[u.op], u.src, full
  if u.op is Ops.MUL and u.dtype in SMALL_INTS: return PIEOps.VMUL, u.src, full
  if u.dtype not in {I8, I16, I32} or u.op not in {Ops.ADD, Ops.SUB, Ops.CAST}: return None
  # sums are limited to the type: either they never leave it, or that is what is wanted
  if u.op is Ops.CAST:
    if (c:=_clamped(u)) is None or c[0].op not in {Ops.ADD, Ops.SUB}: return None
    srcs = tuple(_in_type(x, *full, u.dtype) for x in c[0].src if full[0] <= (at:=_limits(_small(x)))[0] and at[1] <= full[1])
    return (PIEOps.VADDS if c[0].op is Ops.ADD else PIEOps.VSUBS, srcs, c[1:]) if len(srcs) == 2 else None
  a, b = (_limits(x) for x in u.src)
  lo, hi = (a[0]+b[0], a[1]+b[1]) if u.op is Ops.ADD else (a[0]-b[1], a[1]-b[0])
  return (PIEOps.VADDS if u.op is Ops.ADD else PIEOps.VSUBS, u.src, full) if u.dtype.min <= lo and hi <= u.dtype.max else None

def _shifted(u:UOp) -> tuple[UOp, int, int, int]|None:
  """a number that is shifted, limited and stored in a small type: the number, the shift and the limits"""
  if (c:=_clamped(u)) is None or _instruction(u) is not None: return None
  y, n = (c[0].src[0], int(_const_val(c[0].src[1]))) if c[0].op is Ops.SHR and _const_val(c[0].src[1]) is not None else (c[0], 0)
  # a lane that is at its limit is at the limit of the small type too after this many
  return (y, n, *c[1:]) if 0 <= n <= (12 if u.dtype == I8 else 24) else None

def _const_products(c:int, dt:DType) -> list[tuple[int, int]]|None:
  """a constant as a sum of few products of a small type"""
  ret: list[tuple[int, int]] = []
  while c and len(ret) < 3:
    ab = next(((a, c//a) for a in (*range(1, 128), -128) if c % a == 0 and dt.min <= c//a <= dt.max), None)
    ret.append(ab or (127, max(dt.min, min(dt.max, c//127))))
    c -= ret[-1][0]*ret[-1][1]
  return ret if c == 0 else None

def _shr(x:UOp, by:int) -> UOp:
  return _pie_ins(PIEOps.VMUL, x, _pie_ins(PIEOps.VLDBC, UOp.const(1, x.dtype), dtype=x.dtype), UOp.const(by, I32), dtype=x.dtype) if by else x

def _select(mask:UOp, t:UOp, f:UOp, dt:DType) -> UOp:
  return _pie_ins(PIEOps.XORQ, _pie_ins(PIEOps.ANDQ, _pie_ins(PIEOps.XORQ, t, f, dtype=dt), mask, dtype=dt), f, dtype=dt)

class VecContext:
  def __init__(self, sink:UOp, whole:frozenset[UOp]=frozenset()):
    self.whole = whole  # reads of QACC that need the lanes as they are
    nodes = sink.toposort()
    self.last = tuple(u for u in nodes if _native(u) is PIEOps.QREAD_I32)  # what QACC has to be read with before it is used again
    # a condition that chooses many values is the same for all lanes
    self.fixed = {c for c,k in collections.Counter(u.src[0] for u in nodes if u.op is Ops.WHERE).items() if k >= 8}
    self.places: dict[UOp, tuple[int, int|None]] = {}
    self.numbers: dict[Any, int] = {}
    self.cache: dict[tuple[UOp, ...], UOp|None] = {}
    self.reads: dict[UOp, UOp] = {}  # what QACC is read with instead

  def place(self, u:UOp) -> tuple[int, int|None]:
    """
    a number for what a value is without where it is loaded from, and that place, None if it is loaded from nowhere. The lanes of a vector have
    the same number and places that count up, for values that are calculated from loads too.
    """
    if (ret:=self.places.get(u)) is not None: return ret
    what: Any = u
    where: int|None = None
    if u in self.fixed: pass
    elif (at:=_address(u)) is not None and not any(_has_load(t) for t in at[0][1]): what, where = at[:2]
    elif u.op is Ops.LOAD and u.src[0].op is Ops.INDEX:  # of a table: the index is calculated from loads
      n, where = self.place(u.src[0].src[1])
      if where is not None: what = (u.op, u.src[0].src[0], n, *u.src[1:])
    elif u.op in GroupOp.ALU or u.op in {Ops.CAST, Ops.BITCAST}:
      srcs = [self.place(x) for x in u.src]
      if u.op in GroupOp.Commutative: srcs.sort(key=lambda x: (x[0], x[1] or 0))
      if (where:=next((p for _,p in srcs if p is not None), None)) is not None:
        what = (u.op, u.arg, u.dtype, tuple((k, None if p is None else p-where) for k,p in srcs))
    self.places[u] = ret = (self.numbers.setdefault(what, len(self.numbers)), where)
    return ret

  def gather(self, lanes:tuple[UOp, ...]) -> UOp: return _pie_ins(PIEOps.VGATHER, *lanes, dtype=lanes[0].dtype)

  def narrow(self, lanes:tuple[UOp, ...]) -> UOp|None:
    """the lanes of QACC with a constant added, shifted and limited: there is an instruction that reads them like this"""
    found = [x for u in lanes if (x:=_shifted(u)) is not None]
    if len(found) != len(lanes) or any(x[1:] != found[0][1:] for x in found): return None
    dt, (_, n, lo, hi), adds, rds = lanes[0].dtype, found[0], set[int](), set[UOp]()
    for i,(y, *_) in enumerate(found):
      terms = _flatten_add(y)
      adds.add(sum(int(c) for t in terms if (c:=_const_val(t)) is not None))
      if len(rest:=[_widened(t) for t in terms if _const_val(t) is None]) != 1 or rest[0].op is not Ops.LOAD: return None
      if (p:=rest[0].src[0]).op is not Ops.INDEX or _const_val(p.src[1]) != i or p.src[0].op is not Ops.AFTER: return None
      rds.add(p.src[0].src[1])
    if len(rds) != 1 or len(adds) != 1 or _native(rd:=rds.pop()) is not PIEOps.QREAD_I32 or rd in self.whole: return None
    (bits, bound), c = [int(_const_val(x)) for x in _pie_operands(rd)[1:]], adds.pop()
    if bits not in ((20,) if dt == I8 else (40, 64)) or bound+abs(c) > found[0][0].dtype.max or (macs:=_const_products(c, dt)) is None: return None
    after = rd.src[len(_pie_operands(rd))+2:]
    for ab in macs: after = (_pie_ins(PIEOps.QMAC, *(_pie_ins(PIEOps.VLDBC, UOp.const(k, dt), dtype=dt) for k in ab), dtype=VOID, after=after),)
    # reading it like this changes it, so once is all
    if self.reads.setdefault(rd, v:=_pie_ins(PIEOps.QREAD, UOp.const(n, I32), dtype=dt, after=after)) is not v: return None
    return self.limited(v, lo, hi)

  def limited(self, v:UOp, lo:int, hi:int) -> UOp:
    for op, c, limit in ((PIEOps.VMAX, lo, v.dtype.min), (PIEOps.VMIN, hi, v.dtype.max)):
      if c != limit: v = _pie_ins(op, v, _pie_ins(PIEOps.VLDBC, UOp.const(c, v.dtype), dtype=v.dtype), dtype=v.dtype)
    return v

  def fixed_point(self, lanes:tuple[UOp, ...]) -> UOp|None:
    """few products and a constant in every lane, shifted and limited"""
    found, dt = [x for u in lanes if (x:=_shifted(u)) is not None], lanes[0].dtype
    if len(found) != len(lanes) or any(x[1:] != found[0][1:] for x in found): return None
    _, n, lo, hi = found[0]
    if n == 0 and all(x[0].op is Ops.WHERE for x in found):
      return self.vec(tuple(x[0].src[0].where(*(_in_type(y, lo, hi, dt) for y in x[0].src[1:])) for x in found))
    terms = [_flatten_add(x[0]) for x in found]
    consts = {sum(int(c) for t in ts if (c:=_const_val(t)) is not None) for ts in terms}
    products = [[m for t in ts if _const_val(t) is None and (m:=_extract_widening_mul(t)) is not None] for ts in terms]
    count = len(products[0])
    if len(consts) != 1 or not 0 < count <= 4 or any(len(ps) != count or sum(_const_val(t) is None for t in ts) != count or
      not all(can_lossless_cast(m[2], dt) for m in ps) for ps,ts in zip(products, terms)): return None
    bound = max(sum(_bound(*m[:2]) for m in ps) for ps in products) + abs(c:=consts.pop())
    if bound > min(_qacc_bound(dt), found[0][0].dtype.max): return None
    if count == 1 and n == c == 0 and all(_const_val(ps[0][1]) == 1 for ps in products): return None
    pairs = [[self.vec(tuple(ps[i][:2][k].cast(dt) for ps in products)) for k in (0, 1)] for i in range(count)]
    args = [(a, b) for a,b in pairs if a is not None and b is not None]
    if len(args) != count: return None
    # one product: (x + c*2^k) >> n is ((x >> k) + c) >> n-k
    k = n if c == 0 else min(n, (c & -c).bit_length()-1)
    if count == 1 and (bound - abs(c) >> k) + 1 + abs(c >> k) <= dt.max:
      v = _pie_ins(PIEOps.VMUL, *args[0], UOp.const(k, I32), dtype=dt)
      if c: v = _shr(_pie_ins(PIEOps.VADDS, v, _pie_ins(PIEOps.VLDBC, UOp.const(c >> k, dt), dtype=dt), dtype=dt), n-k)
      return self.limited(v, lo, hi)
    # QACC is used by one after the other
    if (macs:=_const_products(c, dt)) is None: return None
    scope = tuple(lanes[0].ranges)
    if any(tuple(x.ranges) != scope or not x.backward_slice.keys().isdisjoint(lanes) for x in self.last): return None
    after: tuple[UOp, ...] = (_pie_ins(PIEOps.QZERO, dtype=VOID, after=scope+self.last),)
    for ab in [*args, *(tuple(_pie_ins(PIEOps.VLDBC, UOp.const(k, dt), dtype=dt) for k in m) for m in macs)]:
      after = (_pie_ins(PIEOps.QMAC, *ab, dtype=VOID, after=after),)
    self.last = (v:=_pie_ins(PIEOps.QREAD, UOp.const(n, I32), dtype=dt, after=after),)
    return self.limited(v, lo, hi)

  def mask(self, conds:tuple[UOp, ...], size:int) -> UOp|None:
    """all bits of a lane with this many bytes are set where its condition is true"""
    c, dt = conds[0], {1: I8, 2: I16, 4: I32}[size]
    if size < 4 and len(some:=dedup(x for x in conds if _const_val(x) is not True)) == 1:
      one = _pie_ins(PIEOps.VLDBC, some[0].where(UOp.const(-1, dt), UOp.const(0, dt)), dtype=dt)
      always = self.vec(tuple(UOp.const(0 if x is some[0] else -1, dt) for x in conds)) if some[0] is not c or conds[-1] is not c else None
      return one if always is None else _pie_ins(PIEOps.ORQ, one, always, dtype=dt)
    if any(x.op is not c.op or len(x.src) != 2 or x.src[0].dtype != c.src[0].dtype for x in conds): return None
    if c.op in {Ops.AND, Ops.OR}:
      ma, mb = (self.mask(tuple(x.src[k] for x in conds), size) for k in (0, 1))
      return None if ma is None or mb is None else _pie_ins(PIEOps.ANDQ if c.op is Ops.AND else PIEOps.ORQ, ma, mb, dtype=dt)
    if c.op is Ops.CMPNE:
      same = tuple(x.src[0] if _const_val(x.src[1]) is True else x.src[0].alu(Ops.CMPEQ, x.src[1]) for x in conds)
      return None if (m:=self.mask(same, size)) is None else _pie_ins(PIEOps.XORQ, m, _pie_ins(PIEOps.VCMP_EQ, m, m, dtype=dt), dtype=dt)
    if c.op not in {Ops.CMPLT, Ops.CMPEQ} or (ct:=c.src[0].dtype) not in SIMD_INTS: return None
    if ct.itemsize*2 == size == 2: return None if (m:=self.mask(conds, 1)) is None else _pie_ins(PIEOps.VZIP8, m, m, dtype=dt)
    x, y = (self.signed(tuple(u.src[k] for u in conds)) for k in (0, 1))
    if ct.itemsize != size or x is None or y is None: return None
    return _pie_ins(PIEOps.VCMP_LT if c.op is Ops.CMPLT else PIEOps.VCMP_EQ, x, y, dtype=dt)

  def lookup(self, lanes:tuple[UOp, ...]) -> UOp|None:
    """values of a table: 4 bytes are loaded for each index of 16 bits, then its lower bits choose from them"""
    (n, dt), ps = (len(lanes), lanes[0].dtype), [u.src[0] for u in lanes if u.op is Ops.LOAD and (len(u.src) == 1 or _is_zero(u.src[1]))]
    if dt.itemsize > 2 or len(ps) != n or any(p.op is not Ops.INDEX or p.src[0] is not ps[0].src[0] for p in ps): return None
    if (table:=ps[0].src[0]).op is not Ops.PARAM: return None
    conds = tuple(_all_true(p.src[1].get_valid(), *u.src[2:]) for u,p in zip(lanes, ps))
    limits = [_limits(p.src[1].get_idx()) for p in ps]
    always, parts, step = all(_const_val(c) is True for c in conds), list[UOp](), 4//dt.itemsize
    # what a lane without a value loads has to be in the table too
    if min(x[0] for x in limits) < 0 or (last:=max(x[1] for x in limits)) > I16.max or not (always or last < table.max_numel()): return None
    whole = self.vec(tuple(_in_type(p.src[1].get_idx(), 0, U8.max, U8) for p in ps)) if n == 16 and last <= U8.max else None
    for i in range(0, n, 8):
      if (at:=_pie_ins(PIEOps.VZIP8, whole, _pie_ins(PIEOps.VZERO, dtype=U8), *[UOp.const(1, I32)]*(i//8), dtype=I16) if whole is not None else
          self.vec(tuple(_in_type(p.src[1].get_idx(), 0, I16.max, I16) for p in ps[i:i+8]))) is None: return None
      def bit(x:int) -> UOp:
        return _pie_ins(PIEOps.VCMP_EQ, _pie_ins(PIEOps.ANDQ, at, b:=_pie_ins(PIEOps.VLDBC, UOp.const(x, I16), dtype=I16), dtype=I16), b, dtype=I16)
      word = _shr(at, step.bit_length()-1)
      los, his = (_pie_ins(PIEOps.VLDX, table.index(UOp.const(0, I32)), word, UOp.const(k, I32), dtype=I32) for k in (0, 4))
      # the index is an operand here too, so that no load overwrites it
      low = _pie_ins(PIEOps.VUNZIP16, los, his, word, dtype=I16)
      high = _pie_ins(PIEOps.VUNZIP16, *(_pie_ins(PIEOps.VSR32, x, UOp.const(16, I32), dtype=I32) for x in (los, his)), dtype=I16)
      half = _select(bit(step//2), high, low, I16)
      parts.append(half if step == 2 else _select(bit(1), _shr(half, 8), half, I16))
    v = parts[0] if step == 2 else _pie_ins(PIEOps.VUNZIP8, parts[0], parts[-1], dtype=dt)
    if always: return v
    return None if (m:=self.mask(conds, dt.itemsize)) is None else _pie_ins(PIEOps.ANDQ, v, m, dtype=dt)

  def signed(self, lanes:tuple[UOp, ...]) -> UOp|None:
    """the lanes, unsigned ones in the same order as signed ones"""
    if (v:=self.vec(lanes)) is None or (dt:=lanes[0].dtype) not in dtypes.uints: return v
    if (st:={U8: I8, U16: I16}.get(dt)) is None: return None
    return _pie_ins(PIEOps.XORQ, v, _pie_ins(PIEOps.VLDBC, UOp.const(st.min, st), dtype=st), dtype=st)

  def vec(self, lanes:tuple[UOp, ...]) -> UOp|None:
    if lanes in self.cache: return self.cache[lanes]
    res = self._vec_impl(lanes)
    self.cache[lanes] = res
    return res

  def _vec_impl(self, lanes:tuple[UOp, ...]) -> UOp|None:
    n, first, dt = len(lanes), lanes[0], lanes[0].dtype
    if dt not in SIMD_INTS or n * dt.itemsize not in {LANES_BYTES, LANES_BYTES//2} or any(u.dtype != dt for u in lanes): return None

    cvals = [_const_val(u) for u in lanes]
    if all(c is not None for c in cvals):
      if not any(cvals): return _pie_ins(PIEOps.VZERO, dtype=dt)
      return _pie_ins(PIEOps.VLDBC, UOp.const(int(cvals[0]), dt), dtype=dt) if len(set(cvals)) == 1 and dt in SMALL_INTS else \
             _pie_ins(PIEOps.VCONST, *(UOp.const(int(c), dt) for c in cvals), *[UOp.const(0, dt)]*(LANES_BYTES//dt.itemsize - n), dtype=dt)

    # Any values that are next to each other in memory, or half a vector of them and zeros
    for count in dedup((n, LANES_BYTES//2//dt.itemsize)):
      at = [a for u in lanes[:count] if (a:=_address(u)) is not None]
      if any(c != 0 for c in cvals[count:]) or len(at) != count or (row:=_in_a_row(at)) is None: continue
      aligned, always = _is_aligned16(at[0][2], dt.itemsize, count*dt.itemsize), _const_val(row[0]) is True
      if count*dt.itemsize < LANES_BYTES: op = (PIEOps.VLD_LU, PIEOps.VLD_L)
      else: op = (PIEOps.VLD_U, PIEOps.VLD) if always else (PIEOps.VLD_GU, PIEOps.VLD_G)
      cond = () if always else (row[0], UOp.const(row[1]*dt.itemsize, I32))
      return _pie_ins(op[aligned], *cond, at[0][0][0].index(at[0][2]), dtype=dt)

    # the same value in all lanes, from memory if it is loaded
    if all(u is first for u in lanes):
      if dt not in SMALL_INTS: return None
      direct = first.op is Ops.LOAD and len(first.src) == 1 and first.src[0].op is Ops.INDEX and _const_val(first.src[0].src[1].get_valid()) is True
      return _pie_ins(PIEOps.VLDBC, first.src[0] if direct else first, dtype=dt)

    if (v:=self.narrow(lanes)) is not None: return v
    ins = [i for u in lanes if (i:=_instruction(u)) is not None]
    if len(ins) == n and all(i[0] is ins[0][0] and i[2] == ins[0][2] for i in ins):
      get = self.signed if (code:=ins[0][0]) in {PIEOps.VMIN, PIEOps.VMAX} else self.vec
      va, vb = (get(tuple(i[1][k] for i in ins)) for k in (0, 1))
      if va is not None and vb is not None:
        v = _pie_ins(code, va, vb, *([UOp.const(0, I32)] if code is PIEOps.VMUL else []), dtype=va.dtype if get == self.signed else dt)
        if v.dtype != dt: return _pie_ins(PIEOps.XORQ, v, _pie_ins(PIEOps.VLDBC, UOp.const(v.dtype.min, v.dtype), dtype=v.dtype), dtype=dt)
        return self.limited(v, *ins[0][2])
    if (v:=self.fixed_point(lanes)) is not None: return v

    if (v:=self.lookup(lanes)) is not None or (v:=self.of_one_kind(lanes)) is not None or n*dt.itemsize < LANES_BYTES: return v
    # two halves that have nothing in common
    halves = [_pie_ins(PIEOps.VZIP8, v, v, dtype=I16) for x in (lanes[:n//2], lanes[n//2:]) if (v:=self.vec(x)) is not None]
    return _pie_ins(PIEOps.VUNZIP8, *halves, dtype=dt) if len(halves) == 2 else None

  def of_one_kind(self, lanes:tuple[UOp, ...]) -> UOp|None:
    """the same operation in every lane, with operands that are vectors"""
    n, first, dt = len(lanes), lanes[0], lanes[0].dtype
    if any(u.op is not first.op for u in lanes): return None
    if first.op is Ops.WHERE:
      t, f = (self.vec(tuple(u.src[k] for u in lanes)) for k in (1, 2))
      if t is None or f is None or (mask:=self.mask(tuple(u.src[0] for u in lanes), dt.itemsize)) is None: return None
      return _select(mask, t, f, dt)

    if first.op in {Ops.CAST, Ops.BITCAST} and dtypes.is_int(st:=first.src[0].dtype) and all(u.src[0].dtype == st for u in lanes):
      srcs = tuple(u.src[0] for u in lanes)
      if st.itemsize == dt.itemsize: return self.vec(srcs)
      if (st.itemsize, dt.itemsize) == (1, 2):
        if (v:=self.vec(srcs)) is None: return None
        zero = _pie_ins(PIEOps.VZERO, dtype=st)
        return _pie_ins(PIEOps.VZIP8, v, zero if st == U8 else _pie_ins(PIEOps.VCMP_LT, v, zero, dtype=st), dtype=dt)
      if n*dt.itemsize == LANES_BYTES and (dt.itemsize == 1 or st == I32):
        if st.itemsize > dt.itemsize*2: srcs = tuple(_in_type(c[0], *c[1:], I16) for u in lanes if (c:=_clamped(u)) is not None)
        if len(srcs) != n: return None
        lo, hi = self.vec(srcs[:n//2]), self.vec(srcs[n//2:])
        return None if lo is None or hi is None else _pie_ins(PIEOps.VUNZIP8 if dt.itemsize == 1 else PIEOps.VUNZIP16, lo, hi, dtype=dt)

    if first.op is Ops.ADD and dt == I32:
      # the sum may leave the type. It never does if one gets the opposite sign of the other one, changing the sign again is as good as the overflow
      ts = [sorted(_flatten_add(u), key=lambda t: max(-(x:=_limits(t))[0], x[1])) for u in lanes]
      va, vb = self.vec(tuple(functools.reduce(lambda x,y: x+y, t[:-1]) for t in ts)), self.vec(tuple(t[-1] for t in ts))
      if va is None or vb is None: return None
      top = _pie_ins(PIEOps.VCONST, *[UOp.const(I32.min, I32)]*n, dtype=I32)
      same = _pie_ins(PIEOps.XORQ, _pie_ins(PIEOps.ANDQ, _pie_ins(PIEOps.XORQ, va, vb, dtype=I32), top, dtype=I32), top, dtype=I32)
      return _pie_ins(PIEOps.XORQ, _pie_ins(PIEOps.VADDS, _pie_ins(PIEOps.XORQ, va, same, dtype=I32), vb, dtype=I32), same, dtype=I32)

    if first.op in {Ops.SHL, Ops.SHR} and dt == I32 and (by:=_const_val(first.src[1])) is not None and 0 <= by < 32 and \
       all(_const_val(u.src[1]) == by for u in lanes) and (va:=self.vec(tuple(u.src[0] for u in lanes))) is not None:
      return _pie_ins(PIEOps.VSL32 if first.op is Ops.SHL else PIEOps.VSR32, va, UOp.const(int(by), I32), dtype=dt)
    return None

# ***** 2. General Dot-Product (ACCX) & Vector Accumulator (QACC) Lowering *****

def _flatten_add(u:UOp, inner:set[UOp]|None=None) -> list[UOp]:
  out, stack = [], [u]
  while stack:
    cur = stack.pop()
    if cur.op is Ops.ADD and (cur is u or inner is None or cur in inner):
      stack.append(cur.src[1])
      stack.append(cur.src[0])
    else:
      out.append(cur)
  return out

def _widened(u:UOp) -> UOp:
  """the value before casts that keep the number"""
  while u.op is Ops.CAST and dtypes.is_int(u.src[0].dtype) and can_lossless_cast(u.src[0].dtype, u.dtype): u = u.src[0]
  return u

def _small(u:UOp) -> UOp:
  """the value in a small type if it has one: before a cast, chosen by a condition from such a value and 0, or clamped"""
  if (u:=_widened(u)).dtype not in SUMS or u.op is Ops.CONST: return u
  if u.op is Ops.WHERE:
    a, b = (_small(x) for x in u.src[1:])
    if _const_val(b) == 0 and a.dtype in SMALL_INTS: return u.src[0].where(a, a.const_like(0))
    if _const_val(a) == 0 and b.dtype in SMALL_INTS: return u.src[0].where(b.const_like(0), b)
  if not _has_load(u): return u
  lo, hi = _limits(u)
  return next((u.cast(t) for t in (I8, I16) if t.min <= lo and hi <= t.max), u)

def _extract_widening_mul(u:UOp) -> tuple[UOp, UOp, DType]|None:
  """the factors of a term of a sum, a small value alone is a product with 1. A product of small signed types that overflows is undefined"""
  gate, m = None, _widened(u)
  if m.op is Ops.WHERE and _const_val(m.src[2]) == 0 and _widened(m.src[1]).op is Ops.MUL: gate, m = m.src[0], _widened(m.src[1])
  shl = _const_val(m.src[1]) if m.op is Ops.SHL else None
  if (m.op is Ops.MUL or shl is not None and shl < 15) and m.dtype in {I8, I16, I32, I64}:
    a, b = m.src if shl is None else (m.src[0], m.const_like(1 << int(shl)))
    a, b = _small(a if gate is None else gate.where(a, a.const_like(0))), _small(b)
  else: a, b = _small(m), UOp.const(1, I32)
  consts = [c for x in (a, b) if (c:=_const_val(x)) is not None]
  kinds = {x.dtype for x in (a, b) if _const_val(x) is None}
  if not kinds or not kinds <= SMALL_INTS: return None
  # the smallest type of the accumulators that has both
  dt = next((t for t in (I8, U8, I16, U16) if all(can_lossless_cast(k, t) for k in kinds) and all(t.min <= c <= t.max for c in consts)), None)
  if dt is None: return None
  a, b = (UOp.const(int(c), dt) if (c:=_const_val(x)) is not None else x.cast(dt) for x in (a, b))
  return a, b, dt

def _bound(a:UOp, b:UOp) -> int: return prod(max(abs(x) for x in _limits(u)) for u in (a, b))

def _qacc_bound(dt:DType) -> int:
  """the largest number in a lane of QACC, or in ACCX, which has as many bits as a lane for int16"""
  return (1 << (19 if dt == I8 else 39)) - 1

def _acc_lane(u:UOp) -> tuple[UOp, int]|None:
  """the value of a sum in a register that an index is"""
  lane = 0
  while u.op in {Ops.AFTER, Ops.INDEX}:
    if u.op is Ops.INDEX:
      if (c:=_const_val(u.src[1])) is None: return None
      lane += int(c)
    u = u.src[0]
  return (u, lane) if u.op is Ops.BUFFER and u.addrspace is AddrSpace.REG and u.dtype in SUMS else None

def _runs(at:Iterable[int], *sizes:int) -> Iterator[list[int]]:
  """places that are next to each other, the largest groups first"""
  todo = sorted(at)
  while todo:
    size = next((c for c in sizes if todo[:c] == list(range(todo[0], todo[0]+c))), 0)
    if size: yield todo[:size]
    todo = todo[max(size, 1):]

# the products of a sum by the term that they are
Products = dict[UOp, tuple[UOp, UOp, DType]]
# what an accumulator calculates, the products of one sum with ACCX, or of a sum in each lane with QACC: the instruction that clears it,
# the multiplications, the terms that are done for each sum, the type, and how large the numbers in a lane can be
Work = tuple[PIEOps, list[tuple[PIEOps, tuple[UOp, ...]]], dict[UOp, set[UOp]], DType, int]

def _parts(bounds:list[int], most:int) -> list[list[int]]:
  """what an accumulator can hold at once"""
  ret, total = list[list[int]](), 0
  for i,b in enumerate(bounds):
    if not ret or (total:=total+b) > most:
      ret.append([])
      total = b
    ret[-1].append(i)
  return ret

def _pack_products(vctx:VecContext, products:list[tuple[UOp, UOp]], dt:DType) -> tuple[UOp, UOp]|None:
  zeros = (UOp.const(0, dt),) * (LANES_BYTES//dt.itemsize - len(products))
  lanes = [tuple(p[k] for p in products)+zeros for k in (0, 1)]
  va, vb = (vctx.vec(x) for x in lanes)
  if va is None and vb is None: return None
  return va if va is not None else vctx.gather(lanes[0]), vb if vb is not None else vctx.gather(lanes[1])

def _products_of_one_sum(vctx:VecContext, u:UOp, products:Products) -> Iterator[Work]:
  groups: dict[tuple, dict[int, UOp]] = {}
  for t,(a,b,dt) in products.items():
    (ka, pa), (kb, pb) = vctx.place(a), vctx.place(b)
    if pa is None or (pb is None and b.op is not Ops.CONST): continue
    groups.setdefault((dt, ka, kb, None if pb is None else pa-pb), {}).setdefault(pa, t)
  vecs: list[tuple[tuple[PIEOps, tuple[UOp, ...]], list[UOp], int]] = []
  for (dt, *_), g in groups.items():
    for run in _runs(g, n:=LANES_BYTES//dt.itemsize, n//2):
      if (v:=_pack_products(vctx, pairs:=[products[g[i]][:2] for i in run], dt)) is None: continue
      vecs.append(((PIEOps.AMAC, v), [g[i] for i in run], sum(_bound(*p) for p in pairs)))
  for part in _parts([x[2] for x in vecs], _qacc_bound(I16)):
    yield PIEOps.AZERO, [vecs[i][0] for i in part], {u:{t for i in part for t in vecs[i][1]}}, I16, sum(vecs[i][2] for i in part)

def _products_of_many_sums(vctx:VecContext, sums:dict[UOp, Products], dt:DType) -> Iterator[Work]:
  n = LANES_BYTES // dt.itemsize
  # sums with the same products, only that a factor, or both, comes from the next place in memory
  alike: dict[tuple, dict[int, tuple[UOp, dict[tuple, UOp]]]] = {}
  for u,ps in sums.items():
    products = {t:m[:2] for t,m in ps.items() if m[2] == dt}
    for moving in ((0, 1), (0,), (1,)):
      at = {t:tuple(vctx.place(x) if k in moving else (x, 0) for k,x in enumerate(m)) for t,m in products.items()}
      places = [a[moving[0]][1] for a in at.values()]
      if not at or any(p is None for a in at.values() for _,p in a): continue
      lane = min(p for p in places if p is not None)
      keyed = {tuple((x, (p or 0)-lane*(k in moving)) for k,(x,p) in enumerate(a)):t for t,a in at.items()}
      if len(keyed) == len(products): alike.setdefault((moving, u.dtype, frozenset(keyed)), {})[lane] = (u, keyed)
  used: set[UOp] = set()
  for g in alike.values():
    for run in _runs((lane for lane,(u,_) in g.items() if u not in used), n, n//2):
      lanes = {k:[sums[g[i][0]][g[i][1][k]][:2] for i in run] for k in g[run[0]][1]}
      macs: dict[tuple, tuple[PIEOps, tuple[UOp, ...]]] = {}
      # a factor that is the same in all lanes, n of them are loaded at once
      for side in (0, 1):
        common: dict[Any, dict[int, tuple]] = {}
        for k,pairs in lanes.items():
          if k not in macs and all(p[side] is pairs[0][side] for p in pairs):
            what, where = vctx.place(pairs[0][side])
            if where is not None: common.setdefault(what, {})[where] = k
        for c in common.values():
          for block in _runs(c, n):
            scalars = s if (s:=vctx.vec(x:=tuple(lanes[c[i]][0][side] for i in block))) is not None else vctx.gather(x)
            vecs = [vctx.vec(tuple(p[1-side] for p in lanes[c[i]])+(UOp.const(0, dt),)*(n-len(run))) for i in block]
            if any(v is None for v in vecs): continue
            macs |= {c[i]:(PIEOps.QSMAC, (v, scalars, UOp.const(sel, I32))) for sel,(i,v) in enumerate(zip(block, vecs)) if v is not None}
      for k,pairs in lanes.items():
        if k not in macs and (v:=_pack_products(vctx, pairs, dt)) is not None: macs[k] = (PIEOps.QMAC, v)
      if len(macs)*2 < len(lanes): continue
      used |= {g[i][0] for i in run}
      keys, bounds = list(macs), [max(_bound(*p) for p in lanes[k]) for k in macs]
      for part in _parts(bounds, _qacc_bound(dt)):
        yield PIEOps.QZERO, [macs[keys[i]] for i in part], {g[i][0]:{g[i][1][keys[k]] for k in part} for i in run}, dt, sum(bounds[i] for i in part)

def _in_order(work:list[Work]) -> list[Work]:
  """a factor can be calculated from another sum, that has to be done before"""
  needs = [UOp.sink(*[x for _,args in w[1] for x in args]).toposort() for w in work]
  ret: list[Work] = []
  todo = list(range(len(work)))
  while ready:=[i for i in todo if not any(t in needs[i] for k in todo for t in work[k][2])]:
    ret += [work[i] for i in ready]
    todo = [i for i in todo if i not in ready]
  return ret

def _read_accumulator(work:Work, slots:itertools.count, after:tuple[UOp, ...], times:int=1) -> tuple[UOp, list[UOp]]:
  zero, _, done, dt, bound = work
  out = next(iter(done)).dtype
  if zero is PIEOps.AZERO: return (rd:=_pie_ins(PIEOps.AREAD, dtype=out, after=after)), [rd]
  # a lane has 20 or 40 bits
  buf = UOp.placeholder((LANES_BYTES//dt.itemsize,), at:=out if dt == I16 else I32, next(slots), AddrSpace.LOCAL)
  rd = _pie_ins(PIEOps.QREAD_I32, buf.index(UOp.const(0, I32)), UOp.const(20 if dt == I8 else 40 if at == I32 else 64, I32),
                UOp.const(min(int(bound*times), I64.max), I64), dtype=VOID, after=after)
  return rd, [buf.after(rd).index(UOp.const(lane, I32)).load().cast(out) for lane in range(len(done))]

def _run_accumulator(work:Work, after:tuple[UOp, ...]) -> UOp:
  chain = _pie_ins(work[0], dtype=VOID, after=after)
  for op, args in work[1]: chain = _pie_ins(op, *args, dtype=VOID, after=(chain,))
  return chain

def _read_after_loop(ctx:tuple, u:UOp) -> UOp|None:
  work, slots, inits, read, times = ctx
  if (key:=_acc_lane(u.src[0])) not in inits: return None
  deps, cur = list[UOp](), u.src[0]
  while cur.op in {Ops.INDEX, Ops.AFTER}:
    if cur.op is Ops.AFTER: deps.extend(cur.src[1:])
    cur = cur.src[0]
  if (after:=tuple(deps)) not in read: read[after] = _read_accumulator(work, slots, after, times)[1]
  lane, init = inits[key]
  return read[after][lane] if _const_val(init) == 0 else read[after][lane] + init

pm_read_after_loop = PatternMatcher([(UPat(Ops.LOAD, name="u"), _read_after_loop)])

def _keep_in_loop(sink:UOp, nodes:list[UOp], scope:tuple[UOp, ...], terms:dict[UOp, list[UOp]], work:Work, slots:itertools.count) -> UOp|None:
  """a loop that adds to sums what one accumulator calculates, and nothing else: it is cleared before the loop and read after it"""
  stores: dict[tuple[UOp, int]|None, list[UOp]] = {}
  loads: dict[tuple[UOp, int]|None, list[UOp]] = {}
  for x in nodes:
    if x.op is Ops.STORE: stores.setdefault(_acc_lane(x.src[0]), []).append(x)
    if x.op is Ops.LOAD: loads.setdefault(_acc_lane(x.src[0]), []).append(x)
  updates: dict[UOp, tuple[int, UOp]] = {}
  inits: dict[tuple[UOp, int], tuple[int, UOp]] = {}
  after: list[UOp] = []
  for lane,(u,done) in enumerate(work[2].items()):
    rest = [t for t in terms[u] if t not in done]
    if len(rest) != 1 or rest[0].op is not Ops.LOAD or (key:=_acc_lane(rest[0].src[0])) is None: return None
    update = [x for x in stores[key] if x.src[1] is u]
    init = [x for x in stores[key] if x.src[1] is not u]
    if len(update) != 1 or len(init) != 1: return None
    updates[update[0]] = (lane, u)
    inits[key] = (lane, init[0].src[1])
    after += [x for x in loads[key] if x is not rest[0]]
  outer = tuple(r for r in scope if all(r in x.ranges for x in after))
  times = [r.vmax+1 for r in scope if r not in outer]
  if not after or any(not isinstance(t, int) for t in times): return None
  if work[4]*prod(times) > _qacc_bound(work[3]): return None
  chain = _run_accumulator(work, outer)
  sink = sink.substitute({x:chain if lane == 0 else NOTHING for x,(lane,_) in updates.items()}, name="accumulator in a loop")
  return graph_rewrite(sink, pm_read_after_loop, ctx=(work, slots, inits, {}, prod(times)), name="read after the loop")

def _lower_sums(sink:UOp, vctx:VecContext, slots:itertools.count) -> UOp:
  """
  Every sum may have products of small integers and anything else as terms. The products that fill a vector are calculated with an accumulator,
  the other terms are added to that as they are. ACCX adds the products of one sum, QACC one product of as many sums as there are lanes.
  """
  nodes = list(sink.toposort())
  # there is one of each accumulator, and this is called again after a change
  if any(_native(u) in {PIEOps.AZERO, PIEOps.QZERO} for u in nodes): return sink
  # a part of a sum that something else needs too is a sum of its own
  users: dict[UOp, list[UOp]] = {}
  for u in nodes:
    for x in u.src:
      if x.op is Ops.ADD and x.dtype in SUMS: users.setdefault(x, []).append(u)
  inner = {u for u,us in users.items() if len(us) == 1 and us[0].op is Ops.ADD}
  terms: dict[UOp, list[UOp]] = {}
  sums: dict[UOp, Products] = {}
  for u in nodes:
    if u.op is Ops.ADD and u.dtype in SUMS and u not in inner:
      terms[u] = _flatten_add(u, inner)
      if products:={t:m for t in terms[u] if (m:=_extract_widening_mul(t)) is not None}: sums[u] = products
  if not sums: return sink
  # only the sums in the loop that calculates the most products get the accumulators, one after the other
  scopes = collections.Counter[frozenset[UOp]]()
  for u,ps in sums.items(): scopes[frozenset(u.ranges)] += len(ps) * prod(int(r.vmax)+1 for r in u.ranges)
  sums = {u:ps for u,ps in sums.items() if frozenset(u.ranges) == scopes.most_common(1)[0][0]}
  scope = tuple(next(iter(sums)).ranges)

  work = [w for u,ps in sums.items() for w in _products_of_one_sum(vctx, u, ps)]
  done = {u:{t for w in work for t in w[2].get(u, ())} for u in sums}
  left = {u:p for u,ps in sums.items() if (p:={t:m for t,m in ps.items() if t not in done[u]})}
  for dt in (I8, I16): work += _products_of_many_sums(vctx, left, dt)
  # reading a lane of QACC takes as long as two products, or four values that are only added. After a loop it is only read once
  def gain(u:UOp, ts:set[UOp]) -> int: return sum(1 if _const_val(sums[u][t][1]) == 1 else 2 for t in ts)
  many = [w for w in _in_order(work) if w[0] is PIEOps.AZERO or gain(*next(iter(w[2].items()))) >= 4]
  if len(one:=work if len(work) == 1 else many) == 1 and (ret:=_keep_in_loop(sink, nodes, scope, terms, one[0], slots)) is not None: return ret

  rest = {u:dict.fromkeys(terms[u]) for u in sums}
  prev: dict[PIEOps, tuple[UOp, ...]] = {}
  for w in many:
    rd, lanes = _read_accumulator(w, slots, (_run_accumulator(w, scope+prev.get(w[0], ())),))
    prev[w[0]] = (rd,)
    for (u, ts), value in zip(w[2].items(), lanes): rest[u] = {**{t:None for t in rest[u] if t not in ts}, value:None}
  subs = {u:functools.reduce(lambda x,y: x+y, ts) for u,ts in rest.items() if list(ts) != terms[u]}
  return sink.substitute(subs, name="sums with an accumulator") if prev else sink

# ***** 3. Pre-ISEL Entry Point *****

def _lower_stores(sink:UOp, vctx:VecContext) -> UOp:
  """stores of vectors, also if they are several smaller ones, of which the last ones can have a condition"""
  groups: dict[Any, list[tuple[Place, UOp, UOp]]] = {}
  for st in sink.toposort():
    if st.op is not Ops.STORE or st.src[0].op not in {Ops.INDEX, Ops.SHRINK}: continue
    val, count = st.src[1], st.src[1].max_numel()
    vals = val.src if val.op is Ops.STACK else tuple(val.index(UOp.const(i, I32)) for i in range(count)) if count > 1 else (val,)
    lanes = [(_place(st.src[0], i, st.src[2:]), v, st) for i,v in enumerate(vals)]
    whole, buf = (size:=len(vals)*vals[0].dtype.itemsize) >= LANES_BYTES and size % (LANES_BYTES//2) == 0, lanes[0][0][0][0]
    if whole or buf.op is Ops.PARAM: groups.setdefault(st if whole else (buf, vals[0].dtype, frozenset(st.ranges)), []).extend(lanes)
  subs: dict[UOp, UOp] = {}
  for lanes in groups.values():
    if (dt:=lanes[0][1].dtype) not in SIMD_INTS or len(lanes)*dt.itemsize % (LANES_BYTES//2): continue
    lanes.sort(key=lambda x: x[0][1])
    vsts: list[UOp] = []
    for part in (lanes[i:i+LANES_BYTES//dt.itemsize] for i in range(0, len(lanes), LANES_BYTES//dt.itemsize)):
      ((buf, _, _), _, idx), at, size = part[0][0], [x[0] for x in part], len(part)*dt.itemsize
      if (row:=_in_a_row(at)) is None or (v:=vctx.vec(tuple(x[1] for x in part))) is None: break
      cond = () if _const_val(row[0]) is True else (row[0], UOp.const(row[1]*dt.itemsize, I32))
      op = (PIEOps.VST_U, PIEOps.VST) if size == LANES_BYTES else (PIEOps.VST_LU, PIEOps.VST_L)
      vsts.append(_pie_ins(op[_is_aligned16(idx, dt.itemsize, size)], *cond, buf.index(idx), v, dtype=VOID, after=tuple(vsts[-1:])))
    else: subs |= {**{x[2]:NOTHING for x in lanes}, lanes[0][2]:vsts[-1]}
  if not subs: return sink
  ret = sink.substitute(subs | vctx.reads, name="stores of vectors")
  # if something still needs the lanes of QACC as they are, they are read as they are
  nodes = ret.toposort()
  if not (whole:={rd for rd in vctx.reads if _pie_operands(rd)[0].src[0] in nodes}): return ret
  return _lower_stores(sink, VecContext(sink, vctx.whole | whole))

pm_clean_noops = PatternMatcher([
  (UPat(Ops.END, name="e"), lambda e: e.replace(src=(e.src[0], *[s for s in e.src[1:] if s is not NOTHING])) if NOTHING in e.src[1:] else None),
  (UPat(Ops.SINK, name="s"), lambda s: s.replace(src=tuple(x for x in s.src if x is not NOTHING)) if NOTHING in s.src else None),
])

def _lower_pie_sink(ctx:itertools.count, sink:UOp) -> UOp|None:
  nsink = _lower_sums(sink, VecContext(sink), ctx)
  nsink = _lower_stores(nsink, VecContext(nsink))
  nsink = graph_rewrite(nsink, pm_clean_noops, name="clean noops")
  return None if nsink is sink else nsink

pm_pre_isel = PatternMatcher([(UPat(Ops.SINK, name="sink"), _lower_pie_sink)])

# ***** 4. Register Allocation & Post-Regalloc Peephole Fusion *****

def _back_and_forth(uops:list[UOp]) -> list[tuple]:
  """the loops that read more than the data cache holds: every second time they go backwards, because what they read last is still there"""
  if any(u.op is Ops.PARAM and u.addrspace is AddrSpace.ALU or u.op is Ops.BACKEDGE for u in uops): return []
  # not if a step needs what the one before has stored. The accumulators have the same sum in any order, their limit is one for the absolute values
  in_order = {r for u in uops if u.op is Ops.AFTER and any(x.op is Ops.STORE for x in u.src) for r in u.src[1:]}
  nest, ret, uses = list[UOp](), list[UOp](), dict[UOp, set[UOp]]()
  for u in uops:
    if u.op is Ops.INDEX and (buf:=u.src[0].buf_uop).op is Ops.PARAM:
      in_index = UOp.sink(u.src[1]).toposort(lambda x: x.op not in {Ops.RANGE, Ops.LOAD})
      uses.setdefault(buf, set()).update(r for x in in_index for r in x.src if r.op is Ops.RANGE)
  for u in uops:
    if u.op is Ops.END: nest.pop()
    if u.op is not Ops.RANGE: continue
    # what the loops around it do not go through is there again in their next step
    sizes = [buf.max_numel()*buf.dtype.itemsize // prod(r.vmax+1 for r in nest if r in rs) for buf,rs in uses.items() if rs & {u, *nest}]
    if u.vmax < 4096 and u not in in_order and all(r.src[0].vmin == r.src[0].vmax for r in (u, *nest)) and sum(sizes) > DCACHE_BYTES and \
       any(u in rs and rs.isdisjoint(nest[-1:]) for rs in uses.values()):
      ret = [r for r in ret if r not in nest[:1]] + [u]
    nest.append(u)
  return [r.arg for r in ret]

class VectorLinearContext(LinearContext):
  def __init__(self, ren, uops):
    super().__init__(ren, uops)
    self.first_slot = max((u.arg.slot for u in uops if u.op in {Ops.BUFFER, Ops.PARAM}), default=-1) + 1
    self.slots: list[UOp] = []
    self.turns, self.core = _back_and_forth(uops), next((u for u in uops if u.op is Ops.SPECIAL), UOp.const(0))

  def assign_spill_slot(self, r):
    slot = UOp._buffer(LANES_BYTES, I8, self.first_slot + len(self.slots), AddrSpace.LOCAL).index(UOp.const(0, I32))
    self.slots.append(slot)
    return slot

  def insert_linearized(self, uops:list[UOp]) -> list[UOp]:
    return [*dedup(u for slot in self.slots for u in slot.toposort()), *self._peephole_fuse(uops)]

  def _peephole_fuse(self, uops:list[UOp]) -> list[UOp]:
    """an instruction can load the next vector too, what its address is calculated from is moved to before it"""
    res, i = list[UOp](), 0
    while i < len(uops):
      u, op, j = uops[i], _native(uops[i]), i+1
      if op not in WITH_LOAD: j = len(uops)
      while j < len(uops) and uops[j].op not in {Ops.RANGE, Ops.END, Ops.STORE, Ops.IF, Ops.ENDIF, Ops.BARRIER} and not _is_pie(uops[j]): j += 1
      if j < len(uops) and _native(ld:=uops[j]) is PIEOps.VLD and (q:=vdef(ld)) is not None and q is not (d:=vdef(u)):
        args = (*(() if d is None else (d,)), *_pie_operands(u))
        res += [*uops[i+1:j], _pie_operands(ld)[0].ins(PIEOps.VLD_WITH, UOp.const(op.value, I32), *args, NOTHING, dtype=ld.dtype, regs=(q,))]
        i = j
      else: res.append(u)
      i += 1
    return res

def _virtual_register(ctx:VectorLinearContext, x:UOp):
  if not _is_pie(x): return None
  op, others = _native(x), {PIEOps.VCONST, PIEOps.VGATHER, PIEOps.QREAD, PIEOps.VZIP8, PIEOps.VUNZIP8, PIEOps.VUNZIP16}
  if not (op.name.startswith("VLD") or op in others or "{x}" in ASM.get(op, "")): return None
  # an unaligned load needs one for the second half, and two instructions change both of their operands
  two = op in {PIEOps.VLD_U, PIEOps.VLD_GU, PIEOps.VLD_LU, PIEOps.VZIP8, PIEOps.VUNZIP8, PIEOps.VUNZIP16}
  dst = tuple(vreg(next(ctx.vregs), x.dtype, Q) for _ in range(1 + two))
  return (ret:=x.src[1].ins(op, *x.src[2:], dtype=x.dtype, regs=dst)), [ret]

pm_pre_regalloc = PatternMatcher([
  (UPat(Ops.CALL, name="x"), _virtual_register),
  # the end of a loop has its place in the list, it does not need the last instruction, that can become another one
  (UPat(Ops.END, name="x"), lambda x: ((ret:=x.replace(src=(NOTHING, *x.src[1:]))), [ret])),
  (UPat(Ops.RANGE, name="x"), lambda ctx,x: ((ret:=x.replace(src=(x.src[0], ctx.core))), [ret]) if x.arg in ctx.turns else None),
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
  op, ops, values = _native(x), _pie_operands(x), list[UOp]()

  def c_arg(u:UOp) -> str:
    values.append(u)
    return f"@{len(values)-1}@"

  def finish(code:str, is_expr:bool=False):
    fmt = re.sub(r"@(\d+)@", r"{\1}", code.replace("{", "{{").replace("}", "}}"))
    stmt = UOp.native((fmt,), dtype=x.dtype if is_expr else VOID, fmt=True).call(*values)
    if is_expr: return stmt, [stmt]
    return (stmt if vdef(x) is None else vdef(x)), [stmt]

  if op in ASM or op is PIEOps.VLD_WITH:
    p, base, args = (c_arg(ops[0]), PIEOps(int(_const_val(ops[1]))), ops[2:]) if op is PIEOps.VLD_WITH else ("", op, ops)
    names = [_qname(u) if (c:=_const_val(u)) is None else str(int(c)) for u in args]
    t = SUFFIXES.get(next((u.dtype for u in args[bool(p) and "{x}" in ASM[base]:] if _const_val(u) is None), VOID), "")
    if base in {PIEOps.VCMP_LT, PIEOps.VCMP_EQ}: t = t.replace("u", "s")
    if not p: return finish(_asm(ASM[op].format(*names, x=_qname(x) if "{x}" in ASM[op] else "", t=t).split("\n"), memory=False))
    lines = ASM[base].format(*names["{x}" in ASM[base]:], x=names[0], t=t).split("\n")
    if WITH_LOAD[base]:
      lines[-1] = lines[-1].replace(" ", f".ld.incp {_qname(x)}, %[p], ", 1)
      return finish("{ const void *_p = %s; %s }" % (p, _asm(lines, '"m"(*(const char(*)[16])_p)', '[p]"+r"(_p)', memory=False)))
    lines[-1] = lines[-1].replace(" ", f".ld.ip {_qname(x)}, %0, 0, ", 1)
    return finish(_asm(lines, f'"r"({p}), "m"(*(const char(*)[16])({p}))', memory=False))

  if op in {PIEOps.VCONST, PIEOps.VGATHER}:
    lanes = [str(c) if (c:=_const_val(u)) is not None else c_arg(u) for u in ops]
    c_type = "static const "*(op is PIEOps.VCONST) + C_TYPES[x.dtype]
    return finish("{ %s _c[] __attribute__((aligned(16))) = {%s}; %s }" % (c_type, ",".join(lanes),
      _asm([f"ee.vld.128.ip {_qname(x)}, %0, 0"], '"r"(_c), "m"(*(const char(*)[16])_c)', memory=False)))

  if op in {PIEOps.VLD, PIEOps.VLD_U, PIEOps.VLD_G, PIEOps.VLD_GU, PIEOps.VLD_L, PIEOps.VLD_LU}:
    qd, qt = (f"q{r.arg.slot}" for r in (regs(x)[0], regs(x)[-1]))
    p, half, zero = c_arg(ops[-1]), op in {PIEOps.VLD_L, PIEOps.VLD_LU}, _asm([f"ee.zero.q {qd}"], memory=False)
    if op in {PIEOps.VLD_U, PIEOps.VLD_GU, PIEOps.VLD_LU}:
      # the last byte that is needed is in the second load, what is above a half is something else
      lines = [f"addi %[e], %[p], {7 if half else 15}", f"ee.ld.128.usar.ip {qd}, %[p], 0", f"ee.vld.128.ip {qt}, %[e], 0",
               f"ee.src.q {qd}, {qd}, {qt}"]
      code = "{ const void *_p = %s; void *_e; %s }" % (p, _asm(lines, '[p]"r"(_p), "m"(*(const char(*)[16])_p)', '[e]"=&r"(_e)', memory=False))
      if half: code += " " + _asm([f"ee.movi.32.q {qd}, %0, {i}" for i in (2, 3)], '"r"(0)', memory=False)
    elif half: code = zero + " " + _asm([f"ee.vld.l.64.ip {qd}, %0, 0"], f'"r"({p}), "m"(*(const char(*)[8])({p}))', memory=False)
    else: code = _asm([f"ee.vld.128.ip {qd}, %0, 0"], f'"r"({p}), "m"(*(const char(*)[16])({p}))', memory=False)
    if len(ops) == 1: return finish(code)
    if free:=int(_const_val(ops[1])):
      zero = "unsigned char _t[16] __attribute__((aligned(16))) = {0}; const unsigned char *_i = (const void*)(%s); " \
             "for (int _k=0; _k<%d; _k++) _t[_k] = _i[_k]; %s" % (
        p, free, _asm([f"ee.vld.128.ip {qd}, %0, 0"], '"r"(_t), "m"(*(const char(*)[16])_t)', memory=False))
    return finish("if (%s) { %s } else { %s }" % (c_arg(ops[0]), code, zero))

  if op is PIEOps.VLDBC:
    bits = x.dtype.itemsize * 8
    if ops[0].op is Ops.INDEX and ops[0].src[0].addrspace != AddrSpace.ALU:
      p = c_arg(ops[0])
      return finish(_asm([f"ee.vldbc.{bits}.ip {_qname(x)}, %0, 0"], f'"r"({p}), "m"(*(const char(*)[{bits//8}])({p}))', memory=False))
    return finish("{ %s _s = %s; %s }" % (C_TYPES[x.dtype], c_arg(ops[0]), _asm([f"ee.vldbc.{bits}.ip {_qname(x)}, %0, 0"],
                                                                                '"r"(&_s), "m"(_s)', memory=False)))

  if op is PIEOps.VLDX:
    p, at, k = c_arg(ops[0]), _qname(ops[1]), int(_const_val(ops[2]))
    return finish(_asm([f"ee.ldxq.32 {_qname(x)}, {at}, %0, {i}, {k+i}" for i in range(4)], f'"r"({p})', memory=False))

  if op in {PIEOps.VZIP8, PIEOps.VUNZIP8, PIEOps.VUNZIP16}:
    (a, b), (qd, qt) = (_qname(u) for u in ops[:2]), (f"q{r.arg.slot}" for r in regs(x))
    name = {PIEOps.VZIP8: "ee.vzip.8", PIEOps.VUNZIP8: "ee.vunzip.8", PIEOps.VUNZIP16: "ee.vunzip.16"}[op]
    # the operands are copied, in an order that loses none of them. The upper half of a zip is in the second register
    qa, qb = (qt, qd) if op is PIEOps.VZIP8 and len(ops) == 3 else (qd, qt)
    copies = [(qb, b), (qa, a)] if qa == b else [(qa, a), (qb, b)]
    if qa == b and qb == a != b: return finish(_asm([f"{name} {qb}, {qa}", f"ee.orq {qd}, {qt}, {qt}"], memory=False))
    return finish(_asm([*(f"ee.orq {d}, {q}, {q}" for d,q in copies if d != q), f"{name} {qa}, {qb}"], memory=False))

  if op in {PIEOps.VST, PIEOps.VST_U, PIEOps.VST_L, PIEOps.VST_LU}:
    p, qv = c_arg(ops[-2]), _qname(ops[-1])
    part = "{ unsigned char _t[16] __attribute__((aligned(16))); unsigned char *_o = (unsigned char*)(%s); %s " \
           "for (int _k=0; _k<%%d; _k++) _o[_k] = _t[_k]; }" % (p, _asm([f"ee.vst.128.ip {qv}, %0, 0"], '"r"(_t)').replace("%", "%%"))
    code = part % (16 if op is PIEOps.VST_U else 8) if op in {PIEOps.VST_U, PIEOps.VST_LU} else \
           _asm([f"ee.vst.{'128' if op is PIEOps.VST else 'l.64'}.ip {qv}, %0, 0"], f'"r"({p})')
    return finish(code if len(ops) == 2 else "if (%s) { %s } else { %s }" % (c_arg(ops[0]), code, part % int(_const_val(ops[1]))))

  if op is PIEOps.AREAD and x.dtype == I64: return finish('({ unsigned int _v; int _h; __asm__ volatile("rur.accx_0 %0" : "=r"(_v)); '
    '__asm__ volatile("rur.accx_1 %0" : "=r"(_h)); (long long)(signed char)_h << 32 | _v; })', is_expr=True)
  if op is PIEOps.AREAD: return finish('({ int _v; __asm__ volatile("rur.accx_0 %0" : "=r"(_v)); _v; })', is_expr=True)
  if op is PIEOps.QREAD:
    return finish(_asm([f"ee.srcmb.{SUFFIXES[x.dtype]}.qacc {_qname(x)}, %0, 0"], f'"r"({c_arg(ops[0])})', memory=False))
  if op is PIEOps.QREAD_I32: return finish(f"__pie_qread_{int(_const_val(ops[1]))}({c_arg(ops[0])});")
  raise RuntimeError(f"unhandled PIEOp: {op}")

pm_post_regalloc = PatternMatcher([(UPat(Ops.CALL, name="x"), _render_pie)])

def _qread_helper(bits:int) -> str:
  """reads the lanes of QACC, numbers of 20 or 40 bits, as int or for 64 as long long. The exported model has all its kernels in one file"""
  size = 20 if bits == 20 else 40
  value = {20: "((int)(_v << 12)) >> 12", 40: "(int)_v", 64: "(long long)(signed char)(_w[_wi + 1] >> _bi) << 32 | _v"}[bits]
  return """#ifndef PIE_QREAD_%d
#define PIE_QREAD_%d
static inline void __pie_qread_%d(%s *out) {
  unsigned int _q[16] __attribute__((aligned(16))), *_p = _q;
  __asm__ volatile("ee.st.qacc_l.l.128.ip %%0, 16\\nee.st.qacc_l.h.32.ip %%0, 16\\n\
ee.st.qacc_h.l.128.ip %%0, 16\\nee.st.qacc_h.h.32.ip %%0, 0" : "+r"(_p) : : "memory");
  for (int _h = 0; _h < 2; _h++) {
    const unsigned int *_w = _q + _h * 8;
    for (int _k = 0; _k < %d; _k++) {
      int _b = _k * %d, _wi = _b >> 5, _bi = _b & 31;
      unsigned int _v = (_w[_wi] >> _bi) | (_bi > %d ? (_w[_wi + 1] << (32 - _bi)) : 0);
      out[_h * %d + _k] = %s;
    }
  }
}
#endif""" % (bits, bits, bits, "long long" if bits == 64 else "int", 160//size, size, max(32-size, 0), 160//size, value)

_X = UOp.variable("x", F32.min, F32.max, F32)
_ROUNDED = {"floor": _X.floor().simplify(), "round": _X.round().simplify()}
_HIGH, _LOW = UPat.cvar("high"), ((_val:=UPat.var("value", F32)) < (_low:=UPat.cvar("low"))).where(_low, _val)
def _clamped_int(value, low, high, out):
  (value, add), dtype = value.pop_const(), out.dtype
  if not all(float(x).is_integer() for x in (low.val, high.val, add)) or not dtype.min <= low.val <= high.val <= dtype.max: return None
  for x, (name, rounded) in itertools.product([u.src[0] for u in value.toposort() if u.op is Ops.TRUNC], _ROUNDED.items()):
    if rounded.substitute({_X: x}) is not value: continue
    lo, hi = int(low.val - add), int(high.val - add)
    # an integer that is divided by a power of 2 is shifted, if float32 has all of these values
    (y, half), n = x.pop_const(), 0
    v, scale = y.pop_const(Ops.MUL)
    if name == "floor" and half == 0.5 and v.op is Ops.CAST and dtypes.is_int(v.src[0].dtype) and 0 < scale < 1: n = round(-math.log2(scale))
    if 0 < n < 23 and scale == 2.0**-n and max(abs(k) for k in _limits(v.src[0])) < 1 << 23:
      return (((v.src[0].cast(I32) + (1 << n-1)) >> n).maximum(lo).minimum(hi) + int(add)).cast(dtype)
    clamp = {(-128, 127): '__asm__("clamps %0, %0, 7" : "+r"(_r));', (-32768, 32767): '__asm__("clamps %0, %0, 15" : "+r"(_r));'}.get(
      (lo, hi), f"if (_r < {lo}) _r = {lo}; if (_r > {hi}) _r = {hi};")
    ret = UOp.native(('({{ int _r; __asm__("%s.s %%0, %%1, 0" : "=r"(_r) : "f"({0})); %s _r; }})' % (name, clamp),), dtype=I32, fmt=True).call(x)
    return (ret + int(add) if add else ret).cast(dtype)
  return None

class ESP32S3Renderer(ClangRenderer, ISARenderer):
  has_shared = packed_args = supports_float4 = False
  vector_bytes = LANES_BYTES
  code_for_workitem = {"g": "__gidx{}".format}
  code_for_op = {k: v for k, v in ClangRenderer.code_for_op.items() if k is not Ops.SQRT} | {Ops.TRUNC: lambda x,dtype:
    f"({{ float _x = {x}; __builtin_fabsf(_x) < 8388608.0f ? __builtin_copysignf((float)(int)_x, _x) : _x; }})"}
  type_map = {**ClangRenderer.type_map, dtypes.int64: "long long", dtypes.uint64: "unsigned long long"}  # a long has 32 bits
  string_rewrite = PatternMatcher([
    # a loop that goes back and forth has the number of the core as a source
    (UPat(Ops.RANGE, src=(UPat(), UPat.var("c")), name="x"), lambda ctx,x,c: f"for (int {(i:=ctx[x])}_by = (__turn[{c.arg}] ^= 1) ? 1 : -1, "
     f"{i} = {i}_by > 0 ? 0 : {x.vmax}; (unsigned){i} < {x.vmax+1}; {i} += {i}_by) {{"),
    (UPat.cvar("c").cast(dtypes.int64), lambda ctx,c: f"({c.val+1}ll-1)" if c.val == dtypes.int64.min else f"{c.val}ll"),
    (UPat.cvar("c").cast(dtypes.uint64), lambda ctx,c: f"{c.val % 2**64}ull"),
    (UPat(Ops.CALL, None, (UPat(Ops.NATIVE, name="f"),), allow_any_len=True, name="x"), lambda ctx,x,f:
     f.arg.code[0].format(*[ctx[s] for s in x.src[1:]]) if isinstance(f.arg.code, tuple) else None),
  ]) + TCCRenderer.string_rewrite

  opt_heuristic = ("tinygrad.runtime.support.esp32s3", "optimize_esp32s3")
  pre_isel_matcher = pm_pre_isel
  isel_matcher = PatternMatcher([])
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
    return Renderer.supported_dtypes(self) - {*dtypes.fp8s, dtypes.bfloat16, dtypes.half, dtypes.double}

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
    helpers = {"__turn[": "static int __turn[2];", **{f"__pie_qread_{b}(": _qread_helper(b) for b in (20, 40, 64)}}
    extra_prefix = [*(prefix or []), *(code for name,code in helpers.items() if any(name in k for k in kernel))]
    return super().render_kernel(function_name, kernel, bufs,
                                 [u for u in uops if u.op is not Ops.NATIVE or type(u.arg.code) is str], extra_prefix or None)

  def _render_entry(self, kernel, bufs):
    if self.target.device == "NULL": return ""
    args = ["gidx0" if name == "__gidx0" else f"*(const {self.render_dtype(u.dtype)}*)&a[{i}]" if u.addrspace is AddrSpace.ALU else f"(void*)a[{i}]"
            for i, (name, (u, _)) in enumerate(bufs)]
    return f'__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int gidx0) {{ {kernel}({", ".join(args)}); }}'

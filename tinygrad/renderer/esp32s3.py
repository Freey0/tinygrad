# True ESP32-S3 PIE SIMD compiler backend for tinygrad.
from dataclasses import replace
import collections, functools, itertools, math, re
from typing import Any, Iterable, Iterator, Sequence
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

# the result has as many lanes as the operands
SAME_LANES = {op for op,asm in ASM.items() if "{x}, {0}" in asm}

def _native(u:UOp): return u.body.arg.code if u.op is Ops.CALL and u.body.op is Ops.NATIVE else None
def _is_pie(u:UOp) -> bool: return isinstance(_native(u), PIEOps)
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

def _pie_ins(op:PIEOps, *operands:UOp, dtype:DType=VOID, after:tuple[UOp, ...]=(), lanes:int|None=None) -> UOp:
  """lanes: how many of the register are used, 1 if they are all the same"""
  if op in {PIEOps.AREAD, PIEOps.QREAD_I32} or dtype not in SIMD_INTS: shape: tuple[int, ...] = ()
  elif lanes is not None: shape = (lanes,)
  elif op in {PIEOps.VLDBC, PIEOps.VZERO}: shape = (1,)
  elif op in SAME_LANES: shape = (max(x.max_numel() for x in operands if x.shape),)
  else: shape = (LANES_BYTES//dtype.itemsize,)
  return UOp.native(op, dtype=dtype, shape=shape).call(*(operands or (NOTHING,)), *((NOTHING,) if operands else ()), *after)

def _pie_operands(x:UOp) -> list[UOp]: return list(itertools.takewhile(lambda u: u.without_after is not NOTHING, x.src[1:]))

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
  if (c:=_const_val(u)) is not None: return UOp.const(~c, u.dtype) if isinstance(c, int) and u.dtype in dtypes.sints else None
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
  if u.op is Ops.STACK and u.dtype in SIMD_INTS: return min((ls:=[_limits(x) for x in u.src]))[0], max(x[1] for x in ls)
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
  y = x.alu(Ops.MAX, UOp.const(lo, x.dtype))
  return y.alu(Ops.CMPLT, top:=UOp.const(hi, x.dtype)).alu(Ops.WHERE, y, top).cast(dt)

def _limited_sum(u:UOp) -> UOp|None:
  """a sum that is limited to its type or to less is one instruction"""
  if (dt:=u.dtype) not in {I8, I16} or not u.shape or (c:=_clamped(u)) is None or c[0].op not in {Ops.ADD, Ops.SUB}: return None
  srcs = [_in_type(x, int(dt.min), int(dt.max), dt) for x in c[0].src if dt.min <= (at:=_limits(_small(x)))[0] and at[1] <= dt.max]
  return _limit(_ins(PIEOps.VADDS if c[0].op is Ops.ADD else PIEOps.VSUBS, *srcs), *c[1:]) if len(srcs) == 2 else None

def _const_products(c:int, dt:DType) -> list[tuple[int, int]]|None:
  """a constant as a sum of few products of a small type"""
  ret: list[tuple[int, int]] = []
  while c and len(ret) < 3:
    ab = next(((a, c//a) for a in (*range(1, 128), -128) if c % a == 0 and dt.min <= c//a <= dt.max), None)
    ret.append(ab or (127, max(dt.min, min(dt.max, c//127))))
    c -= ret[-1][0]*ret[-1][1]
  return ret if c == 0 else None

def _shr(x:UOp, by:int) -> UOp:
  return _pie_ins(PIEOps.VMUL, x, _reg(UOp.const(1, x.dtype)), UOp.const(by, I32), dtype=x.dtype) if by else x

def _limit(v:UOp, lo:int, hi:int) -> UOp:
  if lo != v.dtype.min: v = _ins(PIEOps.VMAX, v, UOp.const(lo, v.dtype))
  return _ins(PIEOps.VMIN, v, UOp.const(hi, v.dtype)) if hi != v.dtype.max else v

def _read_shifted(macs:Sequence[tuple], dt:DType, n:int, after:tuple[UOp, ...]) -> UOp:
  """QACC with products added, a constant is a number here"""
  for m in macs: after = (_pie_ins(PIEOps.QMAC, *(_reg(UOp.const(x, dt) if isinstance(x, int) else x) for x in m), dtype=VOID, after=after),)
  return _pie_ins(PIEOps.QREAD, UOp.const(n, I32), dtype=dt, after=after)

class VecContext:
  def __init__(self, sink:UOp, whole:frozenset[UOp]=frozenset()):
    self.whole = whole  # reads of QACC that need the lanes as they are
    nodes = sink.toposort()
    self.last = tuple(u for u in nodes if _native(u) is PIEOps.QREAD_I32)  # what QACC has to be read with before it is used again
    # a condition that chooses many values is the same for all lanes
    self.fixed = {c for c,k in collections.Counter(u.src[0] for u in nodes if u.op is Ops.WHERE).items() if k >= 8}
    self.places, self.numbers, self.cache = dict[UOp, tuple[int, int|None]](), dict[Any, int](), dict[tuple[UOp, ...], UOp|None]()
    self.lanes, self.reads = tuple[UOp, ...](), dict[UOp, UOp]()  # what is selected now, and what QACC is read with instead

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

  def narrow(self, x:UOp, dt:DType, n:int, bound:int, macs:list[tuple[int, int]]) -> UOp|None:
    """the lanes of QACC with a constant added and shifted: there is an instruction that reads them like this"""
    rds = set[UOp]()
    for i,ld in enumerate(map(_widened, x.src)):
      if ld.op is Ops.CAST and dtypes.is_int(ld.src[0].dtype) and ld.dtype.min <= (at:=_limits(ld.src[0]))[0] and at[1] <= ld.dtype.max:
        ld = _widened(ld.src[0])
      if ld.op is not Ops.LOAD or (p:=ld.src[0]).op is not Ops.INDEX or _const_val(p.src[1]) != i or p.src[0].op is not Ops.AFTER: return None
      rds.add(p.src[0].src[1])
    if len(rds) != 1 or _native(rd:=rds.pop()) is not PIEOps.QREAD_I32 or rd in self.whole: return None
    bits, most = [int(_const_val(x)) for x in _pie_operands(rd)[1:]]
    if bits not in ((20,) if dt == I8 else (40, 64)) or most > bound: return None
    # reading it like this changes it, so once is all
    v = _read_shifted(macs, dt, n, rd.src[len(_pie_operands(rd))+2:])
    return v if self.reads.setdefault(rd, v) is v else None

  def fixed_point(self, u:UOp) -> UOp|None:
    """few products and a constant, or the lanes of QACC and a constant, shifted and limited"""
    if not u.shape or (found:=_clamped(u)) is None: return None
    (y, lo, hi), dt = found, u.dtype
    y, n = (y.src[0], int(by)) if y.op is Ops.SHR and (by:=_const_val(y.src[1])) is not None else (y, 0)
    # a lane that is at its limit is at the limit of the small type too after this many
    if not 0 <= n <= (12 if dt == I8 else 24): return None
    if n == 0 and y.op is Ops.WHERE: return y.src[0].alu(Ops.WHERE, *(_in_type(x, lo, hi, dt) for x in y.src[1:]))
    terms = [t for t in _flatten_add(y) if _const_val(t) is None]
    c = sum(int(x) for t in _flatten_add(y) if (x:=_const_val(t)) is not None)
    macs = _const_products(c, dt)
    if len(terms) == 1 and terms[0].op is Ops.STACK and macs is not None and (v:=self.narrow(terms[0], dt, n, y.dtype.max-abs(c), macs)) is not None:
      return _limit(v, lo, hi)
    products = [m[:2] for t in terms if (m:=_extract_widening_mul(t)) is not None and can_lossless_cast(m[2], dt)]
    if not 0 < len(products) == len(terms) <= 4 or len(products) == 1 and n == c == 0 and _const_val(products[0][1]) == 1: return None
    if (bound:=sum(_bound(*m) for m in products) + abs(c)) > min(_qacc_bound(dt), y.dtype.max): return None
    # what QACC is needed for in there comes first
    args = [tuple(self.select(x.cast(dt) if (k:=_const_val(x)) is None else UOp.const(int(k), dt)) for x in m) for m in products]
    if not all(_selected(x) for m in args for x in m): return None
    # one product: (x + c*2^k) >> n is ((x >> k) + c) >> n-k
    k = n if c == 0 else min(n, (c & -c).bit_length()-1)
    if len(args) == 1 and (bound - abs(c) >> k) + 1 + abs(c >> k) <= dt.max:
      v = _pie_ins(PIEOps.VMUL, *map(_reg, args[0]), UOp.const(k, I32), dtype=dt)
      return _limit(_shr(_ins(PIEOps.VADDS, v, UOp.const(c >> k, dt)), n-k) if c else v, lo, hi)
    # QACC is used by one after the other
    scope = self.lanes[0].ranges
    if any(x.ranges.keys() != scope.keys() or not x.backward_slice.keys().isdisjoint(self.lanes) for x in self.last) or macs is None: return None
    self.last = (v:=_read_shifted([*args, *macs], dt, n, (_pie_ins(PIEOps.QZERO, dtype=VOID, after=(*scope, *self.last)),)),)
    return _limit(v, lo, hi)

  def lookup(self, lanes:tuple[UOp, ...]) -> UOp|None:
    """values of a table: 4 bytes are loaded for each index of 16 bits, then its lower bits choose from them"""
    (n, dt), ps = (len(lanes), lanes[0].dtype), [u.src[0] for u in lanes if u.op is Ops.LOAD and (len(u.src) == 1 or _is_zero(u.src[1]))]
    if len(ps) != n or any(p.op is not Ops.INDEX or (table:=p.src[0]) is not ps[0].src[0] or table.op is not Ops.PARAM for p in ps): return None
    conds = [_all_true(p.src[1].get_valid(), *u.src[2:]) for u,p in zip(lanes, ps)]
    limits = [_limits(p.src[1].get_idx()) for p in ps]
    always, parts, step = all(_const_val(c) is True for c in conds), list[UOp](), 4//dt.itemsize
    # what a lane without a value loads has to be in the table too
    if min(x[0] for x in limits) < 0 or (last:=max(x[1] for x in limits)) > I16.max or not (always or last < table.max_numel()): return None
    whole = self.vec(tuple(_in_type(p.src[1].get_idx(), 0, U8.max, U8) for p in ps)) if n == 16 and last <= U8.max else None
    for i in range(0, n, 8):
      at = _merged([_in_type(p.src[1].get_idx(), 0, I16.max, I16) for p in ps[i:i+8]]) if whole is None else \
        _pie_ins(PIEOps.VZIP8, whole, _pie_ins(PIEOps.VZERO, dtype=U8), *[UOp.const(1, I32)]*(i//8), dtype=I16)
      def bit(x:int) -> UOp: return at.alu(Ops.AND, UOp.const(x, I16)).alu(Ops.CMPEQ, UOp.const(x, I16))
      word = _shr(at, step.bit_length()-1)
      los, his = (_pie_ins(PIEOps.VLDX, table.index(UOp.const(0, I32)), word, UOp.const(k, I32), dtype=I32) for k in (0, 4))
      # the index is an operand here too, so that no load overwrites it
      low = _pie_ins(PIEOps.VUNZIP16, los, his, word, dtype=I16, lanes=min(n, 8))
      high = _pie_ins(PIEOps.VUNZIP16, *(_pie_ins(PIEOps.VSR32, x, UOp.const(16, I32), dtype=I32) for x in (los, his)), dtype=I16, lanes=min(n, 8))
      half = bit(step//2).alu(Ops.WHERE, high, low)
      parts.append(half if step == 2 else bit(1).alu(Ops.WHERE, _shr(half, 8), half))
    v = parts[0] if step == 2 else _pie_ins(PIEOps.VUNZIP8, parts[0], parts[-1], dtype=dt, lanes=n)
    return v if always else _merged(conds).alu(Ops.WHERE, v, UOp.const(0, dt))

  def halves(self, u:UOp) -> UOp|None:
    """a number with half the bits, from two vectors"""
    dt, st, x, n = u.dtype, u.src[0].dtype, u.src[0], LANES_BYTES//2//u.dtype.itemsize
    if u.shape != (n*2,) or not dtypes.is_int(st) or st.itemsize <= dt.itemsize or not (dt.itemsize == 1 or st == I32): return None
    # what is a vector in there, as far as nothing is selected yet
    inner = u.toposort(gate=lambda x: bool(x._shape) and not _is_pie(x) and x.op is not Ops.STACK)
    if any(map(_is_pie, leaves:=dedup(x for y in inner for x in y.src if x not in inner))): return None
    if st.itemsize > dt.itemsize*2:
      if (c:=_clamped(u)) is None: return None
      x = _in_type(c[0], *c[1:], I16)
    vs = [self.select(x.substitute({s:_merged(s.src[k:k+n]) for s in leaves if s.op is Ops.STACK})) for k in (0, n)]
    return _pie_ins(PIEOps.VUNZIP8 if dt.itemsize == 1 else PIEOps.VUNZIP16, *vs, dtype=dt) if all(map(_selected, vs)) else None

  def two_kinds(self, s:UOp) -> UOp|None:
    """two halves that have nothing in common"""
    if len(s.src) != 16 or s.dtype not in {I8, U8} or all(_const_val(x) is not None for x in s.src): return None
    vs = [v for x in (s.src[:8], s.src[8:]) if (v:=self.vec(x)) is not None]
    return _pie_ins(PIEOps.VUNZIP8, *(_pie_ins(PIEOps.VZIP8, v, v, dtype=I16) for v in vs), dtype=s.dtype) if len(vs) == 2 else None

  def select(self, x:UOp) -> UOp: return _reg(graph_rewrite(x, pm_isel, ctx=self, name="instructions", bottom_up=True))

  def vec(self, lanes:tuple[UOp, ...]) -> UOp|None:
    """the register for these lanes"""
    if (dt:=lanes[0].dtype) not in SIMD_INTS or len(lanes)*dt.itemsize not in {LANES_BYTES, LANES_BYTES//2}: return None
    if lanes not in self.cache:
      before, self.lanes = (self.lanes, self.last), lanes
      ret = self.select(_merged(lanes))
      # nothing that was selected in vain uses QACC
      if not _selected(ret): self.last = before[1]
      self.lanes, self.cache[lanes] = before[0], ret if _selected(ret) else None
    return self.cache[lanes]

# ***** a vector is written like one of its lanes, then every instruction has a rule *****

def _row(s:UOp) -> UOp|None:
  """values that are next to each other in memory, or half a vector of them and zeros"""
  if (n:=len(s.src)) < 4 or (dt:=s.src[0].dtype) not in SIMD_INTS or n*dt.itemsize not in {LANES_BYTES, LANES_BYTES//2}: return None
  for count in dedup((n, LANES_BYTES//2//dt.itemsize)):
    at = [a for u in s.src[:count] if (a:=_address(u)) is not None]
    if any(_const_val(u) != 0 for u in s.src[count:]) or len(at) != count or (row:=_in_a_row(at)) is None: continue
    aligned, always = _is_aligned16(at[0][2], dt.itemsize, count*dt.itemsize), _const_val(row[0]) is True
    half, full = (PIEOps.VLD_LU, PIEOps.VLD_L), (PIEOps.VLD_U, PIEOps.VLD) if always else (PIEOps.VLD_GU, PIEOps.VLD_G)
    cond = () if always else (row[0], UOp.const(row[1]*dt.itemsize, I32))
    return _pie_ins((full if count*dt.itemsize == LANES_BYTES else half)[aligned], *cond, at[0][0][0].index(at[0][2]), dtype=dt, lanes=n)
  return None

def _consts(vals:Sequence[int], dt:DType) -> UOp:
  return _pie_ins(PIEOps.VCONST, *(UOp.const(c, dt) for c in (*vals, *[0]*(LANES_BYTES//dt.itemsize - len(vals)))), dtype=dt, lanes=len(vals))

def _all_known(s:UOp) -> UOp|None:
  if len(s.src) < 4 or (dt:=(x:=s.src[0]).dtype) not in SIMD_INTS or len(s.src)*dt.itemsize > LANES_BYTES: return None
  vals = [int(c) for u in s.src if (c:=_const_val(u)) is not None]
  if len(vals) == len(s.src): return _consts(vals, dt) if len(set(vals)) > 1 else None
  # the same value in all lanes, from memory if it is loaded
  if any(u is not x for u in s.src) or dt == I32: return None
  direct = x.op is Ops.LOAD and len(x.src) == 1 and x.src[0].op is Ops.INDEX and _const_val(x.src[0].src[1].get_valid()) is True
  return _pie_ins(PIEOps.VLDBC, x.src[0] if direct else x, dtype=dt)

def _operand(lanes:Sequence[UOp]) -> UOp:
  """a number or a bool that is the same in all lanes stays as it is"""
  same = all(u is lanes[0] for u in lanes) and (_const_val(lanes[0]) is not None or lanes[0].dtype == dtypes.bool)
  return lanes[0] if same else UOp.stack(*lanes)

def _same_operation(s:UOp) -> UOp|None:
  if len(s.src) < 4 or (x:=s.src[0]).op not in GroupOp.ALU|{Ops.CAST, Ops.BITCAST} or all(u is x for u in s.src): return None
  if len({(u.op, u.dtype, u.arg, *[y.dtype for y in u.src]) for u in s.src}) > 1 or any(_const_val(u) is not None for u in s.src): return None
  return x.replace(src=tuple(_operand(xs) for xs in zip(*[u.src for u in s.src])))

# lanes that do the same are one operation of vectors
pm_lanes = PatternMatcher([(UPat(Ops.STACK, name="s"), _same_operation)])

def _merged(lanes:Sequence[UOp]) -> UOp: return graph_rewrite(_operand(lanes), pm_lanes, name="lanes", bottom_up=True)

def _reg(x:UOp) -> UOp:
  if not (c:=_const_val(x)): return x if c is None else _pie_ins(PIEOps.VZERO, dtype=x.dtype)
  return _pie_ins(PIEOps.VLDBC, UOp.const(int(c), x.dtype), dtype=x.dtype)

def _ins(op:PIEOps, *xs:UOp, dtype:DType|None=None) -> UOp:
  """constants are loaded into a register, all other operands are selected after this"""
  return _pie_ins(op, *map(_reg, xs), *((UOp.const(0, I32),) if op is PIEOps.VMUL else ()), dtype=dtype or xs[0].dtype)

def _sum(u:UOp) -> UOp|None:
  """the instructions saturate. A sum that may leave its type has none, only for int32 there are enough bits to do without"""
  (a, b), (c, d) = (_limits(x) for x in u.src)
  if u.dtype.min <= (a+c if u.op is Ops.ADD else a-d) and (b+d if u.op is Ops.ADD else b-c) <= u.dtype.max:
    return _ins(PIEOps.VADDS if u.op is Ops.ADD else PIEOps.VSUBS, *u.src)
  if u.op is Ops.SUB or u.dtype != I32: return None
  # it never does if one gets the opposite sign of the other one, changing the sign again is as good as the overflow
  *some, last = sorted(_flatten_add(u), key=lambda t: max(-(x:=_limits(t))[0], x[1]))
  x, y, top = _reg(functools.reduce(lambda x,y: x.alu(Ops.ADD, y), some)), _reg(last), _consts([I32.min]*4, I32)
  same = _ins(PIEOps.XORQ, _ins(PIEOps.ANDQ, _ins(PIEOps.XORQ, x, y), top), top)
  return _ins(PIEOps.XORQ, _ins(PIEOps.VADDS, _ins(PIEOps.XORQ, x, same), y), same)

def _flip(x:UOp) -> UOp:
  """unsigned lanes in the same order as signed ones, or signed ones back"""
  dt = {U8: I8, U16: I16, I8: U8, I16: U16}[x.dtype]
  if (c:=_const_val(x)) is not None: return UOp.const(int(c)+dt.min, dt)
  return _ins(PIEOps.XORQ, x, UOp.const(min(dt.min, x.dtype.min), dt), dtype=dt)

def _mask(m:UOp, x:UOp) -> UOp:
  """what a bool is in a register: all bits of a lane, which is as wide as what it chooses"""
  dt = {1: I8, 2: I16, 4: I32}[x.dtype.itemsize]
  if m.op is not Ops.STACK: return m.cast(dt) if m.shape else _pie_ins(PIEOps.VLDBC, m.where(UOp.const(-1, dt), UOp.const(0, dt)), dtype=dt)
  vals, some = [_const_val(c) for c in m.src], dedup(c for c in m.src if _const_val(c) is None)
  if len(some) > 1 or some and False in vals: return m.cast(dt)
  known = _consts([-1 if c else 0 for c in vals], dt)
  return _ins(PIEOps.ORQ, _mask(some[0], x), known) if some else known

_VEC, _INTS, BITS = tuple(SIMD_INTS), (I8, I16, I32), {Ops.AND:PIEOps.ANDQ, Ops.OR:PIEOps.ORQ, Ops.XOR:PIEOps.XORQ}
_A, _B, _C, _M = UPat.var("a"), UPat.var("b"), UPat.cvar("c").cast(), UPat.var("m", dtypes.bool)

# what has no shape is a number or an address, not a vector
pm_isel = PatternMatcher([
  # smallest and largest. The smallest is also written as the inverted largest of inverted values
  (UPat((Ops.WHERE, Ops.MAX, Ops.XOR), _VEC, name="u"), lambda u: None if not u.shape or (m:=_min_max(u)) is None else
   _ins(m[0], *m[1]) if u.dtype in _INTS else _flip(_ins(m[0], *map(_flip, m[1])))),
  # the lanes
  (UPat(Ops.STACK, name="s"), _all_known),
  (UPat(Ops.STACK, name="s"), _row),
  (UPat(Ops.STACK, tuple(SMALL_INTS), name="s"), lambda ctx,s: ctx.lookup(s.src) if len(s.src) >= 4 else None),
  (UPat(Ops.STACK, name="s"), lambda ctx,s: ctx.two_kinds(s)),
  # numbers
  (UPat(Ops.CAST, (I8, I16), name="u"), _limited_sum),
  (UPat(Ops.CAST, (I8, I16), name="u"), lambda ctx,u: ctx.fixed_point(u)),
  (UPat.var("a", _VEC).cast(name="m").cast(_VEC, name="u"), lambda u,m,a:
   a.cast(u.dtype) if u.shape and can_lossless_cast(a.dtype, m.dtype) else None),
  (UPat(Ops.CAST, _VEC, name="u"), lambda ctx,u: ctx.halves(u) if u.shape else None),
  (UPat((Ops.ADD, Ops.SUB), _INTS, name="u"), lambda u: _sum(u) if u.shape else None),
  (UPat(Ops.MUL, tuple(SMALL_INTS), src=(_A, _B), name="u"), lambda u,a,b: _ins(PIEOps.VMUL, a, b) if u.shape else None),
  (UPat((Ops.SHL, Ops.SHR), I32, src=(_A, _C), name="u"), lambda u,a,c: None if not u.shape or not 0 <= c.arg < 32 else
   _pie_ins(PIEOps.VSL32 if u.op is Ops.SHL else PIEOps.VSR32, a, UOp.const(c.arg, I32), dtype=I32)),
  # bits
  (UPat(tuple(BITS), _VEC, src=(_A, _B), name="u"), lambda u,a,b: _ins(BITS[u.op], a, b) if u.shape else None),
  # a bool chooses with a mask
  (UPat(Ops.WHERE, _VEC, src=(_M, _A, UPat(Ops.CONST, arg=0).cast()), name="u"), lambda u,m,a:
   None if not u.shape else _mask(m, a) if _const_val(a) == -1 else _ins(PIEOps.ANDQ, a, _mask(m, a))),
  (UPat(Ops.WHERE, _VEC, src=(_M, _A, _B), name="u"), lambda u,m,a,b:
   _ins(PIEOps.XORQ, _ins(PIEOps.ANDQ, _ins(PIEOps.XORQ, a, b), _mask(m, a)), b) if u.shape else None),
  (UPat((Ops.AND, Ops.OR), src=(_A, _B), name="m").cast(_INTS, name="u"), lambda u,m,a,b:
   _ins(BITS[m.op], _mask(a, u), _mask(b, u)) if u.shape and a.dtype == dtypes.bool else None),
  (UPat(Ops.CMPNE, src=(_A, _B)).cast(_INTS, name="u"), lambda u,a,b: None if not u.shape else
   _ins(PIEOps.XORQ, m:=(a if _const_val(b) is True else a.alu(Ops.CMPEQ, b)).cast(u.dtype), _ins(PIEOps.VCMP_EQ, m, m))),
  (UPat((Ops.CMPLT, Ops.CMPEQ), src=(UPat.var("a", (I8, U8)), _B), name="m").cast(I16, name="u"), lambda u,m,a,b:
   _pie_ins(PIEOps.VZIP8, x:=_mask(m, a), x, dtype=I16) if u.shape else None),
  (UPat((Ops.CMPLT, Ops.CMPEQ), src=(_A, _B), name="m").cast(_INTS, name="u"), lambda u,m,a,b:
   _ins(PIEOps.VCMP_LT if m.op is Ops.CMPLT else PIEOps.VCMP_EQ, *((a, b) if a.dtype in _INTS else (_flip(a), _flip(b))), dtype=u.dtype)
   if u.shape and a.dtype.itemsize == u.dtype.itemsize else None),
  # another type: the same bits, or with twice the bits
  (UPat((Ops.CAST, Ops.BITCAST), _VEC, src=(UPat.var("a", _VEC),), name="u"), lambda u,a:
   _ins(PIEOps.ORQ, a, a, dtype=u.dtype) if u.shape and a.dtype.itemsize == u.dtype.itemsize else None),
  (UPat(Ops.CAST, (I16, U16), src=(UPat.var("a", (I8, U8)),), name="u"), lambda u,a: None if not u.shape else
   _pie_ins(PIEOps.VZIP8, a, _ins(PIEOps.VCMP_LT, a, UOp.const(0, I8)) if a.dtype == I8 else _pie_ins(PIEOps.VZERO, dtype=U8), dtype=u.dtype)),
])

def _selected(x:UOp) -> bool:
  """if all of a vector is instructions. What they have besides vectors are addresses and numbers"""
  return all(map(_is_pie, x.toposort(gate=lambda u: bool(u._shape) and u.op is not Ops.NATIVE)))

# ***** 2. General Dot-Product (ACCX) & Vector Accumulator (QACC) Lowering *****

def _flatten_add(u:UOp, inner:set[UOp]|None=None) -> list[UOp]:
  out, stack = [], [u]
  while stack:
    if (cur:=stack.pop()).op is Ops.ADD and (cur is u or inner is None or cur in inner): stack.extend((cur.src[1], cur.src[0]))
    else: out.append(cur)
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
    if _const_val(b) == 0 and a.dtype in SMALL_INTS: return u.src[0].alu(Ops.WHERE, a, UOp.const(0, a.dtype))
    if _const_val(a) == 0 and b.dtype in SMALL_INTS: return u.src[0].alu(Ops.WHERE, UOp.const(0, b.dtype), b)
  if not _has_load(u): return u
  lo, hi = _limits(u)
  return next((u.cast(t) for t in (I8, I16) if t.min <= lo and hi <= t.max), u)

def _extract_widening_mul(u:UOp) -> tuple[UOp, UOp, DType]|None:
  """the factors of a term of a sum, a small value alone is a product with 1. A product of small signed types that overflows is undefined"""
  gate, m = None, _widened(u)
  if m.op is Ops.WHERE and _const_val(m.src[2]) == 0 and _widened(m.src[1]).op is Ops.MUL: gate, m = m.src[0], _widened(m.src[1])
  shl = _const_val(m.src[1]) if m.op is Ops.SHL else None
  if (m.op is Ops.MUL or shl is not None and shl < 15) and m.dtype in {I8, I16, I32, I64}:
    a, b = m.src if shl is None else (m.src[0], UOp.const(1 << int(shl), m.dtype))
    a, b = _small(a if gate is None else gate.alu(Ops.WHERE, a, UOp.const(0, a.dtype))), _small(b)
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
  return (u, lane) if u.op is Ops.BUFFER and u.addrspace is AddrSpace.REG and u.dtype in SIMD_INTS | SUMS else None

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
  if zero is PIEOps.AZERO: return (rd:=_pie_ins(PIEOps.AREAD, dtype=I64 if out == I64 else I32, after=after)), [rd.cast(out)]
  # a lane has 20 or 40 bits
  buf = UOp.placeholder((LANES_BYTES//dt.itemsize,), at:=I64 if dt == I16 and out == I64 else I32, next(slots), AddrSpace.LOCAL)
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
  stores, loads = dict[tuple[UOp, int]|None, list[UOp]](), dict[tuple[UOp, int]|None, list[UOp]]()
  for x in nodes:
    if x.op is Ops.STORE: stores.setdefault(_acc_lane(x.src[0]), []).append(x)
    if x.op is Ops.LOAD: loads.setdefault(_acc_lane(x.src[0]), []).append(x)
  updates, inits, after = dict[UOp, tuple[int, UOp]](), dict[tuple[UOp, int], tuple[int, UOp]](), list[UOp]()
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
      if x.op is Ops.ADD and x.dtype in SIMD_INTS | SUMS: users.setdefault(x, []).append(u)
  inner = {u for u,us in users.items() if len(us) == 1 and us[0].op is Ops.ADD}
  terms, sums = dict[UOp, list[UOp]](), dict[UOp, Products]()
  for u in nodes:
    if u.op is Ops.ADD and u.dtype in SIMD_INTS | SUMS and u not in inner:
      terms[u] = _flatten_add(u, inner)
      if products:={t:m for t in terms[u] if not (t.op is Ops.LOAD and _acc_lane(t.src[0]) is not None)
                    and (m:=_extract_widening_mul(t)) is not None}: sums[u] = products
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

def _back_and_forth(uops:list[UOp]) -> dict[tuple, bool]:
  """the loops that read more than the data cache holds: every second time they go backwards, because what they read last is still there"""
  if any(u.op is Ops.PARAM and u.addrspace is AddrSpace.ALU or u.op is Ops.BACKEDGE for u in uops): return {}
  # not if a step needs what the one before has stored. The accumulators have the same sum in any order, their limit is one for the absolute values
  in_order = {r for u in uops if u.op is Ops.AFTER and any(x.op is Ops.STORE for x in u.src) for r in u.src[1:]}
  nest, ret, uses = list[UOp](), list[tuple[UOp, bool]](), dict[UOp, set[UOp]]()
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
      ret = [(r, inner) for r, inner in ret if r not in nest[:1]] + [(u, bool(nest))]
    nest.append(u)
  return {r.arg: inner for r, inner in ret}

class VectorLinearContext(LinearContext):
  def __init__(self, ren, uops):
    super().__init__(ren, uops)
    self.first_slot, self.slots = max((u.arg.slot for u in uops if u.op in {Ops.BUFFER, Ops.PARAM}), default=-1) + 1, list[UOp]()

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
      zero = "unsigned char _t[16] __attribute__((aligned(16))); %s %s __pie_copy(_t, (const void*)(%s), %d); %s" % (
        zero, _asm([f"ee.vst.128.ip {qd}, %0, 0"], '"r"(_t)'), p, free,
        _asm([f"ee.vld.128.ip {qd}, %0, 0"], '"r"(_t), "m"(*(const char(*)[16])_t)', memory=False))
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
    return finish(_asm([f"ee.ldxq.32 {_qname(x)}, {at}, %0, {i}, {k+i}" for i in range(4)], f'"r"({p})'))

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
    part = "{ unsigned char _t[16] __attribute__((aligned(16))); %s __pie_copy((void*)(%s), _t, %%d); }" % (
      _asm([f"ee.vst.128.ip {qv}, %0, 0"], '"r"(_t)').replace("%", "%%"), p)
    code = part % (16 if op is PIEOps.VST_U else 8) if op in {PIEOps.VST_U, PIEOps.VST_LU} else \
           _asm([f"ee.vst.{'128' if op is PIEOps.VST else 'l.64'}.ip {qv}, %0, 0"], f'"r"({p})')
    if len(ops) == 2: return finish(code)
    return finish("if (%s) { %s }" % (c_arg(ops[0]), code) + (f" else {part % n}" if (n:=int(_const_val(ops[1]))) else ""))

  if op is PIEOps.AREAD and x.dtype == I64: return finish('({ unsigned int _v; int _h; __asm__ volatile("rur.accx_0 %0" : "=r"(_v)); '
    '__asm__ volatile("rur.accx_1 %0" : "=r"(_h)); (long long)(signed char)_h << 32 | _v; })', is_expr=True)
  if op is PIEOps.AREAD: return finish('({ int _v; __asm__ volatile("rur.accx_0 %0" : "=r"(_v)); _v; })', is_expr=True)
  if op is PIEOps.QREAD:
    return finish(_asm([f"ee.srcmb.{SUFFIXES[x.dtype]}.qacc {_qname(x)}, %0, 0"], f'"r"({c_arg(ops[0])})', memory=False))
  if op is PIEOps.QREAD_I32: return finish(f"__pie_qread_{int(_const_val(ops[1]))}({c_arg(ops[0])});")
  raise RuntimeError(f"unhandled PIEOp: {op}")

pm_post_regalloc = PatternMatcher([(UPat(Ops.CALL, name="x"), _render_pie)])

# hardware byte-copy loop: no memcpy/memset that could clobber live q0..q7
_COPY_HELPER = ("#ifndef PIE_COPY\n#define PIE_COPY\nstatic inline __attribute__((always_inline)) void __pie_copy(void *d, const void *s, int n) {\n"
  "  int _v; " + _asm(["loopgtz %3, 1f", "l8ui %2, %0, 0", "addi %0, %0, 1", "s8i %2, %1, 0", "addi %1, %1, 1", "1:"],
                      '"r"(n)', '"+r"(s), "+r"(d), "=&r"(_v)') + "\n}\n#endif")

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
    # a loop that goes back and forth uses a local toggle when nested, or caller-owned __turn when outermost
    (UPat(Ops.RANGE, name="x"), lambda ctx,x: None if (inner:=ctx._turns.get(x.arg)) is None else
     f"for (int {(i:=ctx[x])}_by = {f'({i}_turn ^= 1)' if inner else '__turn'} ? 1 : -1, "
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

  def _render(self, uops):
    self._turns = _back_and_forth(uops)
    try: name, kernel, bufs = super()._render(uops)
    finally: del self._turns
    return name, [f"  int {m.group(1)}_turn = 0;" for k in kernel if (m:=re.search(r"\((\w+)_turn \^= 1\)", k))] + kernel, bufs

  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None):
    if any(" __turn " in k for k in kernel): bufs = [*bufs, ("__turn", (UOp.param(len(bufs), I32, addrspace=AddrSpace.ALU), False))]
    if any(u.op is Ops.SPECIAL for u in uops): bufs = [*bufs, ("__gidx0", (UOp.param(len(bufs), I32, addrspace=AddrSpace.ALU), False))]
    helpers = {"__pie_copy(": _COPY_HELPER, **{f"__pie_qread_{b}(": _qread_helper(b) for b in (20, 40, 64)}}
    extra_prefix = [*(prefix or []), *(code for name,code in helpers.items() if any(name in k for k in kernel))]
    return super().render_kernel(function_name, kernel, bufs,
                                 [u for u in uops if u.op is not Ops.NATIVE or type(u.arg.code) is str], extra_prefix or None)

  def _render_entry(self, kernel, bufs):
    if self.target.device == "NULL": return ""
    args = ["gidx0" if name in {"__gidx0", "__turn"} else f"*(const {self.render_dtype(u.dtype)}*)&a[{i}]" if u.addrspace is AddrSpace.ALU
            else f"(void*)a[{i}]" for i, (name, (u, _)) in enumerate(bufs)]
    return f'__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int gidx0) {{ {kernel}({", ".join(args)}); }}'

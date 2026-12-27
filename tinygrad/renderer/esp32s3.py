"""ESP32-S3: kernels with vector code (PIE) for one or two cores, as C with inline assembly. extra/esp32s3/README.md explains it"""
import functools, itertools, operator, re
from bisect import bisect_right
from copy import copy
from dataclasses import replace
from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import Target, dedup, partition, prod
from tinygrad.renderer import Compiler, Estimates, Renderer
from tinygrad.renderer.cstyle import ClangRenderer, TCCRenderer, pm_narrow_uint
from tinygrad.renderer.x86 import ISARenderer, LinearContext, vdef, vreg
from tinygrad.uop import FastEnum, GroupOp, Ops
from tinygrad.uop.ops import AxisType, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.symbolic import sym, uop_given_valid

LANES, LANE_BITS, LOW_BITS, DCACHE_BYTES = 16, 20, 12, 32768
LANE_MAX = (1 << LANE_BITS-1) - 1
PIECE_MAX = LANE_MAX - (1 << LOW_BITS) + 1  # the rest of the pieces before is in the lanes too
I8, I16, I32, I64, U8, U32, F32, VOID = (getattr(dtypes, k) for k in "int8 int16 int32 int64 uint8 uint32 float32 void".split())
SIGNED, SMALL, INTS = (I8, I16), (I8, U8, I16), (I8, U8, I16, I32, I64)
TRUE, FALSE, NOTHING = UOp.const(True), UOp.const(False), UOp(Ops.NOOP)

# ***** 1. expressions *****

def _native(u):
  """the code of an instruction, or of a mark that fits_lanes sets"""
  return u.body.arg.code if u.op is Ops.CALL and u.body.op is Ops.NATIVE else None
def _is_pie(u): return isinstance(_native(u), PIEOps)
def _is_reduce(u, op=Ops.ADD): return u.op is Ops.REDUCE and u.arg[0] is op and all(map(_is_const_range, u.src[1:]))
def _index(load): return load.src[1].get_idx()
def _gate(load): return load.src[1].get_valid()
def _simplify(u, at=None, given=None):
  """with other values for some axes, and where a condition holds"""
  if at: u = u.substitute(at)
  return graph_rewrite(u if given is None else uop_given_valid(given, u), sym, name="simplify")
def _const_value(u):
  if u.op is Ops.CAST: return c if (c:=_const_value(u.src[0])) is not None and u.dtype.min <= c <= u.dtype.max else None
  return int(u.val) if u.op is Ops.CONST and isinstance(u.val, int) else None
# the range of an operation is that without a wrap around: _fits(u, u.dtype) says if it can have one
def _fits(u, dtype): return dtype.min <= u.vmin and u.vmax <= dtype.max
def _largest(u): return max(abs(int(u.vmin)), abs(int(u.vmax)))
def _strip_casts(u):
  """without casts that change nothing"""
  while u.op is Ops.CAST and u.dtype in (*dtypes.sints, dtypes.weakint) and u.src[0].dtype in dtypes.sints and \
        (u.dtype == dtypes.weakint or _fits(u.src[0], u.dtype)): u = u.src[0]
  return u
def _at(buf, index=0):
  """a pointer into the buffer, or into that of another pointer"""
  return (buf.src[0] if buf.op is Ops.INDEX else buf).index(UOp.const(index, dtypes.weakint) if isinstance(index, int) else index)
def _distance(p, q):
  """from one pointer to another one, None if that is not constant"""
  return d if p.src[0] is q.src[0] and isinstance(d:=(q.src[1] - p.src[1]).ssimplify(), int) else None

# axes
def _is_const_range(u): return u.op is Ops.RANGE and u.src[0].op is Ops.CONST
def _size(*axes): return prod(int(r.vmax) + 1 for r in axes)
def _zeros(*axes): return {r: r.const_like(0) for r in axes}
def _grid(axes): return ({r: r.const_like(i) for r, i in zip(axes, at)} for at in itertools.product(*[range(_size(r)) for r in axes]))
def _flat_index(axes, at=None):
  return sum(((at[r] if at else r).cast(dtypes.weakint) * _size(*axes[i+1:]) for i, r in enumerate(axes)), UOp.const(0, dtypes.weakint))
def _axis_step(index, r):
  """how far an index goes with every step of an axis, None if it is not linear in it"""
  terms = [u.pop_const(Ops.MUL) for u in index.split_uop(Ops.ADD) if r in u.ranges]
  if all(u is r for u, _ in terms): return sum(by for _, by in terms)
  first = index.substitute(_zeros(r))
  by = _const_value(_simplify(index.substitute({r: r.const_like(1)}) - first))
  return by if by is not None and _const_value((index - first - r*by).simplify()) == 0 else None

pm_forget_fits = PatternMatcher([(UPat(Ops.CALL, name="x"), lambda x: x.src[1] if _cuts(x) is not None else None)])
def fits_lanes(acc:UOp, cuts:tuple[int, ...]=()) -> UOp:
  """The identity, with a statement from who knows the constants, like the exporter: lanes of LANE_BITS are enough for acc, as they saturate at every
  step, if acc is shifted and saturated to int8 afterwards. With cuts: no partial sum leaves them, if only LOW_BITS stay there after so many steps.
  What is added to the sum is there first. The steps are counted in the order in which the constant factor has them in memory"""
  return UOp.native(("fits", cuts), dtype=acc.dtype).call(acc)
def _cuts(u): return code[1] if isinstance(code:=_native(u), tuple) and code[0] == "fits" else None

A, B, C = UPat.var("a"), UPat.var("b"), UPat.var("c")
def _rounded_shift(x, scale):
  """floor(x*scale + 0.5) in integers, if scale is 1/2^n and float32 has all of these values"""
  if not 0 < (c:=scale.arg) < 1 or (inv:=round(1/c)) & inv-1 or c*inv != 1 or inv >= 1 << 31: return None
  largest = _largest(x.src[0]) * _size(*x.src[1:]) if _is_reduce(x) else _largest(x)
  return (((x.cast(I32) if x.dtype in SIGNED else x) + (inv >> 1)) >> inv.bit_length()-1).cast(F32) if largest < 1 << 23 else None
def _int_clamp(x, bound, clamp):
  return clamp(x, int(bound.arg)).cast(F32) if float(bound.arg).is_integer() and max(_largest(x), abs(bound.arg)) <= 1 << 24 else None
_INT_AS_FLOAT = UPat.var("x", dtypes.sints).cast(F32)
_SCALED = _INT_AS_FLOAT * UPat.cvar("scale") + UPat.cvar("half")
_TRUNC = UPat(Ops.TRUNC, None, (_SCALED,), name="t")
pm_canonical = PatternMatcher([
  ((A ^ -1) ^ -1, lambda a: a),
  ((A < _TRUNC).where(UPat.var("t") + UPat.cvar("down"), UPat.var("t")), lambda a,t,x,scale,half,down:
   _rounded_shift(x, scale) if a is t.src[0] and half.arg == 0.5 and down.arg == -1 else None),
  (UPat(Ops.WHERE, dtypes.sints, (A < B, A, B)), lambda a,b: (a ^ -1).maximum(b ^ -1) ^ -1),
  # integers that are clamped as floats
  (UPat(Ops.MAX, F32, [_INT_AS_FLOAT, UPat.cvar("c")]), lambda x,c: _int_clamp(x, c, UOp.maximum)),
  ((UPat.cvar("c") < _INT_AS_FLOAT).where(UPat.cvar("c"), _INT_AS_FLOAT), lambda x,c:
   _int_clamp(x, c, lambda x, c: (x ^ -1).maximum(~c) ^ -1)),
  (_INT_AS_FLOAT.cast(INTS + (F32,), name="u"), lambda x,u: x.cast(u.dtype) if u.dtype in INTS and _largest(x) <= 1 << 24 else None),
])

# ***** 2. instructions *****

# A function gives the C for an instruction. Its arguments: the type of the lanes, the register for the value if there is one, the operands as
# VectorContext.ins got them (registers and C expressions as text, constants as integers), and registers for its own use

class PIEOps(FastEnum):
  (VLD, VLD_UNALIGNED, VLDBC, VLUT, VLUT_WIDE, VLUT_LINEAR, VST,  # between memory and vector registers
   VZERO, VADDS, VSUBS, VMIN, VMAX, VCMP_LT, VCMP_EQ, ANDQ, ORQ, XORQ, VEXT, VNARROW, SCRATCH,  # only in these registers
   QZERO, QINIT, QMAC, VSMULAS, QTAP, QSPLIT, QREAD, QJOIN, QSTORE,  # QACC: a sum in every lane
   AZERO, AMAC, AMAC_ROW, AREAD) = range(33)  # ACCX: one sum
Q = tuple(UOp.placeholder((1,), dtypes.uint64, i, AddrSpace.REG) for i in range(8))

def _asm(lines, inputs="", outputs="", memory=True):
  return '__asm__ volatile("%s" : %s : %s%s);' % (r"\n".join(lines), outputs, inputs, ' : "memory"' if memory else "")
def _asm_load(line, p, size): return _asm([line], f'"r"({p}), "m"(*(const char(*)[{size}])({p}))', memory=False)
def _asm_rows(w, a, lines, inputs="", end=False):
  """lines that go on in two rows. end: they need a register %[e]"""
  return "{ const void *_w = %s, *_a = %s;%s %s }" % (
    w, a, " void *_e;" if end else "", _asm(lines, inputs, '[w]"+r"(_w), [a]"+r"(_a)' + (', [e]"=&r"(_e)' if end else "")))
def _repeat(lines, n): return (lines * max(n, 0), "") if n <= 1 else (["loopgtz %[count], 1f", *lines, "1:"], f'[count]"r"({n})')
def _unaligned(end, p, qd, tmp, step=0):
  """16 bytes at any address, where end calculates that of the last byte that is needed"""
  return [end, f"ee.ld.128.usar.ip {qd}, {p}, {step}", f"ee.vld.128.ip {tmp}, %[e], 0", f"ee.src.q {qd}, {qd}, {tmp}"]

def _vld(st, qd, p): return _asm_load(f"ee.vld.128.ip {qd}, %0, 0", p, 16)
def _vldbc(st, qd, p): return _asm_load(f"ee.vldbc.{st[1:]}.ip {qd}, %0, 0", p, int(st[1:]) // 8)
def _vld_unaligned(st, qd, p, last, tmp, *_):
  end, more = (f"addi %[e], %[p], {last}", "") if isinstance(last, int) else ("add %[e], %[p], %[last]", f', [last]"r"({last})')
  return "{ const void *_p = %s; void *_e; %s }" % (p, _asm(
    _unaligned(end, "%[p]", qd, tmp), '[p]"r"(_p), "m"(*(const char(*)[16])_p)' + more, '[e]"=&r"(_e)', memory=False))
def _vext(st, qd, x, signed, high, zero, *_):
  """8 bytes as int16"""
  extend = [f"ee.zero.q {zero}", f"ee.vcmp.lt.s8 {high}, {x}, {zero}"] if signed else [f"ee.zero.q {high}"]
  return _asm([*extend, f"ee.orq {qd}, {x}, {x}", f"ee.vzip.8 {qd}, {high}"], memory=False)
def _vnarrow(st, qd, x, high, *_): return _asm([f"ee.orq {qd}, {x}, {x}", f"ee.vunzip.8 {qd}, {high}"], memory=False)
def _words_at(low, high, index):
  """the low halves of the words at 8 indices"""
  return [*(f"ee.ldxq.32 {(low, high)[i >> 2]}, {index}, %0, {i & 3}, {i}" for i in range(8)), f"ee.vunzip.16 {low}, {high}"]
def _vlut(st, qd, table, index, low, high, a, b, c, *_):
  return _asm([f"ee.orq {low}, {index}, {index}", f"ee.zero.q {high}", f"ee.vzip.8 {low}, {high}", *_words_at(qd, a, low), *_words_at(b, c, high),
               f"ee.vunzip.8 {qd}, {b}"], f'"r"({table})')
def _vlut_wide(st, qd, table, index, at, high, *_):
  return _asm([f"ee.orq {at}, {index}, {index}", *_words_at(qd, high, at)], f'"r"({table})')
def _vlut_linear(st, qd, table, x, one, first, shift, at, two, part, *_):
  """between the two values that are next to (x >> shift) + first, which are in one word"""
  return _asm(["ssr %[shift]", f"ee.vmul.s16 {at}, {x}, {one}", f"ee.vadds.s16 {two}, {one}, {one}", f"ee.vadds.s16 {at}, {at}, {first}", "ssai 2",
               f"ee.vmul.s16 {part}, {at}, {one}", f"ee.andq {at}, {at}, {two}", f"ee.vcmp.eq.s16 {at}, {at}, {two}", *_words_at(qd, two, part),
               f"ee.xorq {two}, {two}, {qd}", f"ee.andq {two}, {two}, {at}", f"ee.xorq {qd}, {qd}, {two}"], f'"r"({table}), [shift]"r"({shift})')
def _vst(st, p, q, count):
  """count: how many lanes, 0 for a whole vector at an aligned address"""
  if count == 0: return _asm([f"ee.vst.128.ip {q}, %0, 0"], f'"r"({p})')
  low, high = [_asm([f"ee.vst.{half}.64.ip {q}, %0, {step}"], "", '"+r"(_o)') for half, step in (("l", 8), ("h", 0))]
  return "{ void *_o = %s; int _n = (%s) * %d; if (!(((unsigned)_o | (unsigned)_n) & 7)) { if (_n) %s if (_n > 8) %s } else { \
signed char _t[16] __attribute__((aligned(16))); %s __builtin_memcpy(_o, _t, _n); } }" % (p, count, int(st[1:]) // 8, low, high, _vst(st, "_t", q, 0))

def _qinit(st, words):  # not "r": that can be the stack pointer, and an interrupt would write over the stack while it is moved
  return _asm(["ee.ld.qacc_l.l.128.ip %0, 16", "ee.ld.qacc_h.l.128.ip %0, 16", "ee.ld.qacc_l.h.32.ip %0, 4", "ee.ld.qacc_h.h.32.ip %0, -36"],
              f'"a"({words}), "m"(*(const unsigned(*)[10])({words}))', memory=False)
def _qstore(st, words):
  return "{ void *_o = %s; %s }" % (words, _asm(["ee.st.qacc_l.l.128.ip %0, 16", "ee.st.qacc_h.l.128.ip %0, 16", "ee.st.qacc_l.h.32.ip %0, 4",
                                                 "ee.st.qacc_h.h.32.ip %0, 0"], "", '"+r"(_o)'))
def _vsmulas(st, w, a, n, group, qa, q0, q1, *_):
  """n steps with a vector of w times one value of a, that are loaded in groups of 16 or 8 bytes. group is 0 if they are at any address"""
  size, qw = int(st[1:]) // 8, (q0, q1)
  next_w = [f"ee.vld.128.ip {q}, %[w], 16" for q in qw]
  def macs(k, go_on): return [f"ee.vsmulas.{st}.qacc" + (f".ld.incp {qw[i & 1]}, %[w], " if go_on or i + 2 < k else " ") + f"{qw[i & 1]}, {qa}, {i}"
                              for i in range(k)]
  if group == 0:
    def block(k, step): return [*_unaligned(f"addi %[e], %[a], {k*size - 1}", "%[a]", qa, q0, step), *next_w[:k], *macs(k, False)]
    full, rest = divmod(n, LANES // size)
    lines, count = _repeat(block(LANES // size, 16 if full > 1 or rest else 0), full)
    return _asm_rows(w, a, [*lines, *(block(rest, 0) if rest else [])], count, end=True)
  load, (*most, last) = (f"ee.vld.128.ip {qa}, %[a], 16" if group * size == 16 else f"ee.vld.l.64.ip {qa}, %[a], 8"), macs(group, True)
  if group * size == 16: last, load_next = f"ee.vsmulas.{st}.qacc.ld.incp {qa}, %[a], {q1}, {qa}, {group - 1}", next_w[1]
  else: load_next = load
  lines, count = _repeat([*most, last, load_next], n // group - 1)
  return _asm_rows(w, a, [load, *next_w, *lines, *macs(group, False)], count)
def _qtap(st, w, a, n, step, a0, a1, w0, w1, *_):
  """n steps with a vector of w times a vector of a, that are step bytes apart there"""
  mode, by, more = ("ip", step, "") if abs(step) <= 496 and step % 16 == 0 else ("xp", "%[step]", f'[step]"r"({step})')
  pairs = ((a0, w0), (a1, w1))
  return _asm_rows(w, a, [x for qa, qw in pairs for x in (f"ee.vld.128.{mode} {qa}, %[a], {by}", f"ee.vld.128.ip {qw}, %[w], 16")] +
                   [x for i in range(n - 2) for qa, qw in (pairs[i & 1],) for x in
                    (f"ee.vmulas.{st}.qacc.ld.{mode} {qa}, %[a], {by}, {qa}, {qw}", f"ee.vld.128.ip {qw}, %[w], 16")] +
                   [f"ee.vmulas.{st}.qacc {', '.join(pairs[i & 1])}" for i in (n, n + 1)], more)
def _qsplit(st, pieces, mask, i, n, a, b, c, *_):
  """the bits from LOW_BITS on go to piece i, if there is one, and only the others stay"""
  lines = ["ee.st.qacc_l.l.128.ip %[v], 16", "ee.st.qacc_h.l.128.ip %[v], -16", "rur.qacc_l_4 %[l]", "rur.qacc_h_4 %[h]",
           f"ee.srcmb.s8.qacc {a}, %[shift], 0", f"ee.vst.128.ip {a}, %[o], 0", "and %[l], %[l], %[top]", "and %[h], %[h], %[top]",
           f"ee.vld.128.ip {c}, %[m], 0", f"ee.vld.128.ip {a}, %[v], 16", f"ee.vld.128.ip {b}, %[v], -16", f"ee.andq {a}, {a}, {c}",
           f"ee.andq {b}, {b}, {c}", f"ee.vst.128.ip {a}, %[v], 16", f"ee.vst.128.ip {b}, %[v], -16", "ee.ld.qacc_l.l.128.ip %[v], 16",
           "ee.ld.qacc_h.l.128.ip %[v], -16", "wur.qacc_l_4 %[l]", "wur.qacc_h_4 %[h]"]
  return "{ int _i = %s; unsigned _v[8] __attribute__((aligned(16))), *_p = _v; int _l, _h; if (_i < %d) %s }" % (i, n, _asm(
    lines, f'[o]"r"((signed char*)({pieces}) + _i*16), [m]"r"({mask}), [shift]"r"({LOW_BITS}), [top]"r"(0xfff00f)',
    '[v]"+r"(_p), [l]"=&r"(_l), [h]"=&r"(_h)'))
def _qread(st, qd, shift): return _asm([f"ee.srcmb.{st}.qacc {qd}, %0, 0"], f'"r"({shift})', memory=False)
def _qjoin(st, qd, pieces, weight, shift, n, a, b, *_):
  """(the sum of n pieces << LOW_BITS + what is in QACC) >> shift"""
  low = min(shift, LOW_BITS)
  add = [f"ee.vmulas.s8.qacc {a}, {b}"] * (1 << max(0, 6 - low))
  add_next = [f"ee.vmulas.s8.qacc.ld.ip {a}, %0, 16, {a}, {b}"] if len(add) == 1 else [*add, f"ee.vld.128.ip {a}, %0, 16"]
  return "{ const void *_h = %s; %s }" % (pieces, _asm(
    [f"ee.srcmb.s8.qacc {a}, %1, 0", f"ee.vld.128.ip {b}, %2, 0", f"ee.vld.128.ip {a}, %0, 16",
     *(["loopgtz %3, 1f", *add_next, "1:"] if n > 1 else []), *add, f"ee.srcmb.s8.qacc {qd}, %4, 0"],
    f'"r"({low}), "r"({weight}), "r"({n - 1}), "r"({shift - low})', '"+r"(_h)'))
def _amac_row(st, w, a, n, q0, q1, *_):
  lines, count = _repeat([f"ee.vmulas.{st}.accx.ld.ip {q0}, %[w], 16, {q0}, {q1}", f"ee.vld.128.ip {q1}, %[a], 16"], n - 1)
  return _asm_rows(w, a, [f"ee.vld.128.ip {q0}, %[w], 16", f"ee.vld.128.ip {q1}, %[a], 16", *lines, f"ee.vmulas.{st}.accx {q0}, {q1}"], count)
def _aread(st, p): return "{ int _v; %s *%s = _v; }" % (_asm(["rur.accx_0 %0"], "", '"=r"(_v)', memory=False), p)

# these only have registers
_REGISTER_OPS = {PIEOps.VZERO: "ee.zero.q", PIEOps.QZERO: "ee.zero.qacc", PIEOps.AZERO: "ee.zero.accx", PIEOps.QMAC: "ee.vmulas.%s.qacc",
                 PIEOps.AMAC: "ee.vmulas.%s.accx", PIEOps.VADDS: "ee.vadds.%s", PIEOps.VSUBS: "ee.vsubs.%s", PIEOps.VMIN: "ee.vmin.%s",
                 PIEOps.VMAX: "ee.vmax.%s", PIEOps.VCMP_LT: "ee.vcmp.lt.%s", PIEOps.VCMP_EQ: "ee.vcmp.eq.%s", PIEOps.ANDQ: "ee.andq",
                 PIEOps.ORQ: "ee.orq", PIEOps.XORQ: "ee.xorq"}
_OTHER_OPS = {op: f for op in PIEOps if (f:=globals().get(f"_{op.name.lower()}")) is not None}  # _vld for PIEOps.VLD

class VectorLinearContext(LinearContext):
  """a register that has to be stored for a while gets a buffer of its own"""
  def __init__(self, ren, uops):
    super().__init__(ren, uops)
    self.first_slot, self.slots, self.turns = _next_slot(uops), [], {r.arg for r in _back_and_forth(uops)}
    self.core = next((u for u in uops if u.op is Ops.SPECIAL), UOp.const(0))
  def assign_spill_slot(self, r):
    self.slots.append(slot:=UOp._buffer(LANES, I8, self.first_slot + len(self.slots), AddrSpace.LOCAL).index(UOp.const(0, I32)))
    return slot
  def insert_linearized(self, uops): return [*dedup(u for slot in self.slots for u in slot.toposort()), *uops]
def _next_slot(uops): return max((u.arg.slot for u in uops if u.op in {Ops.BUFFER, Ops.PARAM}), default=-1) + 1

def _virtual_register(ctx, x):
  if not _is_pie(x) or x.dtype == VOID: return None
  return (ret:=x.src[1].ins(_native(x), *x.src[2:], dtype=x.dtype, regs=(vreg(next(ctx.vregs), x.dtype, Q),))), [ret]
pm_pre_regalloc = PatternMatcher([
  (UPat(Ops.CALL, name="x"), _virtual_register),
  # an array of C is in memory, it is no register
  (UPat(Ops.BUFFER, name="x"), lambda x: ((ret:=x.replace(arg=replace(x.arg, addrspace=AddrSpace.LOCAL))), [ret])),
  (UPat(Ops.RANGE, name="x"), lambda ctx,x: ((ret:=x.replace(src=(x.src[0], ctx.core))), [ret]) if x.arg in ctx.turns else None),
])
def _render_instruction(ctx, x):
  if not _is_pie(x): return None
  if (op:=_native(x)) is PIEOps.SCRATCH: return vdef(x), []
  values = list[UOp]()
  def argument(u):
    if (reg:=vdef(u)) is not None and reg in Q: return f"q{reg.arg.slot}"
    if (c:=_const_value(u)) is not None: return c
    values.append(u)
    return f"@{len(values)-1}@"
  end = next(i for i, u in enumerate(x.src) if u.without_after is NOTHING)
  known = [u for u in (x, *x.src[1:end]) if u.dtype != VOID]
  args, scratch = [argument(u) for u in known], [argument(u) for u in x.src[end+1:] if vdef(u) is not vdef(x)]
  suffix = "s16" if known and known[0].dtype == I16 else "s8"
  code = _asm([f"{_REGISTER_OPS[op].replace('%s', suffix)} {', '.join(map(str, args))}"], memory=False) if op in _REGISTER_OPS else \
         _OTHER_OPS[op](suffix, *args, *scratch)
  stmt = UOp.native((re.sub(r"@(\d+)@", r"{\1}", code.replace("{", "{{").replace("}", "}}")),), dtype=VOID, fmt=True).call(*values)
  return stmt if (result:=vdef(x)) is None else result, [stmt]
pm_post_regalloc = PatternMatcher([(UPat(Ops.CALL, name="x"), _render_instruction)])

# ***** 3. values as vectors *****

# A vector has the values of an expression as they are after a saturation to its type. Whoever needs the exact values has to ask fits() before

class VectorContext:
  """Where vector code is made: for the steps of the axis lane, with values of type dtype. valid holds for a step that is stored, these are the first
  count ones if that is given. counters: they number new loops and buffers"""
  def __init__(self, lane, dtype, counters, valid=TRUE, count=None):
    self.lane, self.dtype, (self.axes, self.slots), self.valid, self.count = lane, dtype, counters, valid, count
    self.lanes, self.lane_bits = LANES // dtype.itemsize, 40 if dtype == I16 else LANE_BITS
    self.guards, self.deps = tuple[UOp, ...](), tuple[UOp, ...]()  # the conditions around this code, and what makes an instruction stay in them
    self.last_sum = tuple[UOp, ...]()  # there is one QACC: the next sum starts after these
    self.values, self.tables = dict[UOp, UOp](), dict[tuple|UOp, UOp]()  # the sums that are done
  def with_lane(self, lane):
    (ret:=copy(self)).lane, ret.values = lane, {}
    return ret
  def when(self, cond, acc, body):
    """body(context, acc) where cond holds, as a loop with one step or none. What is calculated in it is not there after it, only what is in memory"""
    if cond is TRUE: return body(self, acc)
    step, inner = UOp.range(cond.cast(I32), next(self.axes)), self.with_lane(self.lane)
    inner.guards, inner.deps = (*self.guards, cond), (*self.deps, step)
    return ret if (ret:=body(inner, acc)) is None or ret is acc else ret.end(step)
  def either(self, cond, acc, yes, no):
    if (acc:=self.when(cond, acc, yes)) is None: return None
    return self.when(_simplify(cond.logical_not()), acc, no)
  def ranges(self, axes): return {r: UOp.range(_size(r), next(self.axes)) for r in axes}
  def alloc(self, n, dtype=None): return UOp.alloc((n,), dtype or self.dtype, next(self.slots), AddrSpace.REG)
  def fits(self, u): return _fits(u, self.dtype)
  def ins(self, op, *operands, dtype=VOID, scratch=0, after=()):
    """An instruction. What is behind NOTHING is no operand: what has to be done before, and registers for its own use"""
    # a bool from memory is its value and not its address
    ops = [UOp.const(x, I32) if isinstance(x, int) else x.load() if x.op is Ops.INDEX and x.dtype == dtypes.bool else x for x in operands]
    ops.append(NOTHING.after(*after, *self.deps))
    ops += [NOTHING.ins(PIEOps.SCRATCH, UOp.const(i, I32), *ops, dtype=I8) for i in range(scratch)]
    return ops[0].ins(op, *ops[1:], dtype=dtype)
  def load(self, buf, index, dtype=None):
    if index.divides(self.lanes) is not None: return self.ins(PIEOps.VLD, _at(buf, index), dtype=dtype or self.dtype)
    return self.ins(PIEOps.VLD_UNALIGNED, _at(buf, index), LANES - 1, dtype=dtype or self.dtype, scratch=2)
  def table(self, key, size, fill):
    """words in memory that are written once"""
    if key not in self.tables: self.tables[key] = (buf:=self.alloc(size, U32)).after(fill(buf))
    return _at(self.tables[key])
  def const(self, val, dtype=None):
    if val == 0: return self.ins(PIEOps.VZERO, dtype=dtype or self.dtype)
    word = UOp.const((val & 0xffff) * 0x10001 if (dtype or self.dtype) == I16 else (val & 0xff) * 0x1010101, U32)
    return self.ins(PIEOps.VLD, self.table(word, 4, lambda buf: UOp.group(*[_at(buf, i).store(word) for i in range(4)])), dtype=dtype or self.dtype)
  def unknown(self, *conds, stored=False):
    """what the conditions around this code do not say already. stored: the values for steps that are not stored can be anything"""
    known = [c for g in (*self.guards, *[self.valid]*stored) for c in g.split_uop(Ops.AND)]
    return tuple(c for c in dedup(c for g in conds for c in g.split_uop(Ops.AND)) if c is not TRUE and c not in known and
                 (not known or _simplify(c, given=TRUE.uand(*known)) is not TRUE))
  def is_safe(self, load):
    """if a whole vector can be read, with the steps that are not stored"""
    return not (conds:=self.unknown(_gate(load))) or (conds == tuple(self.valid.split_uop(Ops.AND)) and load.src[0].op is Ops.PARAM and
           _index(load).substitute(_zeros(self.lane)).vmax + self.lanes <= (_const_value(load.src[0].src[0]) or 0))

def _minimum(u):
  """a and b, if u is min(a, b): that is ~max(~a, ~b)"""
  is_min = u.op is Ops.XOR and _const_value(u.src[1]) == -1 and (m:=_strip_casts(u.src[0])).op is Ops.MAX
  return [_simplify(_strip_casts(x) ^ -1) for x in m.src] if is_min else None
def _unclamped(u, dtype):
  """without clamps and casts that a saturation to dtype makes unnecessary"""
  def is_needless(c): return c is not None and (c <= dtype.min if u.op is Ops.MAX else c >= dtype.max)
  pair = u.src if (u:=_strip_casts(u)).op is Ops.MAX else _minimum(u) or ()
  inside = next((x for x, y in itertools.permutations(pair, 2) if is_needless(_const_value(y))), None)
  return u if inside is None else _unclamped(inside, dtype)

def _lookup(ctx, load, index, dtype):
  """a value of a table for every lane"""
  if (table:=load.src[0]).op is not Ops.PARAM or _axis_step(index, ctx.lane) is not None or not (entries:=_const_value(table.src[0])): return None
  if load.dtype.itemsize == 1 and entries == 256:
    if index.op in (Ops.CAST, Ops.BITCAST) and index.src[0].dtype.itemsize == 1: index = index.src[0]
    index_dtype = I16 if dtype == I16 else U8 if index.dtype == U8 else I8
    if not _fits(index, index_dtype) or (index.vmin < 0 and dtype == I16) or (at:=_vector(ctx, index, index_dtype)) is None: return None
    i, = ctx.ranges([UOp.range(256, 0)]).values()
    words = ctx.table(table, 256, lambda buf: _at(buf, i).store(_at(table, i).cast(I32).cast(U32)).end(i))
    return ctx.ins(PIEOps.VLUT_WIDE, words, at, dtype=dtype, scratch=3) if dtype == I16 else ctx.ins(PIEOps.VLUT, words, at, dtype=dtype, scratch=6)
  # table[(x + add) >> shift]
  if dtype != I16 or (index:=_strip_casts(index)).op not in (Ops.SHR, Ops.DIV) or not (by:=_const_value(index.src[1])): return None
  shift = by if index.op is Ops.SHR else by.bit_length() - 1 if by > 0 and by & by-1 == 0 else 0
  x, add = _strip_casts(index.src[0]).pop_const()
  if not 2 <= shift <= 15 or not isinstance(add, int) or add % (half:=1 << shift-1) or not ctx.fits(x): return None
  if not 32768 // half <= add // half < min(32768, 2*entries) - 32767 // half or (at:=_vector(ctx, x)) is None: return None
  return ctx.ins(PIEOps.VLUT_LINEAR, _at(table), at, ctx.const(1), ctx.const(add // half), shift-1, dtype=dtype, scratch=4)
def _vector_load(ctx, load, dtype):
  index, step, safe = _index(load), _axis_step(_index(load), ctx.lane), ctx.is_safe(load)
  first = _simplify(index, _zeros(ctx.lane))
  if load.dtype != dtype:
    if dtype != I16 or load.dtype not in (I8, U8) or not safe: return None
    if step != 1: return _lookup(ctx, load, index, dtype)
    half = ctx.ins(PIEOps.VLD_UNALIGNED, _at(load, first), LANES//2 - 1, dtype=load.dtype, scratch=2)
    return ctx.ins(PIEOps.VEXT, half, int(load.dtype == I8), dtype=dtype, scratch=3)
  if safe and step == 0: return ctx.ins(PIEOps.VLDBC, _at(load, index), dtype=dtype)
  if safe and step == 1: return ctx.load(load, first, dtype)
  if step == 1 and ctx.count is not None and ctx.unknown(_gate(load)) == tuple(ctx.valid.split_uop(Ops.AND)):
    return ctx.ins(PIEOps.VLD_UNALIGNED, _at(load, first), _simplify(ctx.count*dtype.itemsize - 1), dtype=dtype, scratch=2)
  return None if ctx.unknown(_gate(load), stored=True) else _lookup(ctx, load, index, dtype)
def _vector(ctx, u, dtype=None):
  """the values of u for all lanes in a register, None if there are no instructions for that"""
  u = _unclamped(u, dtype:=dtype or ctx.dtype)
  if _is_pie(u): return u if u.dtype == dtype else None
  if (c:=_const_value(u)) is not None: return ctx.const(max(dtype.min, min(c, dtype.max)), dtype)
  if u.op is Ops.INDEX: return _vector_load(ctx, u, dtype)
  if dtype != ctx.dtype: return None
  before = ctx.last_sum, {**ctx.values}
  if (ret:=pm_vector.rewrite(u, ctx)) is not None and _is_pie(ret) and ret.dtype == dtype: return ret
  ctx.last_sum, ctx.values = before  # what is not used does not have to be done before the next sum
  return None
def _store_vector(ctx, value, store, depth=0):
  """store(context, vector) for a value. A condition that is the same for all lanes can be a branch, with a store on each side"""
  value = _simplify(graph_rewrite(value, pm_canonical, name="canonical form"))
  if (v:=_vector(ctx, value)) is not None: return store(ctx, v)
  def is_branch(u):
    if u.op is not Ops.WHERE or ctx.lane in (cond:=u.src[0]).ranges or cond.ranges.keys() & summed: return False
    return (c:=_const_value(u.src[2])) not in (0, ctx.dtype.min) or (c == 0 and ctx.lane in u.src[1].ranges and len(summed) > 0)
  summed = _reduce_axes(uops:=value.toposort())
  if depth == 3 or (cond:=next((u.src[0] for u in reversed(uops) if is_branch(u)), None)) is None: return None
  sides = [value.substitute({u: u.src[i] for u in uops if u.op is Ops.WHERE and u.src[0] is cond}) for i in (1, 2)]
  ret = [ctx.when(c, NOTHING, lambda inner, _: _store_vector(inner, x, store, depth+1)) for x, c in zip(sides, (cond, _simplify(cond.logical_not())))]
  return None if None in ret else UOp.group(*ret)
def _reduce_axes(uops): return {r for u in uops if u.op is Ops.REDUCE for r in u.src[1:]}

# ***** 4. sums of products in QACC *****

def _qacc_words(buf, half):
  """where QINIT and QSTORE have the five words with the lanes of one half"""
  return [_at(buf, buf.src[1] + i) for i in (*(half*4 + i for i in range(4)), half + 8)]
def _pack(ctx, buf, value, add):
  """fills the words for QINIT: value(lane) + add for every lane, value is an int32"""
  half, parts = UOp.range(2, next(ctx.axes)), list[UOp]()  # of 20 bits
  for x in (value(half*(ctx.lanes//2) + i) for i in range(ctx.lanes//2)):
    parts.append((low:=(x & 0xfffff) + (add & 0xfffff)) & 0xfffff)
    if ctx.lane_bits == 40: parts.append((x >> 20) + (add >> 20) + (low >> 20) & 0xfffff)
  def word(i):
    return functools.reduce(operator.or_, [x.cast(U32) << at if (at:=20*j - 32*i) >= 0 else x.cast(U32) >> -at
                                           for j, x in enumerate(parts) if -20 < 20*j - 32*i < 32])
  return UOp.group(*[p.store(word(i)) for i, p in enumerate(_qacc_words(buf, half))]).end(half)
def _unpack(ctx, buf, words):
  """stores the lanes that QSTORE wrote as int32"""
  half, bits = UOp.range(2, next(ctx.axes)), ctx.lane_bits
  parts = [p.cast(U32) for p in _qacc_words(words, half)]
  def value(at, low):
    x = parts[at] >> low if low + min(bits, 32) <= 32 else parts[at] >> low | parts[at + 1] << 32 - low
    return x.cast(I32) if bits == 40 else (x << 32 - bits).cast(I32) >> 32 - bits
  return UOp.group(*[_at(buf, half*(ctx.lanes//2) + i).store(value(*divmod(i*bits, 32))) for i in range(ctx.lanes//2)]).end(half)
def _start_sum(ctx, add, load, axes):
  """QACC with add in every lane, and what is loaded for it. axes: the loops around the sum"""
  after = (*axes, *ctx.last_sum)
  if load is None and add == 0: return ctx.ins(PIEOps.QZERO, after=after)
  if load is None:
    words = ctx.table((add, ctx.dtype), 12, lambda buf: _pack(ctx, _at(buf), lambda _: UOp.const(0, I32), add))
    return ctx.ins(PIEOps.QINIT, words, after=after)
  # once for all steps of the loops that it depends on, if these are few
  index, by = _index(load).substitute(_zeros(ctx.lane)), _axis_step(_index(load), ctx.lane)
  loops, guards = sorted(index.ranges, key=lambda r: r.arg), TRUE.uand(*ctx.guards)
  if not all(map(_is_const_range, loops)) or _size(*loops) > 64 or not guards.ranges.keys() <= set(loops): loops = []
  at, buf = ctx.ranges(loops), ctx.alloc(_size(*loops)*12, U32)
  inside = [UOp.range(_simplify(guards, at).cast(I32), next(ctx.axes))] if loops and ctx.guards else []
  row = _at(buf.after(*(inside if loops else ctx.deps)), _simplify(_flat_index(loops, at)*12))
  written = _pack(ctx, row, lambda i: _at(load, _simplify(index, at) + i*by), add).end(*at.values(), *inside)
  return ctx.ins(PIEOps.QINIT, _at(buf.after(written), _flat_index(loops)*12), after=after)

def _gated_load(x):
  """the condition and the load, if x is 0 where that does not hold. Only the condition if there is no load"""
  conds = []
  while x.op is Ops.WHERE and 0 in (sides:=[_const_value(s) for s in x.src[1:]]):
    conds.append(x.src[0] if sides[1] == 0 else x.src[0].logical_not())
    x = _strip_casts(x.src[1 if sides[1] == 0 else 2])
  if x.op is Ops.INDEX: return _simplify(TRUE.uand(*conds, _gate(x))), x
  return FALSE if _const_value(x) == 0 else _simplify(TRUE.uand(*conds)), None

# a run of steps: how many, a pointer to the first value or vector of a, how far it is to the next one, a pointer to the first weights, the conditions
def _runs(ctx, a, w, axes, cuts, loops):
  """The steps of a sum in the order of the axes, a list of runs from every cut to the next one. None if not all values are in memory"""
  (*outer, inner), own, parts = axes, ctx.lane in a.ranges, [list[tuple]() for _ in range(len(cuts) + 1)]
  def add(at, first, n, pos):
    r = inner.replace(src=(inner.src[0].const_like(n),)) if n > 1 else inner.const_like(0)
    here = loops | at | {inner: r + first if first else r}
    cond, load = _gated_load(_strip_casts(_simplify(a, here)))
    if cond is FALSE: return True
    cut = next((c - pos for c in cuts if pos < c < pos + n), 0)
    if load is not None and load.dtype == ctx.dtype and not cut:
      conds, pa, pw = ctx.unknown(cond, stored=own), _at(load, _index(load)), None if w is None else _at(w, _simplify(_index(w), here))
      if own and (_axis_step(pa.src[1], ctx.lane) != 1 or any(ctx.lane in c.ranges for c in conds)): return False
      by = _axis_step(pa.src[1], r) if n > 1 else 0
      if by is not None and not any(r in c.ranges for c in conds) and (n == 1 or pw is None or _axis_step(pw.src[1], r) == ctx.lanes):
        pa, pw = [None if p is None else _at(p, _simplify(p.src[1], _zeros(ctx.lane, *[r][:n-1]))) for p in (pa, pw)]
        parts[bisect_right(cuts, pos)].append((n, pa, by, pw, conds))
        return True
    return n > 1 and add(at, first, half:=cut or n // 2, pos) and add(at, first + half, n - half, pos + half)
  return parts if all(add(at, 0, _size(inner), i*_size(inner)) for i, at in enumerate(_grid(outer))) else None
def _joined(ctx, runs):
  """a run that goes on where the one before it ends belongs to it"""
  ret = list[tuple]()
  for n, a, by, w, conds in runs:
    if ret:
      n0, a0, by0, w0, conds0 = ret[-1]
      gap, by0 = (d:=_distance(a0, a)), d if n0 == 1 else by0
      if conds == conds0 and gap is not None and gap == n0*by0 and (n == 1 or by == by0) and (w is None or _distance(w0, w) == n0*ctx.lanes):
        ret[-1] = (n0 + n, a0, by0, w0, conds)
        continue
    ret.append((n, a, by, w, conds))
  return ret
def _one_instruction(ctx, own, n, a, by, w):
  """for all steps of a run, None if there is none"""
  if n == 1 or w is None: return None
  if own: return (PIEOps.QTAP, by * a.dtype.itemsize) if by % ctx.lanes == 0 and a.src[1].divides(ctx.lanes) is not None else None
  group = next((g for g in (ctx.lanes, ctx.lanes//2) if n % g == 0 and a.src[1].divides(g) is not None), 0)
  return (PIEOps.VSMULAS, group) if by == 1 and (group or n > 2) else None
def _add_runs(ctx, acc, runs, own):
  runs = _joined(ctx, runs)
  def step(acc, a, w):
    x = ctx.load(a, a.src[1]) if own else ctx.ins(PIEOps.VLDBC, a, dtype=ctx.dtype)
    return ctx.ins(PIEOps.QMAC, acc, ctx.const(1) if w is None else ctx.load(w, w.src[1]), x)
  while runs:
    (n, a, by, w, conds), count = runs[0], 1
    if conds:  # a branch for the condition that the most of the next runs have
      cond, count = max(((c, next((i for i, r in enumerate(runs) if c not in r[-1]), len(runs))) for c in conds), key=lambda x: x[1])
      branch = [(*r[:-1], tuple(c for c in r[-1] if c is not cond)) for r in runs[:count]]
      acc = ctx.when(cond, acc, functools.partial(_add_runs, runs=branch, own=own))
    elif (how:=_one_instruction(ctx, own, n, a, by, w)) is not None: acc = ctx.ins(how[0], acc, w, a, n, how[1], scratch=4 if own else 3)
    else:
      for i in (loop:=[UOp.range(n, next(ctx.axes))]) if n > 25 else range(n):
        acc = step(acc, _at(a, a.src[1] + i*by), None if w is None else _at(w, w.src[1] + i*ctx.lanes))
      if n > 25: acc = acc.end(*loop)
    runs = runs[count:]
  return acc
def _add_steps(ctx, acc, a, w, axes, cuts, pieces, first):
  """acc with the sum of a*w. The outer axes are loops if there are too many instructions. After every cut the high bits go to the next piece"""
  own, total, best = ctx.lane in a.ranges, _size(*axes), None
  for i in range(len(axes)):
    if i and cuts and ((rest:=_size(*axes[i:])) % cuts[0] or [*cuts] != [*range(cuts[0], total, cuts[0])]): break
    if _size(*axes[i:-1]) > 64: continue
    loops = ctx.ranges(axes[:i])
    if (parts:=_runs(ctx, a, w, axes[i:], [c for c in cuts if i == 0 or c < rest], loops)) is None: break
    inside = [[(*r[:-1], ()) for r in runs] for runs in parts]
    best = loops, parts, inside
    if sum(1 if _one_instruction(ctx, own, *r[:-1]) else r[0] for runs in inside for r in _joined(ctx, runs)) <= 25: break
  if best is None: return None
  loops, parts, inside = best
  def add(ctx, acc, parts):
    for i, runs in enumerate(parts):
      acc = _add_runs(ctx, acc, runs, own)
      if cuts and (loops or i < len(parts)-1): acc = _split_off(ctx, acc, pieces, _simplify(_flat_index([*loops.values()])*len(parts) + i + first))
    return acc
  conds = dedup(c for runs in parts for r in runs for c in r[-1])
  # where all steps are inside of a padded image, their rows are not cut into pieces
  all_inside = _simplify(TRUE.uand(*conds)) if 1 < len(conds) <= 25 else FALSE
  if all_inside is FALSE: return add(ctx, acc, parts).end(*loops.values())
  return ctx.either(all_inside, acc, lambda inner, acc: add(inner, acc, inside), lambda inner, acc: add(inner, acc, parts)).end(*loops.values())

def _stored(ctx, a, axes):
  """a, calculated for all steps of the axes, and for all lanes if it depends on them, and stored in this order. None if that is too much"""
  *outer, inner = [*axes, ctx.lane] if (own:=ctx.lane in a.ranges) else axes
  if not ctx.fits(a) or _size(*axes) > (128 if own else 1024): return None
  buf, at, written = ctx.alloc(_size(*outer, inner)).after(*ctx.last_sum, *ctx.deps), ctx.ranges(outer), None
  def to(step): return _at(buf, _flat_index(outer, at)*_size(inner) + step)
  if _size(inner) % ctx.lanes == 0:
    block, lane = UOp.range(_size(inner) // ctx.lanes, next(ctx.axes)), UOp.range(ctx.lanes, next(ctx.axes))
    written = _store_vector(ctx.with_lane(lane), _simplify(a, at | {inner: block*ctx.lanes + lane}),
                            lambda inside, v: inside.ins(PIEOps.VST, to(block*ctx.lanes), v, 0))
    if written is not None: written = written.end(block, *at.values())
  if written is None:
    step = UOp.range(_size(inner), next(ctx.axes))
    written = to(step).store(a.substitute(at | {inner: step}).cast(ctx.dtype)).end(step, *at.values())
  ctx.last_sum = (*ctx.last_sum, written)
  return _at(buf.after(written), _flat_index([*outer, inner]))
def _sum_terms(acc):
  """the sums, the other terms, the constant, and what fits_lanes said"""
  def split(u): return [_strip_casts(t) for t in u.split_uop(Ops.ADD)]
  cuts, terms = _cuts(acc), list[UOp]()
  for t in split(_simplify(acc if cuts is None else acc.src[1])):
    if (more:=_cuts(t)) is not None: cuts = more if cuts is None else cuts
    terms += [t] if more is None else split(t.src[1])
  sums, rest = partition(terms, lambda t: t.op is Ops.REDUCE)
  consts, rest = partition([t.src[0] if t.op is Ops.CAST and t.dtype == I64 else t for t in rest], lambda t: _const_value(t) is not None)
  return sums, rest, sum(map(_const_value, consts)), cuts
def _sum_of_products(ctx, acc, terms, add):
  """acc is a*b + c*d + .. + add: each product is one step. None if it can be too large for its type or for a lane"""
  if not _fits(acc, acc.dtype): return None
  largest, factors = abs(add), []
  for t in terms:
    a, b = t.src if t.op is Ops.MUL else (t, UOp.const(1, I32))
    if t.op is Ops.SHL and (c:=_const_value(t.src[1])) in range(31): a, b = t.src[0], UOp.const(1 << c, I32)
    if _const_value(a) is not None: a, b = b, a
    largest += _largest(a) * _largest(b)
    n, c = 1, _const_value(b)
    while c is not None and not ctx.dtype.min <= c <= ctx.dtype.max and c % 2 == 0: n, c = n*2, c // 2  # a factor that is too large, in up to 4 steps
    if n > 4 or a is acc or not ctx.fits(a) or not ctx.fits(b:=b if c is None else UOp.const(c, I32)): return None
    factors += [(a, b)] * n
  if largest >= 1 << ctx.lane_bits-1 or None in (vectors:=[_vector(ctx, x) for ab in factors for x in ab]): return None
  acc = _start_sum(ctx, add, None, vectors)
  for ab in zip(vectors[::2], vectors[1::2]): acc = ctx.ins(PIEOps.QMAC, acc, *ab)
  return acc
def _pieces(ctx, n, shift):
  """Memory for the high bits of the sums at n places, the masks and factors for that, and n. None if these are too many: QJOIN adds them up in the
  lanes, together with the low bits"""
  if not 0 < n <= 62 or (n << 7 + max(0, LOW_BITS - shift)) + (LANE_MAX >> min(shift, LOW_BITS)) > LANE_MAX: return None
  words = [0xfff00fff, 0xf00fff00, 0x0fff00ff, 0xff00fff0] + [(1 << min(LOW_BITS - min(shift, LOW_BITS), 6)) * 0x1010101] * 4
  return _at(ctx.alloc(n*LANES, I8)), ctx.table((shift, "pieces"), 8, lambda buf: UOp.group(*[_at(buf, i).store(UOp.const(x, U32))
                                                                                            for i, x in enumerate(words)])), n
def _split_off(ctx, acc, pieces, i): return ctx.ins(PIEOps.QSPLIT, acc, *pieces[:2], i, pieces[2], scratch=3)
def _sum_parts(ctx, body, axes):
  """a and w, where w has consecutive values for the lanes, in the order of its steps. Without products w is None"""
  if body.op is Ops.MUL:
    pairs = [(a, w) for a, w in itertools.permutations(map(_strip_casts, body.src)) if w.op is Ops.INDEX and w.dtype == ctx.dtype and ctx.is_safe(w)
             and _axis_step(_index(w), ctx.lane) == 1 and _index(w).substitute(_zeros(ctx.lane)).divides(ctx.lanes) is not None]
    if not pairs or not all(map(ctx.fits, pairs[0])): return None
    def span(w): return (i:=_index(w).substitute(_zeros(*[r for r in w.ranges if r not in axes]))).vmax - i.vmin
    a, w = min(pairs, key=lambda pair: span(pair[1]))  # the weights have no gaps
    return a, _at(w, _index(w).substitute(_zeros(ctx.lane))), sorted(axes, key=lambda r: -abs(_axis_step(_index(w), r) or 0))
  return (body, None, axes) if ctx.fits(body) and (ctx.lane in body.ranges or _gated_load(body)[1] is not None) else None

def _emit_sum(ctx, u, exact=None):
  """(a sum + addend) >> shift, saturated. Or the sums as they are, as int32 in the buffer exact. The chip saturates QACC at every step"""
  if exact is None and u in ctx.values: return ctx.values[u]
  acc, shift = (u.src[0], _const_value(u.src[1])) if u.op is Ops.SHR and exact is None else (u, 0)
  if ctx.dtype not in SIGNED or shift not in range(ctx.lane_bits): return None
  def finish(acc, pieces=None):
    if exact is not None:
      ret = _unpack(ctx, exact, _at((buf:=ctx.alloc(12, U32)).after(ctx.ins(PIEOps.QSTORE, _at(buf), after=[acc]))))
    elif pieces is None: ret = ctx.values[u] = ctx.ins(PIEOps.QREAD, acc, shift, dtype=ctx.dtype)
    else:
      high, table, n = pieces
      ret = ctx.values[u] = ctx.ins(PIEOps.QJOIN, acc, high, _at(table, 4), shift, n, dtype=ctx.dtype, scratch=3)
    ctx.last_sum = (ret,)
    return ret
  sums, rest, add, cuts = _sum_terms(acc)
  lane_max = (1 << ctx.lane_bits-1) - 1
  most = lane_max if exact is not None else min(lane_max, int(acc.dtype.max))  # the sum has a type too, and wraps around there
  if not sums: return None if exact is not None or (acc:=_sum_of_products(ctx, acc, rest, add)) is None else finish(acc)
  if len(sums) != 1 or not _is_reduce(sums[0]) or len(rest) > 1: return None
  if (load:=rest[0] if rest else None) is not None and (load.op is not Ops.INDEX or load.dtype != I32 or not ctx.is_safe(load) or
                                                        _axis_step(_index(load), ctx.lane) not in (0, 1)): return None
  addend = abs(add) + (0 if load is None else _largest(load))
  if addend > most and cuts is None: return None  # else who says that the sum fits knows the addend too
  if (parts:=_sum_parts(ctx, body:=_strip_casts(sums[0].src[0]), [*sums[0].src[1:]])) is None: return None
  (a, w, axes), one = parts, max(1, _largest(body) if body.op is not Ops.MUL else prod(_largest(_strip_casts(x)) for x in body.src))
  # a lane that has reached its limit stays there. If the rest cannot bring it back into the range of the result, that is the same
  if cuts is None and _size(*axes)*one + addend <= (most if exact is not None or most < lane_max else
                                                    max(most, 2*lane_max - (int(ctx.dtype.max) << shift))): cuts = ()
  if cuts != () and (exact is not None or ctx.dtype != I8 or not 4 <= shift <= 18): return None
  for calculated in (False, True):  # a is in memory, or it is stored there first
    # if the lanes of a differ, it can have a condition with a load on each side: then a branch around the whole sum is faster
    if calculated and (w is not None and ctx.lane in a.ranges or (a:=_stored(ctx, a, axes)) is None): return None
    marks, pieces, first = cuts, None, 0
    if marks is None or _size(*axes[:-1]) > 64 or len(marks) > 62:  # so many steps fit with any values
      first = int(addend > lane_max >> 1)  # the addend gets a piece of its own
      most_steps, n = (lane_max - max(0 if first else addend, 1 << LOW_BITS)) // one, _size(axes[-1])
      if (by:=max((d for d in range(LANES, most_steps + 1, LANES) if n % d == 0), default=most_steps & -LANES)) == 0: return None
      if n % by == 0 and n > by:
        block, step = UOp.range(n // by, next(ctx.axes)), UOp.range(by, next(ctx.axes))
        a, w = [None if x is None else x.substitute({axes[-1]: block*by + step}) for x in (a, w)]
        axes = [*axes[:-1], block, step]
      marks = range(by, _size(*axes), by)
    if (len(marks) or first) and (pieces:=_pieces(ctx, len(marks) + first, shift)) is None: return None
    acc = _start_sum(ctx, add, load, [r for r in u.ranges if r is not ctx.lane])
    if first: acc = _split_off(ctx, acc, pieces, 0)
    if (acc:=_add_steps(ctx, acc, a, w, axes, marks, pieces, first)) is not None: return finish(acc, pieces)

def _emit_max(ctx, u):
  """the maximum of a window: in registers where all of it is inside of the image, else in memory, step by step. A step can have any condition"""
  x, axes, lane = u.src[0], u.src[1:], ctx.lane
  if ctx.dtype not in SIGNED or not _is_reduce(u, Ops.MAX) or lane not in u.ranges: return None
  conds = dedup(w.src[0] for w in x.toposort() if w.op is Ops.WHERE and lane not in w.src[0].ranges)
  all_inside = _simplify(TRUE.uand(*[c.substitute(at) for c in conds for at in _grid(axes)])) if _size(*axes) <= 25 else FALSE
  def in_registers(ctx):
    vectors = [_vector(ctx, _simplify(x.substitute({c: TRUE for c in conds}), at)) for at in _grid(axes)]
    return None if None in vectors else functools.reduce(lambda a, b: ctx.ins(PIEOps.VMAX, a, b, dtype=ctx.dtype), vectors)
  if all_inside is TRUE and (v:=in_registers(ctx)) is not None: return v
  best = ctx.alloc(ctx.lanes).after(*[r for r in u.ranges if r is not lane])  # it starts again in every step of the loops around it
  def put(ctx, acc, v): return None if v is None else ctx.ins(PIEOps.VST, _at(best), v, 0, after=[acc])
  def step(ctx, acc, x):
    if x.op is Ops.INDEX and (gate:=ctx.unknown(_gate(x), stored=True)): x = TRUE.uand(*gate).where(x, UOp.const(0, x.dtype))
    if x.op is Ops.WHERE and lane not in (cond:=x.src[0]).ranges:
      return ctx.either(cond, acc, *[lambda inner, acc, y=_simplify(y, given=c): step(inner, acc, y)
                                     for y, c in zip(x.src[1:], (cond, cond.logical_not()))])
    if _const_value(x) == ctx.dtype.min: return acc
    if (v:=_vector(ctx, x)) is None: return None
    return put(ctx, acc, ctx.ins(PIEOps.VMAX, ctx.ins(PIEOps.VLD, _at(best.after(acc)), dtype=ctx.dtype), v, dtype=ctx.dtype))
  def steps(ctx, acc):
    acc = step(ctx, put(ctx, acc, ctx.const(int(ctx.dtype.min))), _simplify(x, at:=ctx.ranges(axes)))
    return None if acc is None else acc.end(*at.values())
  acc = None if all_inside in (TRUE, FALSE) else ctx.either(all_inside, NOTHING, lambda inner, acc: put(inner, acc, in_registers(inner)), steps)
  if acc is None and (acc:=steps(ctx, NOTHING)) is None: return None
  ctx.last_sum = (*ctx.last_sum, acc)
  return ctx.ins(PIEOps.VLD, _at(best.after(acc)), dtype=ctx.dtype)

# ***** 5. which instruction calculates a vector *****

def _has_lanes(ctx, *xs): return any(ctx.lane in x.ranges or _is_pie(x) for x in xs)
def _binary(ctx, u, op, a, b):
  """the maximum and the minimum are the same if their operands are saturated first. The others are not, and a sum must not wrap around"""
  if not _has_lanes(ctx, a, b) or (op in (PIEOps.VMIN, PIEOps.VMAX, PIEOps.VADDS, PIEOps.VSUBS) and ctx.dtype not in SIGNED): return None
  if op not in (PIEOps.VMIN, PIEOps.VMAX) and not (ctx.fits(a) and ctx.fits(b)): return None
  if (op in (PIEOps.VADDS, PIEOps.VSUBS) and not _fits(u, u.dtype)) or (x:=_vector(ctx, a)) is None or (y:=_vector(ctx, b)) is None: return None
  return ctx.ins(op, x, y, dtype=ctx.dtype)
def _select(ctx, cond, a, b):
  dtype = I8 if ctx.dtype == U8 else ctx.dtype
  if not _has_lanes(ctx, *cond.src, a, b) or not all(_fits(x, dtype) for x in cond.src): return None
  if None in (vectors:=[*[_vector(ctx, x, dtype) for x in cond.src], _vector(ctx, a), _vector(ctx, b)]): return None
  mask, (a, b) = ctx.ins(PIEOps.VCMP_EQ if cond.op is Ops.CMPEQ else PIEOps.VCMP_LT, *vectors[:2], dtype=dtype), vectors[2:]
  return ctx.ins(PIEOps.XORQ, b, ctx.ins(PIEOps.ANDQ, ctx.ins(PIEOps.XORQ, a, b, dtype=ctx.dtype), mask, dtype=ctx.dtype), dtype=ctx.dtype)
_BINARY = {Ops.ADD: PIEOps.VADDS, Ops.MAX: PIEOps.VMAX, Ops.AND: PIEOps.ANDQ, Ops.OR: PIEOps.ORQ, Ops.XOR: PIEOps.XORQ}
pm_vector = PatternMatcher([
  (UPat((Ops.CMPLT, Ops.CMPEQ), name="cond").where(A, B), _select),
  (UPat(Ops.REDUCE, INTS, name="u"), _emit_max),
  (UPat(Ops.ADD, INTS, [A, B * C], name="u"), lambda ctx,u,a,b,c: _binary(ctx, u, PIEOps.VSUBS, a, b) if _const_value(c) == -1 else None),
  (UPat(Ops.XOR, INTS, name="u"), lambda ctx,u: _binary(ctx, u, PIEOps.VMIN, *ab) if (ab:=_minimum(u)) is not None else None),
  (UPat(tuple(_BINARY), INTS, (A, B), name="u"), lambda ctx,u,a,b: _binary(ctx, u, _BINARY[u.op], a, b)),
  (UPat((Ops.SHR, Ops.ADD, Ops.MUL, Ops.SHL), INTS, name="u"), lambda ctx,u:
   _emit_sum(ctx, u) if ctx.lane in u.ranges or any(map(_is_pie, u.toposort())) else None),
])

# ***** 6. stores: with vectors, with sums from vector code, or an exact int32 sum of products in ACCX *****

def lane_count(x:UOp) -> int:
  """with an int16 value anywhere, also as the output, all are int16"""
  return 8 if any(u.op is Ops.INDEX and u.dtype == I16 for u in x.toposort()) else LANES
def _rows_of_products(r, outer):
  """For an exact sum of products: if the first factor has to be stored, the factors, their condition, and the loops over rows that are consecutive in
  both. A factor is stored in the order of the other one if there are no such rows, and if a loop reads it again"""
  if not _is_reduce(r) or r.dtype != I32 or (mul:=_strip_casts(r.src[0])).op is not Ops.MUL: return None
  axes, factors = r.src[1:], [_strip_casts(x) for x in mul.src]
  def are_rows(axes, *xs):
    return xs[0].dtype in SIGNED and _size(*axes) % (LANES // xs[0].dtype.itemsize) == 0 and all(
      x.dtype == xs[0].dtype and _axis_step(_index(x), r) == _size(*axes[i+1:]) for i, r in enumerate(axes) for x in xs)
  (c0, a), (c1, b) = loads = [*map(_gated_load, factors)]
  if a is not None and b is not None:
    cond = _simplify(c0 & c1)
    if (row:=next((r for r in axes if r not in cond.ranges and are_rows([r], a, b)), None)) is not None: return False, a, b, cond, [row]
  for (cond, w), a in zip(loads[::-1], factors):
    if w is None or cond is not TRUE or not _fits(a, w.dtype) or all(r in axes or r in a.ranges for r in outer): continue
    if are_rows(rows:=sorted(axes, key=lambda r: -(_axis_step(_index(w), r) or 0)), w): return True, a, w, TRUE, rows
  return None
def _exact_sum(counters, end, o, x):
  outer = end.src[1:] if end.op is Ops.END else ()
  if len(sums:=[*filter(_is_reduce, x.toposort())]) != 1 or (found:=_rows_of_products(r:=sums[0], outer)) is None: return None
  is_calculated, a, w, cond, rows = found
  ctx = VectorContext(end, w.dtype, counters)
  if is_calculated and (a:=_stored(ctx, a, rows)) is None: return None
  n, at, total = _size(*rows) // ctx.lanes, ctx.ranges([r for r in r.src[1:] if r not in rows]), ctx.alloc(1, I32)
  def add_row(ctx, acc):
    pa, pw = [_at(f, _simplify(_index(f), at | _zeros(*rows))) for f in (a, w)]
    if n > 1 and all(p.src[1].divides(ctx.lanes) is not None for p in (pa, pw)): return ctx.ins(PIEOps.AMAC_ROW, acc, pa, pw, n, scratch=2)
    i = UOp.range(n, next(ctx.axes))
    return ctx.ins(PIEOps.AMAC, acc, *[ctx.load(p, p.src[1] + i*ctx.lanes) for p in (pa, pw)]).end(i)
  acc = ctx.when(cond.substitute(at), ctx.ins(PIEOps.AZERO, after=outer), add_row).end(*at.values())
  return o.store(x.substitute({r: _at(total.after(ctx.ins(PIEOps.AREAD, _at(total), after=[acc])))})).end(*outer)
def _vector_store(counters, o, x, lane, dtype, rest):
  index, valid, lanes = _simplify(_index(o)), _gate(o), LANES // dtype.itemsize
  first_ones = valid.op is Ops.CMPLT and _axis_step(valid.src[0], lane) == 1 and lane not in valid.src[1].ranges
  if o.dtype not in SMALL or _axis_step(index, lane) != 1 or not (valid is TRUE or first_ones): return None
  count = UOp.const(lanes, I32) if valid is TRUE else _simplify((valid.src[1] - valid.src[0].substitute(_zeros(lane))).minimum(lanes))
  first = _simplify(index, _zeros(lane))
  def store(ctx, v):
    if is_half:=o.dtype.itemsize < dtype.itemsize: v = ctx.ins(PIEOps.VNARROW, v, dtype=I8, scratch=2)
    return ctx.ins(PIEOps.VST, _at(o, first), v, 0 if valid is TRUE and not is_half and first.divides(lanes) is not None else count)
  ctx = VectorContext(lane, dtype, counters, valid, count)
  ret = ctx.when(_simplify(0 < count), NOTHING, lambda inner, _: _store_vector(inner, x, store))
  return None if ret is None else ret.end(*rest)
def _store_with_sums(counters, o, x, lane, dtype, rest):
  """scalar code, that takes the sums for all lanes from memory"""
  ctx, uops, sums = VectorContext(lane, dtype, counters, _gate(o)), x.toposort(), dict[UOp, UOp]()
  each, inner = UOp.range(ctx.lanes, next(ctx.axes)), _reduce_axes(uops)
  for exact in (False, True):
    for u in uops if exact else reversed(uops):
      if lane not in u.ranges or u.ranges.keys() & inner or any(u in s.toposort() for s in sums): continue
      if exact and _is_reduce(u) and u.dtype == I32 and (done:=_emit_sum(ctx, u, buf:=ctx.alloc(ctx.lanes, I32))) is not None:
        sums[u] = _at(buf.after(done), each)
      if not exact and u.dtype in INTS and ctx.fits(u) and any(map(_is_reduce, u.toposort())) and \
         (v:=_emit_sum(ctx, _unclamped(u, dtype))) is not None:
        sums[u] = _at((buf:=ctx.alloc(ctx.lanes)).after(ctx.ins(PIEOps.VST, _at(buf), v, 0)), each).cast(u.dtype)
  return o.substitute({lane: each}).store(x.substitute(sums | {lane: each})).end(each, *rest) if sums else None
def _lower_store(ctx, end, o, x):
  dtype = I16 if (n:=lane_count(end)) == 8 else U8 if o.dtype == U8 else I8
  lanes = [r for r in end.src[1:] if _is_const_range(r) and r.arg[0] is AxisType.UPCAST]
  if not lanes: return _exact_sum(ctx, end, o, x)
  if len(lanes) != 1 or _size(lane:=lanes[0]) != n: return None  # a loop of BEAM: all of its steps would store in the same memory
  rest = [r for r in end.src[1:] if r is not lane]
  if (ret:=_vector_store(ctx, o, x, lane, dtype, rest)) is not None or dtype == U8: return ret
  return _store_with_sums(ctx, o, _simplify(graph_rewrite(x, pm_canonical, name="canonical form")), lane, dtype, rest)
_OUT = UPat(Ops.INDEX, SMALL + (I32, F32), name="o")
pm_store = PatternMatcher([
  (_OUT.store(UPat.var("x")).end(allow_any_len=True, name="end"), _lower_store),
  (_OUT.store(UPat.var("x"), name="store"), lambda ctx,store,o,x: _exact_sum(ctx, store, o, x) if not o.ranges else None)])
def _estimates(uops):
  """what is in the instructions can not be counted afterwards"""
  loads = [u for u in uops if u.op is Ops.INDEX]
  index = UOp.sink(*[u.src[1] for u in loads]).toposort()
  return Estimates(sum(_size(*(u.src[0] if u.op is Ops.REDUCE else u).ranges) for u in uops if u.op in GroupOp.ALU | {Ops.REDUCE} and u not in index),
                   sum(_size(*u.ranges) * u.dtype.itemsize for u in loads), sum(map(_bytes, dedup(u.src[0] for u in loads))))
def _bytes(buf): return buf.max_numel() * buf.dtype.itemsize
def _lower_sink(sink):
  # there is one QACC and one ACCX: with more than one store their sums could be mixed
  uops = sink.toposort()
  if sink.arg.estimates is not None or sum(u.op is Ops.STORE for u in uops) != 1: return None
  counters = itertools.count(max((u.arg[1] for u in uops if u.op is Ops.RANGE), default=-1) + 1), itertools.count(_next_slot(uops))
  ret = graph_rewrite(graph_rewrite(sink, pm_store, counters, bottom_up=True, name="vector code"), pm_forget_fits, name="forget what fits")
  return None if ret is sink else ret.replace(arg=replace(sink.arg, estimates=_estimates(uops)))

# ***** 7. the order of the loops *****

pm_narrow_gate = PatternMatcher([
  # conv(x.int(), padding=1) pads after the cast. The cast goes outside the condition if the pad value fits: then the factor of the sum is narrow
  (UPat.var("cond").where(UPat.var("x", SIGNED).cast(I32), UPat.cvar("pad", I32)), lambda cond,x,pad:
   cond.where(x, x.const_like(pad.val)).cast(I32) if x.dtype.min <= pad.val <= x.dtype.max else None),
  # a condition around a product belongs to the factor with its axes. The other one is the weights
  (UPat.var("cond").where(UPat(Ops.MUL, dtypes.sints, (A, B)), UPat.cvar("c")), lambda cond,a,b,c: next(
    (cond.where(x, x.const_like(0)) * y for x, y in ((a, b), (b, a)) if c.val == 0 and cond.ranges.keys() <= x.ranges.keys()), None)),
])
def _output_index(k):
  end = k.ast.src[0]
  return _index(end.src[0].src[0]) if len(k.ast.src) == 1 and end.op is Ops.END and end.src[0].op is Ops.STORE else None
def _order_loops(k):
  """the output is written consecutively: the loop with the largest step is outermost. But a factor that is stored first is not stored again"""
  if (index:=_output_index(k)) is None: return k
  found = [x for u in k.ast.toposort() if (x:=_rows_of_products(u, k.rngs)) is not None and x[0]]
  first = found[0][1].ranges if found and all(r.arg[0] is not AxisType.UPCAST for r in k.rngs) else ()
  for i, axis in enumerate(loops:=k.upcastable_dims()):
    if (best:=max(loops[i:], key=lambda j: (k.rngs[j] in first, abs(_axis_step(index, k.rngs[j]) or 0)))) != axis:
      k.apply_opt(Opt(OptOps.SWAP, axis, best))
  return k
def _tile_dcache(k):
  """What the outermost loop reads again in every step should still be in the data cache: only a part of it is used at a time, for a block of steps"""
  if len(axes:=k.upcastable_dims()) < 2: return k
  loops, bufs, again = [k.rngs[i] for i in axes], [(_bytes(x.src[0].base), x.src[1].ranges) for x in k.bufs], dict[int, int]()
  for size, ranges in bufs:
    if loops[0] not in ranges and (i:=next((i for i, r in enumerate(loops) if r in ranges), None)) is not None: again[i] = again.get(i, 0) + size
  if not again or (most:=again[at:=max(again, key=again.__getitem__)]) <= DCACHE_BYTES: return k
  sizes, is_small = [_size(r) for r in loops], most <= 40960
  divisors = [[d for d in range(1, n + 1) if n % d == 0] for n in sizes]
  def used(block, everything=False):
    """how much of the buffers that the outermost loop goes through is used in a block"""
    return sum(size * prod(n / full for n, r, full in zip(block, loops, sizes) if r in ranges) for size, ranges in bufs
               if loops[0] in ranges and (everything or loops[at] not in ranges))
  blocks = [b for b in itertools.product(*divisors[:at]) if used(b, is_small) <= (most if is_small else 65536)] if used(sizes) > 131072 else []
  block, ret = max(blocks, key=lambda b: (prod(b), b[-1]), default=()), k.copy()
  part = max(d for d in divisors[at] if d == 1 or most * d <= DCACHE_BYTES * sizes[at])
  try:
    for r, n in (*zip(loops, block), *(zip(loops[at+1:], sizes[at+1:]) if block else ()), (loops[at], part)):
      if n > 1: ret.apply_opt(Opt(OptOps.SPLIT, ret.rngs.index(r), (n, AxisType.LOOP)))
    for inner, outer in itertools.pairwise(() if block else axes[at::-1]): ret.apply_opt(Opt(OptOps.SWAP, inner, outer))
  except KernelOptError: return k
  return ret
def lane_axes(k) -> list[UOp|None]:
  """The axes that can have the vectors, the best one first: that of the output, or those of a sum. An exact sum of products has none"""
  n, index = lane_count(k.ast), _output_index(k)
  def axes(ranges): return [r for r in sorted(ranges, key=lambda r: r.arg) if _is_const_range(r) and r.arg[0] is AxisType.WEAK]
  return dedup([*(r for r in (axes(k.ast.src[0].src[1:]) if index is not None else ()) if _axis_step(index, r) == 1 and _size(r) > n // 4),
                *(r for u in k.ast.toposort() if u.op is Ops.REDUCE and u.dtype in (I32, I64) for r in reversed(axes(u.ranges)) if _size(r) % n == 0),
                None])
def split_lane(k, lane:UOp|None):
  """k with the steps for a vector as an axis of their own, None if there is no vector code for it"""
  ret, n = k.copy(), lane_count(k.ast)
  if lane is not None:
    axis = k.rngs.index(lane)
    if _size(lane) % n: ret.apply_opt(Opt(OptOps.PADTO, axis, n))
    ret.apply_opt(Opt(OptOps.SPLIT, axis, (n, AxisType.UPCAST)))
  ret.ast = _simplify(ret.ast)
  return ret if (lowered:=_lower_sink(ret.ast)) is not None and any(map(_is_pie, lowered.toposort())) else None

def _back_and_forth(uops):
  """The loops that read more than the data cache holds: every second time they go backwards, because what they read last is still there"""
  if any(u.op is Ops.PARAM and u.addrspace is AddrSpace.ALU for u in uops): return []
  def start(u):
    while _native(u) not in (PIEOps.QZERO, PIEOps.QINIT): u = u.src[0] if u.op is Ops.END else u.src[1]
    return u
  # QACC saturates at each step, so the proof that a sum does not is for one order of them. The result of float32 depends on it too
  in_order = {r for u in uops if _native(u) in (PIEOps.QMAC, PIEOps.VSMULAS, PIEOps.QTAP) for r in u.ranges.keys() - start(u).ranges.keys()}
  in_order |= {r for u in uops if u.op is Ops.AFTER and dtypes.is_float(u.dtype) and any(x.op is Ops.STORE for x in u.src) for r in u.src[1:]}
  nest, ret, uses = list[UOp](), list[UOp](), dict[UOp, set[UOp]]()
  for u in uops:
    if u.op is Ops.INDEX and (buf:=u.src[0].buf_uop).op is Ops.PARAM:
      in_index = UOp.sink(u.src[1]).toposort(lambda x: x.op not in {Ops.RANGE, Ops.LOAD})
      uses.setdefault(buf, set()).update(r for x in in_index for r in x.src if r.op is Ops.RANGE)
  for u in uops:
    if u.op in {Ops.END, Ops.BACKEDGE}: nest.pop()
    if u.op is not Ops.RANGE: continue
    loops = [r for r in nest if r.vmax > 0]  # without branches
    if 1 < _size(u) <= 4096 and u not in in_order and all(r.src[0].vmin == r.src[0].vmax for r in (u, *loops)) and \
       any(u in ranges and ranges.isdisjoint(loops[-1:]) for ranges in uses.values()) and \
       sum(_bytes(buf) // _size(*[r for r in loops if r in ranges]) for buf, ranges in uses.items() if ranges & {u, *loops}) > DCACHE_BYTES:
      ret = [r for r in ret if r not in loops[:1]] + [u]
    nest.append(u)
  return ret

# ***** 8. the renderer *****

_X = UOp.variable("x", F32.min, F32.max, F32)
_ROUNDED = {"floor": _simplify(_X.floor()), "round": _simplify(_X.round())}
_HIGH, _LOW = UPat.cvar("high"), ((value:=UPat.var("value", F32)) < (low:=UPat.cvar("low"))).where(low, value)
def _clamped_int(value, low, high, out):
  """a float32 that is rounded, added to a constant, clamped, and converted: these are two or three instructions"""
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
def called_helpers(uops) -> set[str]:
  """the vector instructions of a kernel, and if it has a clamp"""
  return {code.name if isinstance(code, PIEOps) else "clamp" for u in uops if (code:=_native(u)) is not None}

class ESP32S3Renderer(ClangRenderer, ISARenderer):
  has_shared = packed_args = supports_float4 = False
  code_for_workitem = {"g": "__gidx{}".format}
  code_for_op = {k: v for k, v in ClangRenderer.code_for_op.items() if k is not Ops.SQRT} | {Ops.TRUNC: lambda x,dtype:
    f"({{ float _x = {x}; __builtin_fabsf(_x) < 8388608.0f ? __builtin_copysignf((float)(int)_x, _x) : _x; }})"}
  string_rewrite = PatternMatcher([
    # a loop that has one step or none
    (UPat(Ops.RANGE, name="x"), lambda ctx,x: f"if ({ctx[x.src[0]]}) {{" if x.vmax == 0 else None),
    # a loop that goes back and forth has the number of the core as a source
    (UPat(Ops.RANGE, src=(UPat(), UPat.var("c")), name="x"), lambda ctx,x,c:
     f"for (int {(i:=ctx[x])}_by = (__turn[{c.arg}] ^= 1) ? 1 : -1, {i} = {i}_by > 0 ? 0 : {x.vmax}; (unsigned){i} < {_size(x)}; {i} += {i}_by) {{"),
    (UPat(Ops.CALL, None, (UPat(Ops.NATIVE, name="f"),), allow_any_len=True, name="x"), lambda ctx,x,f:
     f.arg.code[0].format(*[ctx[s] for s in x.src[1:]]) if isinstance(f.arg.code, tuple) else None),
  ]) + TCCRenderer.string_rewrite
  pre_expand_matcher = PatternMatcher([(UPat(Ops.SINK, name="sink"), _lower_sink)])
  pre_isel_matcher = isel_matcher = PatternMatcher([])
  pre_regalloc_matcher, post_regalloc_matcher, linear_ctx_type = pm_pre_regalloc, pm_post_regalloc, VectorLinearContext
  extra_matcher = pm_narrow_uint + PatternMatcher([((_HIGH < _LOW).where(_HIGH, _LOW).cast(SMALL, name="out"), _clamped_int)])
  def __init__(self, target=Target("NULL", "ESP32S3", "xtensa-lx7-pie,1c")):  # pylint: disable=super-init-not-called
    from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler
    if (cores:={"": 2, "xtensa-lx7-pie": 2, "xtensa-lx7-pie,1c": 1}.get(target.arch)) is None:
      raise RuntimeError(f"ESP32S3Renderer only supports xtensa-lx7-pie, or xtensa-lx7-pie,1c for one core, got {target.arch}")
    self.target, self.global_max, self.suffix = target, (cores, 0, 0), f"{cores}c"
    self.compiler = Compiler() if target.device == "NULL" else ESP32S3Compiler()
    if target.device == "NULL": self.kernel_typedef = "static __attribute__((noinline)) void"
  def supported_dtypes(self):
    return Renderer.supported_dtypes(self) - {*dtypes.fp8s, dtypes.bfloat16, dtypes.half, dtypes.double, dtypes.long, dtypes.ulong}

  def optimize(self, k):
    k = k.copy()
    k.ast = graph_rewrite(k.ast, pm_narrow_gate, name="narrow gates")
    if (with_lanes:=next((x for lane in lane_axes(k) if (x:=split_lane(k, lane)) is not None), None)) is not None:
      return self._share(_tile_dcache(_order_loops(with_lanes)))
    k.ast = graph_rewrite(k.ast, pm_forget_fits, name="no lanes")
    return self._share(hand_coded_optimizations(k if k.reduceops else _order_loops(k)))
  def _share(self, k):
    """The cores share the outermost loop, if all stores are in it. It takes 20 us to start the second core, and of 3 steps one core would do 2"""
    if (cores:=self.global_max[0]) == 1 or prod(s for s in k.full_shape if isinstance(s, int)) < 8192: return k
    axis = next((i for i in k.upcastable_dims() if k.full_shape[i] not in (1, 3) and all(k.rngs[i] in end.src[1:] for end in k.ast.src)), None)
    if axis is not None: k.apply_opt(Opt(OptOps.SPLIT, axis, (cores, AxisType.GLOBAL, True)))
    return k
  def prepare_model(self, linear, inputs):
    from tinygrad.renderer.esp32s3_model import prepare_model
    return prepare_model(self, linear, inputs)

  def spill(self, slot, x): return slot.ins(PIEOps.VST, x, UOp.const(0, I32), NOTHING, dtype=VOID)
  def fill(self, slot, x, reg): return slot.ins(PIEOps.VLD, NOTHING, dtype=x.dtype, regs=(reg,))
  def render_buffer(self, x):
    if (size:=_bytes(x)) < 1024: return super().render_buffer(x)[:-1] + " __attribute__((aligned(16)));"
    return f"{self._render_dtype(x.dtype)} *{self[x]} = __builtin_alloca_with_align({size}, 128);"
  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None):
    if any(u.op is Ops.SPECIAL for u in uops): bufs = [*bufs, ("__gidx0", (UOp.param(len(bufs), I32, addrspace=AddrSpace.ALU), False))]
    if any("__turn[" in line for line in kernel): prefix = [*(prefix or []), "static int __turn[2];"]
    return super().render_kernel(function_name, kernel, bufs, [u for u in uops if u.op is not Ops.NATIVE or type(u.arg.code) is str], prefix)
  def _render_entry(self, kernel, bufs):
    if self.target.device == "NULL": return ""
    args = ["gidx0" if name == "__gidx0" else f"*(const {self.render_dtype(u.dtype)}*)&a[{i}]" if u.addrspace is AddrSpace.ALU else f"(void*)a[{i}]"
            for i, (name, (u, _)) in enumerate(bufs)]
    return f'__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int gidx0) {{ {kernel}({", ".join(args)}); }}'

import functools, itertools, sys
from typing import Callable, Iterable, Iterator, NamedTuple, Sequence
from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import Target, dedup, getenv, partition, prod, round_up, unwrap
from tinygrad.renderer import Compiler, Renderer
from tinygrad.renderer.cstyle import ClangRenderer, TCCRenderer, pm_narrow_uint
from tinygrad.uop.ops import AxisType, GroupOp, Ops, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.symbolic import invalid_gate, sym, uop_given_valid

# ESP32-S3 Xtensa LX7 + 128-bit PIE SIMD hardware parameters
SIMD_BYTES, Q_HOLD_MAX, VEC_TILE, DCACHE_BYTES, TURN_MAX, PACK_MAX_BYTES, MULTICORE_MIN_WORK = 16, 6, 24, 32768, 4096, 2048, 65536

# ***** the C helpers. A call takes the definitions of the helpers in it along *****

class Helper(NamedTuple):
  kind: str
  name: str  # the kind and the numbers that it is made for
  code: str

def _helper(kind:str, params:str, body:str, *args:int|str, wide:bool=False, ret:str="void", once:bool=False) -> Helper:
  """wide: for int16. once: it runs once per kernel, so it is not inlined"""
  name = "_".join(map(str, (kind + "16"*wide, *args))).replace("-", "m")
  return Helper(kind, name, f"#ifndef TINYGRAD_ESP32S3_{name}\n#define TINYGRAD_ESP32S3_{name}\n"
                f"static {'__attribute__((noinline))' if once else 'inline'} {ret} __esp32s3_{name}({params}) {{\n  {body}\n}}\n#endif")

def _asm(kind:str, params:str, lines:list[str], outs:str, ins:str="", *args:int|str, wide:bool=False, decl:str="", once:bool=False) -> Helper:
  code = "\\n".join(lines).replace(".s8", ".s16" if wide else ".s8")
  return _helper(kind, params, f'{decl}__asm__ volatile("{code}" : {outs} : {ins} : "memory");', *args, wide=wide, once=once)

# QACC has 16 sums of 20 bits, one for each lane of an int8 vector, or 8 of 40 bits for int16: the names of these helpers end with 16
def _lane_helpers(wide:bool) -> list[Helper]:
  size, n1 = 1 + wide, '"r"(n - 1), "r"(s)'
  def op(kind:str, n:int, *lines:str, shift:bool=False) -> Helper:  # o = op(a, ..), vectors in memory
    return _asm(kind, "void *o" + "".join(f", const void *{x}" for x in "abcd"[:n]) + ", int s"*shift, [
      *(f"ee.vld.128.ip q{i},%{i+1},0" for i in range(n)), *lines, "ee.vst.128.ip q0,%0,0"],
      "", ", ".join(f'"r"({x})' for x in "oabcd"[:n+1] + "s"*shift), wide=wide)
  return [
    op("vcopy", 1), *[op(x, 2, f"ee.{x}.s8 q0,q0,q1") for x in ("vmax", "vmin")],
    # a < b ? c : d
    op("vsel", 4, "ee.vcmp.lt.s8 q0,q0,q1", "ee.andq q2,q2,q0", "ee.notq q0,q0", "ee.andq q0,q0,q3", "ee.orq q0,q0,q2"),
    # a < 0 ? (a*b - c) >> s : a, or 2*a. The sum of a lane that is not negative is 0
    *[op(kind, 3, "ee.zero.q q3", "ee.vcmp.lt.s8 q4,q0,q3", "ee.vmin.s8 q5,q0,q3", "ee.vmax.s8 q0,q0,q3", "ee.zero.qacc", "ee.vmulas.s8.qacc q5,q1",
         "ee.vmulas.s8.qacc q4,q2", *twice, "ee.srcmb.s8.qacc q1,%4,0", "ee.orq q0,q0,q1", shift=True)
      for kind, twice in (("vprelu", []), ("vprelu2", ["ee.vadds.s8 q0,q0,q0"]))],
    _asm("vdup", "void *o, const void *a", [f"ee.vldbc.{8*size}.ip q0,%1,0", "ee.vst.128.ip q0,%0,0"], "", '"r"(o), "r"(a)', wide=wide),
    # n bytes at any address: the vector from the two aligned ones that they are in, of which the second is the one with the last byte
    _asm("vget", "void *o, const void *a, int n", ["add %0,%1,%0", "ee.ld.128.usar.ip q0,%1,0", "ee.vld.128.ip q1,%0,0", "ee.src.q q0,q0,q1",
         "ee.vst.128.ip q0,%2,0"], '"+r"(e)', '"r"(a), "r"(o)', wide=wide, decl="int e = n - 1;\n  "),
    # the lanes that qbias has packed. b is again what it was, so the compiler does not need a copy of it. "a" is any register but the stack pointer:
    # that must not move, because an interrupt saves registers below it
    _asm("qinit", "const void *b", ["ee.ld.qacc_l.l.128.ip %0,16", "ee.ld.qacc_h.l.128.ip %0,16", "ee.ld.qacc_l.h.32.ip %0,4",
         "ee.ld.qacc_h.h.32.ip %0,-36"], "", '"a"(b)', wide=wide),
    # shift right, saturate to int8
    _asm("qout", "void *o, int s", ["ee.srcmb.s8.qacc q0,%1,0", "ee.vst.128.ip q0,%0,0"], "", '"r"(o), "r"(s)', wide=wide),
    # like qtaps for any address of a, of whose vectors e bytes are used
    _asm("qtapsu", "const void *a, const void *w, int s, int n, int e", ["loopgtz %2,1f", "add %3,%0,%5", "ee.ld.128.usar.xp q0,%0,%4",
         "ee.vld.128.ip q1,%3,0", "ee.vld.128.ip q2,%1,16", "ee.src.q q0,q0,q1", "ee.vmulas.s8.qacc q0,q2", "1:"],
         '"+r"(a), "+r"(w), "+r"(n), "=&r"(t)', '"r"(s), "r"(e - 1)', wide=wide, decl="int t;\n  "),
    # n vectors of a, s bytes apart, each times the vector w
    _asm("qadd", "const void *a, const void *w, int n, int s", ["ee.vld.128.ip q1,%1,0", "ee.vld.128.xp q0,%0,%3", "loopgtz %2,1f",
         "ee.vmulas.s8.qacc.ld.xp q0,%0,%3,q0,q1", "1:", "ee.vmulas.s8.qacc q0,q1"], '"+r"(a)', f'"r"(w), {n1}', wide=wide)]

def _qtaps(n:int, wide:bool) -> Helper:
  """n vectors of a, s bytes apart, each times its own vector of w"""
  lines = [x for i in range(min(n, 2)) for x in (f"ee.vld.128.xp q{i},%0,%2", f"ee.vld.128.ip q{2+i},%1,16")]
  for i in range(n):
    if i + 2 < n: lines += [f"ee.vmulas.s8.qacc.ld.xp q{i%2},%0,%2,q{i%2},q{2+i%2}", f"ee.vld.128.ip q{2+i%2},%1,16"]
    else: lines.append(f"ee.vmulas.s8.qacc q{i%2},q{2+i%2}")
  return _asm("qtaps", "const void *a, const void *w, int s", lines, '"+r"(a), "+r"(w)', '"r"(s)', n, wide=wide)

def _qcol(odd:bool, wide:bool) -> Helper:
  """2*n + 2 values of a, or one less, s bytes apart, each times its own vector of w. A value is not used right after it is loaded, that would take a
  cycle more: two registers have them in turn"""
  one, two = [[f"ee.vldbc.{8 << wide}.xp q{i},%0,%3", f"ee.vmulas.s8.qacc.ld.ip q1,%1,16,q{3-i},q1"] for i in (0, 3)]
  return _asm("qcol", "const void *a, const void *w, int n, int s", [two[0], "ee.vld.128.ip q1,%1,16", "loopgtz %2,1f", *one, *two, "1:",
    *([] if odd else one), f"ee.vmulas.s8.qacc q{3*odd},q1"], '"+r"(a), "+r"(w)', '"r"(n), "r"(s)', int(odd), wide=wide)

def _qrowu(n:int, wide:bool) -> Helper:
  """n values from any address of a, each times its own vector of w. Long rows are a loop, except for the last values"""
  size, lanes = 1 + wide, SIMD_BYTES // (1 + wide)
  def group(left:int, first:Sequence[str]=()) -> list[str]:  # the values from the next vector of a, if so many are left
    macs = [f"ee.vsmulas.s8.qacc{f'.ld.incp q{1+i%2},%1,' if i+2 < left else ' '}q{1+i%2},q0,{i}" for i in range(min(left, lanes))]
    return [f"addi %2,%0,{len(macs)*size-1}", f"ee.ld.128.usar.ip q0,%0,{16 if left > lanes else 0}", "ee.vld.128.ip q3,%2,0",
            *first[:1], "ee.src.q q0,q0,q3", *first[1:], *macs]
  w, loops = [f"ee.vld.128.ip q{1+i},%1,16" for i in range(min(n, 2))], (n - 2) // lanes if n > 48 else 0
  lines = [*w, f"movi %2,{loops}", "loopgtz %2,1f", *group(n), "1:"] if loops else []
  for left in range(n - loops*lanes, 0, -lanes): lines += group(left, () if lines else w)
  return _asm("qrowu", "const void *a, const void *w", lines, '"+r"(a), "+r"(w), "=&r"(e)', "", n, wide=wide, decl="const void *e;\n  ")

def _qrow(g:int, n:int|None, wide:bool) -> Helper:
  """n groups of g values of a, each value times its own vector of w. Without n that is an argument, and the groups are a loop"""
  size = 1 + wide
  ld, w = f"ee.vld.{'128' if g*size == 16 else 'l.64'}.ip q0,%0,{g*size}", ["ee.vld.128.ip q1,%1,16", "ee.vld.128.ip q2,%1,16"]
  mac = [f"ee.vsmulas.s8.qacc.ld.incp q{1+i%2},%1,q{1+i%2},q0,{i}" for i in range(g)]
  # the last step can load the next values of a, so that they are not used right after the load
  group = [*mac[:-1], f"ee.vsmulas.s8.qacc.ld.incp q0,%0,q2,q0,{g-1}", w[1]] if g*size == 16 else [*mac, ld]
  lines = [ld, *w, *(["loopgtz %2,1f", *group, "1:"] if n is None else group*(n-1)), *mac[:-2],
           *[f"ee.vsmulas.s8.qacc q{1+i%2},q0,{i}" for i in (g-2, g-1)]]
  if n is not None: return _asm("qrow", "const void *a, const void *w", lines, '"+r"(a), "+r"(w)', "", g, n, wide=wide)
  return _asm("qrow", "const void *a, const void *w, int n", lines, '"+r"(a), "+r"(w)', '"r"(n - 1)', g, wide=wide)

# a sum that leaves the lanes is cut: what is above LOW_BITS goes to a vector of int8, and only the rest stays in the lanes
LANES, LANE_BITS, LOW_BITS = SIMD_BYTES, 20, 12

def _qwide(shift:int) -> Helper:
  """the vectors that qsplit and qjoin need: a mask for the rest, and what the lowest bit of the vectors of int8 is after the shift"""
  mask = sum(((1 << LOW_BITS)-1) << LANE_BITS*i for i in range(8))
  words = [*[mask >> 32*i & 0xffffffff for i in range(4)], *[(1 << LOW_BITS - min(shift, LOW_BITS))*0x01010101]*4]
  return _helper("qwide", "unsigned *o", "\n  ".join(f"o[{i}] = {x:#x}u;" for i, x in enumerate(words)), shift, once=True)

def _qjoin(shift:int, cuts:int, high:int) -> Helper:
  """(lanes + (sum(h) << LOW_BITS)) >> shift, saturated: h are so many vectors that qsplit has made, and then those that qstart has made.
  srcmb leaves the shifted sums in the lanes. The vectors of qstart have one sign, so it does not matter if the last ones reach the limit"""
  low = min(shift, LOW_BITS)
  adds = [x for at, n in enumerate((cuts, high)) if n for x in
          (f"ee.vld.128.ip q0,%{at},16", *[f"ee.vmulas.s8.qacc.ld.ip q0,%{at},16,q0,q2"]*(n-1), "ee.vmulas.s8.qacc q0,q2")]
  return _asm("qjoin", "void *o, const void *h, const unsigned *b, const unsigned *c", ["ee.srcmb.s8.qacc q1,%4,0", "ee.vld.128.ip q2,%3,0", *adds,
    "ee.srcmb.s8.qacc q0,%5,0", "ee.vst.128.ip q0,%2,0"], '"+r"(h), "+r"(b)', f'"r"(o), "r"(c), "r"({low}), "r"({shift-low})', shift, cuts, high,
    decl="b += 12; c += 4;\n  ")

def _qld(i:int, n:int) -> Helper:
  ld = "\\n".join(f"ee.vld.128.ip q{2+i+j},%[a],16" for j in range(n))
  return _helper("qld", "const void *a", f'__asm__ volatile("{ld}" : [a]"+r"(a) : "m"(*(const char (*)[{16*n}])a));', i, n)

def _qdot(first:bool, dt:str, n:int, m:int) -> Helper:
  """adds the products of the n vectors that qld has loaded with those of b, for m sums. first: the sums start with 0"""
  # 64-bit ACCX slots: ee.ld/st.accx.ip take 1 cycle
  kind, init, store = ("qdotz", "ee.zero.accx", "ee.st.accx.ip %[s],8") if first else ("qdot", "ee.ld.accx.ip %[s],0", "ee.st.accx.ip %[s],8")
  params = "int *s, const void *b, int skip"
  if n == 1 and m == 1:
    return _asm(kind, params, ["ee.vld.128.ip q0,%[b],0", init, f"ee.vmulas.{dt}.accx q0,q2", store], '[s]"+r"(s)', '[b]"r"(b)', dt, n, m,
                decl="(void)skip; ")
  def step(e:int) -> str:
    return f"{'ip' if e % n != n - 1 else 'xp'} q{e%2},%[b],{'16' if e % n != n - 1 else '%[skip]'}"
  per = 1 + n % 2
  # Keep tail * n >= 2 so the 2-vector preload never reads past b's last vector
  tail = 3 if (n == 1 and m % 2 == 1) else (m - 1) % per + 1
  lines = [f"ee.vld.128.{step(0)}", f"ee.vld.128.{step(1)}", "loopgtz %[n],1f"]
  for cnt, is_tail in ((per, False), (tail, True)):
    if is_tail: lines.append("1:")
    for e in range(cnt * n):
      if e % n == 0: lines.append(init)
      if is_tail and e >= cnt * n - 2: lines.append(f"ee.vmulas.{dt}.accx q{e%2},q{2+e%n}")
      else: lines.append(f"ee.vmulas.{dt}.accx.ld.{step(e+2)},q{e%2},q{2+e%n}")
      if e % n == n - 1: lines.append(store)
  return _asm(kind, params, lines, '[s]"+r"(s), [b]"+r"(b)', '[skip]"r"(skip), [n]"r"(n)', dt, n, m, decl=f"int n = {(m-tail)//per}; ")

def _to_int(kind:str, dt:DType, lo:int, hi:int) -> Helper:
  """a float rounded by rint or floor, + c and clamped"""
  ctype, bits = "signed char" if dt == dtypes.int8 else "short", {(-128, 127): 7, (-32768, 32767): 15}.get((lo, hi))
  clamp = f'__asm__("clamps %0, %0, {bits}" : "+r"(r));' if bits else f"if (r < {lo}) r = {lo}; if (r > {hi}) r = {hi};"
  return _helper(kind, "float x, int c", f'int r;\n  __asm__("{dict(rint="round", floor="floor")[kind]}.s %0, %1, 0" : "=r"(r) : "f"(x));\n'
                 f'  __asm__("clamps %0, %0, 22" : "+r"(r));\n  r += c;\n  {clamp}\n  return ({ctype})r;', f"s{8*dt.itemsize}", lo, hi, ret=ctype)

_QBIAS = _helper("qbias", "unsigned *o, const int *a, int add",
  "for (int h = 0; h < 2; h++, a += 8) {\n"
  "    unsigned " + ", ".join(f"v{i} = a[{i}] + add" for i in range(8)) + ";\n"
  "    o[4*h] = (v0 & 0xfffffu) | v1 << 20; o[4*h+1] = (v1 >> 12 & 0xffu) | (v2 & 0xfffffu) << 8 | v3 << 28;\n"
  "    o[4*h+2] = (v3 >> 4 & 0xffffu) | v4 << 16; o[4*h+3] = (v4 >> 16 & 0xfu) | (v5 & 0xfffffu) << 4 | v6 << 24;\n"
  "    o[8+h] = (v6 >> 8 & 0xfffu) | v7 << 12;\n  }", once=True)
def _qstart(high:int) -> Helper:
  """the start of a sum that is cut, if nobody knows its bias: the low bits for the lanes, and so many vectors with the rest"""
  h = _helper("qstart", "unsigned *o, const int *b, int add", "int l[16]; signed char *h = (signed char*)(o + 12);\n"
    f"  for (int i = 0; i < 16; i++) {{\n    int x = b[i] + add, r = x >> {LOW_BITS};\n    l[i] = x & {(1 << LOW_BITS)-1};\n"
    f"    for (int j = 0; j < {high}; j++) {{ int v = r > 127 ? 127 : r < -128 ? -128 : r; h[16*j+i] = (signed char)v; r -= v; }}\n  }}\n"
    "  __esp32s3_qbias(o, l, 0);", high, once=True)
  return h._replace(code=f"{_QBIAS.code}\n{h.code}")

# those that are not made for certain numbers, by name. No libm and no libc: volatile keeps GCC from folding rintf
_HELPERS = {h.name: h for h in [*_lane_helpers(False), *_lane_helpers(True),
  _helper("rintf", "float x",
    "if (!(__builtin_fabsf(x) < 8388608.0f)) return x;\n"
    "  float t = __builtin_copysignf(8388608.0f, x);\n"
    "  volatile float y = x + t;\n"
    "  return __builtin_copysignf(y - t, x);", ret="float"),
  _helper("floorf", "float x",
    "if (!(__builtin_fabsf(x) < 8388608.0f)) return x;\n"
    '  int r;\n  __asm__("floor.s %0, %1, 0" : "=r"(r) : "f"(x));\n'
    "  return __builtin_copysignf((float)r, x);", ret="float"),
  # 16 sums of a and add in the format that qinit loads: 8 lanes of 20 bits are 16 and 4 bytes
  _QBIAS,
  # the same for 8 sums: 4 lanes of 40 bits
  _helper("qbias", "unsigned *o, const int *a, int add",
    "for (int h = 0; h < 2; h++, a += 4) {\n"
    "    unsigned l[4], u[4];\n"
    "    for (int i = 0; i < 4; i++) { long long x = (long long)a[i] + add; l[i] = (unsigned)x; u[i] = (unsigned)(x >> 32) & 0xffu; }\n"
    "    o[4*h] = l[0]; o[4*h+1] = u[0] | l[1] << 8; o[4*h+2] = l[1] >> 24 | u[1] << 8 | l[2] << 16;\n"
    "    o[4*h+3] = l[2] >> 16 | u[2] << 16 | l[3] << 24; o[8+h] = l[3] >> 8 | u[3] << 24;\n  }", wide=True, once=True),
  # h[at] = lanes >> LOW_BITS, the lanes keep the rest. The highest 32 bits of both halves do not need a vector
  _asm("qsplit", "signed char *h, int at, const void *c", ["ee.st.qacc_l.l.128.ip %0,16", "ee.st.qacc_h.l.128.ip %0,-16", "rur.qacc_l_4 %1",
       "rur.qacc_h_4 %2", "ee.srcmb.s8.qacc q0,%5,0", "ee.vst.128.ip q0,%3,0", "and %1,%1,%6", "and %2,%2,%6", "ee.vld.128.ip q2,%4,0",
       "ee.vld.128.ip q0,%0,16", "ee.vld.128.ip q1,%0,-16", "ee.andq q0,q0,q2", "ee.andq q1,q1,q2", "ee.vst.128.ip q0,%0,16",
       "ee.vst.128.ip q1,%0,-16", "ee.ld.qacc_l.l.128.ip %0,16", "ee.ld.qacc_h.l.128.ip %0,0", "wur.qacc_l_4 %1", "wur.qacc_h_4 %2"],
       '"+r"(p), "=&r"(a), "=&r"(b)', f'"r"(h), "r"(c), "r"({LOW_BITS}), "r"(0xfff00f)',
       decl="unsigned v[8] __attribute__((aligned(16))), *p = v; int a, b;\n  h += at;\n  "),
  # adds the 16 lanes to 32-bit sums and starts again with 0
  _helper("qflush", "int *s",
    "unsigned v[10] __attribute__((aligned(16))), *o = v;\n"
    '  __asm__ volatile("ee.st.qacc_l.l.128.ip %0,16\\nee.st.qacc_h.l.128.ip %0,16\\nee.st.qacc_l.h.32.ip %0,4\\nee.st.qacc_h.h.32.ip %0,0\\n"\n'
    '                   "ee.zero.qacc" : "+r"(o) : : "memory");\n'
    "  for (int h = 0; h < 2; h++, s += 8) {\n"
    "    unsigned a = v[4*h], b = v[4*h+1], c = v[4*h+2], d = v[4*h+3], e = v[8+h];\n"
    "    s[0] += (int)(a << 12) >> 12; s[1] += (int)((a >> 20 | b << 12) << 12) >> 12; s[2] += (int)(b << 4) >> 12;\n"
    "    s[3] += (int)((b >> 28 | c << 4) << 12) >> 12; s[4] += (int)((c >> 16 | d << 16) << 12) >> 12; s[5] += (int)(d << 8) >> 12;\n"
    "    s[6] += (int)((d >> 24 | e << 8) << 12) >> 12; s[7] += (int)e >> 12;\n  }"),
  # a table of 256 bytes: vwide makes words of it, because a vector can be the index of a load, but only of words
  _asm("vwide", "void *o, const void *t", ["loopgtz %2,1f", "ee.vld.128.ip q0,%1,16", *[f"ee.zero.q q{i}" for i in (1, 2, 3)],
    "ee.vzip.8 q0,q1", "ee.vzip.16 q0,q2", "ee.vzip.16 q1,q3", *[f"ee.vst.128.ip q{i},%0,16" for i in (0, 2, 1, 3)], "1:"],
    '"+r"(o), "+r"(t), "+r"(n)', decl="int n = 16;\n  ", once=True),
  _asm("vlut", "void *o, const void *t, const void *a", ["ee.vld.128.ip q0,%2,0", "ee.zero.q q1", "ee.vzip.8 q0,q1",
    *[f"ee.ldxq.32 q{2+i//4},q{i//8},%1,{i%4},{i%8}" for i in range(16)], "ee.vunzip.16 q2,q3", "ee.vunzip.16 q4,q5", "ee.vunzip.8 q2,q4",
    "ee.vst.128.ip q2,%0,0"], "", '"r"(o), "r"(t), "r"(a)'),
  # the same for 8 int16 values: what is looked up is int8 too
  _asm("vlutx", "void *o, const void *t, const void *a", ["ee.vld.128.ip q0,%2,0", *[f"ee.ldxq.32 q{2+i//4},q0,%1,{i%4},{i}" for i in range(8)],
    "ee.vunzip.16 q2,q3", "ee.vunzip.8 q2,q3", "ee.zero.q q1", "ee.vcmp.lt.s8 q3,q2,q1", "ee.vzip.8 q2,q3", "ee.vst.128.ip q2,%0,0"],
    "", '"r"(o), "r"(t), "r"(a)'),
  # int16 values from a table that has one for every ((a >> s) + b) >> 1. It is loaded in pairs, the last bit of the index selects one of them
  _asm("vlut", "void *o, const void *t, const void *a, const void *b, const void *one, int s", ["ee.vld.128.ip q0,%2,0", "ee.vld.128.ip q1,%4,0",
    "ee.vld.128.ip q2,%3,0", "ssr %5", "ee.vmul.s16 q0,q0,q1", "ee.vadds.s16 q5,q1,q1", "ee.vadds.s16 q0,q0,q2", "ssai 2", "ee.vmul.s16 q4,q0,q1",
    "ee.andq q0,q0,q5", "ee.vcmp.eq.s16 q0,q0,q5", *[f"ee.ldxq.32 q{2+i//4},q4,%1,{i%4},{i}" for i in range(8)], "ee.vunzip.16 q2,q3",
    "ee.xorq q3,q3,q2", "ee.andq q3,q3,q0", "ee.xorq q2,q2,q3", "ee.vst.128.ip q2,%0,0"],
    "", '"r"(o), "r"(t), "r"(a), "r"(b), "r"(one), "r"(s)', wide=True),
  # 8 int8 or uint8 values as int16, and n int16 values as bytes
  *[_helper(name, "void *o, const void *a",
    'if (((unsigned)a & 7) == 0)\n'
    f'    __asm__ volatile("ee.vld.l.64.ip q0,%1,0\\n{high}\\nee.vzip.8 q0,q1\\nee.vst.128.ip q0,%0,0"\n'
    '                     : : "r"(o), "r"(a) : "memory");\n'
    f'  else for (int i = 0; i < 8; i++) ((short*)o)[i] = ((const {t} char*)a)[i];')
    for name, high, t in (("vext", "ee.zero.q q2\\nee.vcmp.lt.s8 q1,q0,q2", "signed"), ("vextu", "ee.zero.q q1", "unsigned"))],
  _helper("vnarrow", "void *o, const void *v, int n",
    'if (n == 8 && ((unsigned)o & 7) == 0)\n'
    '    __asm__ volatile("ee.vld.128.ip q0,%1,0\\nee.vunzip.8 q0,q1\\nee.vst.l.64.ip q0,%0,0" : : "r"(o), "r"(v) : "memory");\n'
    '  else for (int i = 0; i < n; i++) ((signed char*)o)[i] = (signed char)((const short*)v)[i];'),
  # the first n bytes of a vector to any address
  _helper("vput", "void *o, const void *v, int n",
    'if ((((unsigned)o | (unsigned)n) & 7) == 0) {\n'
    '    __asm__ volatile("ee.vld.128.ip q0,%1,0\\nee.vst.l.64.ip q0,%0,8" : "+r"(o), "+r"(v) : : "memory");\n'
    '    if (n > 8) __asm__ volatile("ee.vst.h.64.ip q0,%0,0" : "+r"(o) : : "memory");\n'
    '  } else for (int i = 0; i < n; i++) ((char*)o)[i] = ((const char*)v)[i];'),
  _asm("zero", "void *s, int n", ["ee.zero.q q0", "loopgtz %1, 1f", "ee.vst.128.ip q0, %0, 16", "1:"], '"+r"(s)', '"r"(n)')]}

# what QEMU 9.2.2 needs instead, because two instructions are not like on the chip
_QEMU: dict[str, list[tuple[str, str]]] = {
  # ee.ldxq.32 loads the word before
  **dict.fromkeys(("vlut", "vlutx"), [('"r"(t)', '"a"(t)'), ('volatile("', 'volatile("addi.n %1,%1,4\\n'),
                                      ("ee.vst.128.ip q2,%0,0", "ee.vst.128.ip q2,%0,0\\naddi.n %1,%1,-4")]),
  # ee.ld.accx.ip does not sign-extend bit 7 of accx_1, nor does wur.accx_1 (0x00ff instead of -1 saturates): what was there is added afterwards
  "qdot": [("ee.ld.accx.ip %[s],0", "ee.zero.accx"), (': "memory"', ': "a14", "a15", "memory"'),
           ("ee.st.accx.ip %[s],8", "rur.accx_0 a14\\nl32i a15,%[s],0\\nadd a14,a14,a15\\ns32i a14,%[s],0\\naddi %[s],%[s],8")]}
def qemu_code(h:Helper) -> str: return functools.reduce(lambda code, r: code.replace(*r), _QEMU.get(h.kind, []), h.code)

def called_helpers(uops:Iterable[UOp]) -> list[Helper]:
  return sorted({Helper(*h) for u in uops if u.op is Ops.CALL and u.body.op is Ops.NATIVE for h in u.body.arg.defs})

def _is_const_rng(u:UOp) -> bool: return u.op is Ops.RANGE and u.src[0].op is Ops.CONST
def _rlen(u:UOp) -> int: return int(u.vmax) + 1
def _const_rngs(ax:AxisType, rngs:Iterable[UOp], *excl:Iterable[UOp]) -> list[UOp]:
  return sorted([u for u in rngs if _is_const_rng(u) and u.axis_type is ax and not any(u in e for e in excl)], key=lambda u: u.arg)
def _factor(n, most:int) -> int: return max(d for d in range(1, min(most, n)+1) if n % d == 0) if isinstance(n, int) and n > 0 else 1
def _ncall(code:str, *args:UOp, helpers:Iterable[Helper]=(), dtype:DType=dtypes.void, ops:int=0, inline:bool=False) -> UOp:
  # plain tuples, because UOps go to the disk cache: an older version that finds one of its own classes missing there fails
  defs = tuple(map(tuple, dedup(helpers)))
  return UOp.native(code, dtype=dtype, fmt=True, ops=ops, read_only=True, defs=defs).call(*args, inline=inline)

_I_OP = (dtypes.int8, dtypes.int16)
def _size(rngs:Iterable[UOp]) -> int: return prod(_rlen(r) for r in rngs)

# ***** calls of the C helpers *****

_TRUE, _FALSE = UOp.const(True), UOp.const(False)

def _uops(args:Iterable[UOp|int]) -> list[UOp]: return [UOp.const(x, dtypes.weakint) if isinstance(x, int) else x for x in args]
def _do(helper:Helper|str, *args:UOp|int, gate:UOp=_TRUE, unless:UOp=_FALSE, after:Sequence[UOp]=(), ops:int=0) -> UOp:
  """The call of a helper, where gate and not unless. As an argument of another call it is the memory that it writes, its own first argument.
  after: what has to be done before. These are the last sources, so nothing gets between the calls that share the accumulator"""
  h = _HELPERS[helper] if isinstance(helper, str) else helper
  return UOp.native(("do", h, len(args), ops)).call(gate, unless, *_uops(args), *after)
def _is_do(u:UOp) -> bool: return u.op is Ops.CALL and u.src[0].op is Ops.NATIVE and u.src[0].arg.code[0] == "do"

def _from_sum(u:UOp, v:UOp) -> UOp|None:
  """u writes a sum that only v needs, as its argument a: then v takes it from the accumulator instead of memory, and a is the shift"""
  (_, out, _, _), (_, h, n, ops), i = u.src[0].arg.code, v.src[0].arg.code, v.src.index(u) - 3 if u in v.src else 0
  if out.kind != "qout" or u.src[1:3] != v.src[1:3] or not 0 < i < n or (load:=f"ee.vld.128.ip q0,%{i},0") not in h.code: return None
  code = h.code.replace(load, f"ee.srcmb.{'s16' if out.name == 'qout16' else 's8'}.qacc q0,%{i},0").replace("const void *a", "int a")
  h = h._replace(name="q"+h.name, code=code.replace("_"+h.name, "_q"+h.name))
  return v.replace(src=(UOp.native(("do", h, n, ops)), *[u.src[4] if x is u else x for x in v.src[1:]], *u.src[5:]))

def _code(*calls:UOp) -> UOp:
  """these calls and all that they need as one statement of the kernel"""
  lines, args, todo = list[str](), list[UOp](), list(UOp.sink(*calls).toposort(gate=lambda u: u.op is Ops.SINK or _is_do(u)))[:-1]
  for i in range(len(todo)-1, 0, -1):
    if sum(u.src.count(todo[i-1]) for u in todo) == 1 and (u:=_from_sum(*todo[i-1:i+1])) is not None: todo[i-1:i+1] = [u]
  def text(x:UOp) -> str:
    while _is_do(x): x = x.src[3]
    if x.op is Ops.CONST: return str(x.val)
    args.append(x)
    return f"{{{len(args)-1}}}"
  for u in todo:
    (_, h, n, _), (gate, unless, *srcs) = u.src[0].arg.code, u.src[1:]
    line = f"__esp32s3_{h.name}({', '.join(map(text, srcs[:n]))});"
    if gate is not _TRUE: line = f"if ({text(gate)}) {line}"
    # a test of its own: the compiler jumps over all calls that have the same one
    if unless is not _FALSE: line = f"if (!({text(unless)})) {line}"
    lines.append(line)
  return _ncall("\n".join(lines), *args, helpers=[u.src[0].arg.code[1] for u in todo], ops=sum(u.src[0].arg.code[3] for u in todo))

def _when(gate:UOp, unless:UOp, calls:UOp, acc:UOp) -> UOp:
  """a chain of calls after another one, where gate and not unless"""
  for u in calls.toposort(gate=_is_do): acc = u.replace(src=(u.src[0], _and(gate, u.src[1]), unless, *u.src[3:-1], acc))
  return acc
def _is_code(code:str, *src:UPat, **kwargs) -> UPat: return UPat(Ops.CALL, src=(UPat.native(code), *src), **kwargs)

# ***** values in memory *****

_PAD, _LOAD = UPat.cvar("pad").or_casted(), UPat.var("buf").index(UPat.var("idx"), dtype=_I_OP)

# conv(x.int(), padding=1) pads after the cast. The cast goes outside the gate if the pad value fits: then the factor of the sum is narrow
_WIDE = UPat.var("x", _I_OP).cast(dtypes.int32)
def _narrow_pad(x:UOp, pad:UOp) -> UOp|None: return x.const_like(pad.val) if x.dtype.min <= pad.val <= x.dtype.max else None
pm_narrow_gate = PatternMatcher([
  (UPat.var("g").where(_WIDE, _PAD), lambda g,x,pad: g.where(x, p).cast(dtypes.int32) if (p:=_narrow_pad(x, pad)) is not None else None),
  (UPat.var("g").where(_PAD, _WIDE), lambda g,x,pad: g.where(p, x).cast(dtypes.int32) if (p:=_narrow_pad(x, pad)) is not None else None),
])

def _implies(a:UOp, b:UOp) -> bool: return graph_rewrite(uop_given_valid(graph_rewrite(a, sym), b), sym) is _TRUE

# sym moved what it can: these bring the gates that are left to one form, gate.where(buf[idx], pad)
pm_gate = PatternMatcher([
  # a load reads 0 where its index is invalid
  (UPat.var("buf").index(invalid_gate, dtype=_I_OP), lambda buf,cond,x,i: cond.where(buf.index(x), UOp.const(0))),
  # the pad value is on the false side
  (UPat.var("a").where(_PAD, UPat((Ops.INDEX, Ops.WHERE), _I_OP, name="x")), lambda a,x,pad: a.logical_not().where(x, pad)),
  # where the outer gate decides the inner one, the inner one is not needed
  (UPat.var("a").where(UPat.var("b").where(UPat.var("x", _I_OP), UPat.var("y")), _PAD), lambda a,b,x,y,pad:
   a.where(x, pad) if _implies(a, b) else a.where(y, pad) if _implies(a, b.logical_not()) else None),
  # two gates with the same pad value are one gate
  (UPat.var("a").where(UPat.var("b").where(UPat.var("x", _I_OP), _PAD), _PAD), lambda a,b,x,pad: (a & b).where(x, pad)),
])

class LayoutCtx(NamedTuple):
  cache: dict[tuple, UOp]  # buffers that are filled once per kernel
  axis: Iterator[int]      # ids of new loops

def _once(ctx:LayoutCtx, key:tuple, shape:tuple[int, ...], dt:DType, value:Callable[..., UOp]) -> UOp:
  if key not in ctx.cache:
    buf, rngs = UOp.alloc((prod(shape),), dt, addrspace=AddrSpace.REG), [UOp.range(s, next(ctx.axis)) for s in shape]
    ctx.cache[key] = buf.after(_at(buf, _flat_index(rngs)).store(value(*rngs)).end(*rngs))
  return ctx.cache[key]

def index_terms(u:UOp, by:int=1) -> list[tuple[UOp, int]]:
  """u*by as a sum of terms that are multiplied by constants"""
  if u.op is Ops.ADD: return [t for s in u.src for t in index_terms(s, by)]
  if u.op is Ops.MUL and u.src[1].op is Ops.CONST: return index_terms(u.src[0], by*int(u.src[1].val))
  if u.op is Ops.CONST and not u.is_invalid: return [(u.const_like(1), by*int(u.val))]
  return [(u, by)]
def index_step(idx:UOp, r:UOp) -> int|None:
  """how far an index goes with every step of an axis, None if it is not linear in it"""
  terms = [(u, by) for u, by in index_terms(idx) if r in u.ranges]
  return sum(by for _, by in terms) if all(u is r for u, _ in terms) else None

def _split_index(idx:UOp) -> tuple[UOp|None, int]:
  root, off = (None, idx.val) if idx.op is Ops.CONST else idx.pop_const()
  return root, int(off)

def _flat_index(rngs:Sequence[UOp]) -> UOp:
  acc = UOp.const(0, dtypes.weakint)
  for r in rngs: acc = acc * _rlen(r) + r
  return acc

def _at(buf:UOp, idx:UOp) -> UOp: return buf.index(graph_rewrite(idx, sym))

# ***** int8 values for 16 consecutive steps of an axis at a time: one vector, or the 16 sums of LANE_BITS in QACC *****

LANE_MAX = (1 << LANE_BITS-1) - 1
PIECE_MAX = LANE_MAX - (1 << LOW_BITS) + 1  # the rest of the pieces before is in the lanes too

def fits_lanes(acc:UOp, cuts:tuple[int, ...]=()) -> UOp:
  """The identity, with a statement from who knows the constants, like the exporter: lanes of LANE_BITS are enough for acc, as they saturate at every
  step, if acc is shifted and saturated to int8 afterwards. With cuts: no partial sum leaves them, if only LOW_BITS stay there after so many steps.
  What is added to the sum is there first. The steps are counted in the order in which the constant factor has them in memory"""
  return UOp.native(("fits", cuts), dtype=acc.dtype, read_only=True).call(acc)
pm_forget_fits = PatternMatcher([
  (UPat(Ops.CALL, src=(UPat(Ops.NATIVE, name="how"), UPat.var("acc"))), lambda how,acc: acc if how.arg.code[0] == "fits" else None)])

def _cval(u:UOp) -> int|None:
  while u.op is Ops.CAST: u = u.src[0]
  return int(u.val) if u.op is Ops.CONST and isinstance(u.val, int) else None

def _max_bounds(r:UOp, x:UOp) -> UOp:
  """a maximum has the bounds of its values. In a pool the padding is not one of them, if the step in the middle of the window is never padding"""
  if x.op is Ops.WHERE and _cval(x.src[2]) is not None and all(map(_is_const_rng, r.src[1:])) and \
     graph_rewrite(x.src[0].substitute({k: k.const_like(_rlen(k) // 2) for k in r.src[1:]}), sym) is _TRUE: return x.src[1].maximum(x.src[2])
  return x
pm_bounds = pm_forget_fits + PatternMatcher([(UPat(Ops.REDUCE, arg=(Ops.MAX, 0), src=(UPat.var("x"),), allow_any_len=True, name="r"), _max_bounds)])

def value_bounds(u:UOp) -> tuple[int, int]:
  """the least and the largest value of an integer expression"""
  u = graph_rewrite(u, pm_bounds)
  return int(u.vmin), int(u.vmax)

class NoLanes(Exception): pass

def _distance(p:UOp, q:UOp) -> int|None:
  """from one pointer to another one, None if that is not constant"""
  (root, off), (q_root, q_off) = _split_index(p.src[1]), _split_index(q.src[1])
  return q_off - off if p.src[0] is q.src[0] and root is q_root else None
def _and(a:UOp, b:UOp) -> UOp: return graph_rewrite(a & b, sym)
def _simplify(x:UOp, at:dict[UOp, UOp]) -> UOp:
  x = graph_rewrite(x.substitute(at), sym)
  # a load without a gate is left as it is: what fills its buffer can have gated loads
  return x if x.op is Ops.INDEX and x.src[1].get_valid() is _TRUE else graph_rewrite(x, pm_gate)

class Lanes:
  """Lowers integer expressions to PIE calls for consecutive steps of an axis: 16 of them have int8 vectors, 8 have int16 vectors. Every value is a
  vector in memory. pm_vec selects what calculates it, pm_put says where it goes and makes the calls, for a sum with pm_join and pm_mac, and _code
  writes them down. Raises NoLanes if an expression has no lowering"""
  def __init__(self, ctx:LayoutCtx, lane:UOp):
    self.ctx, self.lane, self.zero = ctx, lane, {lane: lane.const_like(0)}
    self.n, self.dt, self.kind, self.most = (8, dtypes.int16, "16", (1<<39)-1) if _rlen(lane) == 8 else (LANES, dtypes.int8, "", LANE_MAX)
    self.lo, self.hi, self.size, self.wide = int(self.dt.min), int(self.dt.max), self.dt.itemsize, self.n == 8
    self.count: UOp|None = None  # so many lanes are used, None if it is always all of them. The others can have any value
    self.values: dict[tuple[UOp, UOp], UOp] = {}

  def temp(self, n:int|None=None, dtype:DType|None=None) -> UOp:
    return _at(UOp.alloc((n or self.n,), dtype or self.dt, addrspace=AddrSpace.REG), UOp.const(0, dtypes.weakint))
  def splat(self, val:int, dtype:DType|None=None, n:int|None=None) -> UOp:
    dt, n = dtype or self.dt, n or (self.n if dtype is None else LANES)
    return _at(_once(self.ctx, ("splat", dt, val, n), (n,), dt, lambda i: UOp.const(val, dt)), UOp.const(0, dtypes.weakint))

  def select(self, u:UOp) -> UOp:
    """the vector sat(u) as instructions"""
    v = graph_rewrite(graph_rewrite(_vec(u), pm_vec, ctx=self, bottom_up=True, name="select vectors"), pm_vec_fused, ctx=self, name="fuse vectors")
    if any(x.op is Ops.CALL and x.src[0].arg.code == "vec" for x in v.toposort()): raise NoLanes("an operation without vectors")
    return v

  def value(self, v:UOp, gate:UOp) -> UOp:
    """a selected vector in memory. Pointers and numbers are already what a call needs"""
    if v.op is not Ops.CALL: return v
    if v.src[0].arg.code == "splat": return self.splat(v.src[1].val)
    for g in (_TRUE, gate):
      if (v, g) in self.values: return self.values[(v, g)]
    self.values[(v, gate)] = ret = _put(self.temp(), v, gate)
    return ret

  def into(self, u:UOp, dst:UOp, gate:UOp=_TRUE) -> UOp:
    """the calls for dst = sat(u) where gate"""
    return graph_rewrite(_put(dst, self.select(u), gate), pm_put, ctx=self, bottom_up=True, name="place vectors")

  def fits(self, u:UOp) -> bool: return self.lo <= (l:=value_bounds(u))[0] and l[1] <= self.hi
  def limit(self, u:UOp) -> int: return min(self.most, int(u.dtype.max))  # what an exact sum with the dtype of u can be

  def once(self, name:Helper|str, size:int, *args:UOp|int, groups:Sequence[UOp]=(), gate:UOp=_TRUE) -> UOp:
    """memory that a helper fills once per kernel, so many words for every step of the groups"""
    if (key:=("once", name, gate, *args)) not in self.ctx.cache:
      new = {r: UOp.range(_rlen(r), next(self.ctx.axis)) for r in groups}
      table = UOp.alloc((_size(groups)*size,), dtypes.uint32, addrspace=AddrSpace.REG)
      args = tuple(graph_rewrite(x.substitute(self.zero | new), sym) if isinstance(x, UOp) else x for x in args)
      fill = _do(name, _at(table, _flat_index(list(new.values()))*size), *args, gate=graph_rewrite(gate.substitute(new), sym))
      self.ctx.cache[key] = table.after(_code(fill).end(*new.values()))
    return _at(self.ctx.cache[key], _flat_index(groups)*size)

  def packed(self, rest:list[UOp], name:Helper|str="", size:int=12) -> UOp:
    """what is added to a sum, an int32 INDEX or nothing and a constant, as LANE_BITS wide lanes: a helper makes so many words of 16 values"""
    loads, consts = partition([u.src[0] if u.op is Ops.CAST and u.dtype == dtypes.int64 else u for u in rest], lambda u: _cval(u) is None)
    name, add = name or "qbias"+self.kind, sum(unwrap(_cval(c)) for c in consts)
    if not loads: return self.once(name, size, self.splat(0, dtypes.int32), add)
    groups = [r for r in loads[0].ranges if r is not self.lane]
    if len(loads) > 1 or (load:=loads[0]).op is not Ops.INDEX or load.dtype != dtypes.int32 or index_step(load.src[1].get_idx(), self.lane) != 1 or \
       not all(map(_is_const_rng, groups)) or (self.count is not None and load.src[0].max_numel() % self.n != 0): raise NoLanes("addend")
    return self.once(name, size, load.src[0].index(load.src[1].get_idx()), add, groups=groups, gate=load.src[1].get_valid())

  def used(self, size:int=1) -> UOp: return UOp.const(self.n*size, dtypes.int32) if self.count is None else self.count*size

  def start(self, dst:UOp, bias:UOp, gate:UOp, after:Sequence[UOp]=()) -> UOp:
    """sets the accumulator. It is no source of a call that could tell two sums with the same bias apart, but where they go is"""
    return _do("qinit", bias, gate=gate, after=[*after, dst])

  def dot(self, dst:UOp, gate:UOp, shift:int, r:UOp, rest:list[UOp]) -> UOp:
    """(sum(a*w) + rest) >> shift, saturated: w has the values for consecutive lanes in one vector"""
    cuts = None
    if r.op is Ops.CALL: r, cuts = r.src[1], r.src[0].arg.code[1]
    if (mul:=_strip(r.src[0])).op is not Ops.MUL or not all(map(self.fits, mul.src)) or not all(map(_is_const_rng, ks:=list(r.src[1:]))):
      raise NoLanes("not a dot product")
    f0, f1 = [u if (u:=_strip(f)).dtype == self.dt else u.cast(self.dt) for f in mul.src]
    prods = [i*j for i in value_bounds(f0) for j in value_bounds(f1)]
    one, add, most = max(1, *map(abs, prods)), sum(max(abs(int(u.vmin)), abs(int(u.vmax))) for u in rest), self.limit(r)
    # see fits_lanes: after a sum has reached its limit, so little is left that it does not come back
    if self.n == LANES and add <= most: most = max(most, 2*LANE_MAX - (127 << shift))
    high = 0
    if cuts is None and (total:=_size(ks)*one) + add > most:
      # so many steps fit with any values, that is at least 31. The bias has as many vectors as can matter
      cuts = tuple(range(n:=max(PIECE_MAX // one // LANES, 1) * LANES, _size(ks), n))
      high = (min(add, total + (128 << shift)) + (1 << LOW_BITS)) // (127 << LOW_BITS) + 1
    is_cut = len(cuts:=cuts or ()) + high > 0
    if is_cut and (self.n == 8 or not 6 <= shift <= 18 or len(cuts) > 62): raise NoLanes("the sum can leave the lanes")
    def ungated(u:UOp) -> UOp:
      while u.op is Ops.WHERE and _implies(gate, u.src[0]): u = u.src[1]
      return u
    rest = [ungated(u) for u in rest]
    if any(u.op is Ops.INDEX and not _implies(gate, u.src[1].get_valid()) for u in rest): raise NoLanes("the addend is not always valid")
    for a, w in ((f0, ungated(f1)), (f1, ungated(f0))):
      if w.op is not Ops.INDEX or not _implies(gate, w.src[1].get_valid()) or index_step(w.src[1].get_idx(), self.lane) != 1: continue
      start = self.packed(rest, *((_qstart(high), 12 + 4*high) if high else ()))
      pieces, wide = (self.temp(LANES*max(len(cuts), 1)), self.once(_qwide(shift), 8)) if is_cut else (dst, dst)
      splits, first = {c: (pieces, i*LANES, wide) for i, c in enumerate(cuts)}, list[UOp]()
      try: steps = self.steps(a, w, ks, splits)
      except NoLanes:
        a, first = self.computed(a, w, ks, gate)
        steps = self.steps(a, w, ks, splits)
      def runs(pm:PatternMatcher) -> UOp:
        return graph_rewrite(graph_rewrite(steps, pm, ctx=self.n, name="join steps"), pm_mac, ctx=self, name="select sums")
      acc, calls, inside = self.start(dst, start, gate, first), runs(pm_join), _FALSE
      # where all of a padded window is inside, the gates do not cut its rows into pieces: most outputs are there
      if len(gates:=[u.src[1] for u in calls.toposort(gate=_is_do) if u.src[1] is not _TRUE]) > 1:
        acc = _when(_and(gate, inside:=_TRUE.uand(*dedup(gates))), _FALSE, runs(pm_inside + pm_join), acc)
      acc = _when(gate, inside, calls, acc)
      if not is_cut: return _do(f"qout{self.kind}", dst, shift, gate=gate, after=[acc])
      return _do(_qjoin(shift, len(cuts), high), dst, pieces, start, wide, gate=gate, after=[acc])
    raise NoLanes("no factor has consecutive values for the lanes")

  def total(self, r:UOp) -> UOp:
    """a pointer to 16 int32 sums of int8 values"""
    ks, x = list(r.src[1:]), _strip(r.src[0])
    if _rlen(self.lane) != LANES or not self.fits(x) or not all(map(_is_const_rng, ks)): raise NoLanes("not a sum of int8")
    if (n:=_size(ks))*max(map(abs, value_bounds(x))) > self.most: raise NoLanes("the sum can leave the lanes")
    if (p:=self.select(x)).op is Ops.INDEX and not any(k in p.src[0].ranges for k in ks) and _size(ks[:-1]) <= 64 and \
       (by:=index_step(p.src[1], ks[-1])) is not None and by % self.n == 0:
      n, rows = _rlen(ks[-1]), [_at(p.src[0], p.src[1].substitute({k: k.const_like(v) for k, v in zip(ks, (*vals, 0))}))
                                for vals in itertools.product(*(range(_rlen(k)) for k in ks[:-1]))]
    else:  # it is calculated, and that needs the accumulator too: all values are stored first
      if n > 128: raise NoLanes("too many values for the stack")
      row, by = UOp.alloc((n*self.n,), self.dt, addrspace=AddrSpace.REG), self.n
      fill = _code(Lanes(self.ctx, self.lane).into(x, _at(row, _flat_index(ks)*self.n)))
      rows = [_at(row.after(fill.end(*ks)), UOp.const(0, dtypes.weakint))]
    zero = _do("zero", t:=self.temp(LANES, dtypes.int32), 4)
    acc = _do("qinit", self.packed([]), after=[zero])
    for a in rows: acc = _do("qadd", a, self.splat(1), n, by, after=[acc], ops=2*self.n*n)
    return t.src[0].after(_code(_do("qflush", t, after=[acc]))).index(self.lane)

  def clamped(self, u:UOp) -> UOp:
    if _rlen(self.lane) != self.n or not self.fits(u): raise NoLanes("a vector saturates to its own type")
    fill = self.into(u, t:=self.temp())
    return t.src[0].after(_code(fill)).index(self.lane)

  def exact(self, r:UOp) -> UOp:
    """int32 sums of products, for any number of lanes. Each one is a sum in ACCX, that has 40 bits: w has all values for a lane next to each other"""
    ks, mul = list(r.src[1:]), _strip(r.src[0])
    if mul.op is not Ops.MUL or r.dtype != dtypes.int32 or not all(map(_is_const_rng, ks)) or self.lane in ks: raise NoLanes("not a dot product")
    # w is the factor that has the lanes. If there is only one lane, it is the one without padding
    a, w = sorted(map(_strip, mul.src), key=lambda f: (self.lane in f.ranges, f.op is Ops.INDEX))
    if a.dtype != w.dtype or a.dtype not in _I_OP or self.lane in a.ranges: raise NoLanes("no vectors for the factors")
    # what is not in memory like that is stored first, with the steps of the sum in the order that the other factor has
    for store_a, store_w in ((False, False), (True, False), (False, True), (True, True)):
      order = next((f.src[1].get_idx() for f in ((a, w) if store_w else (w, a)) if f.op is Ops.INDEX), r)
      ks = sorted(ks, key=lambda k: -abs(index_step(order, k) or 0))
      try: return self.rows(r, self.stored(a, ks) if store_a else a, self.stored(w, ks, [self.lane]) if store_w else w, ks, store_w)
      except NoLanes: pass
    raise NoLanes("no factor has consecutive values")

  def stored(self, x:UOp, ks:list[UOp], lanes:Sequence[UOp]=()) -> UOp:
    """x stored first, with zeros up to a whole vector: once per kernel for all loops around it if that is small, or for the lanes sharing it"""
    n, vlen, groups = _size(ks), SIMD_BYTES // x.dtype.itemsize, [r for r in x.ranges if r not in (*ks, *lanes)]
    row, most = round_up(n, vlen), PACK_MAX_BYTES // x.dtype.itemsize
    whole = all(map(_is_const_rng, groups)) and _size([*groups, *lanes])*row <= most
    if not whole and (row > most or lanes or _rlen(self.lane) == 1): raise NoLanes("to store the values costs as much as the sum")
    axes = [*(groups if whole else []), *lanes]
    pos = _flat_index(axes)*row + _flat_index(ks)
    if (key:=("stored", x, *ks)) not in self.ctx.cache:
      buf = UOp.alloc((_size(axes)*row,), x.dtype, addrspace=AddrSpace.REG)
      # the short axes of a window are unrolled if it is stored again and again
      new = {k: UOp.range(_rlen(k), next(self.ctx.axis), AxisType.UPCAST if not whole and _rlen(k) <= 4 else AxisType.WEAK) for k in [*axes, *ks]}
      dst = buf if row == n else buf.after(_code(_do("zero", _at(buf, UOp.const(0, dtypes.weakint)), _size(axes)*row // vlen)))
      self.ctx.cache[key] = buf.after(_at(dst, pos.substitute(new)).store(x.substitute(new)).end(*new.values()))
    return _at(self.ctx.cache[key], pos)

  def rows(self, r:UOp, a:UOp, w:UOp, ks:list[UOp], filled:bool) -> UOp:
    """up to 6 vectors of a are held in registers and multiplied with those of w for every lane. filled: w has zeros up to a whole vector"""
    if w.op is not Ops.INDEX or any((gate:=w.src[1].get_valid()) is not _TRUE and k in gate.ranges for k in [self.lane, *ks]): raise NoLanes("w")
    w_idx, vlen, m, size = w.src[1].get_idx(), SIMD_BYTES // w.dtype.itemsize, _rlen(self.lane), w.dtype.itemsize
    if (by:=index_step(w_idx, self.lane)) is None or by % vlen or any(index_step(w_idx, k) is None for k in ks): raise NoLanes("w has no rows")
    # the innermost axes are unrolled, up to so many vectors. The others are loops, and so are those that w does not have
    at, loops, inner, most, ids = dict[UOp, UOp](), list[UOp](), list[UOp](), VEC_TILE*vlen, [next(self.ctx.axis) for _ in range(2*len(ks))]
    for k in sorted(ks, key=lambda k: abs(unwrap(index_step(w_idx, k))) or sys.maxsize):
      part = vlen if not inner and _rlen(k) % vlen == 0 else 1
      n = _factor(_rlen(k) // part, most // part)*part if index_step(w_idx, k) else 1
      i, loop = [UOp.range(x, ids.pop()) for x in (n, _rlen(k) // n)]
      at[k], most = loop*n + i, most // n
      if n > 1: inner.append(i)
      if n < _rlen(k): loops.append(loop)
    if not inner or (_size(inner) % vlen and (loops or not filled)): raise NoLanes("no whole vectors")
    a, w = _simplify(a, at), w.src[0].index(graph_rewrite(w_idx.substitute(at), sym))
    steps = graph_rewrite(self.steps(a, w, inner, each=1), pm_join, ctx=1, name="join steps")
    runs = [(*u.src[1:3], u.src[3].val, u.src[4].val, *u.src[5:7]) for u in steps.toposort(gate=lambda u: u.op is Ops.CALL)]
    if any(by != 1 or (n % vlen and not filled) or a.src[1].divides(vlen) is None for a, _, n, by, *_ in runs): raise NoLanes("a has no vectors")
    first = sums = self.temp(round_up(2*m, 4), dtypes.int32)
    if loops or gate is not _TRUE:
      zero = _do("zero", _at(sums.src[0].after(*[x for x in r.ranges if x is not self.lane]), sums.src[1]), sums.src[0].max_numel() // 4)
      first = _at(sums.src[0].after(_code(zero), *loops), sums.src[1])
    vecs, last = [(x, i) for x in runs for i in range(0, x[2], vlen)], list[UOp]()
    for c in range(cnt:=-(-len(vecs) // Q_HOLD_MAX)):
      chunk = vecs[len(vecs)*c//cnt:len(vecs)*(c+1)//cnt]
      for (ap, _, _, _, x_gate, pad), same in itertools.groupby(enumerate(chunk), lambda v: v[1][0]):
        q, (_, i) = (held:=list(same))[0]
        p = _at(ap.src[0], ap.src[1] + i)
        if x_gate is not _TRUE:
          p = _ncall("{0} ? (const void*)({1}) : (const void*)({2})", x_gate.load() if x_gate.op is Ops.INDEX else x_gate, p,
                     self.splat(int(pad.val), a.dtype, Q_HOLD_MAX*vlen), dtype=a.dtype, inline=True)
        last = [_do(_qld(q, len(held)), p, gate=gate, after=last)]
      (_, wp, *_), i = chunk[0]
      last = [_do(_qdot(first is sums and c == 0, f"s{8*size}", len(chunk), m), first, _at(wp.src[0], wp.src[1] + i),
                  (by*size - SIMD_BYTES*(len(chunk)-1)) if m > 1 else 0, gate=gate, after=last, ops=2*len(chunk)*vlen*m)]
    return sums.src[0].after(_code(*last).end(*loops)).index(self.lane*2 if m > 1 else UOp.const(0, dtypes.weakint))

  def computed(self, a:UOp, w:UOp, ks:list[UOp], gate:UOp) -> tuple[UOp, list[UOp]]:
    """a is not in memory as it is: the values that one output needs are stored first, in the order of w. All output channels share them, so without
    own the loop over these is not around it. With own the calls that store them belong to the statement with the sum"""
    ks, own = sorted(ks, key=lambda r: -abs(index_step(w.src[1].get_idx(), r) or 0)), self.lane in a.ranges
    lanes, outer = (self, ks) if own else (Lanes(self.ctx, UOp.range(self.n, next(self.ctx.axis), AxisType.UPCAST)), ks[:-1])
    if not own and _rlen(ks[-1]) % self.n != 0: raise NoLanes("a is not in memory, its rows are no vectors")
    n = 1 if own else _rlen(ks[-1]) // self.n
    row, fill = UOp.alloc((_size(outer)*n*self.n,), self.dt, addrspace=AddrSpace.REG), list[UOp]()
    for i, vals in enumerate(itertools.product(*(range(_rlen(r)) for r in outer), range(n))):
      at = {r: r.const_like(v) for r, v in zip(outer, vals)} | ({} if own else {ks[-1]: lanes.lane + vals[-1]*self.n})
      fill.append(lanes.into(_simplify(a, at), _at(row, UOp.const(i*self.n, dtypes.weakint)), gate if own else _TRUE))
    return (row.index(_flat_index([*ks, self.lane])), fill) if own else (row.after(_code(*fill)).index(_flat_index(ks)), [])

  def steps(self, a:UOp, w:UOp, ks:list[UOp], cuts:dict[int, tuple[UOp, int, UOp]]|None=None, each:int|None=None) -> UOp:
    """the sum as a chain, in which every step has the one before as its last source: `each` values of w times a vector of a, if that has the lanes,
    or times one value of a. cuts: what qsplit needs after so many steps"""
    w_idx, each, vlen, own, cuts = w.src[1].get_idx(), each or self.n, SIMD_BYTES // w.dtype.itemsize, self.lane in a.ranges, cuts or {}
    if any(index_step(w_idx, r) is None for r in ks): raise NoLanes("w")
    *outer, k = sorted(ks, key=lambda r: -abs(unwrap(index_step(w_idx, r))))
    def in_memory(at:dict[UOp, UOp], r:UOp, n:int) -> tuple[UOp, UOp|int, UOp|int, UOp, int]|None:
      """(a, w, distance of the steps, gate, pad) for n steps, None if they are not one. Only rows can have another pad value than 0"""
      if (n > 1 and index_step(w_idx, k) != each) or (la:=_load_at(a, at)) is None or (la[1] and each != 1): return None
      (gate, pad, p), first = la, self.zero | ({r: r.const_like(0)} if n > 1 else {})
      if (wp:=_at(w.src[0], w_idx.substitute(at).substitute(first))).src[1].divides(vlen) is None and each != 1: raise NoLanes("w is not aligned")
      if p.op is not Ops.INDEX: return wp, wp, int(n > 1), gate, pad
      by = 0 if n == 1 else index_step(p.src[1], r) or 0
      if (n > 1 and (by <= 0 or r in gate.ranges)) or (own and (self.lane in gate.ranges or index_step(p.src[1], self.lane) != 1)): return None
      return _at(p.src[0], p.src[1].substitute(first)), wp, by, gate, pad
    def add(acc:UOp, at:dict[UOp, UOp], v:int, n:int, pos:int) -> UOp:
      """n steps of the innermost axis from v on. If they are not one, both parts are added: they are joined again as far as that is possible"""
      r = k.replace(src=(k.src[0].const_like(n),)) if n > 1 else k.const_like(0)
      if (m:=next((c-pos for c in cuts if 0 < c-pos < n), None)) is None and (x:=in_memory(at | {k: r+v if v else r}, r, n)) is not None:
        if pos in cuts: acc = _do("qsplit", *cuts[pos], after=[acc])
        return UOp.native("vectors" if own else "values").call(*_uops([*x[:2], n, *x[2:]]), acc)
      if n == 1: raise NoLanes("a is not in memory")
      return add(add(acc, at, v, m:=m or n//2, pos), at, v+m, n-m, pos+m)
    acc = UOp.sink()
    for i, vals in enumerate(itertools.product(*(range(_rlen(r)) for r in outer))):
      acc = add(acc, {r: r.const_like(v) for r, v in zip(outer, vals)}, 0, _rlen(k), i*_rlen(k))
    return acc

# ***** a sum: n steps with the same distance `by` are joined, then every run of them gets the fastest helper for it *****

def _step(gate:UPat, acc:UPat, i:str="") -> UPat:
  names = [UPat.var("a"+i), UPat.var("w"+i), UPat.cvar("n"+i), UPat.cvar("by"+i)]
  return UPat(Ops.CALL, src=(UPat(Ops.NATIVE, name="kind"), *names, gate, UPat.cvar("pad"), acc), name="u"+i)
def _join(ctx:int, u:UOp, a:UOp, w:UOp, n:UOp, by:UOp, a1:UOp, w1:UOp, n1:UOp, by1:UOp, **_) -> UOp|None:
  """ctx: how many values of w belong to a step. A single step has no distance yet"""
  if _distance(w, w1) != n.val*ctx or (d:=_distance(a, a1)) is None: return None
  step = d if n.val == 1 else by.val
  return u.replace(src=(*u.src[:3], *_uops((n.val + n1.val, step)), *u.src[5:])) if d == n.val*step and by1.val in (0, step) else None
pm_join = PatternMatcher([
  # nothing to add. For a row of vectors the padding is a vector too
  (_step(UPat.const(False), UPat.var("acc")), lambda ctx,acc,**_: acc if ctx != 1 else None),
  (_step(UPat.var("gate"), _step(UPat.var("gate"), UPat()), "1"), _join)])
# all gates are true that can be
pm_inside = PatternMatcher([(_step(UPat.var("gate"), UPat()), lambda u,gate,**_:
  u.replace(src=(*u.src[:5], _TRUE, *u.src[6:])) if gate.op is not Ops.CONST else None)])

def _mac(ctx:Lanes, u:UOp, helper:Helper|str, *more:UOp|int) -> UOp:
  return _do(helper, *u.src[1:3], *more, gate=u.src[5], after=u.src[7:], ops=2*ctx.n*u.src[3].val)
def _mac_groups(ctx:Lanes, u:UOp, a:UOp, n:int) -> UOp|None:
  if (g:=next((g for g in (ctx.n, ctx.n//2) if n % g == 0 and a.src[1].divides(g) is not None), None)) is None: return None
  return _mac(ctx, u, _qrow(g, n//g, ctx.wide)) if n//g <= 2 else _mac(ctx, u, _qrow(g, None, ctx.wide), n//g)
def _run(kind:str) -> UPat: return _is_code(kind, UPat.var("a"), UPat(), UPat.cvar("n"), UPat.cvar("by"), allow_any_len=True, name="u")
pm_mac = PatternMatcher([
  # a vector of a for every step: all are aligned, or at any address
  (_run("vectors"), lambda ctx,u,a,n,by: _mac(ctx, u, _qtaps(n.val, ctx.wide), by.val*ctx.size)
   if by.val % ctx.n == 0 and a.src[1].divides(ctx.n) is not None else None),
  (_run("vectors"), lambda ctx,u,a,n,by: _mac(ctx, u, "qtapsu"+ctx.kind, by.val*ctx.size, n, ctx.used(ctx.size))),
  # a value of a for every step: they are next to each other, in aligned groups or at any address, or apart
  (_run("values"), lambda ctx,u,a,n,by: _mac_groups(ctx, u, a, n.val) if by.val == 1 else None),
  (_run("values"), lambda ctx,u,a,n,by: _mac(ctx, u, _qrowu(n.val, ctx.wide)) if by.val == 1 and n.val > 2 else None),
  (_run("values"), lambda ctx,u,a,n,by: _mac(ctx, u, _qcol(bool(n.val % 2), ctx.wide), (n.val-1) // 2, by.val*ctx.size)),
])

# ***** where a selected vector goes: put(dst, v, gate) stands for dst = v where gate *****

def _put(dst:UOp, v:UOp, gate:UOp) -> UOp: return UOp.native("put").call(dst, v, gate)
def _put_pool(ctx:Lanes, dst:UOp, gate:UOp, *steps:UOp) -> UOp:
  dst = _do("vcopy", dst, ctx.splat(ctx.lo), gate=gate)
  for cond, x in zip(steps[::2], steps[1::2]):
    if (g:=_and(gate, cond)) is not _FALSE: dst = _do("vmax"+ctx.kind, dst, dst, ctx.value(x, g), gate=g)
  return dst
def _put_muls(ctx:Lanes, dst:UOp, gate:UOp, add:UOp, shift:UOp, *factors:UOp) -> UOp:
  acc, muls = ctx.start(dst, ctx.packed([add]), gate), [ctx.value(x, gate) for x in factors]
  for a, b in zip(muls[::2], muls[1::2]): acc = _do(_qtaps(1, ctx.wide), a, b, 0, gate=gate, after=[acc], ops=2*ctx.n)
  return _do("qout"+ctx.kind, dst, shift, gate=gate, after=[*muls, acc])
def _is_put(v:UPat) -> UPat: return UPat(Ops.CALL, src=(UPat.native("put"), UPat.var("dst"), v, UPat.var("gate")))
pm_put = PatternMatcher([
  (UPat(Ops.CALL, src=(UPat.native("put"), UPat.var("dst"), UPat(), UPat.const(False))), lambda dst: dst),
  (_is_put(_is_code("if", UPat.var("c"), UPat.var("a"), UPat.var("b"))), lambda dst,gate,c,a,b:
   _put(_put(dst, a, _and(gate, c)), b, _and(gate, c.logical_not()))),
  (_is_put(_is_code("pool", name="v", allow_any_len=True)), lambda ctx,dst,gate,v: _put_pool(ctx, dst, gate, *v.src[1:])),
  (_is_put(_is_code("muls", name="v", allow_any_len=True)), lambda ctx,dst,gate,v: _put_muls(ctx, dst, gate, *v.src[1:])),
  (_is_put(_is_code("dot", name="v", allow_any_len=True)), lambda ctx,dst,gate,v: ctx.dot(dst, gate, v.src[1].val, v.src[2], v.src[3:])),
  # any other name is a helper
  (_is_put(UPat.any(_is_code("splat", UPat()), UPat(Ops.INDEX)).named("v")), lambda ctx,dst,gate,v: _do("vcopy", dst, ctx.value(v, gate), gate=gate)),
  (_is_put(UPat(Ops.CALL, name="v")), lambda ctx,dst,gate,v: _do(v.src[0].arg.code, dst, *[ctx.value(x, gate) for x in v.src[1:]], gate=gate)),
])

# ***** which instruction calculates a vector: vec(u) stands for the values of u for consecutive lanes, saturated. Every rule replaces it by an
# instruction, and by the vec of what that needs. An expression has no vectors if a vec is left at the end *****

def _vec(u:UOp) -> UOp: return UOp.native("vec").call(u)
def _is_vec(*src:UPat, op:Ops|tuple[Ops, ...]|None=None, dtype=None, name:str="u", **kwargs) -> UPat:
  return UPat(Ops.CALL, src=(UPat.native("vec"), UPat(op, dtype, src or None, name=name, **kwargs)))
def _sel(code:str, *args:UOp|int) -> UOp:
  """a selected vector: a helper that writes it, or one of the other kinds that pm_put has. The arguments are vectors, pointers and numbers"""
  return UOp.native(code).call(*_uops(args))

def _strip(u:UOp) -> UOp:
  """without casts that change nothing: what is left is int8 or int16, or wider and saturated"""
  while u.op is Ops.CAST and u.dtype in dtypes.sints and u.src[0].dtype in dtypes.sints and \
        u.dtype.min <= (b:=value_bounds(u.src[0]))[0] and b[1] <= u.dtype.max: u = u.src[0]
  return u

def _vec_const(ctx:Lanes, u:UOp) -> UOp|None:
  if (c:=_cval(u)) is None or (u.dtype == dtypes.uint8 and ctx.n != LANES): return None
  return _sel("splat", c - 256 if u.dtype == dtypes.uint8 and c > 127 else max(ctx.lo, min(ctx.hi, c)))

def _vec_load(ctx:Lanes, u:UOp) -> UOp|None:
  buf, idx, valid = u.src[0], u.src[1].get_idx(), u.src[1].get_valid()
  if valid is not _TRUE:
    return None if ctx.lane in valid.ranges else _sel("if", valid.logical_not(), _vec(u.const_like(0)), _vec(buf.index(idx)))
  if ctx.lane not in idx.ranges: return _sel(f"vdup{ctx.kind}", u) if u.dtype == ctx.dt else None
  if index_step(idx, ctx.lane) != 1: return None
  p = _at(buf, idx.substitute(ctx.zero))
  if u.dtype.itemsize != ctx.dt.itemsize: return _sel("vext" if u.dtype == dtypes.int8 else "vextu", p)
  return p if p.src[1].divides(ctx.n) is not None else _sel("vget", p, ctx.used(ctx.dt.itemsize))

def _vec_table(ctx:Lanes, buf:UOp, x:UOp) -> UOp|None:
  """buf[(x + add) >> shift]"""
  if ctx.n == LANES: return None
  shift = add = 0
  while x.op is Ops.CAST: x = x.src[0]
  if x.op in (Ops.SHR, Ops.DIV, Ops.TRUNCDIV) and (c:=_cval(x.src[1])) is not None and c > 0:
    if x.op is not Ops.SHR and (c & (c-1) or value_bounds(x.src[0])[0] < 0): return None
    x, shift = x.src[0], c if x.op is Ops.SHR else c.bit_length() - 1
  if x.op is Ops.ADD and (c:=_cval(x.src[1])) is not None: x, add = x.src[0], c
  if shift == 0 or add % (half:=1 << (shift-1)) != 0 or buf.max_numel() > 1 << 14 or not ctx.fits(x): return None
  return _sel("vlut16", _at(buf, UOp.const(0, dtypes.weakint)), _vec(x), _sel("splat", add // half), _sel("splat", 1), shift-1)

def _vec_minmax(ctx:Lanes, op:str, a:UOp, b:UOp) -> UOp:
  if _cval(a) is not None: a, b = b, a
  if (c:=_cval(b)) is not None and (c <= ctx.lo if op == "vmax" else c >= ctx.hi): return _vec(a)  # saturated anyway
  return _sel(op + ctx.kind, _vec(a), _vec(b))

def _vec_pool(ctx:Lanes, u:UOp) -> UOp|None:
  """the maximum of a window, step by step: the steps are pairs of a gate and a vector"""
  if not all(map(_is_const_rng, u.src[1:])): return None
  steps: list[UOp] = []
  for vals in itertools.product(*(range(_rlen(r)) for r in u.src[1:])):
    x, g = _simplify(u.src[0], {r: r.const_like(v) for r, v in zip(u.src[1:], vals)}), _TRUE
    while x.op is Ops.WHERE and ctx.lane not in x.src[0].ranges and (c:=_cval(x.src[2])) is not None and c <= ctx.lo:
      x, g = x.src[1], _and(g, x.src[0])
    if (c:=_cval(x)) is None or c > ctx.lo: steps += [g, _vec(x)]
  return _sel("pool", *steps)

def _vec_sum(ctx:Lanes, u:UOp) -> UOp|None:
  """(a dot product + rest) >> shift, or (a*b + c*d + .. + add) >> shift"""
  if ctx.lane not in u.ranges or (u.dtype == dtypes.int64 and ctx.n == LANES): return None
  acc, shift = (u.src[0], _cval(u.src[1])) if u.op is Ops.SHR else (u, 0)
  fits = None
  if acc.op is Ops.CALL and acc.src[0].arg.code[0] == "fits": fits, acc = acc.src
  if shift is None or not 0 <= shift < (LANE_BITS if ctx.n == LANES else 32): return None
  sums, rest = partition(graph_rewrite(acc, sym).split_uop(Ops.ADD), lambda x: x.op is Ops.REDUCE)
  if sums: return _sel("dot", shift, sums[0] if fits is None else fits.call(sums[0]), *rest) if len(sums) == 1 else None
  consts, terms = partition(rest, lambda t: _cval(t) is not None)
  add, factors, most = sum(unwrap(_cval(c)) for c in consts), [], 0
  for t in terms:
    a, b = t.src if t.op is Ops.MUL else (t.src[0], UOp.const(1 << c, dtypes.int32)) if t.op is Ops.SHL and (c:=_cval(t.src[1])) is not None else \
           (t, UOp.const(1, dtypes.int32))
    most += max(abs(i*j) for i in value_bounds(a) for j in value_bounds(b))
    if _cval(a) is not None: a, b = b, a
    n, c = 1, _cval(b)
    while c is not None and not ctx.lo <= c <= ctx.hi and c % 2 == 0: n, c = n * 2, c // 2
    if n > 4 or (c is not None and not ctx.lo <= c <= ctx.hi): return None  # a large factor
    if not ctx.fits(a) or (c is None and not ctx.fits(b)): return None
    factors += [_vec(a), _vec(b if c is None else UOp.const(c, dtypes.int32))] * n
  return _sel("muls", add, shift, *factors) if most + abs(add) <= ctx.limit(u) else None

_INT, _A, _B = (*dtypes.sints, dtypes.uint8), UPat.var("a"), UPat.var("b")
pm_vec = PatternMatcher([
  (_is_vec(op=Ops.CAST), lambda u: _vec(x) if (x:=_strip(u)) is not u else None),
  # int8 vectors have the bits of uint8 values, int16 vectors would need the values
  (_is_vec(UPat.var("x", (dtypes.int8, dtypes.uint8)), op=Ops.BITCAST), lambda ctx,u,x: _vec(x) if ctx.n == LANES else None),
  (_is_vec(op=(Ops.CONST, Ops.CAST)), _vec_const),
  # the same condition for all lanes
  (_is_vec(UPat.var("c"), _A, _B, op=Ops.WHERE, dtype=_INT), lambda ctx,u,c,a,b:
   _sel("if", c, _vec(a.cast(u.dtype)), _vec(b.cast(u.dtype))) if ctx.lane not in c.ranges else None),
  # memory
  (_is_vec(op=Ops.INDEX, dtype=(dtypes.int8, dtypes.uint8, dtypes.int16)), _vec_load),
  (_is_vec(UPat.var("buf"), UPat.var("x", dtypes.uint8).cast(), op=Ops.INDEX, dtype=(dtypes.int8, dtypes.uint8)), lambda ctx,u,buf,x:
   _sel("vlut" if ctx.n == LANES else "vlutx", ctx.once("vwide", 256, _at(buf, UOp.const(0, dtypes.weakint))), _vec(x))
   if (ctx.n == LANES or u.dtype == dtypes.int8) and buf.max_numel() == 256 else None),
  (_is_vec(UPat.var("buf"), UPat.var("x"), op=Ops.INDEX, dtype=dtypes.int16), lambda ctx,u,buf,x: _vec_table(ctx, buf, x)),
  # the vectors are signed: uint8 values are only copied and selected
  (_is_vec(_A, _B, op=Ops.MAX, dtype=dtypes.sints), lambda ctx,u,a,b: _vec_minmax(ctx, "vmax", a, b)),
  (_is_vec(_A < _B, _A, _B, op=Ops.WHERE, dtype=dtypes.sints), lambda ctx,u,a,b: _vec_minmax(ctx, "vmin", a, b)),
  (_is_vec(UPat((Ops.CMPEQ, Ops.CMPNE), src=(UPat.var("c", dtypes.bool), UPat.cvar("k").or_casted()), name="eq"), _A, _B, op=Ops.WHERE, dtype=_INT),
   lambda u,eq,c,k,a,b: _vec(c.where(b, a) if bool(k.val) is (eq.op is Ops.CMPNE) else c.where(a, b))),
  (_is_vec(UPat.var("x") < UPat.var("y"), _A, _B, op=Ops.WHERE, dtype=_INT), lambda ctx,u,x,y,a,b:
   _sel(f"vsel{ctx.kind}", *[_vec(v) for v in (x, y, a.cast(u.dtype), b.cast(u.dtype))])
   if all((_cval(v) is not None or v.dtype in dtypes.ints) and ctx.fits(v) for v in (x, y)) else None),
  (_is_vec(op=Ops.REDUCE, dtype=dtypes.sints, arg=(Ops.MAX, 0)), _vec_pool),
  (_is_vec(op=(Ops.SHR, Ops.ADD, Ops.MUL, Ops.SHL, Ops.CALL), dtype=(dtypes.int32, dtypes.int64)), _vec_sum),
])

def _vec_prelu(ctx:Lanes, u:UOp, x:UOp, half:UOp, shift:UOp, a:UOp, b:UOp, pos:UOp) -> UOp|None:
  """x < 0 ? (x*a + half) >> shift : x, or 2*x"""
  if x not in (a, b) or half.val != (1 << shift.val) >> 1 or -half.val < ctx.lo: return None
  if pos is not x and pos is not _sel("muls", 0, 0, x, _sel("splat", 2)): return None
  return _sel(f"vprelu{'2'*(pos is not x)}{ctx.kind}", x, b if a is x else a, _sel("splat", -half.val), shift.val)
pm_vec_fused = PatternMatcher([
  (UPat(Ops.CALL, src=(UPat.any(UPat.native("vsel"), UPat.native("vsel16")), UPat.var("x"), _is_code("splat", UPat.const(0)),
                       _is_code("muls", *map(UPat.cvar, ("half", "shift")), *map(UPat.var, ("a", "b"))), UPat.var("pos")), name="u"), _vec_prelu),
])

def _load_at(x:UOp, at:dict[UOp, UOp]) -> tuple[UOp, int, UOp]|None:
  """x with some axes fixed, as (gate, pad, pointer): it is the pad value where the gate is false. None if it is anything else"""
  x = _simplify(x, at)
  if x.op is Ops.CONST: return UOp.const(False), int(x.val), x
  if (m:=next(iter(UPat.any(_LOAD, UPat.var("gate").where(_LOAD, _PAD)).match(x, {})), None)) is None: return None
  return m.get("gate", _TRUE), int(m["pad"].val) if "pad" in m else 0, _at(m["buf"], m["idx"])

def lane_count(x:UOp) -> int:
  """int8 values are calculated 16 at a time. With an int16 value anywhere, also as the output, all are int16"""
  return 8 if any(u.op is Ops.INDEX and u.dtype == dtypes.int16 for u in x.toposort()) else LANES

def _lanes(ctx:LayoutCtx, rngs:Iterable[UOp]) -> Lanes|None:
  """one of the axes has the steps for a vector, or none if there is only one. The calls are not expanded: all other axes have to be loops"""
  return None if len(up:=_const_rngs(AxisType.UPCAST, rngs)) > 1 else Lanes(ctx, up[0] if up else UOp.range(1, next(ctx.axis)))

def _lane_store(ctx:LayoutCtx, end:UOp, o:UOp, x:UOp) -> UOp|None:
  """a whole kernel: 16 steps of the axis that is consecutive in the output, or 8 if it calculates with int16"""
  x, idx, valid = graph_rewrite(x, sym), o.src[1].get_idx(), graph_rewrite(o.src[1].get_valid(), sym)
  if (lanes:=_lanes(ctx, end.src[1:])) is None or _rlen(lanes.lane) != lane_count(end) or index_step(idx, lane:=lanes.lane) != 1: return None
  # an axis that is no multiple of 16 was padded, its last vector is only valid in part
  part, rest = partition(valid.split_uop(Ops.AND), lambda g: lane in g.ranges)
  if part:
    if len(part) != 1 or part[0].op is not Ops.CMPLT or index_step(part[0].src[0], lane) != 1 or lane in part[0].src[1].ranges: return None
    lanes.count = graph_rewrite((part[0].src[1] - part[0].src[0].substitute(lanes.zero)).cast(dtypes.int32).minimum(lanes.n), sym)
    x = graph_rewrite(x.substitute({part[0]: _TRUE}), sym)
  if o.dtype == dtypes.uint8 and x.op is Ops.BITCAST: x = x.src[0]  # only the bits are stored
  gate, dst, same = graph_rewrite(_TRUE.uand(*rest), sym), _at(o.src[0], idx.substitute(lanes.zero)), o.dtype.itemsize == lanes.dt.itemsize
  whole = lanes.count is None and same and dst.src[1].divides(lanes.n) is not None
  try: fill = lanes.into(x, t:=dst if whole else lanes.temp(), gate)
  except NoLanes: return None
  if not whole: fill = _do("vput" if same else "vnarrow", dst, t, lanes.used(o.dtype.itemsize), gate=gate, after=[fill])
  return _code(fill).end(*[r for r in end.src[1:] if r is not lane]) if _is_do(fill) else None

def _lane_value(ctx:LayoutCtx, u:UOp, lower:Callable[[Lanes, UOp], UOp]) -> UOp|None:
  """a value in any other kernel"""
  if (lanes:=_lanes(ctx, u.ranges)) is None: return None
  try: return lower(lanes, u).cast(u.dtype)
  except NoLanes: return None

_STORE = UPat(Ops.END, src=(UPat(Ops.STORE, src=(UPat(Ops.INDEX, (dtypes.int8, dtypes.uint8, dtypes.int16), name="o"), UPat.var("x"))),),
              allow_any_len=True, name="end")
_SAT = UPat(Ops.SHR, (dtypes.int32, dtypes.int64)).maximum(UPat.cvar())
pm_lane_store = PatternMatcher([(_STORE, _lane_store)])
_SUM = UPat(Ops.REDUCE, dtypes.int32, arg=(Ops.ADD, 0), name="u")
pm_lane_value = PatternMatcher([
  (_SUM, lambda ctx,u: _lane_value(ctx, u, Lanes.total)),
  ((UPat.cvar("hi") < _SAT).where(UPat.cvar("hi"), _SAT).named("u"), lambda ctx,u,hi: _lane_value(ctx, u, Lanes.clamped))])
pm_lane_exact = PatternMatcher([(_SUM, lambda ctx,u: _lane_value(ctx, u, Lanes.exact))])

def _layout_ctx(sink:UOp) -> LayoutCtx:
  return LayoutCtx({}, itertools.count(max((u.axis_id[0] for u in sink.toposort() if u.op is Ops.RANGE), default=-1) + 1))

def _lower_pie(sink:UOp) -> UOp:
  ctx = _layout_ctx(sink)
  # from the outside to the inside: a value in one of these can be another one
  sink = graph_rewrite(sink, pm_lane_store + pm_lane_value + pm_lane_exact, ctx=ctx, bottom_up=True, name="lanes")
  return graph_rewrite(sink, pm_forget_fits, name="no lanes")

# ***** Scheduler policy (owned by ESP32S3Renderer, zero leakage into core heuristic.py) *****

def _apply_multicore(k):
  if (nc:=k.ren.global_max[0]) <= 1: return k
  if prod(s for s in k.full_shape if isinstance(s, int)) < MULTICORE_MIN_WORK: return k
  if not k.ast.src or not all(s.op is Ops.END for s in k.ast.src): return k
  ends = [s.src[1:] for s in k.ast.src]
  shared = [i for i in k.upcastable_dims() if all(k.rngs[i] in e for e in ends)]
  even = [i for i in shared if k.full_shape[i] % nc == 0]
  if even:
    axis = min(even, key=lambda i: (any(k.rngs[i] in b.src[1].ranges and not any(k.rngs[j] in b.src[1].ranges for j in even if j != i)
                                        for b in k.bufs[1:]), i))
    k.apply_opt(Opt(OptOps.SPLIT, axis, (nc, AxisType.GLOBAL, True)))
  elif (odd:=[i for i in shared if k.full_shape[i] >= 3]):
    # Pad the largest shared odd outer axis up to a multiple of nc so odd shapes still split across both cores
    axis = max(odd, key=lambda i: (k.full_shape[i], -i))
    tk = k.copy()
    try:
      tk.apply_opt(Opt(OptOps.PADTO, axis, nc))
      tk.apply_opt(Opt(OptOps.SPLIT, axis, (nc, AxisType.GLOBAL, True)))
      return tk
    except KernelOptError: pass
  return k

def _nbytes(x:UOp) -> int: return x.src[0].max_numel() * x.src[0].dtype.itemsize
def _tile_dcache(k):
  """What every step of the outermost loop reads again, like the weights for every pixel or the values of an attention, has to stay in the data
  cache. If it is too large, as many steps of its first loop as fit are done for all steps of the loops before it, then the next ones. These read a
  large input again each time, so they go over a block of it that stays in the cache too, together with all the weights if these are few"""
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
  block = max(fit, key=lambda b: (prod(b), b[-1]), default=())
  tile = max(d for d in steps[at] if d == 1 or own[at] * d <= DCACHE_BYTES * sizes[at])
  try:
    for r, n in [*zip(outer, block), *(zip(outer[at+1:], sizes[at+1:]) if block else ()), (outer[at], tile)]:
      if n > 1: tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(r), (n, AxisType.LOOP)))
    if not block:
      for aa, bb in reversed(list(itertools.pairwise(axes[:at+1]))): tk.apply_opt(Opt(OptOps.SWAP, aa, bb))
  except KernelOptError: return k
  return tk

def _out_step(k, r:UOp) -> int: return abs(index_step(k.ast.src[0].src[0].src[0].src[1].get_idx(), r) or 0)

def lane_axes(k) -> list[tuple[PatternMatcher, UOp|None, int]]:
  """The axes that can have the vectors, the best one first, as (rules, axis, steps): 16 steps at a time, or 8 with int16 values, for a kernel that is
  one store, or for a sum in it. An exact sum of products can have any number of them, also only one"""
  n, uops = lane_count(k.ast), k.ast.toposort()
  def inner_first(*ops:Ops) -> list[UOp]:
    return dedup([r for op in ops for u in uops if u.op is op and u.dtype in (dtypes.int32, dtypes.int64)
                  for r in reversed(_const_rngs(AxisType.WEAK, u.ranges))])
  axes: list[tuple[PatternMatcher, UOp|None, int]] = []
  if len(k.ast.src) == 1 and _STORE.match(k.ast.src[0], {}):
    axes += [(pm_lane_store, r, n) for r in _const_rngs(AxisType.WEAK, k.ast.src[0].src[1:]) if _out_step(k, r) == 1 and _rlen(r) > n // 4]
  axes += [(pm_lane_value, r, n) for r in inner_first(Ops.REDUCE, Ops.WHERE) if _rlen(r) % n == 0]
  return axes + [(pm_lane_exact, r, m) for r in inner_first(Ops.REDUCE) if (m:=_factor(_rlen(r), LANES)) > 1] + [(pm_lane_exact, None, 1)]

def split_lane(k, pm:PatternMatcher, lane:UOp|None, m:int):
  """k with the steps for a vector as an axis of their own, None if the rules lower nothing then"""
  tk = k.copy()
  if lane is not None:
    i = k.rngs.index(lane)
    if _rlen(lane) % m != 0: tk.apply_opt(Opt(OptOps.PADTO, i, m))
    tk.apply_opt(Opt(OptOps.SPLIT, i, (m, AxisType.UPCAST)))
  tk.ast = graph_rewrite(tk.ast, sym, name="lanes")
  return tk if any(pm.rewrite(x, ctx=_layout_ctx(tk.ast)) is not None for x in tk.ast.toposort()) else None

def _in_output_order(k):
  """the output is written consecutively"""
  for i, x in enumerate(loops:=k.upcastable_dims()):
    if (y:=max(loops[i:], key=lambda j: _out_step(k, k.rngs[j]))) != x: k.apply_opt(Opt(OptOps.SWAP, x, y))
  return k

def _optimize_esp32s3(k):
  k = k.copy()
  k.ast = graph_rewrite(k.ast, pm_narrow_gate, name="narrow gates")
  for pm, lane, m in lane_axes(k):
    if (tk:=split_lane(k, pm, lane, m)) is None: continue
    return _apply_multicore(_tile_dcache(_in_output_order(tk) if pm is pm_lane_store else tk))
  k.ast = graph_rewrite(k.ast, pm_forget_fits, name="no lanes")
  return _apply_multicore(hand_coded_optimizations(k if k.reduceops else _in_output_order(k)))

# Programmatically derive _RINT and _FLOOR from UOp.round() and floor() (single source of truth, tracks elementwise.py automatically)
def _uop_to_upat(u:UOp, vmap:dict[UOp, UPat]) -> UPat:
  if u in vmap: return vmap[u]
  if u.op is Ops.CONST: return UPat.const(u.arg, u.dtype)
  return UPat(u.op, u.dtype, src=tuple(_uop_to_upat(s, vmap) for s in u.src), arg=u.arg)

_VX = UOp.variable("_esp_rx", -1e9, 1e9, dtypes.float32)
_RINT, _FLOOR = [_uop_to_upat(graph_rewrite(u, sym), {_VX: UPat.var("x", dtypes.float32)}) for u in (_VX.round(), _VX.floor())]
_RINT_GATE = UPat(_RINT.op, dtypes.float32, src=tuple(UPat(s.op) for s in unwrap(_RINT.src)[0]), name="w")
def _float_call(name:str, x:UOp) -> UOp: return _ncall(f"__esp32s3_{name}({{0}})", x, helpers=[_HELPERS[name]], dtype=dtypes.float32)
def _rounded(kind:str) -> UOp: return _float_call(f"{kind}f", _VX)
def _clamped(kind:str) -> UPat:
  """a value that is rounded to an integer by a helper, clamped, and cast to int8 or int16: there are instructions for this"""
  call = UPat(Ops.CALL, src=(UPat(Ops.NATIVE, arg=_rounded(kind).body.arg), UPat.var("x")), name="call")
  least = (UPat.any(call, call + UPat.cvar("c")).named("v") < UPat.cvar("lo")).where(UPat.cvar("lo"), UPat.var("v"))
  return (UPat.cvar("hi") < least).where(UPat.cvar("hi"), least).cast(_I_OP, name="out")

def _round_clamp(call:UOp, x:UOp, lo:UOp, hi:UOp, v:UOp, out:UOp, c:UOp|None=None) -> UOp|None:
  if not all(float(u.arg).is_integer() for u in (lo, hi, c) if u is not None): return None
  lo_i, hi_i, c_i = int(lo.arg), int(hi.arg), 0 if c is None else int(c.arg)
  if not out.dtype.min <= lo_i <= hi_i <= out.dtype.max or abs(c_i) >= 1<<21: return None
  h = _to_int("rint" if call.body.arg == _rounded("rint").body.arg else "floor", out.dtype, lo_i, hi_i)
  return _ncall(f"__esp32s3_{h.name}({{0}}, {c_i})", x, helpers=[h], dtype=out.dtype)

pm_floor = PatternMatcher([(_FLOOR, lambda x: _float_call("floorf", x)), (_clamped("floor"), _round_clamp)])
def _trunc(x:UOp) -> UOp:
  """to an int and back, with the sign of x also for 0. From 2**23 on (the bits 0x4b000000) every float is an integer, or inf or nan"""
  u, sign = x.bitcast(dtypes.uint32), UOp.cconst(1 << 31, dtypes.uint32)
  whole = x.cast(dtypes.int32).cast(dtypes.float32).bitcast(dtypes.uint32) | (u & sign)
  return ((u & UOp.cconst((1 << 31) - 1, dtypes.uint32)) < UOp.cconst(0x4b000000, dtypes.uint32)).where(whole.bitcast(dtypes.float32), x)
pm_trunc = PatternMatcher([(UPat(Ops.TRUNC, src=(UPat.var("x"),)), _trunc)])

def _turns(uops:list[UOp]) -> list[UOp]:
  """The loops that start where the last one of them stopped, in this kernel or in the one before: what was used last is still in the data cache.
  They are outermost or read a buffer again for every step of the loop around them, and use more than the cache keeps. Not loops with many small
  steps: to calculate the addresses in both directions takes some 25 cycles for each"""
  nest, ret, uses = list[UOp](), list[UOp](), dict[UOp, set[UOp]]()
  if any(u.op is Ops.PARAM and u.addrspace is AddrSpace.ALU for u in uops): return ret  # one row of a kernel, the next one is another kernel's
  for u in uops:
    if u.op is Ops.INDEX and u.src[0].buf_uop.op is Ops.PARAM:
      rngs = {r for x in UOp.sink(u.src[1]).toposort(lambda x: x.op is not Ops.RANGE) for r in x.src if r.op is Ops.RANGE}
      uses[u.src[0].buf_uop] = uses.get(u.src[0].buf_uop, set()) | rngs
  for u in uops:
    if u.op in {Ops.END, Ops.BACKEDGE}: nest.pop()
    if u.op is not Ops.RANGE: continue
    if _rlen(u) <= TURN_MAX and all(r.src[0].vmin == r.src[0].vmax for r in (u, *nest)) and \
       any(u in ls and not ls & {*nest[-1:]} for ls in uses.values()) and \
       sum(b.max_numel() * b.dtype.itemsize // prod(_rlen(r) for r in nest if r in ls) for b, ls in uses.items() if ls & {u, *nest}) > DCACHE_BYTES:
      ret = [*[r for r in ret if r not in nest[:1]], u]
    nest.append(u)
  return ret

class ESP32S3Renderer(ClangRenderer):
  has_shared, packed_args, supports_float4, view_align = False, False, False, SIMD_BYTES
  code_for_workitem = {"g": lambda x: f"__gidx{x}"}
  code_for_op = {k: v for k, v in ClangRenderer.code_for_op.items() if k not in (Ops.SQRT, Ops.TRUNC)}
  string_rewrite = PatternMatcher([(UPat(Ops.RANGE, name="x"), lambda ctx,x: None if x not in ctx.turns else
    f"for (int {ctx[x]}_by = (__turn ^= 1) ? 1 : -1, {ctx[x]} = {ctx[x]}_by > 0 ? 0 : {_rlen(x)-1}; (unsigned){ctx[x]} < {_rlen(x)}; "
    f"{ctx[x]} += {ctx[x]}_by) {{")]) + TCCRenderer.string_rewrite
  pre_expand_matcher = PatternMatcher([
    (UPat(Ops.REDUCE, arg=(Ops.ADD, 0), src=(UPat(Ops.REDUCE, arg=(Ops.ADD, 0), name="inner"),), allow_any_len=True, name="outer"),
     lambda inner, outer: inner.replace(src=inner.src + outer.src[1:]) if inner.dtype == outer.dtype else None),
    (UPat(Ops.SINK, name="sink"), _lower_pie),
  ])
  extra_matcher = pm_narrow_uint + PatternMatcher([
    (_RINT_GATE, lambda w: next((_float_call("rintf", m["x"]) for m in _RINT.match(w, {})), None)),
    (_clamped("rint"), _round_clamp),
    # after the rules above: round() is made of floor() and trunc()
    (UPat(Ops.SINK, name="sink"), lambda sink: graph_rewrite(graph_rewrite(sink, pm_floor), pm_trunc)),
  ])

  def __init__(self, target:Target):
    from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler
    self.target = target
    cores = target.get("cores", 1 if ",1c" in target.arch else getenv("ESP32S3_CORES", 2))
    self.global_max = (max(1, min(2, cores)), 0, 0)
    self.suffix = f"{'MOCK_' if target.interface == 'MOCK' else ''}{self.global_max[0]}c"
    if target.get("aot", 0): self.kernel_typedef = "static __attribute__((noinline)) void"
    self.compiler = Compiler() if target.device == "NULL" else ESP32S3Compiler()

  @staticmethod
  def slow_to_repeat(x):
    # float code takes much longer than a load, and with int8 values from int16 ones a kernel would have half the lanes
    uops = x.toposort(gate=lambda u: u.op in GroupOp.Elementwise|GroupOp.Movement)
    return x.dtype == dtypes.int8 and any(s.dtype == dtypes.int16 for u in uops for s in u.src) or \
      any(u.op in GroupOp.ALU and u.dtype in dtypes.floats and not u.is_virtual for u in uops)
  def prepare_model(self, linear, inputs):
    from tinygrad.renderer.esp32s3_model import prepare_model  # needs numpy
    return prepare_model(self, linear, inputs)
  def optimize(self, k): return _optimize_esp32s3(k)

  def supported_dtypes(self):
    return Renderer.supported_dtypes(self) - {*dtypes.fp8s, dtypes.bfloat16, dtypes.half, dtypes.double, dtypes.long, dtypes.ulong}

  def render_buffer(self, x:UOp):
    # GCC puts arrays between the stack pointer and the registers that it spills, and a load only reaches the first 1020 bytes
    if (size:=x.max_numel() * x.dtype.itemsize) >= 1024:
      return f"{self._render_dtype(x.dtype)} *{self[x]} = __builtin_alloca_with_align({size}, {SIMD_BYTES*8});"
    return super().render_buffer(x)[:-1] + " __attribute__((aligned(16)));"

  def _render(self, uops:list[UOp]):
    self.turns = _turns(uops)
    return super()._render(uops)

  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None) -> str:
    hdr = [*(prefix or []), *(qemu_code(h) if self.target.interface == "MOCK" else h.code for h in called_helpers(uops))]
    # all kernels of a model have one variable, but not if they run on two cores
    if self.turns and self.target.get("aot", 0) and self.global_max[0] == 1: hdr.append("static int __turn;")
    elif self.turns: kernel = ["  int __turn = 0;", *kernel]
    self.extra_args = ["int __gidx0"] if any(u.op is Ops.SPECIAL for u in uops) else []
    return super().render_kernel(function_name, kernel, bufs, uops, hdr or None)

  def _render_entry(self, function_name:str, bufs:list[tuple[str, tuple[UOp, bool]]]) -> str:
    if self.target.get("aot", 0): return ""
    a = ", ".join([*(f"*(const {self.render_dtype(u.dtype)}*)(const void*)&a[{i}]" if u.addrspace is AddrSpace.ALU
                     else f"(void*)(unsigned int)a[{i}]" for i, (_, (u, _)) in enumerate(bufs)),
                   *(["gidx0"] if self.extra_args else [])])
    return (f'#ifdef TINYGRAD_ESP32S3_ENTRY\n__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int gidx0) {{ '
            f'(void)gidx0; {function_name}({a}); }}\n#endif')

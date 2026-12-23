import itertools, re, sys
from dataclasses import replace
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

# On-demand freestanding C/Xtensa helpers (no libm/libc; volatile prevents GCC from folding rintf)
_HELPERS: dict[str, tuple[str, str]] = {
  "rintf": ("float __esp32s3_rintf(float x)",
    "if (!(__builtin_fabsf(x) < 8388608.0f)) return x;\n"
    "  float t = __builtin_copysignf(8388608.0f, x);\n"
    "  volatile float y = x + t;\n"
    "  return __builtin_copysignf(y - t, x);"),
  "floorf": ("float __esp32s3_floorf(float x)",
    "if (!(__builtin_fabsf(x) < 8388608.0f)) return x;\n"
    '  int r;\n  __asm__("floor.s %0, %1, 0" : "=r"(r) : "f"(x));\n'
    "  return __builtin_copysignf((float)r, x);"),
  # 16 sums of a and add in the format that qinit loads: 8 lanes of 20 bits are 16 and 4 bytes
  "qbias": ("void __esp32s3_qbias(unsigned *o, const int *a, int add)",
    "for (int h = 0; h < 2; h++, a += 8) {\n"
    "    unsigned " + ", ".join(f"v{i} = a[{i}] + add" for i in range(8)) + ";\n"
    "    o[4*h] = (v0 & 0xfffffu) | v1 << 20; o[4*h+1] = (v1 >> 12 & 0xffu) | (v2 & 0xfffffu) << 8 | v3 << 28;\n"
    "    o[4*h+2] = (v3 >> 4 & 0xffffu) | v4 << 16; o[4*h+3] = (v4 >> 16 & 0xfu) | (v5 & 0xfffffu) << 4 | v6 << 24;\n"
    "    o[8+h] = (v6 >> 8 & 0xfffu) | v7 << 12;\n  }"),
  # the same for 8 sums: 4 lanes of 40 bits
  "qbias16": ("void __esp32s3_qbias16(unsigned *o, const int *a, int add)",
    "for (int h = 0; h < 2; h++, a += 4) {\n"
    "    unsigned l[4], u[4];\n"
    "    for (int i = 0; i < 4; i++) { long long x = (long long)a[i] + add; l[i] = (unsigned)x; u[i] = (unsigned)(x >> 32) & 0xffu; }\n"
    "    o[4*h] = l[0]; o[4*h+1] = u[0] | l[1] << 8; o[4*h+2] = l[1] >> 24 | u[1] << 8 | l[2] << 16;\n"
    "    o[4*h+3] = l[2] >> 16 | u[2] << 16 | l[3] << 24; o[8+h] = l[3] >> 8 | u[3] << 24;\n  }"),
  # adds the 16 lanes to 32-bit sums and starts again with 0
  "qflush": ("void __esp32s3_qflush(int *s)",
    "unsigned v[10] __attribute__((aligned(16))), *o = v;\n"
    '  __asm__ volatile("ee.st.qacc_l.l.128.ip %0,16\\nee.st.qacc_h.l.128.ip %0,16\\nee.st.qacc_l.h.32.ip %0,4\\nee.st.qacc_h.h.32.ip %0,0\\n"\n'
    '                   "ee.zero.qacc" : "+r"(o) : : "memory");\n'
    "  for (int h = 0; h < 2; h++, s += 8) {\n"
    "    unsigned a = v[4*h], b = v[4*h+1], c = v[4*h+2], d = v[4*h+3], e = v[8+h];\n"
    "    s[0] += (int)(a << 12) >> 12; s[1] += (int)((a >> 20 | b << 12) << 12) >> 12; s[2] += (int)(b << 4) >> 12;\n"
    "    s[3] += (int)((b >> 28 | c << 4) << 12) >> 12; s[4] += (int)((c >> 16 | d << 16) << 12) >> 12; s[5] += (int)(d << 8) >> 12;\n"
    "    s[6] += (int)((d >> 24 | e << 8) << 12) >> 12; s[7] += (int)e >> 12;\n  }"),
  # the start of a sum in pieces: the low bits of what is added to it for the lanes, and 16 int16 with the rest. If that is too large, 64 pieces
  # cannot bring the sum back into the range of the output
  "qstart": ("void __esp32s3_qstart(unsigned *o, const int *b, int add)", "int l[16]; short *g = (short*)(o + 12);\n"
    "  for (int i = 0; i < 16; i++) {\n    int x = b[i] + add, h = x >> 12;\n"
    "    l[i] = x & 4095; g[i] = h > 24575 ? 24575 : h < -24575 ? -24575 : h;\n  }\n  __esp32s3_qbias(o, l, 0);"),
  # a table of 256 bytes: vwide makes words of it, because a vector can be the index of a load, but only of words
  "vwide": ("void __esp32s3_vwide(void *o, const void *t)", 'int n = 16;\n  __asm__ volatile("' + "\\n".join([
    "loopgtz %2,1f", "ee.vld.128.ip q0,%1,16", *[f"ee.zero.q q{i}" for i in (1, 2, 3)], "ee.vzip.8 q0,q1", "ee.vzip.16 q0,q2", "ee.vzip.16 q1,q3",
    *[f"ee.vst.128.ip q{i},%0,16" for i in (0, 2, 1, 3)], "1:"]) + '" : "+r"(o), "+r"(t), "+r"(n) : : "memory");'),
  "vlut": ("void __esp32s3_vlut(void *o, const void *t, const void *a)", '__asm__ volatile("' + "\\n".join([
    "ee.vld.128.ip q0,%2,0", "ee.zero.q q1", "ee.vzip.8 q0,q1", *[f"ee.ldxq.32 q{2+i//4},q{i//8},%1,{i%4},{i%8}" for i in range(16)],
    "ee.vunzip.16 q2,q3", "ee.vunzip.16 q4,q5", "ee.vunzip.8 q2,q4", "ee.vst.128.ip q2,%0,0"]) + '" : "+r"(o), "+r"(t), "+r"(a) : : "memory");'),
  # int16 values from a table that has one for every (a + add) >> shift, 8 int8 values as int16, and n int16 values as bytes
  "vlut16": ("void __esp32s3_vlut16(void *o, const void *t, const void *a, int add, int shift)",
    "for (int i = 0; i < 8; i++) ((short*)o)[i] = ((const short*)t)[(((const short*)a)[i] + add) >> shift];"),
  "vext": ("void __esp32s3_vext(void *o, const void *a)",
    'if (((unsigned)a & 7) == 0)\n'
    '    __asm__ volatile("ee.vld.l.64.ip q0,%1,0\\nee.zero.q q2\\nee.vcmp.lt.s8 q1,q0,q2\\nee.vzip.8 q0,q1\\nee.vst.128.ip q0,%0,0"\n'
    '                     : "+r"(o), "+r"(a) : : "memory");\n'
    '  else for (int i = 0; i < 8; i++) ((short*)o)[i] = ((const signed char*)a)[i];'),
  "vnarrow": ("void __esp32s3_vnarrow(void *o, const void *v, int n)",
    "for (int i = 0; i < n; i++) ((signed char*)o)[i] = (signed char)((const short*)v)[i];"),
  # the first n bytes of a vector to any address
  "vput": ("void __esp32s3_vput(void *o, const void *v, int n)",
    'if ((((unsigned)o | (unsigned)n) & 7) == 0) {\n'
    '    __asm__ volatile("ee.vld.128.ip q0,%1,0\\nee.vst.l.64.ip q0,%0,8" : "+r"(o), "+r"(v) : : "memory");\n'
    '    if (n > 8) __asm__ volatile("ee.vst.h.64.ip q0,%0,0" : "+r"(o) : : "memory");\n'
    '  } else for (int i = 0; i < n; i++) ((char*)o)[i] = ((const char*)v)[i];'),
  "zero": ("void __esp32s3_zero(void *s, int n)",
    '__asm__ volatile("ee.zero.q q0\\n\\tloopgtz %1, 1f\\n\\tee.vst.128.ip q0, %0, 16\\n1:" : "+r"(s) : "r"(n) : "memory");'),
}

def _cdef(name:str, sig:str, body:str) -> str:
  inline = "__attribute__((noinline))" if name.lower().startswith(("qbias", "qstart", "qwide", "vwide")) else "inline"  # these run once
  return f"#ifndef TINYGRAD_ESP32S3_{name}\n#define TINYGRAD_ESP32S3_{name}\nstatic {inline} {sig} {{\n  {body}\n}}\n#endif"

def _rint_clamp_def(kind:str, dt_s:str, lo:int, hi:int) -> str:
  ctype = "signed char" if dt_s == "s8" else "short"
  bits = {(-128, 127): 7, (-32768, 32767): 15}.get((lo, hi))
  clamp = f'__asm__("clamps %0, %0, {bits}" : "+r"(r));' if bits else f"if (r < {lo}) r = {lo}; if (r > {hi}) r = {hi};"
  tag = f"{kind.upper()}_{dt_s.upper()}_{lo}_{hi}".replace("-", "M")
  fn, instr = f"__esp32s3_{kind}_{dt_s}_{lo}_{hi}".replace("-", "m"), {"rint": "round", "floor": "floor"}[kind]
  return _cdef(tag, f"{ctype} {fn}(float x, int c)",
               f'int r;\n  __asm__("{instr}.s %0, %1, 0" : "=r"(r) : "f"(x));\n  __asm__("clamps %0, %0, 22" : "+r"(r));\n'
               f'  r += c;\n  {clamp}\n  return ({ctype})r;')

def _pie_qld(i:int, n:int) -> str:
  ld = "\\n".join(f"ee.vld.128.ip q{2+i+j},%[a],16" for j in range(n))
  return _cdef(f"QLD_{i}_{n}", f"void __esp32s3_qld_{i}_{n}(const void *a)",
               f'__asm__ volatile("{ld}" : [a]"+r"(a) : "m"(*(const char (*)[{16*n}])a));')

def _pie_qdot(op:str, dt:str, n:int, m:int, mock:bool=False) -> str:
  # 64-bit ACCX slots: ee.ld/st.accx.ip (1 cycle/row on silicon). QEMU 9.2.2 fails to sign-extend bit 7 of accx_1 on both ee.ld.accx.ip and
  # wur.accx_1 (loading 0x00ff instead of -1, saturating to 0x7f_ffff_ffff on the next MAC), so MOCK accumulates via rur.accx_0.
  q_reload = mock and op == "qdot"
  init = "ee.zero.accx" if (op == "qdotz" or q_reload) else "ee.ld.accx.ip %[s],0"
  end_row = (["rur.accx_0 %[t]", "l32i %[v],%[s],0", "add %[t],%[t],%[v]", "s32i %[t],%[s],0", "addi %[s],%[s],8"]
             if q_reload else ["ee.st.accx.ip %[s],8"])
  if n == 1 and m == 1:
    asm = "\\n".join(["ee.vld.128.ip q0,%[b],0", init, f"ee.vmulas.{dt}.accx q0,q2", *end_row])
    decls = "int t, v; " if q_reload else ""
    outs = '[s]"+r"(s), [t]"=&r"(t), [v]"=&r"(v)' if q_reload else '[s]"+r"(s)'
    return _cdef(f"{op}_{dt}_{n}_{m}", f"void __esp32s3_{op}_{dt}_{n}_{m}(int *s, const void *b, int skip)",
                 f'(void)skip; {decls}__asm__ volatile("{asm}" : {outs} : [b]"r"(b) : "memory");')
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
      if e % n == n - 1: lines.extend(end_row)
  decls = "int t, v, n" if q_reload else "int n"
  outs = '[s]"+r"(s), [b]"+r"(b), [t]"=&r"(t), [v]"=&r"(v)' if q_reload else '[s]"+r"(s), [b]"+r"(b)'
  asm = "\\n".join(lines)
  return _cdef(f"{op}_{dt}_{n}_{m}", f"void __esp32s3_{op}_{dt}_{n}_{m}(int *s, const void *b, int skip)",
               f'{decls} = {(m-tail)//per}; __asm__ volatile("{asm}" : {outs} : [skip]"r"(skip), [n]"r"(n) : "memory");')

_VECTOR_OPS: dict[str, tuple[int, list[str]]] = {
  "vcopy": (1, []), **{x: (2, [f"ee.{x}.s8 q0,q0,q1"]) for x in ("vmax", "vmin")},
  "vsel": (4, ["ee.vcmp.lt.s8 q0,q0,q1", "ee.andq q2,q2,q0", "ee.notq q0,q0", "ee.andq q0,q0,q3", "ee.orq q0,q0,q2"]),  # a < b ? c : d
  # a < 0 ? (a*b - c) >> s : a, or 2*a. The sum of a lane that is not negative is 0
  **{f"vprelu{x}": (3, ["ee.zero.q q3", "ee.vcmp.lt.s8 q4,q0,q3", "ee.vmin.s8 q5,q0,q3", "ee.vmax.s8 q0,q0,q3", "ee.zero.qacc",
                        "ee.vmulas.s8.qacc q5,q1", "ee.vmulas.s8.qacc q4,q2", *twice, "ee.srcmb.s8.qacc q1,%4,0", "ee.orq q0,q0,q1"])
     for x, twice in (("", []), ("2", ["ee.vadds.s8 q0,q0,q0"]))}}

_QACC_OPS = ("qinit", "qout", "qtaps", "qtapsu", "qadd", "qrow", "qrowu", "qcol")
# a sum that leaves the lanes: after every piece, what is above LOW_BITS goes to 16 int16 sums, and only the rest stays in the lanes
LOW_BITS = 12

def _pie_pieces(kind:str, shift:int) -> str:
  """qsplit: *o = *g + (lanes >> LOW_BITS), the lanes keep the rest. qjoin: *o = (*g << LOW_BITS + lanes) >> shift, saturated to int8.
  qwide makes the vectors that they need: two masks for the rest, the limits of int8, and the factors for *g and for the rest"""
  below = shift < LOW_BITS
  if kind == "qwide":
    mask = sum(((1 << LOW_BITS)-1) << LANE_BITS*i for i in range(8))
    m = [mask >> 32*i & 0xffffffff for i in range(5)]
    factors = [(1 << LOW_BITS-shift)*0x01010101, 0x01010101] if below else [0x00010001, 0]
    words = [*m[:4], m[4], m[4], 0, 0, *[x for v in (0x007f007f, 0xff80ff80, *factors) for x in [v]*4]]
    return _cdef(f"{kind}_{shift}", f"void __esp32s3_{kind}_{shift}(unsigned *o)", "\n  ".join(f"o[{i}] = {x:#x}u;" for i, x in enumerate(words)))
  split = ["ee.st.qacc_l.l.128.ip %0,16", "ee.st.qacc_h.l.128.ip %0,16", "ee.st.qacc_l.h.32.ip %0,4", "ee.st.qacc_h.h.32.ip %0,-36",
           f"movi.n %4,{LOW_BITS}", "ee.srcmb.s8.qacc q0,%4,0", "ee.zero.q q1", "ee.vcmp.lt.s8 q1,q0,q1", "ee.vzip.8 q0,q1",
           "ee.vld.128.ip q2,%2,16", "ee.vld.128.ip q3,%2,0", "ee.vadds.s16 q2,q2,q0", "ee.vadds.s16 q3,q3,q1"]
  by = (16, 16, -32)
  rest = ["ee.vld.128.ip q4,%3,16", "ee.vld.128.ip q5,%3,16", *[f"ee.vld.128.ip q{i},%0,{by[i]}" for i in range(3)],
          "ee.andq q0,q0,q4", "ee.andq q1,q1,q4", "ee.andq q2,q2,q5", *[f"ee.vst.128.ip q{i},%0,{by[i]}" for i in range(3)],
          "ee.ld.qacc_l.l.128.ip %0,16", "ee.ld.qacc_h.l.128.ip %0,16", "ee.ld.qacc_l.h.32.ip %0,4", "ee.ld.qacc_h.h.32.ip %0,0"]
  narrow = [*[f"ee.v{op}.s16 q{i},q{i},q{by}" for op, by in (("min", 6), ("max", 7)) for i in (2, 3)], "ee.vunzip.8 q2,q3"]
  if kind == "qsplit": lines = [*split, "ee.vst.128.ip q2,%1,16", "ee.vst.128.ip q3,%1,0", *rest]
  elif below:  # (int8(*g) << LOW_BITS-shift) + (rest >> shift): the lanes add and saturate them
    lines = [*split, "addi %3,%3,32", "ee.vld.128.ip q6,%3,16", "ee.vld.128.ip q7,%3,-48", *narrow, "mv.qr q3,q2", *rest, f"movi.n %4,{shift}",
             "ee.srcmb.s8.qacc q0,%4,0", "addi %3,%3,32", "ee.vld.128.ip q4,%3,16", "ee.vld.128.ip q5,%3,0", "ee.zero.qacc",
             "ee.vmulas.s8.qacc q3,q4", "ee.vmulas.s8.qacc q0,q5", "movi.n %4,0", "ee.srcmb.s8.qacc q0,%4,0", "ee.vst.128.ip q0,%1,0"]
  else:
    more = ["ee.vld.128.ip q5,%3,0", f"ssai {shift-LOW_BITS}", "ee.vmul.s16 q2,q2,q5", "ee.vmul.s16 q3,q3,q5"] if shift > LOW_BITS else []
    lines = [*split, "addi %3,%3,32", "ee.vld.128.ip q6,%3,16", "ee.vld.128.ip q7,%3,16", *more, *narrow, "ee.vst.128.ip q2,%1,0"]
  name, code = kind if kind == "qsplit" else f"{kind}_{shift}", "\\n".join(lines)
  return _cdef(name, f"void __esp32s3_{name}(void *o, const void *g, const void *c)",
    f'unsigned v[12] __attribute__((aligned(16))), *p = v; int t;\n  __asm__ volatile("{code}"\n'
    '                   : "+r"(p), "+r"(o), "+r"(g), "+r"(c), "=&r"(t) : : "memory");')

def _pie_lanes(kind:str, args:list[str]) -> str:
  """QACC has 16 sums of 20 bits, one for each lane of an int8 vector, or 8 of 40 bits for int16: these helpers end with 16"""
  s16 = "16" if (wide:=kind.endswith("16")) else ""
  kind, size = kind.removesuffix("16"), 2 if wide else 1
  def asm(name:str, sig:str, lines:list[str], outs:str, ins:str="") -> str:
    code = "\\n".join(lines).replace(".s8", ".s16" if wide else ".s8")
    return _cdef(name, f"void __esp32s3_{name}({sig})", f'__asm__ volatile("{code}" : {outs} : {ins} : "memory");')
  if kind == "qinit":  # the 20-bit lanes that qbias has packed
    return asm(kind+s16, "const void *b", ["ee.ld.qacc_l.l.128.ip %0,16", "ee.ld.qacc_h.l.128.ip %0,16", "ee.ld.qacc_l.h.32.ip %0,4",
                                       "ee.ld.qacc_h.h.32.ip %0,0"], '"+r"(b)')
  if kind == "qout":  # shift right, saturate to int8
    return asm(kind+s16, "void *o, int s", ["ee.srcmb.s8.qacc q0,%1,0", "ee.vst.128.ip q0,%0,0"], '"+r"(o)', '"r"(s)')
  # n bytes at any address: the vector from the two aligned ones that they are in, of which the second is the one with the last byte
  unaligned = ["add %{e},%0,%{e}", "ee.ld.128.usar.ip q0,%0,0", "ee.vld.128.ip q1,%{e},0", "ee.src.q q0,q0,q1"]
  if kind == "vdup": return asm(kind+s16, "void *o, const void *a", [f"ee.vldbc.{8*size}.ip q0,%1,0", "ee.vst.128.ip q0,%0,0"], '"+r"(o), "+r"(a)')
  if kind == "vget":
    return asm(kind+s16, "void *o, const void *a, int n", [*(x.replace("{e}", "2") for x in unaligned), "ee.vst.128.ip q0,%1,0"],
               '"+r"(a), "+r"(o), "+r"(e)').replace("{\n  ", "{\n  int e = n - 1;\n  ", 1)
  if (ops:=_VECTOR_OPS.get(kind)) is not None:  # o = op(a, ..), vectors in memory
    names, shift = "abcd"[:ops[0]], any("%4" in x for x in ops[1])
    return asm(kind+s16, "void *o" + "".join(f", const void *{x}" for x in names) + ", int s"*shift, [
               *(f"ee.vld.128.ip q{i},%{i+1},0" for i in range(ops[0])), *ops[1], "ee.vst.128.ip q0,%0,0"],
               ", ".join(f'"+r"({x})' for x in "o" + names), '"r"(s)'*shift)
  if kind == "qtapsu":  # like qtaps for any address of a, of whose vectors e bytes are used
    lines = ["loopgtz %2,1f", "add %3,%0,%5", "ee.ld.128.usar.xp q0,%0,%4", "ee.vld.128.ip q1,%3,0", "ee.src.q q0,q0,q1", "ee.vld.128.ip q2,%1,16",
             "ee.vmulas.s8.qacc q0,q2", "1:"]
    return asm(kind+s16, "const void *a, const void *w, int s, int n, int e", lines, '"+r"(a), "+r"(w), "+r"(n), "=&r"(t)', '"r"(s), "r"(e - 1)')\
      .replace("{\n  ", "{\n  int t;\n  ", 1)
  if kind == "qtaps":  # n vectors of a, s bytes apart, each times its own vector of w
    n = int(args[0])
    lines = [x for i in range(min(n, 2)) for x in (f"ee.vld.128.xp q{i},%0,%2", f"ee.vld.128.ip q{2+i},%1,16")]
    for i in range(n):
      if i + 2 < n: lines += [f"ee.vmulas.s8.qacc.ld.xp q{i%2},%0,%2,q{i%2},q{2+i%2}", f"ee.vld.128.ip q{2+i%2},%1,16"]
      else: lines.append(f"ee.vmulas.s8.qacc q{i%2},q{2+i%2}")
    return asm(f"qtaps{s16}_{n}", "const void *a, const void *w, int s", lines, '"+r"(a), "+r"(w)', '"r"(s)')
  if kind == "qadd":  # n vectors of a, s bytes apart, each times the vector w
    return asm(kind+s16, "const void *a, const void *w, int n, int s", ["ee.vld.128.ip q1,%1,0", "ee.vld.128.xp q0,%0,%3", "loopgtz %2,1f",
               "ee.vmulas.s8.qacc.ld.xp q0,%0,%3,q0,q1", "1:", "ee.vmulas.s8.qacc q0,q1"], '"+r"(a), "+r"(w)', '"r"(n - 1), "r"(s)')
  if kind == "qcol":  # n values of a, s bytes apart, each times its own vector of w
    ld = f"ee.vldbc.{8*size}.xp q0,%0,%3"
    return asm(kind+s16, "const void *a, const void *w, int n, int s", ["ee.vld.128.ip q1,%1,16", "loopgtz %2,1f", ld,
               "ee.vmulas.s8.qacc.ld.ip q1,%1,16,q0,q1", "1:", ld, "ee.vmulas.s8.qacc q0,q1"], '"+r"(a), "+r"(w)', '"r"(n - 1), "r"(s)')
  if kind == "qrowu":  # n values from any address of a, each times its own vector of w
    n, lanes = int(args[0]), SIMD_BYTES // size
    lines = [f"ee.vld.128.ip q{1+i},%1,16" for i in range(min(n, 2))]
    for i in range(n):
      if i % lanes == 0:
        lines += [f"addi %2,%0,{min(lanes, n-i)*size-1}", f"ee.ld.128.usar.ip q0,%0,{16 if i+lanes < n else 0}", "ee.vld.128.ip q3,%2,0",
                  "ee.src.q q0,q0,q3"]
      ld, at = (".ld.incp", f"q{1+i%2},%1,") if i+2 < n else ("", "")
      lines.append(f"ee.vsmulas.s8.qacc{ld} {at}q{1+i%2},q0,{i%lanes}")
    return asm(f"qrowu{s16}_{n}", "const void *a, const void *w", lines, '"+r"(a), "+r"(w), "=&r"(e)').replace("{\n  ", "{\n  const void *e;\n  ", 1)
  # qrow: n groups of g values of a, each value times its own vector of w
  g = int(args[0])
  if g == 1:
    ld = f"ee.vldbc.{8*size}.ip q0,%0,{size}"
    lines = ["ee.vld.128.ip q1,%1,16", "loopgtz %2,1f", ld, "ee.vmulas.s8.qacc.ld.ip q1,%1,16,q0,q1", "1:", ld, "ee.vmulas.s8.qacc q0,q1"]
  else:
    ld = f"ee.vld.{'128' if g*size == 16 else 'l.64'}.ip q0,%0,{g*size}"
    mac = [f"ee.vsmulas.s8.qacc.ld.incp q{1+i%2},%1,q{1+i%2},q0,{i}" for i in range(g)]
    # a number of groups in the name: they are not a loop
    loop = [ld, *mac]*(int(args[1])-1) if len(args) > 1 else ["loopgtz %2,1f", ld, *mac, "1:"]
    lines = ["ee.vld.128.ip q1,%1,16", "ee.vld.128.ip q2,%1,16", *loop, ld, *mac[:-2],
             *[f"ee.vsmulas.s8.qacc q{1+i%2},q0,{i}" for i in (g-2, g-1)]]
    if len(args) > 1: return asm(f"qrow{s16}_{g}_{args[1]}", "const void *a, const void *w", lines, '"+r"(a), "+r"(w)')
  return asm(f"qrow{s16}_{g}", "const void *a, const void *w, int n", lines, '"+r"(a), "+r"(w)', '"r"(n - 1)')

def _is_const_rng(u:UOp) -> bool: return u.op is Ops.RANGE and u.src[0].op is Ops.CONST
def _rlen(u:UOp) -> int: return int(u.vmax) + 1
def _const_rngs(ax:AxisType, rngs:Iterable[UOp], *excl:Iterable[UOp]) -> list[UOp]:
  return sorted([u for u in rngs if _is_const_rng(u) and u.axis_type is ax and not any(u in e for e in excl)], key=lambda u: u.arg)
def _factor(n, most:int) -> int: return max(d for d in range(1, min(most, n)+1) if n % d == 0) if isinstance(n, int) and n > 0 else 1
def _ncall(code:str, *args:UOp, dtype:DType=dtypes.void, ops:int=0, inline:bool=False) -> UOp:
  return UOp.native(code, dtype=dtype, fmt=True, ops=ops, read_only=True).call(*args, inline=inline)

_I_OP = (dtypes.int8, dtypes.int16)
def _size(rngs:Iterable[UOp]) -> int: return prod(_rlen(r) for r in rngs)

# ***** calls of the C helpers *****

_TRUE = UOp.const(True)

class Calls:
  """Calls of helpers that are one statement of the kernel, in the order in which they are added. The accumulator belongs to one statement"""
  def __init__(self): self.lines, self.args, self.ops = list[str](), list[UOp](), 0
  def call(self, name:str, *args:UOp|int, gate:UOp=_TRUE, unless:UOp|None=None, ops:int=0) -> None:
    def text(x:UOp|int) -> str:
      if isinstance(x, int): return str(x)
      self.args.append(x)
      return f"{{{len(self.args)-1}}}"
    line = f"__esp32s3_{name}({', '.join(map(text, args))});"
    if gate is not _TRUE: line = f"if ({text(gate)}) {line}"
    # a test of its own: the compiler jumps over all calls that have the same one
    if unless is not None: line = f"if (!({text(unless)})) {line}"
    self.lines.append(line)
    self.ops += ops
  def done(self) -> UOp: return _ncall("\n".join(self.lines), *self.args, ops=self.ops)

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

def _stride(idx:UOp, r:UOp) -> int|None:
  """sym has distributed idx into a sum of terms: the factor of r, None if idx is not linear in r"""
  terms = [t.pop_const(Ops.MUL) for t in idx.split_uop(Ops.ADD) if r in t.ranges]
  return sum(int(c) for _, c in terms) if all(x is r for x, _ in terms) else None

def _split_index(idx:UOp) -> tuple[UOp|None, int]:
  root, off = (None, idx.val) if idx.op is Ops.CONST else idx.pop_const()
  return root, int(off)

def _flat_index(rngs:Sequence[UOp]) -> UOp:
  acc = UOp.const(0, dtypes.weakint)
  for r in rngs: acc = acc * _rlen(r) + r
  return acc

def _at(buf:UOp, idx:UOp) -> UOp: return buf.index(graph_rewrite(idx, sym))

# ***** int8 values for 16 consecutive steps of an axis at a time: one vector, or the 16 sums of LANE_BITS in QACC *****

LANES, LANE_BITS = SIMD_BYTES, 20
LANE_MAX = (1 << LANE_BITS-1) - 1
PIECE_MAX = LANE_MAX - (1 << LOW_BITS) + 1  # the rest of the pieces before is in the lanes too

def fits_lanes(acc:UOp, steps:int=0) -> UOp:
  """The identity, with a statement from who knows the constants, like the exporter: lanes of LANE_BITS are enough for acc, as they saturate at every
  step, if acc is shifted and saturated to int8 afterwards. With steps: no partial sum leaves them in any piece of that many steps, without what is
  added to the sum. The steps are counted in the order in which the constant factor has them in memory"""
  return UOp.native(("fits", steps), dtype=acc.dtype, read_only=True).call(acc)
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

def value_bounds(u:UOp, known:dict[UOp, tuple[int, int]]) -> tuple[int, int]:
  """The least and the largest value of an integer expression. known: the same for the values of buffers"""
  u = graph_rewrite(u.substitute({p: p.replace(arg=replace(p.arg, vmin_vmax=b)) for p, b in known.items()}), pm_bounds)
  return int(u.vmin), int(u.vmax)

class NoLanes(Exception): pass

class Run(NamedTuple):
  gate: UOp
  pad: int     # what a is where the gate is false
  a: UOp       # pointers
  w: UOp
  n: int       # how many steps
  step: int    # bytes of a from one step to the next
  pos: int     # the number of the first step in the whole sum

def _distance(p:UOp, q:UOp) -> int|None:
  """from one pointer to another one, None if that is not constant"""
  (root, off), (q_root, q_off) = _split_index(p.src[1]), _split_index(q.src[1])
  return q_off - off if p.src[0] is q.src[0] and root is q_root else None
def _and(a:UOp, b:UOp) -> UOp: return graph_rewrite(a & b, sym)
def _simplify(x:UOp, at:dict[UOp, UOp]) -> UOp:
  x = graph_rewrite(x.substitute(at), sym)
  # a load without a gate is left as it is: what fills its buffer can have gated loads
  return x if x.op is Ops.INDEX and x.src[1].get_valid() is _TRUE else graph_rewrite(x, pm_gate)

class Lanes(Calls):
  """Lowers integer expressions to PIE calls for consecutive steps of an axis: 16 of them have int8 vectors, 8 have int16 vectors. Every value is a
  vector in memory. Raises NoLanes if an expression has no lowering"""
  def __init__(self, ctx:LayoutCtx, lane:UOp):
    super().__init__()
    self.ctx, self.lane, self.zero = ctx, lane, {lane: lane.const_like(0)}
    self.n, self.dt, self.kind, self.most = (8, dtypes.int16, "16", (1<<39)-1) if _rlen(lane) == 8 else (LANES, dtypes.int8, "", LANE_MAX)
    self.lo, self.hi = int(self.dt.min), int(self.dt.max)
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
    """a pointer to a selected vector. Pointers and numbers are already what a call needs"""
    if v.op is not Ops.CALL: return v
    if v.src[0].arg.code[0] == "splat": return self.splat(v.src[0].arg.code[1])
    for g in (_TRUE, gate):
      if (v, g) in self.values: return self.values[(v, g)]
    self.emit(v, t:=self.temp(), gate)
    self.values[(v, gate)] = t
    return t

  def into(self, u:UOp, dst:UOp, gate:UOp=_TRUE) -> None: self.emit(self.select(u), dst, gate)
  def emit(self, v:UOp, dst:UOp, gate:UOp) -> None:
    """dst = v where gate"""
    if gate.op is Ops.CONST and not gate.val: return
    match (v.src[0].arg.code if v.op is Ops.CALL else ("splat",)), v.src[1:]:
      case ("splat", *_), _: self.call("vcopy", dst, self.value(v, gate), gate=gate)
      case ("if",), (cond, a, b):
        self.emit(a, dst, _and(gate, cond))
        self.emit(b, dst, _and(gate, cond.logical_not()))
      case ("pool",), steps:
        self.call("vcopy", dst, self.splat(self.lo), gate=gate)
        for cond, x in zip(steps[::2], steps[1::2]):
          if (g:=_and(gate, cond)).op is Ops.CONST and not g.val: continue
          self.call(f"vmax{self.kind}", dst, dst, self.value(x, g), gate=g)
      case ("muls", add, shift), factors:
        muls = [self.value(x, gate) for x in factors]
        self.call("qinit", self.packed([UOp.const(add, dtypes.int32)]), gate=gate)
        for a, b in zip(muls[::2], muls[1::2]): self.call(f"qtaps{self.kind}_1", a, b, 0, gate=gate, ops=2*self.n)
        self.call(f"qout{self.kind}", dst, shift, gate=gate)
      case ("dot", shift, steps), (r, *rest): self.dot(r, rest, shift, steps, dst, gate)
      case ("ins", name, *imm), args: self.call(name, dst, *[self.value(x, gate) for x in args], *imm, gate=gate)

  def fits(self, u:UOp) -> bool: return self.lo <= (l:=value_bounds(u, {}))[0] and l[1] <= self.hi
  def limit(self, u:UOp) -> int: return min(self.most, int(u.dtype.max))  # what an exact sum with the dtype of u can be

  def once(self, name:str, size:int, *args:UOp|int, groups:Sequence[UOp]=(), gate:UOp=_TRUE) -> UOp:
    """memory that a helper fills once per kernel, so many words for every step of the groups"""
    if (key:=("once", name, gate, *args)) not in self.ctx.cache:
      new = {r: UOp.range(_rlen(r), next(self.ctx.axis)) for r in groups}
      table, fill = UOp.alloc((_size(groups)*size,), dtypes.uint32, addrspace=AddrSpace.REG), Calls()
      args = tuple(graph_rewrite(x.substitute(self.zero | new), sym) if isinstance(x, UOp) else x for x in args)
      fill.call(name, _at(table, _flat_index(list(new.values()))*size), *args, gate=graph_rewrite(gate.substitute(new), sym))
      self.ctx.cache[key] = table.after(fill.done().end(*new.values()))
    return _at(self.ctx.cache[key], _flat_index(groups)*size)

  def packed(self, rest:list[UOp], name:str="", size:int=12) -> UOp:
    """what is added to a sum, an int32 INDEX or nothing and a constant, as LANE_BITS wide lanes: a helper makes so many words of 16 values"""
    loads, consts = partition([u.src[0] if u.op is Ops.CAST and u.dtype == dtypes.int64 else u for u in rest], lambda u: _cval(u) is None)
    name, add = name or "qbias"+self.kind, sum(unwrap(_cval(c)) for c in consts)
    if not loads: return self.once(name, size, self.splat(0, dtypes.int32), add)
    groups = [r for r in loads[0].ranges if r is not self.lane]
    if len(loads) > 1 or (load:=loads[0]).op is not Ops.INDEX or load.dtype != dtypes.int32 or _stride(load.src[1].get_idx(), self.lane) != 1 or \
       not all(map(_is_const_rng, groups)) or (self.count is not None and load.src[0].max_numel() % self.n != 0): raise NoLanes("addend")
    return self.once(name, size, load.src[0].index(load.src[1].get_idx()), add, groups=groups, gate=load.src[1].get_valid())

  def used(self, size:int=1) -> UOp: return UOp.const(self.n*size, dtypes.int32) if self.count is None else self.count*size

  def dot(self, r:UOp, rest:list[UOp], shift:int, steps:int|None, dst:UOp, gate:UOp) -> None:
    """(sum(a*w) + rest) >> shift, saturated: w has the values for consecutive lanes in one vector"""
    if (mul:=_strip(r.src[0])).op is not Ops.MUL or not all(map(self.fits, mul.src)) or not all(map(_is_const_rng, ks:=list(r.src[1:]))):
      raise NoLanes("not a dot product")
    f0, f1 = [u if (u:=_strip(f)).dtype == self.dt else u.cast(self.dt) for f in mul.src]
    prods = [i*j for i in value_bounds(f0, {}) for j in value_bounds(f1, {})]
    one, add, most = max(1, *map(abs, prods)), sum(max(abs(int(u.vmin)), abs(int(u.vmax))) for u in rest), self.limit(r)
    # see fits_lanes: after a sum has reached its limit, so little is left that it does not come back
    if self.n == LANES and add <= most: most = max(most, 2*LANE_MAX - (127 << shift))
    # so many steps fit with any values, that is at least 31
    if steps is None: steps = 0 if _size(ks)*one + add <= most else max(PIECE_MAX // one // LANES, 1) * LANES
    if steps and (self.n == 8 or not 6 <= shift <= 18 or _size(ks) > 64*steps): raise NoLanes("the sum can leave the lanes")
    def ungated(u:UOp) -> UOp:
      while u.op is Ops.WHERE and _implies(gate, u.src[0]): u = u.src[1]
      return u
    rest = [ungated(u) for u in rest]
    if any(u.op is Ops.INDEX and not _implies(gate, u.src[1].get_valid()) for u in rest): raise NoLanes("the addend is not always valid")
    for a, w in ((f0, ungated(f1)), (f1, ungated(f0))):
      if w.op is not Ops.INDEX or not _implies(gate, w.src[1].get_valid()) or _stride(w.src[1].get_idx(), self.lane) != 1: continue
      own = self.lane in a.ranges
      try: runs = self.runs(a, w, ks, own)
      except NoLanes: runs = self.runs(a:=self.computed(a, w, ks, own, gate), w, ks, own)
      # where all of a padded window is inside, the gates do not cut its rows into pieces: most outputs are there
      inside, merged = _TRUE.uand(*dict.fromkeys(x.gate for x in runs)), None
      if sum(x.gate is not _TRUE for x in runs) > 1: merged = self.runs(a, w, ks, own, inside=True)
      start = self.packed(rest, *(("qstart", 20) if steps else ()))
      self.call("qinit", start, gate=gate)
      if steps and not runs: raise NoLanes("a sum of nothing")
      pieces = (self.temp(LANES, dtypes.int16), start.src[0].index(start.src[1] + 12), self.once(f"qwide_{shift}", 24)) if steps else None
      if merged is not None: self.add(merged, own, steps, pieces, _and(gate, inside))
      self.add(runs, own, steps, pieces, gate, None if merged is None else inside)
      if pieces is None: return self.call(f"qout{self.kind}", dst, shift, gate=gate)
      return self.call(f"qjoin_{shift}", dst, pieces[0], pieces[2], gate=gate)
    raise NoLanes("no factor has consecutive values for the lanes")

  def add(self, runs:list[Run], own:bool, steps:int, pieces:tuple[UOp, UOp, UOp]|None, gate:UOp, unless:UOp|None=None) -> None:
    """adds the products of the runs to the accumulator. If they are too many for it, it is split after every so many steps"""
    if pieces is not None:
      runs = [Run(x.gate, 0, _at(x.a.src[0], x.a.src[1] + i*x.step), _at(x.w.src[0], x.w.src[1] + i*self.n),
                  min(steps - (x.pos+i) % steps, x.n - i), x.step, x.pos+i)
              for x in runs for i in range(x.n) if i == 0 or (x.pos + i) % steps == 0]
    def grouped(g:int) -> bool: return all(x.n % g == 0 and x.step == 1 and x.a.src[1].divides(g) is not None for x in runs)
    first = True
    g = 1 if own else next(g for g in (self.n, self.n//2, 1) if g == 1 or grouped(g))
    for i, x in enumerate(runs):
      by, more = x.step * self.dt.itemsize, tuple[UOp|int, ...]()
      if own and x.step % self.n == 0 and x.a.src[1].divides(self.n) is not None: name, more = f"qtaps{self.kind}_{x.n}", (by,)
      elif own: name, more = f"qtapsu{self.kind}", (by, x.n, self.used(self.dt.itemsize))
      elif x.step != 1: name, more = f"qcol{self.kind}", (x.n, by)
      elif g == 1 and 3 <= x.n <= 48: name = f"qrowu{self.kind}_{x.n}"
      elif g > 1 and x.n//g <= 2: name = f"qrow{self.kind}_{g}_{x.n//g}"
      else: name, more = f"qrow{self.kind}_{g}", (x.n//g,)
      self.call(name, x.a, x.w, *more, gate=_and(gate, x.gate), unless=unless, ops=2*self.n*x.n)
      # qjoin splits the last piece, but it reads the high sums from where the first split has put them
      if pieces is not None and (runs[i+1].pos // steps != x.pos // steps if i < len(runs)-1 else first):
        self.call("qsplit", pieces[0], pieces[1 if first else 0], pieces[2], gate=gate, unless=unless)
        first = False

  def total(self, r:UOp) -> UOp:
    """a pointer to 16 int32 sums of int8 values"""
    ks, x = list(r.src[1:]), _strip(r.src[0])
    if _rlen(self.lane) != LANES or not self.fits(x) or not all(map(_is_const_rng, ks)): raise NoLanes("not a sum of int8")
    if (n:=_size(ks))*max(map(abs, value_bounds(x, {}))) > self.most: raise NoLanes("the sum can leave the lanes")
    if (p:=self.select(x)).op is Ops.INDEX and not any(k in p.src[0].ranges for k in ks) and _size(ks[:-1]) <= 64 and \
       (by:=_stride(p.src[1], ks[-1])) is not None and by % self.n == 0:
      n, rows = _rlen(ks[-1]), [_at(p.src[0], p.src[1].substitute({k: k.const_like(v) for k, v in zip(ks, (*vals, 0))}))
                                for vals in itertools.product(*(range(_rlen(k)) for k in ks[:-1]))]
    else:  # it is calculated, and that needs the accumulator too: all values are stored first
      if n > 128: raise NoLanes("too many values for the stack")
      lanes, row, by = Lanes(self.ctx, self.lane), UOp.alloc((n*self.n,), self.dt, addrspace=AddrSpace.REG), self.n
      lanes.into(x, _at(row, _flat_index(ks)*self.n))
      rows = [_at(row.after(lanes.done().end(*ks)), UOp.const(0, dtypes.weakint))]
    self.call("zero", t:=self.temp(LANES, dtypes.int32), 4)
    self.call("qinit", self.packed([]))
    for a in rows: self.call("qadd", a, self.splat(1), n, by, ops=2*self.n*n)
    self.call("qflush", t)
    return t.src[0].after(self.done()).index(self.lane)

  def clamped(self, u:UOp) -> UOp:
    if _rlen(self.lane) != self.n or not self.fits(u): raise NoLanes("a vector saturates to its own type")
    self.into(u, t:=self.temp())
    return t.src[0].after(self.done()).index(self.lane)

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
      ks = sorted(ks, key=lambda k: -abs(_stride(order, k) or 0))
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
      buf, fill = UOp.alloc((_size(axes)*row,), x.dtype, addrspace=AddrSpace.REG), Calls()
      # the short axes of a window are unrolled if it is stored again and again
      new = {k: UOp.range(_rlen(k), next(self.ctx.axis), AxisType.UPCAST if not whole and _rlen(k) <= 4 else AxisType.WEAK) for k in [*axes, *ks]}
      fill.call("zero", _at(buf, UOp.const(0, dtypes.weakint)), _size(axes)*row // vlen)
      dst = buf if row == n else buf.after(fill.done())
      self.ctx.cache[key] = buf.after(_at(dst, pos.substitute(new)).store(x.substitute(new)).end(*new.values()))
    return _at(self.ctx.cache[key], pos)

  def rows(self, r:UOp, a:UOp, w:UOp, ks:list[UOp], filled:bool) -> UOp:
    """up to 6 vectors of a are held in registers and multiplied with those of w for every lane. filled: w has zeros up to a whole vector"""
    if w.op is not Ops.INDEX or any((gate:=w.src[1].get_valid()) is not _TRUE and k in gate.ranges for k in [self.lane, *ks]): raise NoLanes("w")
    w_idx, vlen, m, size = w.src[1].get_idx(), SIMD_BYTES // w.dtype.itemsize, _rlen(self.lane), w.dtype.itemsize
    if (by:=_stride(w_idx, self.lane)) is None or by % vlen or any(_stride(w_idx, k) is None for k in ks): raise NoLanes("w has no rows")
    # the innermost axes are unrolled, up to so many vectors. The others are loops, and so are those that w does not have
    at, loops, inner, most, ids = dict[UOp, UOp](), list[UOp](), list[UOp](), VEC_TILE*vlen, [next(self.ctx.axis) for _ in range(2*len(ks))]
    for k in sorted(ks, key=lambda k: abs(unwrap(_stride(w_idx, k))) or sys.maxsize):
      part = vlen if not inner and _rlen(k) % vlen == 0 else 1
      n = _factor(_rlen(k) // part, most // part)*part if _stride(w_idx, k) else 1
      i, loop = [UOp.range(x, ids.pop()) for x in (n, _rlen(k) // n)]
      at[k], most = loop*n + i, most // n
      if n > 1: inner.append(i)
      if n < _rlen(k): loops.append(loop)
    if not inner or (_size(inner) % vlen and (loops or not filled)): raise NoLanes("no whole vectors")
    a, w = _simplify(a, at), w.src[0].index(graph_rewrite(w_idx.substitute(at), sym))
    runs = self.runs(a, w, inner, False, each=1)
    if any(x.step != 1 or (x.n % vlen and not filled) or (x.a.src[1].divides(vlen) is None) for x in runs): raise NoLanes("a has no vectors")
    first = sums = self.temp(round_up(2*m, 4), dtypes.int32)
    if loops or gate is not _TRUE:
      zero = Calls()
      zero.call("zero", _at(sums.src[0].after(*[x for x in r.ranges if x is not self.lane]), sums.src[1]), sums.src[0].max_numel() // 4)
      first = _at(sums.src[0].after(zero.done(), *loops), sums.src[1])
    vecs = [(x, i) for x in runs for i in range(0, x.n, vlen)]
    for c in range(cnt:=-(-len(vecs) // Q_HOLD_MAX)):
      chunk = vecs[len(vecs)*c//cnt:len(vecs)*(c+1)//cnt]
      for _, same in itertools.groupby(enumerate(chunk), lambda v: v[1][0].pos):
        q, (x, i) = (held:=list(same))[0]
        p = _at(x.a.src[0], x.a.src[1] + i)
        if x.gate is not _TRUE:
          p = _ncall("{0} ? (const void*)({1}) : (const void*)({2})", x.gate.load() if x.gate.op is Ops.INDEX else x.gate, p,
                     self.splat(x.pad, a.dtype, Q_HOLD_MAX*vlen), dtype=a.dtype, inline=True)
        self.call(f"qld_{q}_{len(held)}", p, gate=gate)
      x, i = chunk[0]
      self.call(f"{'qdotz' if first is sums and c == 0 else 'qdot'}_s{8*size}_{len(chunk)}_{m}", first, _at(x.w.src[0], x.w.src[1] + i),
                (by*size - SIMD_BYTES*(len(chunk)-1)) if m > 1 else 0, gate=gate, ops=2*len(chunk)*vlen*m)
    return sums.src[0].after(self.done().end(*loops)).index(self.lane*2 if m > 1 else UOp.const(0, dtypes.weakint))

  def computed(self, a:UOp, w:UOp, ks:list[UOp], own:bool, gate:UOp) -> UOp:
    """a is not in memory as it is: the values that one output needs are stored first, in the order of w. All output channels share them, so without
    own the loop over these is not around it"""
    ks = sorted(ks, key=lambda r: -abs(_stride(w.src[1].get_idx(), r) or 0))
    lanes, outer = (self, ks) if own else (Lanes(self.ctx, UOp.range(self.n, next(self.ctx.axis), AxisType.UPCAST)), ks[:-1])
    if not own and _rlen(ks[-1]) % self.n != 0: raise NoLanes("a is not in memory, its rows are no vectors")
    n = 1 if own else _rlen(ks[-1]) // self.n
    row = UOp.alloc((_size(outer)*n*self.n,), self.dt, addrspace=AddrSpace.REG)
    for i, vals in enumerate(itertools.product(*(range(_rlen(r)) for r in outer), range(n))):
      at = {r: r.const_like(v) for r, v in zip(outer, vals)} | ({} if own else {ks[-1]: lanes.lane + vals[-1]*self.n})
      lanes.into(_simplify(a, at), _at(row, UOp.const(i*self.n, dtypes.weakint)), gate if own else _TRUE)
    return row.index(_flat_index([*ks, self.lane])) if own else row.after(lanes.done()).index(_flat_index(ks))

  def runs(self, a:UOp, w:UOp, ks:list[UOp], own:bool, inside:bool=False, each:int|None=None) -> list[Run]:
    """the sum as runs that read a with a constant step and w consecutively, so many for each step. inside: all gates of a are true"""
    w_idx, each, vlen = w.src[1].get_idx(), each or self.n, SIMD_BYTES // w.dtype.itemsize
    if any(_stride(w_idx, r) is None for r in ks): raise NoLanes("w")
    ks = sorted(ks, key=lambda r: -abs(unwrap(_stride(w_idx, r))))
    # the innermost axis of a row is not split into single steps if a is consecutive there
    inner = ks[-1] if not own and _stride(w_idx, ks[-1]) == each else None
    def steps(at:dict[UOp, UOp], pos:int, k:UOp|None=None) -> Run|None:
      """the steps of the axis k, or one step. None if a is not in memory, or not consecutive along k. Only rows can have another pad value than 0"""
      if (la:=_load_at(a, at)) is None or (la[1] and each != 1): return None
      (gate, pad, p), n, by, first = la, 1 if k is None else _rlen(k), 0 if own else 1, self.zero if k is None else self.zero | {k: k.const_like(0)}
      wp = _at(w.src[0], w_idx.substitute(at).substitute(first))
      if p.op is not Ops.INDEX: return Run(gate, pad, wp, wp, n, by, pos)
      if own and (self.lane in gate.ranges or _stride(p.src[1], self.lane) != 1): return None  # its values for the lanes are no vector
      if k is not None and (k in gate.ranges or not (by:=_stride(p.src[1], k) or 0) > 0): return None
      return Run(_TRUE if inside else gate, pad, _at(p.src[0], p.src[1].substitute(first)), wp, n, by, pos)
    ret, pos = list[Run](), 0
    for vals in itertools.product(*(range(_rlen(r)) for r in (ks if inner is None else ks[:-1]))):
      at = {r: r.const_like(v) for r, v in zip(ks, vals)}
      new = [steps(at if inner is None else at | {inner: inner}, pos, inner)]
      if new[0] is None and inner is not None and _rlen(inner) % 8 == 0 and _rlen(inner) > 8:
        # e.g. a concat along this axis: groups of 8 come from one of the buffers
        k0 = inner.replace(src=(inner.src[0].const_like(8),))
        new = [steps(at | {inner: k0 + v}, pos + v, k0) for v in range(0, _rlen(inner), 8)]
      for x in new:
        if x is None: raise NoLanes("a is not in memory")
        pos += x.n
        if x.gate.op is Ops.CONST and not x.gate.val and each != 1: continue
        last = ret[-1] if ret and ret[-1][:2] == x[:2] and _distance(ret[-1].w, x.w) == ret[-1].n*each else None
        if last is not None and (by:=_distance(last.a, x.a)) is not None and own and last.n == 1: ret[-1] = last._replace(n=2, step=by)
        elif last is not None and by == last.n*last.step and (own or x.step == last.step): ret[-1] = last._replace(n=last.n + x.n)
        else: ret.append(x)
    if any(x.w.src[1].divides(vlen) is None for x in ret): raise NoLanes("w is not aligned")
    return ret

# ***** which instruction calculates a vector: vec(u) stands for the values of u for consecutive lanes, saturated. Every rule replaces it by an
# instruction, and by the vec of what that needs. An expression has no vectors if a vec is left at the end *****

def _vec(u:UOp) -> UOp: return UOp.native("vec").call(u)
def _is_vec(*src:UPat, op:Ops|tuple[Ops, ...]|None=None, dtype=None, name:str="u", **kwargs) -> UPat:
  return UPat(Ops.CALL, src=(UPat.native("vec"), UPat(op, dtype, src or None, name=name, **kwargs)))
def _ins(name:str, *args:UOp, imm:tuple[int, ...]=()) -> UOp:
  """a helper that writes one vector: its arguments are vectors, pointers and numbers"""
  return UOp.native(("ins", name, *imm)).call(*args)

def _strip(u:UOp) -> UOp:
  """without casts that change nothing: what is left is int8 or int16, or wider and saturated"""
  while u.op is Ops.CAST and u.dtype in dtypes.sints and u.src[0].dtype in dtypes.sints and \
        u.dtype.min <= (b:=value_bounds(u.src[0], {}))[0] and b[1] <= u.dtype.max: u = u.src[0]
  return u

def _vec_const(ctx:Lanes, u:UOp) -> UOp|None:
  if (c:=_cval(u)) is None or (u.dtype == dtypes.uint8 and ctx.n != LANES): return None
  return UOp.native(("splat", c - 256 if u.dtype == dtypes.uint8 and c > 127 else max(ctx.lo, min(ctx.hi, c)))).call()

def _vec_load(ctx:Lanes, u:UOp) -> UOp|None:
  buf, idx, valid = u.src[0], u.src[1].get_idx(), u.src[1].get_valid()
  if valid is not _TRUE:
    return None if ctx.lane in valid.ranges else UOp.native(("if",)).call(valid.logical_not(), _vec(u.const_like(0)), _vec(buf.index(idx)))
  if ctx.lane not in idx.ranges: return _ins(f"vdup{ctx.kind}", u) if u.dtype == ctx.dt else None
  if _stride(idx, ctx.lane) != 1: return None
  p = _at(buf, idx.substitute(ctx.zero))
  if u.dtype.itemsize != ctx.dt.itemsize: return _ins("vext", p) if u.dtype == dtypes.int8 else None
  return p if p.src[1].divides(ctx.n) is not None else _ins("vget", p, ctx.used(ctx.dt.itemsize))

def _vec_table(ctx:Lanes, buf:UOp, x:UOp) -> UOp|None:
  """buf[(x + add) >> shift]"""
  if ctx.n == LANES: return None
  shift = add = 0
  while x.op is Ops.CAST: x = x.src[0]
  if x.op in (Ops.SHR, Ops.DIV, Ops.TRUNCDIV) and (c:=_cval(x.src[1])) is not None and c > 0:
    if x.op is not Ops.SHR and (c & (c-1) or value_bounds(x.src[0], {})[0] < 0): return None
    x, shift = x.src[0], c if x.op is Ops.SHR else c.bit_length() - 1
  if x.op is Ops.ADD and (c:=_cval(x.src[1])) is not None: x, add = x.src[0], c
  return _ins("vlut16", _at(buf, UOp.const(0, dtypes.weakint)), _vec(x), imm=(add, shift)) if ctx.fits(x) else None

def _vec_minmax(ctx:Lanes, op:str, a:UOp, b:UOp) -> UOp:
  if _cval(a) is not None: a, b = b, a
  if (c:=_cval(b)) is not None and (c <= ctx.lo if op == "vmax" else c >= ctx.hi): return _vec(a)  # saturated anyway
  return _ins(op + ctx.kind, _vec(a), _vec(b))

def _vec_pool(ctx:Lanes, u:UOp) -> UOp|None:
  """the maximum of a window, step by step: the steps are pairs of a gate and a vector"""
  if not all(map(_is_const_rng, u.src[1:])): return None
  steps: list[UOp] = []
  for vals in itertools.product(*(range(_rlen(r)) for r in u.src[1:])):
    x, g = _simplify(u.src[0], {r: r.const_like(v) for r, v in zip(u.src[1:], vals)}), _TRUE
    while x.op is Ops.WHERE and ctx.lane not in x.src[0].ranges and (c:=_cval(x.src[2])) is not None and c <= ctx.lo:
      x, g = x.src[1], _and(g, x.src[0])
    if (c:=_cval(x)) is None or c > ctx.lo: steps += [g, _vec(x)]
  return UOp.native(("pool",)).call(*steps)

def _vec_sum(ctx:Lanes, u:UOp) -> UOp|None:
  """(a dot product + rest) >> shift, or (a*b + c*d + .. + add) >> shift"""
  if ctx.lane not in u.ranges or (u.dtype == dtypes.int64 and ctx.n == LANES): return None
  acc, shift = (u.src[0], _cval(u.src[1])) if u.op is Ops.SHR else (u, 0)
  steps = None
  if acc.op is Ops.CALL and acc.src[0].arg.code[0] == "fits": acc, steps = acc.src[1], acc.src[0].arg.code[1]
  if shift is None or not 0 <= shift < (LANE_BITS if ctx.n == LANES else 32): return None
  sums, rest = partition(graph_rewrite(acc, sym).split_uop(Ops.ADD), lambda x: x.op is Ops.REDUCE)
  if sums: return UOp.native(("dot", shift, steps)).call(sums[0], *rest) if len(sums) == 1 else None
  consts, terms = partition(rest, lambda t: _cval(t) is not None)
  add, factors, most = sum(unwrap(_cval(c)) for c in consts), [], 0
  for t in terms:
    a, b = t.src if t.op is Ops.MUL else (t.src[0], UOp.const(1 << c, dtypes.int32)) if t.op is Ops.SHL and (c:=_cval(t.src[1])) is not None else \
           (t, UOp.const(1, dtypes.int32))
    most += max(abs(i*j) for i in value_bounds(a, {}) for j in value_bounds(b, {}))
    if _cval(a) is not None: a, b = b, a
    n, c = 1, _cval(b)
    while c is not None and not ctx.lo <= c <= ctx.hi and c % 2 == 0: n, c = n * 2, c // 2
    if n > 4 or (c is not None and not ctx.lo <= c <= ctx.hi): return None  # a large factor
    if not ctx.fits(a) or (c is None and not ctx.fits(b)): return None
    factors += [_vec(a), _vec(b if c is None else UOp.const(c, dtypes.int32))] * n
  return UOp.native(("muls", add, shift)).call(*factors) if most + abs(add) <= ctx.limit(u) else None

_INT, _A, _B = (*dtypes.sints, dtypes.uint8), UPat.var("a"), UPat.var("b")
pm_vec = PatternMatcher([
  (_is_vec(op=Ops.CAST), lambda u: _vec(x) if (x:=_strip(u)) is not u else None),
  # int8 vectors have the bits of uint8 values, int16 vectors would need the values
  (_is_vec(UPat.var("x", (dtypes.int8, dtypes.uint8)), op=Ops.BITCAST), lambda ctx,u,x: _vec(x) if ctx.n == LANES else None),
  (_is_vec(op=(Ops.CONST, Ops.CAST)), _vec_const),
  # the same condition for all lanes
  (_is_vec(UPat.var("c"), _A, _B, op=Ops.WHERE, dtype=_INT), lambda ctx,u,c,a,b:
   UOp.native(("if",)).call(c, _vec(a.cast(u.dtype)), _vec(b.cast(u.dtype))) if ctx.lane not in c.ranges else None),
  # memory
  (_is_vec(op=Ops.INDEX, dtype=(dtypes.int8, dtypes.uint8, dtypes.int16)), _vec_load),
  (_is_vec(UPat.var("buf"), UPat.var("x", dtypes.uint8).cast(), op=Ops.INDEX, dtype=(dtypes.int8, dtypes.uint8)), lambda ctx,u,buf,x:
   _ins("vlut", ctx.once("vwide", 256, _at(buf, UOp.const(0, dtypes.weakint))), _vec(x)) if ctx.n == LANES and buf.max_numel() == 256 else None),
  (_is_vec(UPat.var("buf"), UPat.var("x"), op=Ops.INDEX, dtype=dtypes.int16), lambda ctx,u,buf,x: _vec_table(ctx, buf, x)),
  # the vectors are signed: uint8 values are only copied and selected
  (_is_vec(_A, _B, op=Ops.MAX, dtype=dtypes.sints), lambda ctx,u,a,b: _vec_minmax(ctx, "vmax", a, b)),
  (_is_vec(_A < _B, _A, _B, op=Ops.WHERE, dtype=dtypes.sints), lambda ctx,u,a,b: _vec_minmax(ctx, "vmin", a, b)),
  (_is_vec(UPat((Ops.CMPEQ, Ops.CMPNE), src=(UPat.var("c", dtypes.bool), UPat.cvar("k").or_casted()), name="eq"), _A, _B, op=Ops.WHERE, dtype=_INT),
   lambda u,eq,c,k,a,b: _vec(c.where(b, a) if bool(k.val) is (eq.op is Ops.CMPNE) else c.where(a, b))),
  (_is_vec(UPat.var("x") < UPat.var("y"), _A, _B, op=Ops.WHERE, dtype=_INT), lambda ctx,u,x,y,a,b:
   _ins(f"vsel{ctx.kind}", *[_vec(v) for v in (x, y, a.cast(u.dtype), b.cast(u.dtype))])
   if all((_cval(v) is not None or v.dtype in dtypes.ints) and ctx.fits(v) for v in (x, y)) else None),
  (_is_vec(op=Ops.REDUCE, dtype=dtypes.sints, arg=(Ops.MAX, 0)), _vec_pool),
  (_is_vec(op=(Ops.SHR, Ops.ADD, Ops.MUL, Ops.SHL, Ops.CALL), dtype=(dtypes.int32, dtypes.int64)), _vec_sum),
])

def _vec_prelu(ctx:Lanes, u:UOp, x:UOp, zero:UOp, neg:UOp, pos:UOp) -> UOp|None:
  """x < 0 ? (x*a + half) >> shift : x, or 2*x"""
  def code(v:UOp): return v.src[0].arg.code if v.op is Ops.CALL else ()
  match code(zero), (code(neg), *neg.src[1:]), (code(pos), *pos.src[1:]):
    case ("splat", 0), (("muls", half, shift), a, b), (more, *twice) if code(u) == ("ins", f"vsel{ctx.kind}") and x in (a, b):
      if half != (1 << shift) >> 1 or -half < ctx.lo: return None
      if pos is not x and (more != ("muls", 0, 0) or x not in twice or [("splat", 2)] != [code(v) for v in twice if v is not x]): return None
      return _ins(f"vprelu{'2'*(pos is not x)}{ctx.kind}", x, b if a is x else a, UOp.native(("splat", -half)).call(), imm=(shift,))
  return None
pm_vec_fused = PatternMatcher([(UPat(Ops.CALL, src=(UPat(), *map(UPat.var, ("x", "zero", "neg", "pos"))), name="u"), _vec_prelu)])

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
  if (lanes:=_lanes(ctx, end.src[1:])) is None or _rlen(lanes.lane) != lane_count(end) or _stride(idx, lane:=lanes.lane) != 1: return None
  # an axis that is no multiple of 16 was padded, its last vector is only valid in part
  part, rest = partition(valid.split_uop(Ops.AND), lambda g: lane in g.ranges)
  if part:
    if len(part) != 1 or part[0].op is not Ops.CMPLT or _stride(part[0].src[0], lane) != 1 or lane in part[0].src[1].ranges: return None
    lanes.count = graph_rewrite((part[0].src[1] - part[0].src[0].substitute(lanes.zero)).cast(dtypes.int32).minimum(lanes.n), sym)
    x = graph_rewrite(x.substitute({part[0]: _TRUE}), sym)
  if o.dtype == dtypes.uint8 and x.op is Ops.BITCAST: x = x.src[0]  # only the bits are stored
  gate, dst, same = graph_rewrite(_TRUE.uand(*rest), sym), _at(o.src[0], idx.substitute(lanes.zero)), o.dtype.itemsize == lanes.dt.itemsize
  whole = lanes.count is None and same and dst.src[1].divides(lanes.n) is not None
  try: lanes.into(x, t:=dst if whole else lanes.temp(), gate)
  except NoLanes: return None
  if not whole: lanes.call("vput" if same else "vnarrow", dst, t, lanes.used(o.dtype.itemsize), gate=gate)
  return lanes.done().end(*[r for r in end.src[1:] if r is not lane]) if lanes.lines else None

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

# ***** the C helpers a kernel calls, by name *****

def _helper_def(name:str, mock:bool) -> str:
  kind, *args = name.split("_")
  if kind == "qld": return _pie_qld(int(args[0]), int(args[1]))
  if kind in ("qdot", "qdotz"): return _pie_qdot(kind, args[0], int(args[1]), int(args[2]), mock)
  if kind.removesuffix("16") in (*_QACC_OPS, "vget", "vdup", *_VECTOR_OPS): return _pie_lanes(kind, args)
  if kind in ("qsplit", "qjoin", "qwide"): return _pie_pieces(kind, int(args[0]) if args else 0)
  if kind in ("rint", "floor"): return _rint_clamp_def(kind, args[0], *[int(a.replace("m", "-")) for a in args[1:]])
  # QEMU's ee.ldxq.32 loads the word before the one that the chip loads
  if kind == "vlut" and mock: return _cdef("VLUT", (vlut:=_HELPERS["vlut"])[0], vlut[1].replace('("', '("addi.n %1,%1,4\\n', 1))
  return _cdef(kind.upper(), *_HELPERS[kind])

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

def _tile_dcache(k):
  """What every step of the outermost loop reads again, like the weights for every pixel or the values of an attention, has to stay in the data
  cache. If it is too large, the first loop that it has for itself goes outermost, except for as many of its steps as fit"""
  if len(axes:=k.upcastable_dims()) < 2: return k
  outer, own = [k.rngs[i] for i in axes], dict[int, int]()
  for x in k.bufs:
    if outer[0] not in x.src[1].ranges and (first:=next((i for i, r in enumerate(outer) if r in x.src[1].ranges), None)) is not None:
      own[first] = own.get(first, 0) + x.src[0].max_numel() * x.src[0].dtype.itemsize
  if not own or own[at:=max(own, key=lambda i: own[i])] <= DCACHE_BYTES: return k
  n, tk = _rlen(outer[at]), k.copy()
  tile = max(d for d in range(1, n + 1) if n % d == 0 and (d == 1 or own[at] * d <= DCACHE_BYTES * n))
  try:
    if tile > 1: tk.apply_opt(Opt(OptOps.SPLIT, axes[at], (tile, AxisType.LOOP)))
    for aa, bb in reversed(list(itertools.pairwise(axes[:at+1]))): tk.apply_opt(Opt(OptOps.SWAP, aa, bb))
  except KernelOptError: return k
  return tk

def _out_stride(k, r:UOp) -> int: return abs(_stride(k.ast.src[0].src[0].src[0].src[1].get_idx(), r) or 0)

def lane_axes(k) -> list[tuple[PatternMatcher, UOp|None, int]]:
  """The axes that can have the vectors, the best one first, as (rules, axis, steps): 16 steps at a time, or 8 with int16 values, for a kernel that is
  one store, or for a sum in it. An exact sum of products can have any number of them, also only one"""
  n, uops = lane_count(k.ast), k.ast.toposort()
  def inner_first(*ops:Ops) -> list[UOp]:
    return dedup([r for op in ops for u in uops if u.op is op and u.dtype in (dtypes.int32, dtypes.int64)
                  for r in reversed(_const_rngs(AxisType.WEAK, u.ranges))])
  axes: list[tuple[PatternMatcher, UOp|None, int]] = []
  if len(k.ast.src) == 1 and _STORE.match(k.ast.src[0], {}):
    axes += [(pm_lane_store, r, n) for r in _const_rngs(AxisType.WEAK, k.ast.src[0].src[1:]) if _out_stride(k, r) == 1 and _rlen(r) > n // 4]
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

def _optimize_esp32s3(k):
  k = k.copy()
  k.ast = graph_rewrite(k.ast, pm_narrow_gate, name="narrow gates")
  for pm, lane, m in lane_axes(k):
    if (tk:=split_lane(k, pm, lane, m)) is None: continue
    if pm is pm_lane_store:  # the output is written consecutively
      for i, x in enumerate(loops:=tk.upcastable_dims()):
        if (y:=max(loops[i:], key=lambda j: _out_stride(tk, tk.rngs[j]))) != x: tk.apply_opt(Opt(OptOps.SWAP, x, y))
    return _apply_multicore(_tile_dcache(tk))
  k.ast = graph_rewrite(k.ast, pm_forget_fits, name="no lanes")
  return _apply_multicore(hand_coded_optimizations(k))

# Programmatically derive _RINT and _FLOOR from UOp.round() and floor() (single source of truth, tracks elementwise.py automatically)
def _uop_to_upat(u:UOp, vmap:dict[UOp, UPat]) -> UPat:
  if u in vmap: return vmap[u]
  if u.op is Ops.CONST: return UPat.const(u.arg, u.dtype)
  return UPat(u.op, u.dtype, src=tuple(_uop_to_upat(s, vmap) for s in u.src), arg=u.arg)

_VX = UOp.variable("_esp_rx", -1e9, 1e9, dtypes.float32)
_RINT, _FLOOR = [_uop_to_upat(graph_rewrite(u, sym), {_VX: UPat.var("x", dtypes.float32)}) for u in (_VX.round(), _VX.floor())]
_RINT_GATE = UPat(_RINT.op, dtypes.float32, src=tuple(UPat(s.op) for s in unwrap(_RINT.src)[0]), name="w")
def _rounded(kind:str) -> UOp: return _ncall(f"__esp32s3_{kind}f({{0}})", _VX, dtype=dtypes.float32)
def _clamped(kind:str) -> UPat:
  """a value that is rounded to an integer by a helper, clamped, and cast to int8 or int16: there are instructions for this"""
  call = UPat(Ops.CALL, src=(UPat(Ops.NATIVE, arg=_rounded(kind).body.arg), UPat.var("x")), name="call")
  least = (UPat.any(call, call + UPat.cvar("c")).named("v") < UPat.cvar("lo")).where(UPat.cvar("lo"), UPat.var("v"))
  return (UPat.cvar("hi") < least).where(UPat.cvar("hi"), least).cast(_I_OP, name="out")

def _round_clamp(call:UOp, x:UOp, lo:UOp, hi:UOp, v:UOp, out:UOp, c:UOp|None=None) -> UOp|None:
  if not all(float(u.arg).is_integer() for u in (lo, hi, c) if u is not None): return None
  lo_i, hi_i, c_i = int(lo.arg), int(hi.arg), 0 if c is None else int(c.arg)
  if not out.dtype.min <= lo_i <= hi_i <= out.dtype.max or abs(c_i) >= 1<<21: return None
  kind = "rint" if call.body.arg == _rounded("rint").body.arg else "floor"
  name = f"{kind}_{'s8' if out.dtype == dtypes.int8 else 's16'}_{lo_i}_{hi_i}".replace("-", "m")
  return _ncall(f"__esp32s3_{name}({{0}}, {c_i})", x, dtype=out.dtype)

pm_floor = PatternMatcher([(_FLOOR, lambda x: _ncall("__esp32s3_floorf({0})", x, dtype=dtypes.float32)), (_clamped("floor"), _round_clamp)])
def _trunc(x:UOp) -> UOp:
  """to an int and back, with the sign of x also for 0. From 2**23 on (the bits 0x4b000000) every float is an integer, or inf or nan"""
  u, sign = x.bitcast(dtypes.uint32), UOp.cconst(1 << 31, dtypes.uint32)
  whole = x.cast(dtypes.int32).cast(dtypes.float32).bitcast(dtypes.uint32) | (u & sign)
  return ((u & UOp.cconst((1 << 31) - 1, dtypes.uint32)) < UOp.cconst(0x4b000000, dtypes.uint32)).where(whole.bitcast(dtypes.float32), x)
pm_trunc = PatternMatcher([(UPat(Ops.TRUNC, src=(UPat.var("x"),)), _trunc)])

def _turns(uops:list[UOp]) -> list[UOp]:
  """The loops that start where the last one of them stopped, in this kernel or in the one before: what was used last is still in the data cache.
  They are the outermost loops that use more than the cache keeps, or the loop in one if every step of that one reads a buffer again and uses more.
  Not loops with many small steps: to calculate the addresses in both directions takes some 25 cycles for each"""
  nest, ret = list[UOp](), list[UOp]()
  if any(u.op is Ops.PARAM and u.addrspace is AddrSpace.ALU for u in uops): return ret  # one row of a kernel, the next one is another kernel's
  uses = [(u.src[0].buf_uop, {r for x in UOp.sink(u.src[1]).toposort(lambda x: x.op is not Ops.RANGE) for r in x.src if r.op is Ops.RANGE})
          for u in uops if u.op is Ops.INDEX and u.src[0].buf_uop.op is Ops.PARAM]
  for u in uops:
    if u.op in {Ops.END, Ops.BACKEDGE}: nest.pop()
    if u.op is not Ops.RANGE: continue
    if len(nest) < 2 and _rlen(u) <= TURN_MAX and u.axis_type is AxisType.WEAK and all(r.src[0].vmin == r.src[0].vmax for r in (u, *nest)):
      steps = {b: _rlen(nest[0]) if any(nest[0] in ls for c, ls in uses if c is b) else 1 for b, ls in uses if ls & {u, *nest}} if nest else \
              {b: 1 for b, ls in uses if u in ls}
      if 1 in steps.values() and sum(b.max_numel() * b.dtype.itemsize // n for b, n in steps.items()) > DCACHE_BYTES:
        ret = [*[r for r in ret if r not in nest], u]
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
    (_RINT_GATE, lambda w: next((_ncall("__esp32s3_rintf({0})", m["x"], dtype=dtypes.float32) for m in _RINT.match(w, {})), None)),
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
    called = [n for u in uops if u.op is Ops.CALL and u.body.op is Ops.NATIVE for n in re.findall(r"__esp32s3_(\w+)\(", str(u.body.arg.code))]
    if "qstart" in (names:=set(called)): names.add("qbias")
    hdr = [*(prefix or []), *(_helper_def(n, self.target.interface == "MOCK") for n in sorted(names))]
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

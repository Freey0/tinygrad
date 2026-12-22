import re, itertools
from collections import defaultdict
from tinygrad.dtype import AddrSpace, DType, dtypes
from typing import Callable, NamedTuple, Sequence
from tinygrad.helpers import Target, round_up
from tinygrad.renderer import Compiler, Renderer, tc
from tinygrad.renderer.cstyle import ClangRenderer, TCCRenderer, pm_narrow_uint
from tinygrad.uop.ops import Ops, PatternMatcher, UOp, UPat

# Freestanding C prelude for ESP32-S3 (no libm/libc: volatile prevents GCC from folding rintf under -ffast-math or emitting memset in pack).
ESP32S3_PRELUDE = r"""#ifndef TINYGRAD_ESP32S3
#define TINYGRAD_ESP32S3
static inline float __esp32s3_truncf(float x) {
  union { float f; unsigned int u; } v = { x };
  int e = (int)(v.u >> 23) % 256 - 127;
  if (e < 23) v.u &= e < 0 ? 0x80000000u : ~(0x7FFFFFu >> e);
  return v.f;
}
static inline float __esp32s3_rintf(float x) {
  if (!(__builtin_fabsf(x) < 8388608.0f)) return x;
  float t = __builtin_copysignf(8388608.0f, x);
  volatile float y = x + t;
  return __builtin_copysignf(y - t, x);
}
static inline void __esp32s3_fill(void *d, int v, int n) {
  for (int i = 0; i < n / 4; i++) ((volatile int *)d)[i] = (v & 0xFF) * 0x01010101;
}
static inline void __esp32s3_pack(volatile signed char *d, const signed char *s, int m, int n, int nb) {
  for (int i = 0; i < m; i++) for (int j = 0; j < nb; j++) *d++ = j < n ? *s++ : 0;
}
#ifdef __XTENSA__
static inline signed char __esp32s3_rint_s8(float x, int c) {
  int r;
  __asm__("round.s %0, %1, 0" : "=r"(r) : "f"(x));
  __asm__("clamps %0, %0, 22" : "+r"(r));
  r += c;
  __asm__("clamps %0, %0, 7" : "+r"(r));
  return (signed char)r;
}
static inline void __esp32s3_zero(void *s, int n) {
  __asm__ volatile("ee.zero.q q0\n\tloopgtz %1, 1f\n\tee.vst.128.ip q0, %0, 16\n1:" : "+r"(s) : "r"(n) : "memory");
}
#else
static signed char __esp32s3_q[96];
static inline void __esp32s3_zero(void *s, int n) { for (int i = 0; i < 4 * n; i++) ((int *)s)[i] = 0; }
#define _ESP32S3_DOT(N, T) static inline int __esp32s3_dot_##N(const void *a, const void *b, int n) { \
  int r = 0; for (int i = 0; i < n; i++) r += ((const T *)a)[i] * ((const T *)b)[i]; return r; }
_ESP32S3_DOT(s8, signed char)
_ESP32S3_DOT(s16, short)
static inline signed char __esp32s3_rint_s8(float x, int c) {
  union { float f; int i; } v = { x + 12582912.0f };
  int r = (v.i > 0 ? v.i : 0) + c - 0x4B400000;
  return (signed char)(r < -128 ? -128 : r > 127 ? 127 : r);
}
#endif
#endif"""

def _cdef(name:str, sig:str, xtensa:str, host:str) -> str:
  return (f"#ifndef TINYGRAD_ESP32S3_{name}\n#define TINYGRAD_ESP32S3_{name}\nstatic inline {sig} {{\n"
          f"#ifdef __XTENSA__\n  {xtensa}\n#else\n  {host}\n#endif\n}}\n#endif")

def _pie_qld(i:int, n:int) -> str:
  ld = "\\n".join(f"ee.vld.128.ip q{2+i+j},%[a],16" for j in range(n))
  return _cdef(f"QLD_{i}_{n}", f"void __esp32s3_qld_{i}_{n}(const void *a)",
               f'__asm__ volatile("{ld}" : [a]"+r"(a) : "m"(*(const char (*)[{16*n}])a));',
               f"for (int j = 0; j < {16*n}; j++) __esp32s3_q[{16*i}+j] = ((const signed char *)a)[j];")

def _pie_qdot(op:str, dt:str, n:int, m:int) -> str:
  def step(e:int) -> str:
    return f"{'ip' if e % n != n - 1 else 'xp'} q{e%2},%[b],{'16' if e % n != n - 1 else '%[skip]'}"
  per = 1 + n % 2
  tail = (m - 1) % per + 1
  init = "ee.zero.accx" if op == "qdotz" else "ee.ld.accx.ip %[s],0"
  lines = [f"ee.vld.128.{step(0)}", f"ee.vld.128.{step(1)}", "loopgtz %[n],1f"]
  for cnt, is_tail in ((per, False), (tail, True)):
    if is_tail: lines.append("1:")
    for e in range(cnt * n):
      if e % n == 0: lines.append(init)
      if is_tail and e >= cnt * n - 2: lines.append(f"ee.vmulas.{dt}.accx q{e%2},q{2+e%n}")
      else: lines.append(f"ee.vmulas.{dt}.accx.ld.{step(e+2)},q{e%2},q{2+e%n}")
      if e % n == n - 1: lines.append("ee.st.accx.ip %[s],8")
  asm, acc = "\\n".join(lines), "0" if op == "qdotz" else "s[2*i]"
  return _cdef(f"{op}_{dt}_{n}_{m}", f"void __esp32s3_{op}_{dt}_{n}_{m}(int *s, const void *b, int skip)",
               f'int n = {(m-tail)//per}; __asm__ volatile("{asm}" : [s]"+r"(s), [b]"+r"(b) : [skip]"r"(skip), [n]"r"(n) : "memory");',
               f"for (int i = 0; i < {m}; i++) s[2*i] = {acc} + "
               f"__esp32s3_dot_{dt}(__esp32s3_q, (const signed char *)b + i*(skip + {16*(n-1)}), {16*n//(int(dt[1:])//8)});")

def _const(u:UOp) -> int|None: return int(c.val) if (c:=u.src[0] if u.op is Ops.CAST else u).op is Ops.CONST else None

def _native(code:str, *args:UOp) -> UOp: return UOp.native(code, dtype=dtypes.void, fmt=True).call(*args)

class Vec(NamedTuple):
  """16 bytes in memory: offsets from the same key can be compared, a gated one reads the value in pad where the gate is not set"""
  key: tuple
  off: int
  ptr: UOp
  gate: UOp|None = None
  pad: int = 0

def _lane(l:UOp) -> Vec|None:
  """where a lane is loaded from"""
  v, i = (l.src[0], _const(l.src[1])) if l.op is Ops.INDEX else (l, 0)
  if v.op is not Ops.LOAD or i is None or v.src[0].op not in (Ops.INDEX, Ops.SHRINK) or v.src[0].src[1].op is Ops.WHERE: return None
  if v.src[0].src[0].addrspace not in (AddrSpace.GLOBAL, AddrSpace.LOCAL): return None
  gate, alt = v.src[2] if len(v.src) == 3 else None, v.src[1].src if len(v.src) == 3 and v.src[1].op is Ops.STACK else v.src[1:2]
  if len(pads:={_const(c) for c in alt} or {0}) != 1 or (pad:=pads.pop()) is None or (pad != 0 and l.dtype != dtypes.int8): return None
  terms = list(v.src[0].src[1].split_uop(Ops.ADD))
  key = (v.src[0].src[0], frozenset(t for t in terms if _const(t) is None), gate)
  return Vec(key, (sum(_const(t) or 0 for t in terms) + i)*l.dtype.itemsize, v.src[0], gate, pad)

def _vectors(lanes:Sequence[UOp]) -> list[Vec]|None:
  """the 16-byte loads that hold the lanes in order"""
  n = 16 // lanes[0].dtype.itemsize
  if len(lanes) % n or any(l.op is not Ops.INDEX or l.src[0] is not lanes[i-i%n].src[0] or _const(l.src[1]) != i%n for i,l in enumerate(lanes)):
    return None
  vs = [v for l in lanes[::n] if l.src[0].max_numel() == n and (v:=_lane(l)) is not None]
  return vs if len(vs) == len(lanes)//n else None

def _runs(vs:list[int], key:Callable[[int], Vec]) -> list[list[int]]:
  """splits vs where the vectors do not follow each other in memory"""
  cuts = [i for i in range(len(vs)) if i == 0 or key(vs[i])[:2] != (key(vs[i-1]).key, key(vs[i-1]).off + 16)]
  return [vs[i:j] for i,j in zip(cuts, [*cuts[1:], len(vs)])]

class _PIE:
  """replaces every WMMA with calls to PIE routines, that multiply up to 6 vectors of a with the same vectors of each row of b.
  the sum of a row is in a 64-bit slot: that is how the 40-bit accumulator is stored"""
  def __init__(self, sink:UOp):
    uops = list(sink.toposort())
    self.slot = itertools.count(min([0]+[u.arg.slot for u in uops if u.op is Ops.BUFFER])-1, -1)
    self.users: defaultdict[UOp, list[UOp]] = defaultdict(list)
    for u in uops:
      for x in u.src: self.users[x].append(u)
    self.written = {u.src[0].buf_uop for u in uops if u.op is Ops.STORE}
    self.cache: dict[tuple, UOp] = {}
    self.subs: dict[UOp, UOp] = {}
    for w in uops:
      if w.op is Ops.WMMA: self.lower(w)

  def buffer(self, n:int, dt:DType) -> UOp: return UOp.placeholder((n,), dt, next(self.slot), AddrSpace.REG)

  def once(self, key:tuple, n:int, code:str, *args:UOp) -> UOp:
    if key not in self.cache: self.cache[key] = (buf:=self.buffer(n, dtypes.int8)).after(_native(code, buf, *args))
    return self.cache[key]

  def rows(self, lanes:Sequence[UOp], k:int, gates:bool) -> list[Vec]:
    """the vectors of the rows of k lanes, the last one of a row is filled up with zeros"""
    n = 16 // (dt:=lanes[0].dtype).itemsize
    if k % n == 0 and (vs:=_vectors(lanes)) is not None and (gates or all(v.gate is None for v in vs)): return vs
    m, nk, ads = len(lanes)//k, round_up(k, n), [_lane(l) for l in lanes]
    # the short rows of a buffer that is only read are copied to vectors once per kernel
    if m > 1 and dt == dtypes.int8 and (p:=ads[0]) is not None and p.gate is None and (src:=p.key[0]) not in self.written:
      total = src.max_numel()
      if all(v is not None and v[:2] == (p.key, p.off+i) for i,v in enumerate(ads)) and total % k == p.off % k == 0 and total//k*nk <= 2048 and \
         all(t.op is Ops.MUL and (_const(t.src[1]) or 1) % k == 0 for t in p.key[1]):
        buf = self.once((src, k), total//k*nk, f"__esp32s3_pack({{0}}, {{1}}, {total//k}, {k}, {nk});", src)
        at = p.ptr.src[1].alu(Ops.TRUNCDIV, UOp.cconst(k, dtypes.int32)) * UOp.cconst(nk, dtypes.int32)
        return [Vec((buf,), 16*i, buf.index(at + UOp.cconst(16*i, dtypes.int32))) for i in range(m*nk//16)]
    buf = self.buffer(m*nk, dt)
    if k != nk: buf = buf.after(_native(f"__esp32s3_zero({{0}}, {m*nk//n});", buf))
    buf = buf.after(*[buf.index(UOp.cconst(i//k*nk+i%k, dtypes.int32)).store(l) for i,l in enumerate(lanes)])
    return [Vec((buf,), 16*i, buf.index(UOp.cconst(n*i, dtypes.int32))) for i in range(m*nk//n)]

  def lower(self, w:UOp):
    (n, _, k), dt = w.arg[0], w.arg[1]
    la, lb = [list(x.src) if x.op is Ops.STACK else [x.index(UOp.cconst(i, dtypes.int32)) for i in range(x.max_numel())] for x in w.src[:2]]
    if k*dt.itemsize % 16 and len(offs:=[v.off for l in lb[:k] if (v:=_lane(l)) is not None]) == k:
      # the order of the products in a sum is free: the one of b in memory
      perm = sorted(range(k), key=offs.__getitem__)
      la, lb = [la[i] for i in perm], [lb[r*k+i] for r in range(n) for i in perm]
    if n == 1 and any(v is not None and v.gate is not None for v in map(_lane, lb)): la, lb = lb, la
    a, b = self.rows(la, k, True), self.rows(lb, k, False)
    per, args, code = len(b)//n, list[UOp](), list[str]()
    def ref(u:UOp) -> str:
      if u not in args: args.append(u)
      return f"{{{args.index(u)}}}"
    def ptr(v:Vec) -> str:
      if v.gate is None: return ref(v.ptr)
      pad = self.once(("pad", v.pad), 96, f"__esp32s3_fill({{0}}, {v.pad}, 96);")
      return f"({ref(v.gate)} ? (const void*)({ref(v.ptr)}) : (const void*)({ref(pad)}))"

    acc = w.src[2].src if w.src[2].op is Ops.STACK else (w.src[2],)
    outs = [[o for o in self.users[w] if o.op is Ops.INDEX and _const(o.src[1]) == i] for i in range(n)]
    assert sum(map(len, outs)) == len(self.users[w]), "a WMMA is read by lane"
    # a sum that goes back to the registers it started from stays in their slots
    regs = [(l.src[0].src[0].without_after, _const(l.src[0].src[1])) for l in acc if l.op is Ops.LOAD and l.src[0].addrspace is AddrSpace.REG]
    stores = [s for os in outs for o in os for s in self.users[o]]
    inplace = len(regs) == n and [(regs[0][0], i) for i in range(n)] == regs == \
      [(s.src[0].src[0].without_after, _const(s.src[0].src[1])) if s.op is Ops.STORE else None for s in stores]
    slots = self.wide(acc[0].src[0].src[0]) if inplace else self.buffer(2*n, dtypes.int32)

    order = sorted(range(per), key=lambda v: ([x.key for x in b[:per]].index(b[v].key), b[v].off))
    stride = b[per].off - b[0].off if n > 1 else 0
    regular = all(b[r*per+v].key == b[v].key and b[r*per+v].off == b[v].off+r*stride for r in range(n) for v in range(per))
    for r,m in [(0, n)] if regular else [(r, 1) for r in range(n)]:
      runs = [(run, (len(run)+5)//6) for run in _runs(order, lambda v: b[r*per+v])]
      for ci,c in enumerate([run[len(run)*i//cnt:len(run)*(i+1)//cnt] for run,cnt in runs for i in range(cnt)]):
        at = 0
        for q in _runs(c, a.__getitem__):
          code.append(f"__esp32s3_qld_{at}_{len(q)}({ptr(a[q[0]])});")
          at += len(q)
        code.append(f"__esp32s3_{'qdot' if inplace or ci else 'qdotz'}_{'s8' if dt == dtypes.int8 else 's16'}_{at}_{m}"
                    f"({ref(slots)}+{2*r}, {ref(b[r*per+c[0]].ptr)}, {stride-16*(at-1)});")
    call = _native("\n".join(code), *args)
    if inplace: self.subs.update((s, call) for s in stores)
    else:
      for i,os in enumerate(outs):
        r = slots.after(call).index(UOp.cconst(2*i, dtypes.int32)).load()
        for o in os: self.subs[o] = r if _const(acc[i]) == 0 else r + acc[i]

  def wide(self, x:UOp) -> UOp:
    """the int32 register buffer x is (after) with a 64-bit slot for each of its elements"""
    if x.op is Ops.AFTER: return x.replace(src=(self.wide(x.src[0]), *x.src[1:]))
    if (x,) in self.cache: return self.cache[(x,)]
    n = x.max_numel()
    self.cache[(x,)] = ret = self.buffer(round_up(2*n, 4), dtypes.int32)
    for u in [u for u in self.users if u.op is Ops.INDEX and u.src[0].without_after is x]:
      base, stores = self.wide(u.src[0]), [s for s in self.users[u] if s.op is Ops.STORE]
      self.subs[u] = at = base.index(u.src[1] * UOp.cconst(2, dtypes.int32))
      zeros = [s for o in self.users[u.src[0]] if o.op is Ops.INDEX for s in self.users[o] if s.op is Ops.STORE and _const(s.src[1]) == 0]
      for s in stores:
        self.subs[s] = _native(f"__esp32s3_zero({{0}}, {ret.max_numel()//4});", base) if s in zeros and len(zeros) == n else \
          _native("({0})[0] = {1}; ({0})[1] = {1} >> 31;", at, s.src[1])
    return ret

_X = UPat.var("x", dtypes.float32)
_H, _RL, _RH = UPat(Ops.TRUNC, src=(_X,)) * 0.5, _X + -0.5, _X + 0.5
_TL, _TH = UPat(Ops.TRUNC, src=(_RL,)), UPat(Ops.TRUNC, src=(_RH,))
_RINT = (UPat.cvar(arg=0.0) < _X).eq(UPat(Ops.TRUNC, src=(_H,)).eq(_H)).where((_TL < _RL).where(_TL + 1.0, _TL), (_RH < _TH).where(_TH + -1.0, _TH))
_A = UPat(Ops.ADD, dtypes.float32, src=(UPat.var("r"), UPat.cvar("c")), name="a")
_LO = (_A < UPat.cvar(arg=-128.0)).where(UPat.cvar(arg=-128.0), _A).named("b")

class ESP32S3Renderer(ClangRenderer):
  has_shared, packed_args, supports_float4, hoist_loads, beam_loop_div, tensor_cores = False, False, False, False, 8, tc.esp32s3
  cache_tile_bytes, tc_tile = 32768, (16, 24)
  vec_widths, string_rewrite = {dtypes.int8: (16,), dtypes.int16: (8,)}, TCCRenderer.string_rewrite
  code_for_op = {k: v for k, v in ClangRenderer.code_for_op.items() if k is not Ops.SQRT} | {Ops.TRUNC: lambda x, dtype: f"__esp32s3_truncf({x})"}
  extra_matcher = pm_narrow_uint + PatternMatcher([
    (UPat(Ops.SINK, name="sink"), lambda sink: sink.substitute(subs) if (subs:=_PIE(sink).subs) else None),
    (UPat(Ops.WHERE, dtypes.float32, src=(UPat(Ops.CMPEQ), UPat(Ops.WHERE), UPat(Ops.WHERE)), name="w"),
     lambda w: next((UOp.native("__esp32s3_rintf({0})", dtype=dtypes.float32, fmt=True).call(m["x"]) for m in _RINT.match(w, {})), None)),
    ((UPat.cvar(arg=127.0) < _LO).where(UPat.cvar(arg=127.0), _LO).cast(dtypes.int8),
     lambda r, c, **_: UOp.native(f"__esp32s3_rint_s8({{0}}, {int(c.arg)})", dtype=dtypes.int8, fmt=True).call(r.src[1])
       if r.op is Ops.CALL and r.src[0].arg.code == "__esp32s3_rintf({0})" and c.arg == int(c.arg) and abs(c.arg) < 1<<21 else None),
  ])

  def __init__(self, target:Target):
    from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler
    self.target = target
    self.compiler = Compiler() if target.device == "NULL" else ESP32S3Compiler(bool(target.interface))

  def supported_dtypes(self):
    return Renderer.supported_dtypes(self) - {*dtypes.fp8s, dtypes.bfloat16, dtypes.half, dtypes.double, dtypes.long, dtypes.ulong}

  def render_vector_prefix(self, dt:DType, count:int) -> str:
    return (f"typedef {self.render_dtype(dt)} {self._render_dtype(dt, count, AddrSpace.REG)} "
            f"__attribute__((aligned({dt.itemsize}), vector_size({dt.itemsize*count})));")

  def render_buffer(self, x:UOp): return super().render_buffer(x)[:-1] + " __attribute__((aligned(16)));"

  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None) -> str:
    s = "\n".join(kernel)
    return super().render_kernel(function_name, kernel, bufs, uops, [
      *(prefix or []), ESP32S3_PRELUDE,
      *(_pie_qld(int(i), int(n)) for i, n in sorted(set(re.findall(r"__esp32s3_qld_(\d+)_(\d+)\(", s)))),
      *(_pie_qdot(o, t, int(n), int(m)) for o, t, n, m in sorted(set(re.findall(r"__esp32s3_(qdotz?)_(s\d+)_(\d+)_(\d+)\(", s)))),
    ])

  def _render_entry(self, function_name:str, bufs:list[tuple[str, tuple[UOp, bool]]]) -> str:
    a = ", ".join(f"*(const {self.render_dtype(u.dtype)}*)(const void*)&a[{i}]" if u.addrspace is AddrSpace.ALU else f"(void*)(unsigned int)a[{i}]"
                  for i, (_, (u, _)) in enumerate(bufs))
    return (f'#ifdef TINYGRAD_ESP32S3_ENTRY\n__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a) {{ '
            f'{function_name}({a}); }}\n#endif')

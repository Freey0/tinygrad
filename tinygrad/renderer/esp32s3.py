import re, itertools
from string import Template
from collections import defaultdict
from typing import Callable
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import Target
from tinygrad.renderer import Renderer, tc
from tinygrad.renderer.cstyle import CStyleLanguage, ClangRenderer, TCCRenderer, _wmma_name, pm_narrow_uint
from tinygrad.uop.ops import Ops, PatternMatcher, UOp, UPat

# ***** Espressif ESP32-S3: Xtensa LX7 with the PIE 128-bit SIMD unit, whose MACs sum into its one 40-bit accumulator ACCX *****

# every kernel has these, an unused static inline function compiles to nothing. -nostdlib: no libm, so trunc and round are bit and FPU tricks.
# Built for the board (__XTENSA__) the helpers are PIE asm, anywhere else (the simulator) portable C
ESP32S3_PRELUDE = r"""#ifndef TINYGRAD_ESP32S3
#define TINYGRAD_ESP32S3
static inline float __esp32s3_truncf(float x) {
  union { float f; unsigned int u; } v = { x }; int e = (int)((v.u >> 23) & 0xFFu) - 127;
  if (e >= 23) return x;
  if (e < 0) { v.u &= 0x80000000u; return v.f; }
  v.u &= ~(0x7FFFFFu >> e); return v.f;
}
/* round half to even with the FPU's IEEE rounding: adding +-2^23 rounds the fraction away (exact for |x| < 2^23), larger |x|, inf and nan
   are integral already. -ffast-math would fold (x + t) - t into x, so there x + t goes through a volatile */
static inline float __esp32s3_rintf(float x) {
  if (!(__builtin_fabsf(x) < 8388608.0f)) return x;
  float t = __builtin_copysignf(8388608.0f, x);
#ifdef __FAST_MATH__
  volatile
#endif
  float y = x + t;
  return __builtin_copysignf(y - t, x);
}
/* clamp(rint(x) + c, -128, 127) for |c| < 2^21, an int8 requantization. round.s rounds half to even and saturates, clamps r to 23 bits so + c
   cannot wrap. Separate asms: GCC schedules other work into their latencies. Off the board, x + 1.5*2^23 rounds x into the low mantissa bits,
   exact for |x| < 2^22 and monotonic beyond; a negative sum (x <= -1.5*2^23) is clamped to 0 first */
static inline signed char __esp32s3_rint_s8(float x, int c) {
#ifdef __XTENSA__
  int r;
  __asm__("round.s %0, %1, 0" : "=r"(r) : "f"(x));
  __asm__("clamps %0, %0, 22" : "+r"(r));
  r += c;
  __asm__("clamps %0, %0, 7" : "+r"(r));
  return (signed char)r;
#else
  union { float f; int i; } v = { x + 12582912.0f };
  int r = (v.i > 0 ? v.i : 0) + c - 0x4B400000;
  return (signed char)(r < -128 ? -128 : r > 127 ? 127 : r);
#endif
}
static inline int __esp32s3_dot_s8(const void *a, const void *b, int n) {
  const signed char *pa = (const signed char *)a, *pb = (const signed char *)b;
  int r = 0;
  for (int i = 0; i < n; i++) r += pa[i] * pb[i];
  return r;
}
#ifdef __XTENSA__
static inline void __esp32s3_accx_zero(int *s) { (void)s; __asm__ volatile("ee.zero.accx"); }
static inline int __esp32s3_accx_read(int *s) { (void)s; int r; __asm__ volatile("rur.accx_0 %0" : "=r"(r)); return r; }
#else
static inline void __esp32s3_accx_zero(int *s) { *s = 0; }
static inline int __esp32s3_accx_read(int *s) { return *s; }
#endif
"""
# a WMMA is one 16-byte MAC into ACCX: _acc adds to an ACCX sum held across calls, the plain one is a whole dot product
ESP32S3_PRELUDE += "".join(Template(r"""static inline void __${name}_acc(int *s, const void *a, const void *b) {
#ifdef __XTENSA__
  (void)s;
  __asm__ volatile("ee.vld.128.ip q0,%0,0\nee.vld.128.ip q1,%1,0\nee.vmulas.s${bits}.accx q0,q1\n"
                   :: "r"(a), "r"(b), "m"(*(const char (*)[16])a), "m"(*(const char (*)[16])b));
#else
  const ${T} *pa = (const ${T} *)a, *pb = (const ${T} *)b;
  int acc = *s; for (int i = 0; i < ${K}; i++) acc += (int)pa[i] * (int)pb[i]; *s = acc;
#endif
}
static inline int __${name}(const void *a, const void *b, int c) {
  int s; __esp32s3_accx_zero(&s); __${name}_acc(&s, a, b); return c + __esp32s3_accx_read(&s);
}
""").substitute(name=f"WMMA_{'_'.join(map(str, t.dims))}_{t.dtype_in.name}_{t.dtype_out.name}", bits=8*t.dtype_in.itemsize,
                T=CStyleLanguage.type_map[t.dtype_in], K=t.dims[2]) for t in tc.esp32s3) + "#endif"

# int8 dot products over n consecutive 16-byte vectors, one asm chain each (a MAC with .ld.ip also loads the next vector):
# dot_s8_n streams both operands through q0..q3, a b load before each MAC, so a MAC costs two instructions. qhold_n loads one operand into
# q2..q(n+1) once for a group of chains, then dot_held_s8_n streams only the other one, one instruction per MAC; held is for the portable path.
# dot_held_acc_s8_n adds into *acc: ACCX starts from it (zeroed first: wur.accx_0 sets only the low 32 bits) and is stored back.
_PIE_DOTS = Template(r"""#ifndef TINYGRAD_ESP32S3_DOT_$n
#define TINYGRAD_ESP32S3_DOT_$n
#ifdef __XTENSA__
static inline int __esp32s3_dot_s8_$n(const void *a, const void *b) {
  int r;
  __asm__ volatile("$dot" : [r]"=r"(r), [a]"+r"(a), [b]"+r"(b) : "m"(*(const char (*)[$nb])a), "m"(*(const char (*)[$nb])b));
  return r;
}
static inline void __esp32s3_dot_acc_s8_$n(int *s, const void *a, const void *b) {
  (void)s;
  __asm__ volatile("$dot_acc" : [a]"+r"(a), [b]"+r"(b) : "m"(*(const char (*)[$nb])a), "m"(*(const char (*)[$nb])b));
}
static inline void __esp32s3_qhold_$n(const void *a) { __asm__ volatile("$hold" : [a]"+r"(a) : "m"(*(const char (*)[$nb])a)); }
static inline int __esp32s3_dot_held_s8_$n(const void *b, const void *held) {
  (void)held;
  int r;
  __asm__ volatile("ee.zero.accx\n$held\nrur.accx_0 %[r]" : [r]"=r"(r), [b]"+r"(b) : "m"(*(const char (*)[$nb])b));
  return r;
}
static inline void __esp32s3_dot_held_acc_s8_$n(int *acc, const void *b, const void *held) {
  (void)held;
  int t;
  __asm__ volatile("l32i %[t],%[acc],0\nee.zero.accx\nwur.accx_0 %[t]\n$held\nrur.accx_0 %[t]\ns32i %[t],%[acc],0"
                   : [t]"=&r"(t), [b]"+r"(b), "+m"(*acc) : [acc]"r"(acc), "m"(*(const char (*)[$nb])b));
}
#else
static inline int __esp32s3_dot_s8_$n(const void *a, const void *b) { return __esp32s3_dot_s8(a, b, $nb); }
static inline void __esp32s3_dot_acc_s8_$n(int *s, const void *a, const void *b) { *s += __esp32s3_dot_s8(a, b, $nb); }
static inline void __esp32s3_qhold_$n(const void *a) { (void)a; }
static inline int __esp32s3_dot_held_s8_$n(const void *b, const void *held) { return __esp32s3_dot_s8(held, b, $nb); }
static inline void __esp32s3_dot_held_acc_s8_$n(int *acc, const void *b, const void *held) { *acc += __esp32s3_dot_s8(held, b, $nb); }
#endif
#endif""")
def _pie_dots(n:int) -> str:
  dot = ["ee.zero.accx", "ee.vld.128.ip q0,%[a],16", "ee.vld.128.ip q1,%[b],16"]
  for x in (i%2*2 for i in range(n-1)): dot += [f"ee.vld.128.ip q{3-x},%[b],16", f"ee.vmulas.s8.accx.ld.ip q{2-x},%[a],16,q{x},q{x+1}"]
  dot += [f"ee.vmulas.s8.accx q{(n-1)%2*2},q{(n-1)%2*2+1}", "rur.accx_0 %[r]"]
  held = ["ee.vld.128.ip q0,%[b],16", *(f"ee.vmulas.s8.accx.ld.ip q{(i+1)%2},%[b],16,q{2+i},q{i%2}" for i in range(n-1)),
          f"ee.vmulas.s8.accx q{n+1},q{(n-1)%2}"]
  return _PIE_DOTS.substitute(n=n, nb=16*n, dot="\\n".join(dot), dot_acc="\\n".join(dot[1:-1]), hold="\\n".join(f"ee.vld.128.ip q{2+i},%[a],16" for i in range(n)),
                              held="\\n".join(held))

def _const(u:UOp) -> UOp|None: return c if (c:=u.src[0] if u.op is Ops.CAST else u).op is Ops.CONST else None
def _is_zero(u:UOp) -> bool: return all(map(_is_zero, u.src)) if u.op is Ops.STACK else (c:=_const(u)) is not None and c.arg == 0

def _pie_rewrite(uops:list[UOp], render_type:Callable[[UOp], str]) -> list[UOp]:
  # WMMAs become calls of the helpers above. ACCX is one register, so each sum kept in it owns a span of the linear uops no other one touches.
  pos, users = {u:i for i,u in enumerate(uops)}, defaultdict(list)
  for u in uops:
    for s in u.src: users[s].append(u)
  block = list(itertools.accumulate((u.op in (Ops.RANGE, Ops.END, Ops.IF, Ops.ENDIF, Ops.BACKEDGE) for u in uops), initial=0))
  place: dict[UOp, list[tuple[UOp, UOp|None]]] = {}  # the uops rendered in place of a uop, each with the uop whose value it stands for
  def drop(*us:UOp): place.update({u:[] for u in us})
  def call(code:str, *args:UOp, dt:DType=dtypes.void, inline=False) -> UOp: return UOp.native(code, dtype=dt, fmt=True).call(*args, inline=inline)
  def elem(u:UOp) -> tuple[UOp, UOp]|None:  # the (buffer, index) a LOAD or STORE accesses
    return (u.src[0].src[0].without_after, u.src[0].src[1]) if u.op in (Ops.LOAD, Ops.STORE) and u.src[0].op is Ops.INDEX else None

  # WMMA operands are 16-byte aligned pointers: a 16-byte vector load passes its address, a gated int8 one whose masked lanes are one constant
  # a select of its address or a block of that constant (filled through volatile words: no memset in freestanding code), others an aligned copy
  def vec16(u:UOp) -> bool: return (u.op is Ops.LOAD and u.src[0].op is Ops.SHRINK and u.src[0].src[1].op is not Ops.WHERE and
                                    u.src[0].src[0].addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL) and u.max_numel()*u.dtype.itemsize == 16)
  def pad_byte(u:UOp) -> int|None:
    if not (vec16(u) and len(u.src) == 3 and u.dtype.itemsize == 1 and u.src[1].op is Ops.STACK and len(u.src[1].src) == 16): return None
    v = _const(u.src[1].src[0])
    return int(v.arg) & 0xFF if v is not None and all((c:=_const(s)) is not None and c.arg == v.arg for s in u.src[1].src) else None
  opnds = {op for w in uops if w.op is Ops.WMMA for op in w.src[:2]}
  gated = {op:pv for op in opnds if (pv:=pad_byte(op)) is not None and all(c.op is Ops.WMMA for c in users[op])}
  direct = {op for op in opnds if vec16(op) and len(op.src) == 1}
  ptr = {op:op.src[0] for op in direct}
  drop(*(op for op in direct if all(c.op is Ops.WMMA for c in users[op])))
  for k, op in enumerate(u for u in uops if u in opnds and u not in direct):
    ptr[op] = call(f"_g{k}" if op in gated else f"&_p{k}", inline=True)
    if op in gated:
      place[op] = [(call(f"const void *_g{k} = {{0}} ? (const void*){{1}} : (const void*)__esp32s3_pad_{gated[op]:02x};", op.src[2], op.src[0]),
                    None)]
    else: place[op] = [(op, op), (call(f"{render_type(op)} _p{k} __attribute__((aligned(16))) = {{0}};", op), None)]
    place[op].append((ptr[op], None))
  def mac(w:UOp, acc:UOp) -> UOp: return call(f"__{_wmma_name(w)}_acc({{0}}, {{1}}, {{2}});", acc, ptr[w.src[0]], ptr[w.src[1]])

  claimed: list[tuple[int, int]] = []
  def claim(lo:int, hi:int, ws:list[UOp]) -> bool:  # uops lo..hi hold all of ws, no other WMMA and no claimed uop
    if any(not lo <= pos[w] <= hi for w in ws) or any(a <= hi and lo <= b for a,b in claimed) or \
       any(u.op is Ops.WMMA and u not in ws for u in uops[lo:hi+1]): return False
    claimed.append((lo, hi))
    return True
  def wmma_tree(root:UOp, acc:UOp|None=None) -> tuple[list[UOp], set[UOp]]|None:
    # an ADD tree of WMMAs with a zero accumulator (with acc, also one load of that buffer): (the WMMAs, the ADDs, lane INDEXes and load)
    ld, ws, inner, stack = None, [], set(), [root]
    while stack:
      if (u:=stack.pop()).op is Ops.ADD:
        inner.add(u)
        stack.extend(u.src)
      elif acc is not None and ld is None and (e:=elem(u)) is not None and u.op is Ops.LOAD and e[0] is acc: inner.add(ld:=u)
      elif (w:=u.src[0] if u.op is Ops.INDEX else u).op is Ops.WMMA and _is_zero(w.src[2]):
        if u is not w: inner.add(u)
        ws.append(w)
      else: return None
    return (ws, inner) if (ld is not None and ws if acc is not None else len(ws) >= 2) else None

  # n WMMAs over n consecutive vector pairs are one asm chain (a MAC with .ld.ip also loads the next vector)
  acc_chains: list[int] = []
  def vec(op:UOp) -> tuple[tuple, int]|None:  # an int8 operand's (buffer, symbolic index terms, gate) and constant index offset
    if op.dtype != dtypes.int8 or not (op in gated or op in direct): return None
    terms = [c if (c:=_const(t)) is not None else t for t in op.src[0].src[1].split_uop(Ops.ADD)]
    return ((op.src[0].src[0], tuple(sorted((t for t in terms if t.op is not Ops.CONST), key=id)),
             frozenset(op.src[2].split_uop(Ops.AND)) if op in gated else None), sum(t.arg for t in terms if t.op is Ops.CONST))
  def runs(ws:list[UOp]) -> list[list[UOp]]:  # ws split into runs of consecutive vector pairs, each one chain
    vs = sorted([(b, a, w) for w in ws if (a:=vec(w.src[0])) is not None and (b:=vec(w.src[1])) is not None], key=lambda v: (v[0][1], v[1][1]))
    out: list[list[UOp]] = [[w] for w in ws if w not in {v[2] for v in vs}]
    for (pb, pa, _), (b, a, w) in zip([(None, None, None), *vs], vs):
      if pb is not None and b == (pb[0], pb[1]+16) and a == (pa[0], pa[1]+16): out[-1].append(w)
      else: out.append([w])
    return out
  def dot_chain(ws:list[UOp]) -> tuple[int, tuple[UOp, UOp]]|None:  # (n, (first a, first b)) if ws multiply n consecutive vector pairs
    return (len(ws), (r[0][0].src[0], r[0][0].src[1])) if len(r:=runs(ws)) == 1 else None
  def mac_runs(ws:list[UOp], acc:UOp):  # ws added into ACCX: a chain per run of consecutive vectors
    for r in runs(ws):
      if len(r) == 1: place[r[0]] = [(mac(r[0], acc), r[0])]
      else:
        drop(*r)
        place[max(r, key=pos.__getitem__)] = [(call(f"__esp32s3_dot_acc_s8_{len(r)}({{0}}, {{1}}, {{2}});", acc, ptr[r[0].src[0]], ptr[r[0].src[1]]), None)]
        acc_chains.append(len(r))

  # an int32 register accumulator (acc = 0 ... acc = acc + WMMA + ... ... read acc) lives in ACCX from its first zeroing to its last read
  regs: defaultdict[UOp, list[UOp]] = defaultdict(list)
  for u in uops:
    if (e:=elem(u)) is not None and (b:=e[0]).op is Ops.BUFFER and b.addrspace is AddrSpace.REG and b.max_numel() == 1 and b.dtype == dtypes.int32:
      regs[b].append(u)
  for b in [u for u in uops if u in regs]:
    inits = [u for u in regs[b] if u.op is Ops.STORE and _is_zero(u.src[1])]
    adds = [u for u in regs[b] if u.op is Ops.STORE and u not in inits]
    trees = [t for u in adds if (t:=wmma_tree(u.src[1], b)) is not None and all(len(users[x]) == 1 for x in (*t[0], *t[1]))]
    if not inits or not adds or len(trees) != len(adds): continue
    ws, inner = [w for t in trees for w in t[0]], {x for t in trees for x in t[1]}
    if not (reads:=[u for u in regs[b] if u.op is Ops.LOAD and u not in inner]) or not claim(pos[inits[0]], pos[reads[-1]], ws): continue
    place.update({u:[(call("__esp32s3_accx_zero({0});", b), u)] for u in inits})
    for t in trees: mac_runs(t[0], b)
    place.update({u:[(call("__esp32s3_accx_read({0})", b, dt=dtypes.int32), u)] for u in reads})
    drop(*adds, *inner)

  # a straight-line int32 sum of WMMAs: one asm chain if it runs over consecutive vectors, else ACCX zeroed before it and read at its root
  chains: dict[UOp, tuple[int, tuple[UOp, UOp]]] = {}
  n_accx = 0
  for u in uops:
    if u.op is not Ops.ADD or u.dtype != dtypes.int32 or u in place or any(c.op is Ops.ADD and wmma_tree(c) for c in users[u]): continue
    if (t:=wmma_tree(u)) is None or not all(len(users[x]) == 1 for x in (*t[0], *(t[1]-{u}))): continue
    lo = min(pos[w] for w in t[0])
    if block[lo] != block[pos[u]] or not claim(lo, pos[u], t[0]): continue
    drop(*(t[1]-{u}))
    if (ch:=dot_chain(t[0])) is not None:
      chains[u] = ch
      drop(*t[0])
      continue
    mac_runs(t[0], acc:=call(f"&_accx{n_accx}", inline=True))
    place[uops[lo]] = [(call(f"int _accx{n_accx}; __esp32s3_accx_zero(&_accx{n_accx});"), None), (acc, None), *place[uops[lo]]]
    place[u] = [(call("__esp32s3_accx_read({0})", acc, dt=dtypes.int32), u)]
    n_accx += 1

  # chains of one block that share an operand of at most 6 vectors load it into q2..q7 once and stream only the other one. A group is
  # rendered at once, at its first chain if every operand exists by then, else at its last if no result is used before, so nothing between
  # the hold and the chains touches the q registers. If each chain is added into an int32 register (acc[i] = acc[i] + chain) and nothing else
  # touches those elements from there to the store, ACCX starts from acc[i] and the C load, add and store go away.
  def acc_update(r:UOp) -> tuple[UOp, UOp, UOp]|None:
    if len(users[r]) != 1 or (add:=users[r][0]).op is not Ops.ADD or len(users[add]) != 1: return None
    ld, st = add.src[0] if add.src[1] is r else add.src[1], users[add][0]
    if ld.op is not Ops.LOAD or ld.dtype != dtypes.int32 or len(users[ld]) != 1 or (e:=elem(ld)) is None: return None
    return (ld, add, st) if e[0].op is Ops.BUFFER and e[0].addrspace is AddrSpace.REG and st.op is Ops.STORE and st.src[1] is add \
      and elem(st) == e else None
  blocks: defaultdict[int, list[UOp]] = defaultdict(list)
  for r,(n,_) in chains.items():
    if n <= 6: blocks[block[pos[r]]].append(r)
  for rs in blocks.values():
    side = min((0, 1), key=lambda i: len({chains[r][1][i] for r in rs}))
    groups: defaultdict[tuple, list[UOp]] = defaultdict(list)
    for r in rs: groups[(chains[r][1][side], chains[r][0])].append(r)
    for grp in groups.values():
      if len(grp) < 2: continue
      if all(pos[op] < pos[grp[0]] for r in grp for op in chains[r][1]): at = grp[0]
      elif all(pos[c] > pos[grp[-1]] for r in grp for c in users[r]): at = grp[-1]
      else: continue
      ups = [up for r in grp if (up:=acc_update(r)) is not None]
      mine, elems = {x for up in ups for x in up}, {elem(st) for _,_,st in ups}
      fused = len(ups) == len(grp) and not any(x not in mine and elem(x) in elems for x in uops[pos[at]:max(pos[st] for _,_,st in ups)+1])
      n, held = chains[at][0], ptr[chains[at][1][side]]
      drop(*grp)
      place[at] = [(call(f"__esp32s3_qhold_{n}({{0}});", held), None)]
      for i, r in enumerate(grp):
        other = ptr[chains[r][1][1-side]]
        if fused: place[at].append((call(f"__esp32s3_dot_held_acc_s8_{n}({{0}}, {{1}}, {{2}});", ups[i][2].src[0], other, held), None))
        else: place[at].append((call(f"__esp32s3_dot_held_s8_{n}({{0}}, {{1}})", other, held, dt=dtypes.int32), r))
      if fused: drop(*mine)
  for r,(n,(a,b)) in chains.items():
    if r not in place: place[r] = [(call(f"__esp32s3_dot_s8_{n}({{0}}, {{1}})", ptr[a], ptr[b], dt=dtypes.int32), r)]
  for w in uops:
    if w.op is Ops.WMMA and w not in place:
      place[w] = [(call(f"__{_wmma_name(w)}({{0}}, {{1}}, {{2}})", ptr[w.src[0]], ptr[w.src[1]], w.src[2], dt=w.dtype), w)]
  if gated:  # the constant blocks are declared before the first loop: a chain's pointer walks n vectors of one
    first, words = next(u for u in uops if u.op is Ops.RANGE or u in gated), 4*max([1, *acc_chains, *(n for n,_ in chains.values())])
    place[first] = [(call(f"unsigned int __esp32s3_pad_{pv:02x}[{words}] __attribute__((aligned(16))); for (int _i = 0; _i < {words}; _i++) "
                          f"((volatile unsigned int *)__esp32s3_pad_{pv:02x})[_i] = 0x{pv*0x01010101:08x}u;"), None)
                    for pv in sorted(set(gated.values()))] + place.get(first, [(first, first)])

  out: list[UOp] = []
  subs: dict[UOp, UOp] = {}
  for u in uops:
    for x, orig in place.get(u, [(u, u)]):
      out.append(y:=x.replace(src=tuple(subs.get(s, s) for s in x.src)))
      if orig is not None: subs[orig] = y
  return out

def _rint_pat() -> UPat:
  # Tensor.round() as it reaches the renderer: where((0 < x) == (trunc(trunc(x)*0.5) == trunc(x)*0.5), ceil(x-0.5), floor(x+0.5)), with ceil
  # and floor built from trunc. Four TRUNCs and a chain of compares, where the FPU needs two adds (__esp32s3_rintf).
  x = UPat.var("x", dtypes.float32)
  h, lo, hi = UPat(Ops.TRUNC, src=(x,)) * 0.5, x + -0.5, x + 0.5
  tl, th = UPat(Ops.TRUNC, src=(lo,)), UPat(Ops.TRUNC, src=(hi,))
  return (UPat.cvar(arg=0.0) < x).eq(UPat(Ops.TRUNC, src=(h,)).eq(h)).where((tl < lo).where(tl + 1.0, tl), (hi < th).where(th + -1.0, th))
_RINT = _rint_pat()
def _lower_rint(w:UOp) -> UOp|None:
  # ~14 commutative nodes: compiled, the pattern is 2^14 operand orders and seconds per process (BEAM's workers timed out on it), so only
  # its root is a compiled pattern and the interpreter, which prunes as it goes, matches the rest
  return next((UOp.native("__esp32s3_rintf({0})", dtype=dtypes.float32, fmt=True).call(m["x"]) for m in _RINT.match(w, {})), None)

def _lower_rint_s8(r:UOp, c:UOp, **_) -> UOp|None:
  # (signed char)clip(rint(x) + c, -128, 127) with rint already lowered: one FPU rounding and integer ops (__esp32s3_rint_s8)
  if r.op is not Ops.CALL or r.src[0].arg.code != "__esp32s3_rintf({0})" or c.arg != int(c.arg) or abs(c.arg) >= 1<<21: return None
  return UOp.native(f"__esp32s3_rint_s8({{0}}, {int(c.arg)})", dtype=dtypes.int8, fmt=True).call(r.src[1])
_ADD = UPat(Ops.ADD, dtypes.float32, src=(UPat.var("r"), UPat.cvar("c")), name="a")
_LO = (_ADD < UPat.cvar(arg=-128.0)).where(UPat.cvar(arg=-128.0), _ADD).named("b")

class ESP32S3Renderer(ClangRenderer):
  # Xtensa LX7: 32-bit, single-precision FPU, freestanding. Built by xtensa-esp32s3-elf-gcc, or by a host compiler for the simulator.
  has_local, has_shared, packed_args = False, False, False
  beam_loop_div = 8  # a 240 MHz core runs every BEAM candidate: time an eighth of the outermost loop
  vec_widths = {dtypes.int8: (16, 8, 4, 2), dtypes.uint8: (16, 8, 4, 2), dtypes.int16: (8, 4, 2), dtypes.uint16: (8, 4, 2)}
  tensor_cores = tc.esp32s3
  code_for_op = {k:v for k,v in ClangRenderer.code_for_op.items() if k is not Ops.SQRT} | {Ops.TRUNC: lambda x,dtype: f"__esp32s3_truncf({x})"}
  extra_matcher = pm_narrow_uint + PatternMatcher([
    (UPat(Ops.WHERE, dtypes.float32, src=(UPat(Ops.CMPEQ), UPat(Ops.WHERE), UPat(Ops.WHERE)), name="w"), _lower_rint),
    ((UPat.cvar(arg=127.0) < _LO).where(UPat.cvar(arg=127.0), _LO).cast(dtypes.int8), _lower_rint_s8)])
  string_rewrite = TCCRenderer.string_rewrite  # gcc has no __builtin_bit_cast

  def __init__(self, target:Target):
    CStyleLanguage.__init__(self, target)
    from tinygrad.runtime.ops_esp32s3 import get_esp32s3_compiler
    self.compiler = get_esp32s3_compiler(target)

  def supported_dtypes(self):
    return Renderer.supported_dtypes(self) - {*dtypes.fp8s, dtypes.bfloat16, dtypes.half, dtypes.double, dtypes.long, dtypes.ulong}

  def render_vector_prefix(self, dt:DType, count:int) -> str:  # gcc has no ext_vector_type
    vec = self._render_dtype(dt, count, AddrSpace.REG)
    return f"typedef {self.render_dtype(dt)} {vec} __attribute__((aligned({dt.itemsize}), vector_size({dt.itemsize*count})));"

  def _render(self, uops:list[UOp]): return super()._render(_pie_rewrite(uops, self.render_type) if any(u.op is Ops.WMMA for u in uops) else uops)

  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None) -> str:
    dots = sorted({int(n) for n in re.findall(r"__esp32s3_\w+_(\d+)\(", "\n".join(kernel))})
    return super().render_kernel(function_name, kernel, bufs, uops, [*(prefix or []), ESP32S3_PRELUDE, *map(_pie_dots, dots)])

  def _render_entry(self, function_name:str, bufs:list[tuple[str,tuple[UOp,bool]]]) -> str:
    # flat-binary entry for the RPC board (its objects are built with -DTINYGRAD_ESP32S3_ENTRY): the args come as one array of 32-bit words
    args = [f"*(const {self.render_dtype(u.dtype)}*)(const void*)&a[{i}]" if u.addrspace is AddrSpace.ALU else f"(void*)(unsigned int)a[{i}]"
            for i, (_, (u, _)) in enumerate(bufs)]
    return (f'#ifdef TINYGRAD_ESP32S3_ENTRY\n__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a) {{ '
            f'{function_name}({", ".join(args)}); }}\n#endif')

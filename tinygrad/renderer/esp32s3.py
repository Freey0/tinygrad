import re, itertools
from string import Template
from collections import defaultdict
from typing import Callable
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import Target, round_up
from tinygrad.renderer import Renderer, tc
from tinygrad.renderer.cstyle import CStyleLanguage, ClangRenderer, TCCRenderer, _wmma_name, pm_narrow_uint
from tinygrad.uop.ops import GroupOp, Ops, PatternMatcher, UOp, UPat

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
/* m rows of n bytes, each padded with zeros to nb: volatile, freestanding code has no memcpy or memset for GCC to call */
static inline void __esp32s3_pack(volatile signed char *d, const signed char *s, int m, int n, int nb) {
  for (int i = 0; i < m; i++) for (int j = 0; j < nb; j++) *d++ = j < n ? *s++ : 0;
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
static inline void __esp32s3_zero(int *s, int n) {  /* n 16-byte blocks */
  __asm__ volatile("ee.zero.q q0\n\tloopgtz %1, 1f\n\tee.vst.128.ip q0, %0, 16\n1:" : "+r"(s) : "r"(n) : "memory");
}
#else
static signed char __esp32s3_q[96];  /* q2..q7 */
static inline void __esp32s3_accx_zero(int *s) { *s = 0; }
static inline int __esp32s3_accx_read(int *s) { return *s; }
static inline void __esp32s3_zero(int *s, int n) { for (int i = 0; i < 4*n; i++) s[i] = 0; }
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

# an int8 dot product over n consecutive 16-byte vectors is one asm chain: both operands stream through q0..q3, a MAC with .ld.ip also loads the
# next vector of a and a load of b goes before each MAC, so a MAC costs two instructions
_PIE_DOT = Template(r"""#ifndef TINYGRAD_ESP32S3_DOT_$n
#define TINYGRAD_ESP32S3_DOT_$n
#ifdef __XTENSA__
static inline int __esp32s3_dot_s8_$n(const void *a, const void *b) {
  int r;
  __asm__ volatile("ee.zero.accx\n$dot\nrur.accx_0 %[r]"
                   : [r]"=r"(r), [a]"+r"(a), [b]"+r"(b) : "m"(*(const char (*)[$nb])a), "m"(*(const char (*)[$nb])b));
  return r;
}
static inline void __esp32s3_dot_acc_s8_$n(int *s, const void *a, const void *b) {
  (void)s;
  __asm__ volatile("$dot" : [a]"+r"(a), [b]"+r"(b) : "m"(*(const char (*)[$nb])a), "m"(*(const char (*)[$nb])b));
}
#else
static inline int __esp32s3_dot_s8_$n(const void *a, const void *b) { return __esp32s3_dot_s8(a, b, $nb); }
static inline void __esp32s3_dot_acc_s8_$n(int *s, const void *a, const void *b) { *s += __esp32s3_dot_s8(a, b, $nb); }
#endif
#endif""")
def _pie_dot(n:int) -> str:
  dot = ["ee.vld.128.ip q0,%[a],16", "ee.vld.128.ip q1,%[b],16"]
  for x in (i%2*2 for i in range(n-1)): dot += [f"ee.vld.128.ip q{3-x},%[b],16", f"ee.vmulas.s8.accx.ld.ip q{2-x},%[a],16,q{x},q{x+1}"]
  return _PIE_DOT.substitute(n=n, nb=16*n, dot="\\n".join([*dot, f"ee.vmulas.s8.accx q{(n-1)%2*2},q{(n-1)%2*2+1}"]))

# m int8 dot products that share one operand: qld_i_n loads n of its vectors into q(2+i).. (at most 6 fit), qdot_n_m multiplies the n held vectors
# with m rows of n consecutive vectors, skip bytes from the last vector of a row to the first of the next. Each row adds into its own 64-bit slot
# (ACCX as ee.st.accx stores it, an int's low word), qdotz starts from zero. A MAC costs one instruction: it also loads the row vector two MACs
# ahead, as the next instruction would stall on its load, but the last two load nothing, those would be past the last row.
_PIE_QLD = Template(r"""#ifndef TINYGRAD_ESP32S3_QLD_${i}_$n
#define TINYGRAD_ESP32S3_QLD_${i}_$n
static inline void __esp32s3_qld_${i}_$n(const void *a) {
#ifdef __XTENSA__
  __asm__ volatile("$ld" : [a]"+r"(a) : "m"(*(const char (*)[16*$n])a));
#else
  for (int i = 0; i < 16*$n; i++) __esp32s3_q[16*$i+i] = ((const signed char *)a)[i];
#endif
}
#endif""")
_PIE_QDOT = Template(r"""#ifndef TINYGRAD_ESP32S3_${name}
#define TINYGRAD_ESP32S3_${name}
static inline void __esp32s3_${name}(int *s, const void *b, int skip) {
#ifdef __XTENSA__
  int n = $loops;
  __asm__ volatile("$dots" : [s]"+r"(s), [b]"+r"(b) : [skip]"r"(skip), [n]"r"(n) : "memory");
#else
  for (int i = 0; i < $m; i++) s[2*i] = $acc + __esp32s3_dot_s8(__esp32s3_q, (const signed char *)b + i*(skip + 16*$n - 16), 16*$n);
#endif
}
#endif""")
def _pie_qld(i:int, n:int) -> str: return _PIE_QLD.substitute(i=i, n=n, ld="\\n".join(f"ee.vld.128.ip q{2+i+j},%[a],16" for j in range(n)))
def _pie_qdot(op:str, n:int, m:int) -> str:
  def step(e:int) -> str: return ("ip", "16") if e%n != n-1 else ("xp", "%[skip]")  # how the pointer moves on after loading a row's vector e
  def rows(cnt:int, last:bool) -> list[str]:
    ret = []
    for e in range(cnt*n):
      if e%n == 0: ret.append("ee.zero.accx" if op == "qdotz" else "ee.ld.accx.ip %[s],0")
      ret.append(f"ee.vmulas.s8.accx q{e%2},q{2+e%n}" if last and e >= cnt*n-2 else
                 "ee.vmulas.s8.accx.ld.{} q{},%[b],{},q{},q{}".format((st:=step(e+2))[0], e%2, st[1], e%2, 2+e%n))
      if e%n == n-1: ret.append("ee.st.accx.ip %[s],8")
    return ret
  per = 1 + n%2  # rows per loop: the row vectors alternate between q0 and q1
  tail = (m-1)%per + 1
  dots = [*(f"ee.vld.128.{step(e)[0]} q{e},%[b],{step(e)[1]}" for e in range(2)), "loopgtz %[n],1f", *rows(per, False), "1:", *rows(tail, True)]
  return _PIE_QDOT.substitute(name=f"{op}_{n}_{m}", n=n, m=m, loops=(m-tail)//per, acc="0" if op == "qdotz" else "s[2*i]", dots="\\n".join(dots))

def _const(u:UOp) -> UOp|None: return c if (c:=u.src[0] if u.op is Ops.CAST else u).op is Ops.CONST else None
def _is_zero(u:UOp) -> bool: return all(map(_is_zero, u.src)) if u.op is Ops.STACK else (c:=_const(u)) is not None and c.arg == 0

_BLOCK_ENDS = (Ops.RANGE, Ops.END, Ops.IF, Ops.ENDIF, Ops.BACKEDGE)  # the last uop of a straight-line block

def _pie_rewrite(uops:list[UOp], render_type:Callable[[UOp], str]) -> list[UOp]:
  # WMMAs become calls of the helpers above. ACCX is one register, so each sum kept in it owns a span of the linear uops no other one touches.
  pos, users = {u:i for i,u in enumerate(uops)}, defaultdict(list)
  for u in uops:
    for s in u.src: users[s].append(u)
  block = list(itertools.accumulate((u.op in _BLOCK_ENDS for u in uops), initial=0))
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
  def wmma_tree(root:UOp, acc:tuple[UOp, UOp]|None=None) -> tuple[list[UOp], set[UOp]]|None:
    # an ADD tree of WMMAs with a zero accumulator (with acc, also one load of that element): (the WMMAs, the ADDs, lane INDEXes and load)
    ld, ws, inner, stack = None, [], set(), [root]
    while stack:
      if (u:=stack.pop()).op is Ops.ADD:
        inner.add(u)
        stack.extend(u.src)
      elif acc is not None and ld is None and u.op is Ops.LOAD and elem(u) == acc: inner.add(ld:=u)
      elif (w:=u.src[0] if u.op is Ops.INDEX else u).op is Ops.WMMA and _is_zero(w.src[2]):
        if u is not w: inner.add(u)
        ws.append(w)
      else: return None
    return (ws, inner) if (ld is not None and ws if acc is not None else len(ws) >= 2) else None

  # n WMMAs over n consecutive vector pairs are one asm chain (a MAC with .ld.ip also loads the next vector)
  acc_chains: list[int] = []
  def address(ld:UOp) -> tuple[tuple, int]:  # a load's (buffer, symbolic index terms, gate) and constant index offset
    terms = [c if (c:=_const(t)) is not None else t for t in ld.src[0].src[1].split_uop(Ops.ADD)]
    return ((ld.src[0].src[0], tuple(sorted((t for t in terms if t.op is not Ops.CONST), key=id)),
             frozenset(ld.src[2].split_uop(Ops.AND)) if len(ld.src) == 3 else None), sum(t.arg for t in terms if t.op is Ops.CONST))
  def vec(op:UOp) -> tuple[tuple, int]|None:  # an int8 WMMA operand that is a pointer
    return address(op) if op.dtype == dtypes.int8 and (op in gated or op in direct) else None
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
        place[max(r, key=pos.__getitem__)] = [
          (call(f"__esp32s3_dot_acc_s8_{len(r)}({{0}}, {{1}}, {{2}});", acc, ptr[r[0].src[0]], ptr[r[0].src[1]]), None)]
        acc_chains.append(len(r))

  # sums over the same vectors of one operand (output channels over one window of the input) are one group of rows, rendered at once at its last
  # sum: hold at most 6 of the shared vectors in q2..q7, qdot them with all rows, hold the next 6. A row's sum is in its slot, either of the
  # int32 register buffer it is accumulated in (every access of it has to be a zeroing, such a sum or a read) or of a new one
  def rows_of(roots:list[UOp]) -> list[tuple[UOp, list[UOp], set[UOp]]]:
    ts = [(u, *t) for u in roots if (t:=wmma_tree(u.src[1], elem(u)) if u.op is Ops.STORE else wmma_tree(u)) is not None]
    return [(u, ws, inner) for u, ws, inner in ts if all(len(users[x]) == 1 for x in (*ws, *(inner-{u}))) and block[pos[ws[0]]] == block[pos[u]]]
  def group(rows:list[tuple[UOp, list[UOp], set[UOp]]], side:int) -> tuple|None:
    # (the rows in memory order, the bytes between them, the held vectors with the first row's vector for each, in chunks of at most 6)
    maps = [{w.src[side]:w.src[1-side] for w in ws} for _,ws,_ in rows]
    if len(rows) < 2 or any(len(m) != len(ws) for m,(_,ws,_) in zip(maps, rows)): return None
    vs = [{h:v for h,x in m.items() if x in direct and (v:=vec(x)) is not None} for m in maps]
    if any(v.keys() != maps[0].keys() for v in vs) or len({v[0] for m in vs for v in m.values()}) != 1: return None
    order = sorted(range(len(rows)), key=lambda i: min(o for _,o in vs[i].values()))
    v0, stride = vs[order[0]], next(vs[order[1]][h][1] - vs[order[0]][h][1] for h in maps[0])
    if any(vs[i][h][1] != v0[h][1] + k*stride for k,i in enumerate(order) for h in v0): return None
    chunks: list[list[UOp]] = []
    for _, run in itertools.groupby(enumerate(sorted(v0, key=lambda h: v0[h][1])), key=lambda ih: v0[ih[1]][1] - 16*ih[0]):
      hs = [h for _,h in run]
      k = (len(hs)+5) // 6
      chunks += [hs[len(hs)*i//k:len(hs)*(i+1)//k] for i in range(k)]
    return [rows[i] for i in order], stride, [[(h, maps[order[0]][h]) for h in c] for c in chunks]
  def groups(rows:list[tuple[UOp, list[UOp], set[UOp]]]) -> list[tuple]|None:  # rows split into groups, None if one is in no group
    side = min((0, 1), key=lambda i: len({frozenset(w.src[i] for w in ws) for _,ws,_ in rows}))
    by: defaultdict[tuple, list] = defaultdict(list)
    for r in rows: by[(block[pos[r[0]]], frozenset(w.src[side] for w in r[1]))].append(r)
    gs = [group(g, side) for g in by.values()]
    return None if None in gs else gs
  def render_group(g:tuple, at:UOp, slot:str, zero:bool) -> list[UOp]:
    rows, stride, chunks = g
    claimed.append((pos[at], pos[at]))
    ret: list[UOp] = []
    for c in chunks:
      qs = [(h, vec(h)) for h,_ in c]
      starts = [i for i,(_,v) in enumerate(qs) if i == 0 or v is None or (p:=qs[i-1][1]) is None or v != (p[0], p[1]+16)]
      for i, end in zip(starts, [*starts[1:], len(qs)]):
        ret.append(call(f"__esp32s3_qld_{i}_{end-i}({{0}});", ptr[qs[i][0]]))
        acc_chains.append(end-i)
      ret.append(call(f"__esp32s3_qdot{'z' if zero else ''}_{len(c)}_{len(rows)}({slot}, {{0}}, {stride-16*(len(c)-1)});", ptr[c[0][1]]))
      zero = False
    for _,ws,inner in rows: drop(*ws, *inner)
    return ret
  n_slots = 0
  def slots_at(at:UOp, roots:list[UOp], calls:list[UOp]):  # render calls at a uop, into new slots that stand for the sums at roots
    nonlocal n_slots
    place[at] = [(call(f"int _s{n_slots}[{2*len(roots)}] __attribute__((aligned(16)));"), None), *((c, None) for c in calls),
                 *((call(f"_s{n_slots}[{2*k}]", dt=dtypes.int32, inline=True), r) for k,r in enumerate(roots))]
    n_slots += 1
  bufs: defaultdict[UOp, list[UOp]] = defaultdict(list)
  for u in uops:
    if (e:=elem(u)) is not None and (b:=e[0]).op is Ops.BUFFER and b.addrspace is AddrSpace.REG and b.max_numel() > 1 and b.dtype == dtypes.int32:
      bufs[b].append(u)
  for b, us in bufs.items():
    inits = [u for u in us if u.op is Ops.STORE and _is_zero(u.src[1])]
    rows = rows_of([u for u in us if u.op is Ops.STORE and u not in inits])
    mine = {x for u,_,inner in rows for x in (u, *inner)}
    if not rows or any(_const(elem(u)[1]) is None or (u.op is Ops.STORE and u not in mine and u not in inits) for u in us): continue
    if len(inits) != b.max_numel() or len({block[pos[u]] for u in inits}) != 1 or (gs:=groups(rows)) is None: continue
    idx = {u:int(_const(elem(u)[1]).arg) for u in us}
    if any(idx[r[0]] != idx[rs[0][0]]+k for rs,_,_ in gs for k,r in enumerate(rs)): continue
    if any(min(pos[x] for r in rs for x in r[2]) < pos[u] < max(pos[r[0]] for r in rs) for rs,_,_ in gs for u in us if u not in mine): continue
    place[b] = [(call(f"int _s{n_slots}[{4*((b.max_numel()+1)//2)}] __attribute__((aligned(16)));"), None)]
    drop(*(u for u in uops if (u.op is Ops.AFTER and u.without_after is b) or (u.op is Ops.INDEX and u.src[0].without_after is b)), *inits, *mine)
    place[inits[0]] = [(call(f"__esp32s3_zero(_s{n_slots}, {(b.max_numel()+1)//2});"), None)]
    place.update({u:[(call(f"_s{n_slots}[{2*idx[u]}]", dt=dtypes.int32, inline=True), u)] for u in us if u not in mine and u not in inits})
    for g in gs:
      at = max((r[0] for r in g[0]), key=pos.__getitem__)
      place[at] = [(c, None) for c in render_group(g, at, f"_s{n_slots}+{2*idx[g[0][0][0]]}", False)]
    n_slots += 1
  sums = rows_of([u for u in uops if u.op is Ops.ADD and u.dtype == dtypes.int32 and u not in place
                  and not any(c.op is Ops.ADD and wmma_tree(c) for c in users[u])])
  by_sums: defaultdict[tuple, list] = defaultdict(list)
  for r in sums: by_sums[(block[pos[r[0]]], len(r[1]))].append(r)
  for rows in by_sums.values():
    for g in groups(rows) or []:
      # at the last sum, or at the first one if a result is used before that (the pointers have to exist by then)
      first, at = (f((r[0] for r in g[0]), key=pos.__getitem__) for f in (min, max))
      if any(pos[c] < pos[at] for r in g[0] for c in users[r[0]]) and any(pos[x] > pos[at:=first] for c in g[2] for hv in c for x in hv): continue
      slots_at(at, [r[0] for r in g[0]], render_group(g, at, f"_s{n_slots}", True))

  # a window of few values (a first layer's 3x3 over 3 channels) has no WMMA, its sums are scalar. Rows of n <= 96 products of the same int8 values
  # with n consecutive bytes each are a group too, of zero-padded vectors: the values are stored in a block, and the buffer the rows are in is
  # copied once, before the first loop
  def products(root:UOp) -> tuple[list[UOp], set[UOp]]|None:  # an ADD tree of int8 products: (the MULs, the ADDs, CASTs and MULs)
    muls, inner, stack = [], set(), [root]
    while stack:
      inner.add(u:=stack.pop())
      if u.op is Ops.ADD: stack += u.src
      elif u.op is Ops.CAST and (m:=u.src[0]).op is Ops.MUL and m.dtype == dtypes.int8: muls.append(m)
      else: return None
    return (muls, inner|set(muls)) if len(muls) >= 8 else None
  def byte(u:UOp) -> tuple[UOp, int]|None:  # an int8 value that is an ungated load or a lane of one: (the load, the lane)
    ld, lane = (u.src[0], int(c.arg)) if u.op is Ops.INDEX and (c:=_const(u.src[1])) is not None else (u, 0)
    return (ld, lane) if ld.op is Ops.LOAD and len(ld.src) == 1 and ld.src[0].src[0].addrspace is AddrSpace.GLOBAL else None
  def coeff(t:UOp) -> int:  # an index term's constant factor
    if t.op not in (Ops.MUL, Ops.SHL) or (c:=_const(t.src[1])) is None: return 1
    return int(c.arg) if t.op is Ops.MUL else 1 << int(c.arg)
  written = {u.src[0].src[0].without_after for u in uops if u.op is Ops.STORE}
  prologue: list[tuple[UOp, UOp|None]] = []
  copies: dict[tuple[UOp, int], str] = {}
  by_products: defaultdict[tuple[int, int], list[tuple[UOp, list[UOp], set[UOp]]]] = defaultdict(list)
  for u in uops:
    if u.op is Ops.ADD and u.dtype == dtypes.int32 and u not in place and (t:=products(u)) is not None and \
       not any(c.op is Ops.ADD and products(c) for c in users[u]) and all(len(users[x]) == 1 for x in t[1]-{u}):
      by_products[(block[pos[u]], len(t[0]))].append((u, *t))
  for (_, n), sums in by_products.items():
    shared = set.intersection(*({x for m in ms for x in m.src} for _,ms,_ in sums))
    ops = [[(byte(m.src[1]), m.src[0]) if m.src[0] in shared else (byte(m.src[0]), m.src[1]) for m in ms] for _,ms,_ in sums]
    if len(sums) < 2 or any(b is None for r in ops for b,_ in r): continue
    # each row as (buffer and terms, offset, value, load, lane) in memory order
    rows = sorted([sorted([((ad:=address(ld))[0], ad[1]+lane, x, ld, lane) for (ld,lane),x in r], key=lambda v: v[1]) + [u]
                   for r,(u,_,_) in zip(ops, sums)], key=lambda r: r[0][1])
    (key, o0, _, ld0, lane0), xs = rows[0][0], [v[2] for v in rows[0][:-1]]
    if any(v[:2] != (key, o0+i*n+j) or v[2] is not xs[j] for i,r in enumerate(rows) for j,v in enumerate(r[:-1])): continue
    total, nb = (buf:=key[0]).max_numel(), round_up(n, 16)
    if n > 96 or buf in written or total % n or total//n*nb > 2048 or any(c % n for c in (o0, *map(coeff, key[1]))): continue
    first, at = (f((r[-1] for r in rows), key=pos.__getitem__) for f in (min, max))
    if any(pos[c] < pos[at] for r in rows for c in users[r[-1]]) and any(pos[x] > pos[at:=first] for x in xs): continue
    if (buf, n) not in copies:
      copies[(buf, n)] = f"_r{len(copies)}"
      prologue.append((call(f"signed char _r{len(copies)-1}[{total//n*nb}] __attribute__((aligned(16))); "
                            f"__esp32s3_pack(_r{len(copies)-1}, {{0}}, {total//n}, {n}, {nb});", buf), None))
    prologue.append((call(f"signed char _x{n_slots}[{nb}] __attribute__((aligned(16))); __esp32s3_pack(_x{n_slots}, 0, 1, 0, {nb});"), None))
    for _,_,inner in sums: drop(*inner)
    slots_at(at, [r[-1] for r in rows], [
      *(call(f"_x{n_slots}[{j}] = {{0}};", x) for j,x in enumerate(xs)), call(f"__esp32s3_qld_0_{nb//16}(_x{n_slots});"),
      call(f"__esp32s3_qdotz_{nb//16}_{len(rows)}(_s{n_slots}, {copies[(buf, n)]}+({{0}}+{lane0})/{n}*{nb}, 16);", ld0.src[0].src[1])])

  # an int32 register accumulator (acc = 0 ... acc = acc + WMMA + ... ... read acc) lives in ACCX from its first zeroing to its last read
  regs: defaultdict[UOp, list[UOp]] = defaultdict(list)
  for u in uops:
    if (e:=elem(u)) is not None and (b:=e[0]).op is Ops.BUFFER and b.addrspace is AddrSpace.REG and b.max_numel() == 1 and b.dtype == dtypes.int32:
      regs[b].append(u)
  for b in [u for u in uops if u in regs]:
    inits = [u for u in regs[b] if u.op is Ops.STORE and _is_zero(u.src[1])]
    adds = [u for u in regs[b] if u.op is Ops.STORE and u not in inits]
    trees = [t for u in adds if (t:=wmma_tree(u.src[1], elem(u))) is not None and all(len(users[x]) == 1 for x in (*t[0], *t[1]))]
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

  for r,(n,(a,b)) in chains.items(): place[r] = [(call(f"__esp32s3_dot_s8_{n}({{0}}, {{1}})", ptr[a], ptr[b], dt=dtypes.int32), r)]
  for w in uops:
    if w.op is Ops.WMMA and w not in place:
      place[w] = [(call(f"__{_wmma_name(w)}({{0}}, {{1}}, {{2}})", ptr[w.src[0]], ptr[w.src[1]], w.src[2], dt=w.dtype), w)]
  if gated:
    words = 4*max([1, *acc_chains, *(n for n,_ in chains.values())])  # a chain's pointer walks n vectors of the constant
    prologue += [(call(f"unsigned int __esp32s3_pad_{pv:02x}[{words}] __attribute__((aligned(16))); for (int _i = 0; _i < {words}; _i++) "
                       f"((volatile unsigned int *)__esp32s3_pad_{pv:02x})[_i] = 0x{pv*0x01010101:08x}u;"), None)
                 for pv in sorted(set(gated.values()))]
  if prologue:  # before the first loop
    first = next(u for u in uops if u.op is Ops.RANGE or u in gated or len(place.get(u, [])) > 1)
    place[first] = prologue + place.get(first, [(first, first)])

  out: list[UOp] = []
  subs: dict[UOp, UOp] = {}
  for u in uops:
    for x, orig in place.get(u, [(u, u)]):
      out.append(y:=x.replace(src=tuple(subs.get(s, s) for s in x.src)))
      if orig is not None: subs[orig] = y
  return _depth_first(out)

def _depth_first(uops:list[UOp]) -> list[UOp]:
  # within a block, the ALU and the loads of buffers no one writes go right before what uses them: GCC holds the values of 16 unrolled outputs on
  # the stack if every load comes first
  written = {u.src[0].src[0].without_after for u in uops if u.op is Ops.STORE}
  def moves(u:UOp) -> bool:
    if u.op is Ops.LOAD: return (b:=u.src[0].src[0].without_after).op is Ops.PARAM and b not in written
    if u.op is Ops.CALL: return u.arg.inline or u.src[0].arg.code.startswith("__esp32s3_rint")
    return u.op in GroupOp.ALU|{Ops.CAST, Ops.BITCAST, Ops.INDEX, Ops.SHRINK, Ops.STACK}
  out: list[UOp] = []
  blocks: list[dict[UOp, None]] = [{}]
  for u in uops:
    blocks[-1][u] = None
    if u.op in _BLOCK_ENDS: blocks.append({})
  for todo in blocks:
    for root in [*(u for u in todo if not moves(u) and u.op not in _BLOCK_ENDS), *todo]:
      stack = [root]
      while stack:
        if (u:=stack[-1]) not in todo: stack.pop()
        elif srcs:=[s for s in u.src if s in todo]: stack += srcs[::-1]
        else:
          del todo[u]
          out.append(stack.pop())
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
  has_local, has_shared, packed_args, supports_float4 = False, False, False, False
  beam_loop_div = 8  # a 240 MHz core runs every BEAM candidate: time an eighth of the outermost loop
  vec_widths = {dtypes.int8: (16,), dtypes.int16: (8,)}  # a WMMA operand, narrower vectors are no better than scalars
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

  def _render(self, uops:list[UOp]): return super()._render(_pie_rewrite(uops, self.render_type))

  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None) -> str:
    src = "\n".join(kernel)
    helpers = [_pie_dot(int(n)) for n in sorted(set(re.findall(r"__esp32s3_dot_(?:acc_)?s8_(\d+)\(", src)))]
    helpers += [_pie_qld(int(i), int(n)) for i,n in sorted(set(re.findall(r"__esp32s3_qld_(\d+)_(\d+)\(", src)))]
    helpers += [_pie_qdot(op, int(n), int(m)) for op,n,m in sorted(set(re.findall(r"__esp32s3_(qdotz?)_(\d+)_(\d+)\(", src)))]
    return super().render_kernel(function_name, kernel, bufs, uops, [*(prefix or []), ESP32S3_PRELUDE, *helpers])

  def _render_entry(self, function_name:str, bufs:list[tuple[str,tuple[UOp,bool]]]) -> str:
    # flat-binary entry for the RPC board (its objects are built with -DTINYGRAD_ESP32S3_ENTRY): the args come as one array of 32-bit words
    args = [f"*(const {self.render_dtype(u.dtype)}*)(const void*)&a[{i}]" if u.addrspace is AddrSpace.ALU else f"(void*)(unsigned int)a[{i}]"
            for i, (_, (u, _)) in enumerate(bufs)]
    return (f'#ifdef TINYGRAD_ESP32S3_ENTRY\n__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a) {{ '
            f'{function_name}({", ".join(args)}); }}\n#endif')

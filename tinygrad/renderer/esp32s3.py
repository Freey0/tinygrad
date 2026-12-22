import re, itertools
from collections import defaultdict
from typing import Any, Callable, Sequence
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import Target, round_up
from tinygrad.renderer import Compiler, Renderer, tc
from tinygrad.renderer.cstyle import ClangRenderer, TCCRenderer, _wmma_name, pm_narrow_uint
from tinygrad.uop.ops import GroupOp, Ops, PatternMatcher, UOp, UPat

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
static inline void __esp32s3_pack(volatile signed char *d, const signed char *s, int m, int n, int nb) {
  for (int i = 0; i < m; i++) for (int j = 0; j < nb; j++) *d++ = j < n ? *s++ : 0;
}
#define _ESP32S3_WMMA_BASE(N, BODY) \
  static inline void __##N##_acc(int *s, const void *a, const void *b) { BODY; } \
  static inline int __##N(const void *a, const void *b, int c) { \
    int s; __esp32s3_accx_zero(&s); __##N##_acc(&s, a, b); return c + __esp32s3_accx_read(&s); }
#ifdef __XTENSA__
static inline signed char __esp32s3_rint_s8(float x, int c) {
  int r;
  __asm__("round.s %0, %1, 0" : "=r"(r) : "f"(x));
  __asm__("clamps %0, %0, 22" : "+r"(r));
  r += c;
  __asm__("clamps %0, %0, 7" : "+r"(r));
  return (signed char)r;
}
static inline void __esp32s3_accx_zero(int *s) { (void)s; __asm__ volatile("ee.zero.accx"); }
static inline int __esp32s3_accx_read(int *s) { (void)s; int r; __asm__ volatile("rur.accx_0 %0" : "=r"(r)); return r; }
static inline void __esp32s3_zero(int *s, int n) {
  __asm__ volatile("ee.zero.q q0\n\tloopgtz %1, 1f\n\tee.vst.128.ip q0, %0, 16\n1:" : "+r"(s) : "r"(n) : "memory");
}
#define _ESP32S3_WMMA(N, OP, HOST) _ESP32S3_WMMA_BASE(N, (void)s; \
  __asm__ volatile("ee.vld.128.ip q0,%0,0\nee.vld.128.ip q1,%1,0\n" OP " q0,q1\n" \
                   :: "r"(a), "r"(b), "m"(*(const char (*)[16])a), "m"(*(const char (*)[16])b)))
#else
static signed char __esp32s3_q[96];
static inline void __esp32s3_accx_zero(int *s) { *s = 0; }
static inline int __esp32s3_accx_read(int *s) { return *s; }
static inline void __esp32s3_zero(int *s, int n) { for (int i = 0; i < 4 * n; i++) s[i] = 0; }
static inline int __esp32s3_dot_s8(const void *a, const void *b, int n) {
  int r = 0;
  for (int i = 0; i < n; i++) r += ((const signed char *)a)[i] * ((const signed char *)b)[i];
  return r;
}
static inline signed char __esp32s3_rint_s8(float x, int c) {
  union { float f; int i; } v = { x + 12582912.0f };
  int r = (v.i > 0 ? v.i : 0) + c - 0x4B400000;
  return (signed char)(r < -128 ? -128 : r > 127 ? 127 : r);
}
#define _ESP32S3_WMMA(N, OP, HOST) _ESP32S3_WMMA_BASE(N, HOST)
#endif
_ESP32S3_WMMA(WMMA_1_1_16_i8_i32, "ee.vmulas.s8.accx", *s += __esp32s3_dot_s8(a, b, 16))
_ESP32S3_WMMA(WMMA_1_1_8_i16_i32, "ee.vmulas.s16.accx", for (int i = 0; i < 8; i++) *s += ((const short *)a)[i] * ((const short *)b)[i])
#endif"""

def _cdef(name:str, sig:str, xtensa:str, host:str) -> str:
  return (f"#ifndef TINYGRAD_ESP32S3_{name}\n#define TINYGRAD_ESP32S3_{name}\nstatic inline {sig} {{\n"
          f"#ifdef __XTENSA__\n  {xtensa}\n#else\n  {host}\n#endif\n}}\n#endif")

def _pie_dot(n:int) -> str:
  lines = ["ee.vld.128.ip q0,%[a],16", "ee.vld.128.ip q1,%[b],16"]
  for i in range(n - 1):
    x = (i % 2) * 2
    lines += [f"ee.vld.128.ip q{3-x},%[b],16", f"ee.vmulas.s8.accx.ld.ip q{2-x},%[a],16,q{x},q{x+1}"]
  last = ((n - 1) % 2) * 2
  lines.append(f"ee.vmulas.s8.accx q{last},q{last+1}")
  asm, mem = "\\n".join(lines), f'"m"(*(const char (*)[{16*n}])'
  return _cdef(f"DOT_{n}", f"void __esp32s3_dot_acc_s8_{n}(int *s, const void *a, const void *b)",
               f'(void)s; __asm__ volatile("{asm}" : [a]"+r"(a), [b]"+r"(b) : {mem}a), {mem}b));',
               f"*s += __esp32s3_dot_s8(a, b, {16*n});")

def _pie_qld(i:int, n:int) -> str:
  ld = "\\n".join(f"ee.vld.128.ip q{2+i+j},%[a],16" for j in range(n))
  return _cdef(f"QLD_{i}_{n}", f"void __esp32s3_qld_{i}_{n}(const void *a)",
               f'__asm__ volatile("{ld}" : [a]"+r"(a) : "m"(*(const char (*)[{16*n}])a));',
               f"for (int j = 0; j < {16*n}; j++) __esp32s3_q[{16*i}+j] = ((const signed char *)a)[j];")

def _pie_qdot(op:str, n:int, m:int) -> str:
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
      if is_tail and e >= cnt * n - 2: lines.append(f"ee.vmulas.s8.accx q{e%2},q{2+e%n}")
      else: lines.append(f"ee.vmulas.s8.accx.ld.{step(e+2)},q{e%2},q{2+e%n}")
      if e % n == n - 1: lines.append("ee.st.accx.ip %[s],8")
  asm, acc = "\\n".join(lines), "0" if op == "qdotz" else "s[2*i]"
  return _cdef(f"{op}_{n}_{m}", f"void __esp32s3_{op}_{n}_{m}(int *s, const void *b, int skip)",
               f'int n = {(m-tail)//per}; __asm__ volatile("{asm}" : [s]"+r"(s), [b]"+r"(b) : [skip]"r"(skip), [n]"r"(n) : "memory");',
               f"for (int i = 0; i < {m}; i++) s[2*i] = {acc} + "
               f"__esp32s3_dot_s8(__esp32s3_q, (const signed char *)b + i*(skip + {16*(n-1)}), {16*n});")

def _const(u:UOp) -> UOp|None:
  c = u.src[0] if u.op is Ops.CAST else u
  return c if c.op is Ops.CONST else None

def _is_zero(u:UOp) -> bool:
  if u.op is Ops.STACK: return all(map(_is_zero, u.src))
  c = _const(u)
  return c is not None and c.arg == 0

def _group_by(xs:Any, fn:Callable) -> dict:
  d: defaultdict = defaultdict(list)
  for x in xs: d[fn(x)].append(x)
  return d

def _runs16(xs:Any, key:Callable) -> list[list]:
  return [[x for _, x in g] for _, g in itertools.groupby(enumerate(sorted(xs, key=key)), key=lambda ix: key(ix[1]) - 16 * ix[0])]

_BLOCK_ENDS = (Ops.RANGE, Ops.END, Ops.IF, Ops.ENDIF, Ops.BACKEDGE)
Row = tuple[UOp, list[UOp], set[UOp]]
Grp = tuple[list[Row], int, list[list[tuple[UOp, UOp]]]]
Item = UOp | tuple[UOp, UOp]

def _pie_rewrite(uops:list[UOp], render_type:Callable[[UOp], str]) -> list[UOp]:
  pos = {u: i for i, u in enumerate(uops)}
  users: defaultdict[UOp, list[UOp]] = defaultdict(list)
  for u in uops:
    for s in u.src: users[s].append(u)
  block = list(itertools.accumulate((u.op in _BLOCK_ENDS for u in uops), initial=0))
  place: dict[UOp, list[Item]] = {}

  def drop(*us:UOp):
    for u in us: place[u] = []
  def stmt(code:str, *args:UOp, dt:DType=dtypes.void, inline=False) -> UOp:
    return UOp.native(code, dtype=dt, fmt=True).call(*args, inline=inline)
  def call(fn:str, *args:UOp|str, dt:DType=dtypes.void) -> UOp:
    us = [a for a in args if isinstance(a, UOp)]
    rendered = ", ".join(f"{{{us.index(a)}}}" if isinstance(a, UOp) else a for a in args)
    return stmt(f"{fn}({rendered}){';' if dt is dtypes.void else ''}", *us, dt=dt)
  def elem(u:UOp) -> tuple[UOp, UOp]|None:
    return (u.src[0].src[0].without_after, u.src[0].src[1]) if u.op in (Ops.LOAD, Ops.STORE) and u.src[0].op is Ops.INDEX else None

  def max_adds(fn:Callable[[UOp], tuple[list[UOp], set[UOp]]|None]) -> list[Row]:
    res, seen = [], set()
    for u in reversed(uops):
      if u.op is Ops.ADD and u.dtype == dtypes.int32 and u not in place and u not in seen and (t:=fn(u)):
        seen |= t[1]
        if all(len(users[x]) == 1 for x in (*t[0], *(t[1] - {u}))): res.append((u, *t))
    return res[::-1]

  def group_at(roots:list[UOp], deps:list[UOp]) -> UOp|None:
    first, last = min(roots, key=pos.__getitem__), max(roots, key=pos.__getitem__)
    if not any(pos[c] < pos[last] for r in roots for c in users[r]): return last
    return first if all(pos[x] <= pos[first] for x in deps) else None

  # 1. WMMA operand pointers: direct 16B loads, gated int8 loads (data or pad block), or aligned stack copies
  opnds = {op for w in uops if w.op is Ops.WMMA for op in w.src[:2]}
  v16 = {u for u in opnds if u.op is Ops.LOAD and u.src[0].op is Ops.SHRINK and u.src[0].src[1].op is not Ops.WHERE and
         u.src[0].src[0].addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL) and u.max_numel() * u.dtype.itemsize == 16}
  direct = {op for op in v16 if len(op.src) == 1}
  gated: dict[UOp, int] = {}
  for op in v16 - direct:
    if len(op.src) == 3 and op.dtype.itemsize == 1 and op.src[1].op is Ops.STACK and len(op.src[1].src) == 16 and \
       all(c.op is Ops.WMMA for c in users[op]) and all(_const(s) is not None for s in op.src[1].src):
      cs = {int(s.val) & 0xFF for s in op.src[1].src}
      if len(cs) == 1: gated[op] = next(iter(cs))

  ptr: dict[UOp, UOp|str] = {op: op.src[0] for op in direct}
  drop(*(op for op in direct if all(c.op is Ops.WMMA for c in users[op])))
  for k, op in enumerate(u for u in uops if u in opnds and u not in direct):
    if op in gated:
      ptr[op] = f"_g{k}"
      place[op] = [stmt(f"const void *_g{k} = {{0}} ? (const void*){{1}} : (const void*)__esp32s3_pad_{gated[op]:02x};", op.src[2], op.src[0])]
    else:
      ptr[op] = f"&_p{k}"
      place[op] = [(op, op), stmt(f"{render_type(op)} _p{k} __attribute__((aligned(16))) = {{0}};", op)]

  claimed: list[tuple[int, int]] = []
  acc_chains: list[int] = []
  slots, accxs = itertools.count(), itertools.count()

  def claim(lo:int, hi:int, ws:list[UOp]) -> bool:
    if any(not lo <= pos[w] <= hi for w in ws) or any(a <= hi and lo <= b for a, b in claimed): return False
    if any(u.op is Ops.WMMA and u not in ws for u in uops[lo:hi+1]): return False
    claimed.append((lo, hi))
    return True

  def add_tree(root:UOp, acc:tuple[UOp, UOp]|None=None, scalar:bool=False) -> tuple[list[UOp], set[UOp]]|None:
    ld, ls, inn, stk = None, [], set(), [root]
    while stk:
      u = stk.pop()
      if u.op is not Ops.WMMA: inn.add(u)
      if u.op is Ops.ADD: stk.extend(u.src)
      elif scalar and u.op is Ops.CAST and (m:=u.src[0]).op is Ops.MUL and m.dtype == dtypes.int8: ls.append(m)
      elif not scalar and acc and ld is None and u.op is Ops.LOAD and elem(u) == acc: ld = u
      elif not scalar and (w:=u.src[0] if u.op is Ops.INDEX else u).op is Ops.WMMA and _is_zero(w.src[2]): ls.append(w)
      else: return None
    ok = (len(ls) >= 8) if scalar else (ld is not None and bool(ls)) if acc else (len(ls) >= 2)
    return (ls, inn | (set(ls) if scalar else set())) if ok else None

  def address(ld:UOp) -> tuple[tuple, int]:
    terms = [t.src[0] if t.op is Ops.CAST and t.src[0].op is Ops.CONST else t for t in ld.src[0].src[1].split_uop(Ops.ADD)]
    sym = tuple(sorted((t for t in terms if t.op is not Ops.CONST), key=id))
    gate = frozenset(ld.src[2].split_uop(Ops.AND)) if len(ld.src) == 3 else None
    return (ld.src[0].src[0], sym, gate), sum(t.arg for t in terms if t.op is Ops.CONST)

  def vec(op:UOp) -> tuple[tuple, int]|None:
    return address(op) if op.dtype == dtypes.int8 and (op in gated or op in direct) else None

  def mac_runs(ws:list[UOp], acc:UOp|str):
    pairs = [(a, b, w) for w in ws if (a:=vec(w.src[0])) is not None and (b:=vec(w.src[1])) is not None]
    paired = {w for _, _, w in pairs}
    runs = [[w] for w in ws if w not in paired]
    for xs in _group_by(pairs, lambda p: (p[0][0], p[1][0], p[1][1] - p[0][1])).values():
      runs.extend([w for _, _, w in g] for g in _runs16(xs, lambda p: p[0][1]))
    for r in runs:
      drop(*r)
      fn = f"__{_wmma_name(r[0])}_acc" if len(r) == 1 else f"__esp32s3_dot_acc_s8_{len(r)}"
      c = call(fn, acc, ptr[r[0].src[0]], ptr[r[0].src[1]])
      place[max(r, key=pos.__getitem__)] = [(c, r[0]) if len(r) == 1 else c]
      if len(r) > 1: acc_chains.append(len(r))

  # 2. Group rows that share one operand's vectors into qld (q2..q7) + qdot/qdotz hardware loops
  def groups(rows:list[Row]) -> list[Grp]:
    gs: list[Grp] = []
    for bkt in _group_by(rows, lambda r: (block[pos[r[0]]], len(r[1]))).values():
      side = min((0, 1), key=lambda i: len({frozenset(w.src[i] for w in ws) for _, ws, _ in bkt}))
      for g in _group_by(bkt, lambda r: frozenset(w.src[side] for w in r[1])).values():
        maps = [{w.src[side]: w.src[1-side] for w in ws} for _, ws, _ in g]
        vs = [{h: address(x) for h, x in m.items() if x in direct and x.dtype == dtypes.int8} for m in maps]
        if len(g) < 2 or any(len(m) != len(ws) or v.keys() != maps[0].keys() for m, v, (_, ws, _) in zip(maps, vs, g)): continue
        if len({v[0] for m in vs for v in m.values()}) != 1: continue
        order = sorted(range(len(g)), key=lambda i: min(o for _, o in vs[i].values()))
        v0 = vs[order[0]]
        stride = next(vs[order[1]][h][1] - v0[h][1] for h in maps[0])
        if any(vs[i][h][1] != v0[h][1] + k * stride for k, i in enumerate(order) for h in v0): continue
        chunks = [[(h, maps[order[0]][h]) for h in hs[len(hs)*i//k:len(hs)*(i+1)//k]]
                  for hs in _runs16(v0, lambda h: v0[h][1]) for k in [(len(hs) + 5) // 6] for i in range(k)]
        gs.append(([g[i] for i in order], stride, chunks))
    return gs

  def render_group(g:Grp, at:UOp, slot:str, zero:bool) -> list[Item]:
    claimed.append((pos[at], pos[at]))
    ret: list[Item] = []
    for ci, c in enumerate(g[2]):
      qs = [(h, vec(h)) for h, _ in c]
      cuts = [i for i, (_, v) in enumerate(qs) if i == 0 or v is None or (prev:=qs[i-1][1]) is None or v != (prev[0], prev[1] + 16)]
      spans = list(zip(cuts, [*cuts[1:], len(qs)]))
      acc_chains.extend(e - i for i, e in spans)
      for i, e in spans: ret.append(call(f"__esp32s3_qld_{i}_{e-i}", ptr[qs[i][0]]))
      op = "qdotz" if zero and ci == 0 else "qdot"
      ret.append(call(f"__esp32s3_{op}_{len(c)}_{len(g[0])}", slot, ptr[c[0][1]], str(g[1] - 16 * (len(c) - 1))))
    drop(*(x for _, ws, inner in g[0] for x in (*ws, *inner)))
    return ret

  def slots_at(at:UOp, si:int, roots:list[UOp], calls:Sequence[Item]):
    place[at] = [stmt(f"int _s{si}[{2*len(roots)}] __attribute__((aligned(16)));"), *calls,
                 *((stmt(f"_s{si}[{2*k}]", dt=dtypes.int32, inline=True), r) for k, r in enumerate(roots))]

  # 3a. Multi-element int32 register buffers -> 64-bit slots + qdot; save 1-element buffers for ACCX (step 3d)
  regs1 = []
  reg_ops = [u for u in uops if (e:=elem(u)) and e[0].op is Ops.BUFFER and e[0].addrspace is AddrSpace.REG and e[0].dtype == dtypes.int32]
  for b, us in _group_by(reg_ops, lambda u: u.src[0].src[0].without_after).items():
    inits = [u for u in us if u.op is Ops.STORE and _is_zero(u.src[1])]
    adds = [u for u in us if u.op is Ops.STORE and not _is_zero(u.src[1])]
    rows = [(u, *t) for u in adds if (t:=add_tree(u.src[1], (b, u.src[0].src[1]))) and all(len(users[x]) == 1 for x in (*t[0], *(t[1] - {u})))]
    mine = {x for u, _, inn in rows for x in (u, *inn)}
    reads = [u for u in us if u.op is Ops.LOAD and u not in mine]
    if not (inits and rows and len(rows) == len(adds)): continue
    if b.max_numel() == 1 and reads: regs1.append((b, inits, rows, mine, reads))
    idx = {u: int(c.arg) for u in us if (c:=_const(u.src[0].src[1])) is not None}
    if b.max_numel() <= 1 or len(idx) != len(us) or len(inits) != b.max_numel() or len({block[pos[u]] for u in inits}) != 1: continue
    if any(block[pos[ws[0]]] != block[pos[u]] for u, ws, _ in rows): continue
    gs = groups(rows)
    if sum(len(rs) for rs, _, _ in gs) != len(rows): continue
    if any(idx[r[0]] != idx[rs[0][0]] + k for rs, _, _ in gs for k, r in enumerate(rs)): continue
    if any(min(pos[x] for r in rs for x in r[2]) < pos[u] < max(pos[r[0]] for r in rs) for rs, _, _ in gs for u in (*inits, *reads)): continue
    drop(*(u for u in uops if u.op in (Ops.AFTER, Ops.INDEX) and u.src[0].without_after is b), *inits, *mine)
    si = next(slots)
    nblk = (b.max_numel() + 1) // 2
    place[b] = [stmt(f"int _s{si}[{4*nblk}] __attribute__((aligned(16)));")]
    place[inits[0]] = [call("__esp32s3_zero", f"_s{si}", str(nblk))]
    for u in reads: place[u] = [(stmt(f"_s{si}[{2*idx[u]}]", dt=dtypes.int32, inline=True), u)]
    for g in gs:
      at = max((r[0] for r in g[0]), key=pos.__getitem__)
      place[at] = render_group(g, at, f"_s{si}+{2*idx[g[0][0][0]]}", False)

  # 3b. Straight-line WMMA add-trees sharing operands -> new slots + qdotz
  wmma_adds = max_adds(add_tree)
  for g in groups([r for r in wmma_adds if block[pos[r[1][0]]] == block[pos[r[0]]]]):
    roots = [r[0] for r in g[0]]
    deps = [x for c in g[2] for hv in c for x in hv]
    if (gat:=group_at(roots, deps)) is not None:
      si = next(slots)
      slots_at(gat, si, roots, render_group(g, gat, f"_s{si}", True))

  # 3c. Small scalar int8 windows (e.g. first-layer 3x3x3 = 27B) -> zero-padded 16B vectors + qdotz
  def byte(m:UOp, sh:set[UOp]) -> tuple[tuple, int, UOp, UOp, int]|None:
    u, x = (m.src[1], m.src[0]) if m.src[0] in sh else m.src
    ld, ln = (u.src[0], int(u.src[1].val)) if u.op is Ops.INDEX and _const(u.src[1]) is not None else (u, 0)
    if ld.op is not Ops.LOAD or len(ld.src) != 1 or ld.src[0].src[0].addrspace is not AddrSpace.GLOBAL: return None
    key, off = address(ld)
    return (key, off + ln, x, ld, ln)

  written = {u.src[0].src[0].without_after for u in uops if u.op is Ops.STORE}
  prologue: list[Item] = []
  copies: dict[tuple[UOp, int], str] = {}
  for (_, n), psums in _group_by(max_adds(lambda u: add_tree(u, scalar=True)), lambda r: (block[pos[r[0]]], len(r[1]))).items():
    shared = set.intersection(*({x for m in ms for x in m.src} for _, ms, _ in psums))
    raw = [[byte(m, shared) for m in ms] for _, ms, _ in psums]
    if len(psums) < 2 or any(v is None for row in raw for v in row): continue
    prows = sorted([(sorted([v for v in r if v], key=lambda v: v[1]), u) for r, (u, _, _) in zip(raw, psums)], key=lambda rv: rv[0][0][1])
    key, o0, _, ld0, lane0 = prows[0][0][0]
    xs = [v[2] for v in prows[0][0]]
    buf = key[0]
    total, nb = buf.max_numel(), round_up(n, 16)
    if any(v[:2] != (key, o0 + i * n + j) or v[2] is not xs[j] for i, (vs, _) in enumerate(prows) for j, v in enumerate(vs)): continue
    if n > 96 or buf in written or total % n or total // n * nb > 2048: continue
    def coeff(t:UOp) -> int:
      if t.op is Ops.MUL and _const(t.src[1]) is not None: return int(t.src[1].val)
      return 1 << int(t.src[1].val) if t.op is Ops.SHL and _const(t.src[1]) is not None else 1
    if o0 % n or any(coeff(t) % n for t in key[1]) or (pat:=group_at([u for _, u in prows], xs)) is None: continue
    if (buf, n) not in copies:
      rn = copies[(buf, n)] = f"_r{len(copies)}"
      prologue.append(stmt(f"signed char {rn}[{total//n*nb}] __attribute__((aligned(16))); __esp32s3_pack({rn}, {{0}}, {total//n}, {n}, {nb});", buf))
    si = next(slots)
    prologue.append(stmt(f"signed char _x{si}[{nb}] __attribute__((aligned(16))); __esp32s3_pack(_x{si}, 0, 1, 0, {nb});"))
    drop(*(x for _, _, inner in psums for x in inner))
    calls = [*(stmt(f"_x{si}[{j}] = {{0}};", x) for j, x in enumerate(xs)),
             call(f"__esp32s3_qld_0_{nb//16}", f"_x{si}"),
             stmt(f"__esp32s3_qdotz_{nb//16}_{len(prows)}(_s{si}, {copies[(buf, n)]}+({{0}}+{lane0})/{n}*{nb}, 16);", ld0.src[0].src[1])]
    slots_at(pat, si, [u for _, u in prows], calls)

  # 3d. Single-element int32 register accumulators and remaining WMMA sums -> ACCX chains
  for b, inits, rtrees, mine, reads in regs1:
    if not claim(pos[inits[0]], pos[reads[-1]], [w for _, tw, _ in rtrees for w in tw]): continue
    drop(*mine)
    for u in inits: place[u] = [(call("__esp32s3_accx_zero", b), u)]
    for u in reads: place[u] = [(call("__esp32s3_accx_read", b, dt=dtypes.int32), u)]
    for _, tw, _ in rtrees: mac_runs(tw, b)

  for u, ws, inner in wmma_adds:
    lo = min(pos[w] for w in ws)
    if u in place or block[lo] != block[pos[u]] or not claim(lo, pos[u], ws): continue
    drop(*(inner - {u}))
    a = next(accxs)
    mac_runs(ws, f"&_accx{a}")
    place[uops[lo]] = [stmt(f"int _accx{a}; __esp32s3_accx_zero(&_accx{a});"), *place[uops[lo]]]
    place[u] = [(call("__esp32s3_accx_read", f"&_accx{a}", dt=dtypes.int32), u)]

  for w in uops:
    if w.op is Ops.WMMA and w not in place: place[w] = [(call(f"__{_wmma_name(w)}", ptr[w.src[0]], ptr[w.src[1]], w.src[2], dt=w.dtype), w)]

  # 4. Pad blocks and prologue placement, then splice and locally schedule
  if gated:
    wi = 4 * max([1, *acc_chains])
    for pv in sorted(set(gated.values())):
      prologue.append(stmt(f"unsigned int __esp32s3_pad_{pv:02x}[{wi}] __attribute__((aligned(16))); "
                           f"for (int _i = 0; _i < {wi}; _i++) ((volatile unsigned int *)__esp32s3_pad_{pv:02x})[_i] = 0x{pv*0x01010101:08x}u;"))
  if prologue:
    first = next(u for u in uops if u.op is Ops.RANGE or u in gated or len(place.get(u, [])) > 1)
    place[first] = prologue + place.get(first, [(first, first)])

  out: list[UOp] = []
  subs: dict[UOp, UOp] = {}
  for u in uops:
    for item in place.get(u, [(u, u)]):
      x, orig = item if isinstance(item, tuple) else (item, None)
      y = x.replace(src=tuple(subs.get(s, s) for s in x.src))
      out.append(y)
      if orig is not None: subs[orig] = y
  return _depth_first(out)

def _depth_first(uops:list[UOp]) -> list[UOp]:
  # Move ALU and read-only loads right before their use within a block so GCC doesn't spill 16 unrolled outputs.
  written = {u.src[0].src[0].without_after for u in uops if u.op is Ops.STORE}
  out: list[UOp] = []
  todo: dict[UOp, None] = {}
  def moves(u:UOp) -> bool:
    if u.op is Ops.LOAD: return (b:=u.src[0].src[0].without_after).op is Ops.PARAM and b not in written
    if u.op is Ops.CALL: return u.arg.inline or u.src[0].arg.code.startswith("__esp32s3_rint")
    return u.op in GroupOp.ALU | {Ops.CAST, Ops.BITCAST, Ops.INDEX, Ops.SHRINK, Ops.STACK}
  for u in [*uops, None]:
    if u is not None: todo[u] = None
    if u is None or u.op in _BLOCK_ENDS:
      for root in [*(x for x in todo if not moves(x) and x.op not in _BLOCK_ENDS), *todo]:
        stk = [root]
        while stk:
          x = stk[-1]
          if x not in todo: stk.pop()
          elif srcs:=[s for s in x.src if s in todo]: stk += srcs[::-1]
          else:
            todo.pop(x)
            out.append(stk.pop())
  return out

_X = UPat.var("x", dtypes.float32)
_H, _RL, _RH = UPat(Ops.TRUNC, src=(_X,)) * 0.5, _X + -0.5, _X + 0.5
_TL, _TH = UPat(Ops.TRUNC, src=(_RL,)), UPat(Ops.TRUNC, src=(_RH,))
_RINT = (UPat.cvar(arg=0.0) < _X).eq(UPat(Ops.TRUNC, src=(_H,)).eq(_H)).where((_TL < _RL).where(_TL + 1.0, _TL), (_RH < _TH).where(_TH + -1.0, _TH))
_A = UPat(Ops.ADD, dtypes.float32, src=(UPat.var("r"), UPat.cvar("c")), name="a")
_LO = (_A < UPat.cvar(arg=-128.0)).where(UPat.cvar(arg=-128.0), _A).named("b")

class ESP32S3Renderer(ClangRenderer):
  has_shared, packed_args, supports_float4, beam_loop_div, tensor_cores = False, False, False, 8, tc.esp32s3
  vec_widths, string_rewrite = {dtypes.int8: (16,), dtypes.int16: (8,)}, TCCRenderer.string_rewrite
  code_for_op = {k: v for k, v in ClangRenderer.code_for_op.items() if k is not Ops.SQRT} | {Ops.TRUNC: lambda x, dtype: f"__esp32s3_truncf({x})"}
  extra_matcher = pm_narrow_uint + PatternMatcher([
    (UPat(Ops.WHERE, dtypes.float32, src=(UPat(Ops.CMPEQ), UPat(Ops.WHERE), UPat(Ops.WHERE)), name="w"),
     lambda w: next((UOp.native("__esp32s3_rintf({0})", dtype=dtypes.float32, fmt=True).call(m["x"]) for m in _RINT.match(w, {})), None)),
    ((UPat.cvar(arg=127.0) < _LO).where(UPat.cvar(arg=127.0), _LO).cast(dtypes.int8),
     lambda r, c, **_: UOp.native(f"__esp32s3_rint_s8({{0}}, {int(c.arg)})", dtype=dtypes.int8, fmt=True).call(r.src[1])
       if r.op is Ops.CALL and r.src[0].arg.code == "__esp32s3_rintf({0})" and c.arg == int(c.arg) and abs(c.arg) < 1<<21 else None),
  ])

  def __init__(self, target:Target):
    from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler
    self.target = target
    self.compiler = Compiler() if target.device == "NULL" else ESP32S3Compiler(target.interface == "SERIAL")

  def supported_dtypes(self):
    return Renderer.supported_dtypes(self) - {*dtypes.fp8s, dtypes.bfloat16, dtypes.half, dtypes.double, dtypes.long, dtypes.ulong}

  def render_vector_prefix(self, dt:DType, count:int) -> str:
    return (f"typedef {self.render_dtype(dt)} {self._render_dtype(dt, count, AddrSpace.REG)} "
            f"__attribute__((aligned({dt.itemsize}), vector_size({dt.itemsize*count})));")

  def _render(self, uops:list[UOp]): return super()._render(_pie_rewrite(uops, self.render_type))

  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None) -> str:
    s = "\n".join(kernel)
    return super().render_kernel(function_name, kernel, bufs, uops, [
      *(prefix or []), ESP32S3_PRELUDE,
      *(_pie_dot(int(n)) for n in sorted(set(re.findall(r"__esp32s3_dot_acc_s8_(\d+)\(", s)))),
      *(_pie_qld(int(i), int(n)) for i, n in sorted(set(re.findall(r"__esp32s3_qld_(\d+)_(\d+)\(", s)))),
      *(_pie_qdot(o, int(n), int(m)) for o, n, m in sorted(set(re.findall(r"__esp32s3_(qdotz?)_(\d+)_(\d+)\(", s)))),
    ])

  def _render_entry(self, function_name:str, bufs:list[tuple[str, tuple[UOp, bool]]]) -> str:
    a = ", ".join(f"*(const {self.render_dtype(u.dtype)}*)(const void*)&a[{i}]" if u.addrspace is AddrSpace.ALU else f"(void*)(unsigned int)a[{i}]"
                  for i, (_, (u, _)) in enumerate(bufs))
    return (f'#ifdef TINYGRAD_ESP32S3_ENTRY\n__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a) {{ '
            f'{function_name}({a}); }}\n#endif')

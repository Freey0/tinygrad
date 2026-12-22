import itertools, math, re
from typing import Callable, Iterable, Iterator, NamedTuple, Sequence
from tinygrad.codegen.decomp.op import pm_trunc_decomp
from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import Target, getenv, partition, prod, round_up, unwrap
from tinygrad.renderer import Compiler, Renderer
from tinygrad.renderer.cstyle import ClangRenderer, TCCRenderer, pm_narrow_uint
from tinygrad.uop.ops import AxisType, Ops, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.symbolic import invalid_gate, sym, uop_given_valid

# ESP32-S3 Xtensa LX7 + 128-bit PIE SIMD hardware parameters
SIMD_BYTES, Q_HOLD_MAX, OUT_TILE, VEC_TILE, DCACHE_BYTES, PACK_MAX_BYTES, MULTICORE_MIN_WORK = 16, 6, 16, 24, 32768, 2048, 65536

# On-demand freestanding C/Xtensa helpers (no libm/libc; volatile prevents GCC from folding rintf)
_HELPERS: dict[str, tuple[str, str]] = {
  "rintf": ("float __esp32s3_rintf(float x)",
    "if (!(__builtin_fabsf(x) < 8388608.0f)) return x;\n"
    "  float t = __builtin_copysignf(8388608.0f, x);\n"
    "  volatile float y = x + t;\n"
    "  return __builtin_copysignf(y - t, x);"),
  # 16 sums of a and add in the format that qinit loads: 8 lanes of 20 bits are 16 and 4 bytes
  "qbias": ("void __esp32s3_qbias(unsigned *o, const int *a, int add)",
    "for (int h = 0; h < 2; h++, a += 8) {\n"
    "    unsigned v[8];\n"
    "    for (int i = 0; i < 8; i++) v[i] = (unsigned)(a[i] + add) & 0xfffffu;\n"
    "    o[4*h] = v[0] | v[1] << 20; o[4*h+1] = v[1] >> 12 | v[2] << 8 | v[3] << 28;\n"
    "    o[4*h+2] = v[3] >> 4 | v[4] << 16; o[4*h+3] = v[4] >> 16 | v[5] << 4 | v[6] << 24; o[8+h] = v[6] >> 8 | v[7] << 12;\n  }"),
  "zero": ("void __esp32s3_zero(void *s, int n)",
    '__asm__ volatile("ee.zero.q q0\\n\\tloopgtz %1, 1f\\n\\tee.vst.128.ip q0, %0, 16\\n1:" : "+r"(s) : "r"(n) : "memory");'),
}

def _cdef(name:str, sig:str, body:str) -> str:
  return f"#ifndef TINYGRAD_ESP32S3_{name}\n#define TINYGRAD_ESP32S3_{name}\nstatic inline {sig} {{\n  {body}\n}}\n#endif"

def _rint_clamp_def(dt_s:str, lo:int, hi:int) -> str:
  ctype = "signed char" if dt_s == "s8" else "short"
  bits = {(-128, 127): 7, (-32768, 32767): 15}.get((lo, hi))
  clamp = f'__asm__("clamps %0, %0, {bits}" : "+r"(r));' if bits else f"if (r < {lo}) r = {lo}; if (r > {hi}) r = {hi};"
  tag = f"RINT_{dt_s.upper()}_{lo}_{hi}".replace("-", "M")
  fn = f"__esp32s3_rint_{dt_s}_{lo}_{hi}".replace("-", "m")
  return _cdef(tag, f"{ctype} {fn}(float x, int c)",
               f'int r;\n  __asm__("round.s %0, %1, 0" : "=r"(r) : "f"(x));\n  __asm__("clamps %0, %0, 22" : "+r"(r));\n'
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

def _pie_lanes(kind:str, args:list[str]) -> str:
  """QACC has 16 sums of 20 bits, one for each lane of a vector"""
  def asm(name:str, sig:str, lines:list[str], outs:str, ins:str="") -> str:
    code = "\\n".join(lines)
    return _cdef(name, f"void __esp32s3_{name}({sig})", f'__asm__ volatile("{code}" : {outs} : {ins} : "memory");')
  if kind == "qinit":  # the 20-bit lanes that qbias has packed
    return asm(kind, "const void *b", ["ee.ld.qacc_l.l.128.ip %0,16", "ee.ld.qacc_h.l.128.ip %0,16", "ee.ld.qacc_l.h.32.ip %0,4",
                                       "ee.ld.qacc_h.h.32.ip %0,0"], '"+r"(b)')
  if kind == "qout":  # shift right, saturate to int8
    return asm(kind, "void *o, int s", ["ee.srcmb.s8.qacc q0,%1,0", "ee.vst.128.ip q0,%0,0"], '"+r"(o)', '"r"(s)')
  if kind == "qstore":
    op = {"copy": [], "relu": ["ee.zero.q q1", "ee.vmax.s8 q0,q0,q1"]}[args[0]]
    return asm("_".join([kind, *args]), "void *o, const void *a", ["ee.vld.128.ip q0,%1,0", *op, "ee.vst.128.ip q0,%0,0"], '"+r"(o), "+r"(a)')
  if kind == "qtaps":  # n vectors of a, s bytes apart, each times its own vector of w
    n = int(args[0])
    lines = [x for i in range(min(n, 2)) for x in (f"ee.vld.128.xp q{i},%0,%2", f"ee.vld.128.ip q{2+i},%1,16")]
    for i in range(n):
      if i + 2 < n: lines += [f"ee.vmulas.s8.qacc.ld.xp q{i%2},%0,%2,q{i%2},q{2+i%2}", f"ee.vld.128.ip q{2+i%2},%1,16"]
      else: lines.append(f"ee.vmulas.s8.qacc q{i%2},q{2+i%2}")
    return asm(f"qtaps_{n}", "const void *a, const void *w, int s", lines, '"+r"(a), "+r"(w)', '"r"(s)')
  # qrow: n groups of g values of a, each value times its own vector of w
  g = int(args[0])
  if g == 1:
    ld = "ee.vldbc.8.ip q0,%0,1"
    lines = ["ee.vld.128.ip q1,%1,16", "loopgtz %2,1f", ld, "ee.vmulas.s8.qacc.ld.ip q1,%1,16,q0,q1", "1:", ld, "ee.vmulas.s8.qacc q0,q1"]
  else:
    ld = f"ee.vld.{'128' if g == 16 else 'l.64'}.ip q0,%0,{g}"
    mac = [f"ee.vsmulas.s8.qacc.ld.incp q{1+i%2},%1,q{1+i%2},q0,{i}" for i in range(g)]
    lines = ["ee.vld.128.ip q1,%1,16", "ee.vld.128.ip q2,%1,16", "loopgtz %2,1f", ld, *mac, "1:", ld, *mac[:-2],
             *[f"ee.vsmulas.s8.qacc q{1+i%2},q0,{i}" for i in (g-2, g-1)]]
  return asm(f"qrow_{g}", "const void *a, const void *w, int n", lines, '"+r"(a), "+r"(w)', '"r"(n - 1)')

def _is_const_rng(u:UOp) -> bool: return u.op is Ops.RANGE and u.src[0].op is Ops.CONST
def _rlen(u:UOp) -> int: return int(u.vmax) + 1
def _const_rngs(ax:AxisType, rngs:Iterable[UOp], *excl:Iterable[UOp]) -> list[UOp]:
  return sorted([u for u in rngs if _is_const_rng(u) and u.axis_type is ax and not any(u in e for e in excl)], key=lambda u: u.arg)
def _factor(n, most:int) -> int: return max(d for d in range(1, min(most, n)+1) if n % d == 0) if isinstance(n, int) and n > 0 else 1
def _consecutive(b:UOp, rngs:Sequence[UOp]) -> bool: return any(t in rngs for t in b.src[1].get_idx().split_uop(Ops.ADD))
def _ncall(code:str, *args:UOp, dtype:DType=dtypes.void, ops:int=0, inline:bool=False) -> UOp:
  return UOp.native(code, dtype=dtype, fmt=True, ops=ops, read_only=True).call(*args, inline=inline)

# ***** int8/int16 dot products: which ones are lowered to PIE *****

_I_OP = (dtypes.int8, dtypes.int16)
_INT_DOT = UPat(Ops.REDUCE, dtypes.int32, arg=(Ops.ADD, 0), src=(UPat.any(*[
  dot for dt in _I_OP for a, b in [(UPat.var("a", dt), UPat.var("b", dt))]
  for dot in (a.cast(dtypes.int32) * b.cast(dtypes.int32), (a * b).cast(dtypes.int32))]),), allow_any_len=True, name="r")

class PIEPlan(NamedTuple):
  a: UOp
  b: UOp
  ks: list[UOp]     # unrolled reduce axes, in the order of the REDUCE's srcs
  rows: list[UOp]   # unrolled axes only b has
  tiles: list[UOp]  # the other unrolled axes
  loops: list[UOp]  # reduce axes that stay loops

def _vlen(dt:DType) -> int: return SIMD_BYTES // dt.itemsize
def _size(rngs:Iterable[UOp]) -> int: return prod(_rlen(r) for r in rngs)

def plan_pie(r:UOp, a:UOp, b:UOp) -> PIEPlan|None:
  """Single source of truth: return a PIEPlan iff the dot product r of a and b can be lowered to 128-bit PIE SIMD."""
  ks = [u for u in r.src[1:] if _is_const_rng(u) and u.axis_type is AxisType.UPCAST]
  loops = [u for u in r.src[1:] if u not in ks and not (_is_const_rng(u) and _rlen(u) == 1)]
  own_a, own_b = [_const_rngs(AxisType.UPCAST, x.ranges, ks, y.ranges) for x, y in ((a, b), (b, a))]
  if own_a and not own_b: a, b, own_b = b, a, own_a
  # K is whole vectors, or the layout makes it so: worth it for int8 rows with all of K unrolled
  if not ks or (_size(ks) % _vlen(a.dtype) != 0 and (a.dtype != dtypes.int8 or _size(ks) < 8 or not own_b or loops)): return None
  return PIEPlan(a, b, ks, own_b, _const_rngs(AxisType.UPCAST, a.ranges | b.ranges, ks, own_b), loops)

pm_plan = PatternMatcher([(_INT_DOT, plan_pie)])

# ***** layout: both operands become whole 16-byte aligned vectors in memory, no instructions here *****

_TRUE, _PAD, _LOAD = UOp.const(True), UPat.cvar("pad").or_casted(), UPat.var("buf").index(UPat.var("idx"), dtype=_I_OP)

# conv(x.int(), padding=1) pads after the cast. The cast goes outside the gate if the pad value fits: then _INT_DOT finds a narrow operand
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
  written: set[UOp]        # buffers the kernel stores to
  cache: dict[tuple, UOp]  # buffers that are filled once per kernel
  axis: Iterator[int]      # ids of new loops

def _once(ctx:LayoutCtx, key:tuple, shape:tuple[int, ...], dt:DType, value:Callable[..., UOp]) -> UOp:
  if key not in ctx.cache:
    buf, rngs = UOp.alloc((prod(shape),), dt, addrspace=AddrSpace.REG), [UOp.range(s, next(ctx.axis)) for s in shape]
    ctx.cache[key] = buf.after(_at(buf, _flat_index(rngs)).store(value(*rngs)).end(*rngs))
  return ctx.cache[key]

def _pad_block(ctx:LayoutCtx, gate:UOp, x:UOp, pad:UOp, buf:UOp, idx:UOp) -> UOp:
  block = _once(ctx, (x.dtype, pad.val), (Q_HOLD_MAX * _vlen(x.dtype),), x.dtype, lambda i: x.const_like(pad.val))
  return gate.where(x, block.index(UOp.const(0, dtypes.weakint)))

# the pad value is read from memory too: from a block of it, as long as the most vectors that are loaded at once
pm_pad = PatternMatcher([(UPat.var("gate").where(_LOAD.named("x"), _PAD), _pad_block)])

def _stride(idx:UOp, r:UOp) -> int|None:
  """sym has distributed idx into a sum of terms: the factor of r, None if idx is not linear in r"""
  terms = [t.pop_const(Ops.MUL) for t in idx.split_uop(Ops.ADD) if r in t.ranges]
  return sum(int(c) for _, c in terms) if all(x is r for x, _ in terms) else None

def _dense_tail(idx:UOp, rngs:Sequence[UOp], blocked:Iterable[UOp]=()) -> tuple[int, int]:
  """rngs[n:] walk size consecutive elements of idx: return (n, size)"""
  n, size = len(rngs), 1
  while n and rngs[n-1] not in blocked and _stride(idx, rngs[n-1]) == size: n, size = n - 1, size * _rlen(rngs[n-1])
  return n, size

def _flat_index(rngs:Sequence[UOp]) -> UOp:
  acc = UOp.const(0, dtypes.weakint)
  for r in rngs: acc = acc * _rlen(r) + r
  return acc

def _at(buf:UOp, idx:UOp) -> UOp: return buf.index(graph_rewrite(idx, sym))

def _pack_rows(ctx:tuple[LayoutCtx, list[UOp], list[UOp], list[UOp]], buf:UOp, idx:UOp) -> UOp|None:
  lctx, rows, ks, new_ks = ctx
  k_len, nk, total = _size(ks), _size(new_ks), buf.max_numel()
  if buf in lctx.written or _dense_tail(idx, rows + ks)[0] != 0 or total % k_len != 0 or (total // k_len) * nk > PACK_MAX_BYTES: return None
  if (row:=graph_rewrite(idx.substitute({r: r.const_like(0) for r in rows + ks}), sym).divides(k_len)) is None: return None
  # an invalid index reads 0
  packed = _once(lctx, (buf, k_len, nk), (total // k_len, nk), buf.dtype, lambda r, k: buf.index((r * k_len + k).valid(k < k_len)))
  return _at(packed, (row + _flat_index(rows)) * nk + _flat_index(new_ks))

# the rows of a small constant matrix are padded with zeros to whole vectors once per kernel (e.g. 3x3x3 = 27 to 32 bytes)
pm_pack = PatternMatcher([(UPat(Ops.PARAM, dtypes.int8, name="buf").index(UPat.var("idx")), _pack_rows)])

def _stack_copy(x:UOp, rngs:list[UOp], ks:list[UOp], new_ks:list[UOp]) -> UOp:
  """any other value (unaligned slices, strided matmul columns, 3x3x3 input windows, fused expressions) is stored to the stack first"""
  rngs, nk = [u for u in rngs if u in x.ranges], _size(new_ks)
  tmp = UOp.alloc((_size(rngs) * nk,), x.dtype, addrspace=AddrSpace.REG)
  if _size(ks) != nk: tmp = tmp.after(_ncall(f"__esp32s3_zero({{0}}, {_size(rngs) * nk // _vlen(x.dtype)});", tmp))
  row = _flat_index(rngs) * nk
  return _at(tmp.after(tmp.index(row + _flat_index(ks)).store(x).end(*rngs, *ks)), row + _flat_index(new_ks))

# a vector in memory: with a gate, all of it is either read or the pad value, which is the start of a block that a loop has filled with a constant
_FILL = UPat(Ops.END, src=(UPat(Ops.STORE, src=(UPat(), UPat.cvar().or_casted())), UPat(Ops.RANGE)))
_BLOCK = UPat(Ops.INDEX, _I_OP, src=(UPat(Ops.AFTER, src=(UPat(Ops.ALLOC), _FILL)), UPat(Ops.CONST, arg=0)), name="pad")
_MEM = UPat.any(_LOAD, UPat.var("gate").where(_LOAD, _BLOCK))
def _memory(x:UOp) -> dict[str, UOp]: return next(iter(_MEM.match(x, {})), {})

class Vec(NamedTuple):
  key: tuple  # vectors with the same key are off bytes from each other
  off: int
  ptr: UOp

def _vectors(x:UOp, ks:list[UOp], rows:list[UOp], tile:dict[UOp, UOp]) -> list[Vec]|None:
  """the pointers to x's vectors over (rows, ks), None if x is not whole 16-byte aligned vectors in memory"""
  if not (m:=_memory(x)): return None
  buf, idx, gate, pad, vlen = m["buf"], m["idx"], m.get("gate", _TRUE), m.get("pad"), _vlen(x.dtype)
  n, size = _dense_tail(idx, ks, gate.ranges)
  if buf.addrspace not in (AddrSpace.GLOBAL, AddrSpace.LOCAL, AddrSpace.REG) or size % vlen != 0: return None
  outer, first, vecs = rows + ks[:n], tile | {r: r.const_like(0) for r in ks[n:]}, []
  for vals in itertools.product(*(range(_rlen(r)) for r in outer)):
    at = first | {r: r.const_like(v) for r, v in zip(outer, vals)}
    base, g = [graph_rewrite(u.substitute(at), sym) for u in (idx, gate)]
    if base.divides(vlen) is None: return None
    root, off = (None, base.val) if base.op is Ops.CONST else base.pop_const()
    for o in range(0, size, vlen):
      ptr = _at(buf, base + o)
      # an INDEX is a pointer in a call's args, src[0] of the pad value is its block
      if g is not _TRUE:
        ptr = _ncall("{0} ? (const void*)({1}) : (const void*)({2})", g.load() if g.op is Ops.INDEX else g, ptr, unwrap(pad).src[0],
                     dtype=x.dtype, inline=True)
      vecs.append(Vec((buf, root, g, pad), (int(off) + o) * x.dtype.itemsize, ptr))
  return vecs

def _pads_in_memory(ctx:LayoutCtx, x:UOp) -> UOp:
  x = graph_rewrite(x, pm_gate, name="pie gates")
  return x if (ret:=pm_pad.rewrite(x, ctx)) is None else ret

def _layout_dot(ctx:LayoutCtx, r:UOp, a:UOp, b:UOp) -> UOp|None:
  if (p:=plan_pie(r, a, b)) is None: return None
  a, b, ks, rows, tiles, loops = p
  ma, mb = _pads_in_memory(ctx, a), _pads_in_memory(ctx, b)
  # only a can have gates
  if not rows and "gate" in _memory(mb) and "gate" not in _memory(ma): a, b, ma, mb = b, a, mb, ma
  # the K axes are in the order b has them in memory
  strides = {u: math.inf if (s:=_stride(idx, u)) is None else abs(s) for u in ks} if (idx:=_memory(mb).get("idx")) is not None else {}
  ks = sorted(ks, key=lambda u: (-strides.get(u, 0), u.arg))
  nk = round_up(_size(ks), _vlen(a.dtype))
  new_ks = ks if nk == _size(ks) else [ks[0].replace(src=(ks[0].src[0].const_like(nk),))]
  if _vectors(ma, ks, tiles, {}) is None: ma = _stack_copy(a, tiles, ks, new_ks)
  if (vb:=_vectors(mb, ks, tiles + rows, {})) is None or any(v.ptr.op is not Ops.INDEX for v in vb):
    mb = _stack_copy(b, tiles + rows, ks, new_ks) if (packed:=pm_pack.rewrite(mb, (ctx, rows, ks, new_ks))) is None else packed
  return r.replace(src=(ma.cast(dtypes.int32) * mb.cast(dtypes.int32), *new_ks, *loops))

pm_layout = PatternMatcher([(_INT_DOT, _layout_dot)])

# ***** instructions: up to 6 vectors of a are held in q registers and multiplied with every row of b *****

def _runs(vs:list[int], key:Callable[[int], Vec]) -> list[list[int]]:
  groups = itertools.groupby(enumerate(vs), lambda x: (key(x[1]).key, key(x[1]).off - x[0] * SIMD_BYTES))
  return [[v for _, v in g] for _, g in groups]

def _lower_dot(r:UOp, a:UOp, b:UOp) -> UOp|None:
  if (p:=plan_pie(r, a, b)) is None: return None
  a, b, ks, rows, tiles, loops = p
  dt_s, vlen, n_rows = "s8" if a.dtype == dtypes.int8 else "s16", _vlen(a.dtype), _size(rows)
  n_slots = round_up(2 * _size(tiles) * n_rows, 4)
  slots = UOp.alloc((n_slots,), dtypes.int32, addrspace=AddrSpace.REG)
  cur_slots = slots.after(*[u for u in a.ranges | b.ranges if u not in loops and u.axis_type is not AxisType.UPCAST])
  if loops: cur_slots = slots.after(_ncall(f"__esp32s3_zero({{0}}, {n_slots // 4});", cur_slots), *loops)

  last_call: UOp|None = None
  for t_idx, vals in enumerate(itertools.product(*(range(_rlen(u)) for u in tiles))):
    tile = {u: u.const_like(v) for u, v in zip(tiles, vals)}
    va, vb = unwrap(_vectors(a, ks, [], tile)), unwrap(_vectors(b, ks, rows, tile))
    per = len(vb) // n_rows
    order = sorted(range(per), key=lambda v: ([x.key for x in vb[:per]].index(vb[v].key), vb[v].off))
    stride = vb[per].off - vb[0].off if n_rows > 1 else 0
    regular = all(vb[row*per+v].key == vb[v].key and vb[row*per+v].off == vb[v].off + row*stride for row in range(n_rows) for v in range(per))
    for row, cnt_m in [(0, n_rows)] if regular else [(row, 1) for row in range(n_rows)]:
      runs = [(run, (len(run) + Q_HOLD_MAX - 1) // Q_HOLD_MAX) for run in _runs(order, lambda v: vb[row*per+v])]
      for ci, chunk in enumerate([run[len(run)*i//cnt:len(run)*(i+1)//cnt] for run, cnt in runs for i in range(cnt)]):
        qlds = _runs(chunk, va.__getitem__)
        op, skip = ("qdot" if loops or ci > 0 else "qdotz"), ((stride - SIMD_BYTES * (len(chunk) - 1)) if cnt_m > 1 else 0)
        s_base = cur_slots if last_call is None else cur_slots.after(last_call)
        code = [f"__esp32s3_qld_{chunk.index(q[0])}_{len(q)}({{{i}}});" for i, q in enumerate(qlds, 2)]
        last_call = _ncall("\n".join([*code, f"__esp32s3_{op}_{dt_s}_{len(chunk)}_{cnt_m}({{0}}, {{1}}, {skip});"]),
                           s_base.index(UOp.const(2 * (t_idx * n_rows + row), dtypes.weakint)), vb[row*per+chunk[0]].ptr,
                           *[va[q[0]].ptr for q in qlds], ops=2 * len(chunk) * vlen * cnt_m)
  return slots.after(unwrap(last_call).end(*loops)).index(2 * (_flat_index(tiles) * n_rows + _flat_index(rows)))

pm_pie = PatternMatcher([(_INT_DOT, _lower_dot)])

# ***** 16 sums in the lanes of QACC: a requantized int8 output channel per lane *****

LANES, LANE_BITS = SIMD_BYTES, 20
def fits_lanes(acc:UOp) -> UOp:
  """acc, with the statement that none of its partial sums leaves LANE_BITS: for who knows the constants, like the exporter. It is the identity"""
  return _ncall("({0})", acc, dtype=acc.dtype, inline=True)
_FITS = UPat(Ops.CALL, dtypes.int32, src=(UPat(Ops.NATIVE, arg=fits_lanes(UOp.const(0, dtypes.int32)).body.arg), UPat.var("acc")), name="fits")
pm_forget_fits = PatternMatcher([(_FITS, lambda fits,acc: acc)])
_SHR = UPat(Ops.SHR, dtypes.int32, src=(UPat.any(_FITS, UPat.var("acc")), UPat.cvar("s")))
_REQUANT = (UPat.const(127) < _SHR.maximum(-128)).where(127, _SHR.maximum(-128))

class LanePlan(NamedTuple):
  a: UOp
  w: UOp
  lane: UOp         # the output axis whose steps are the lanes
  own: bool         # a has the lane axis too: a depthwise convolution
  ks: list[UOp]     # the axes of the sum
  rest: list[UOp]   # what is added to the sum: bias, rounding
  shift: int

def plan_lanes(acc:UOp, s:UOp, fits:UOp|None=None) -> LanePlan|None:
  """a LanePlan if no partial sum of acc leaves LANE_BITS and one factor (w) has the values for consecutive output channels in one vector"""
  sums, rest = partition(graph_rewrite(acc, sym).split_uop(Ops.ADD), lambda u: u.op is Ops.REDUCE)
  if len(sums) != 1 or not 0 <= s.val < LANE_BITS or (m:=next(iter(_INT_DOT.match(sums[0], {})), None)) is None: return None
  if m["a"].dtype != dtypes.int8: return None
  ks, mul = list(sums[0].src[1:]), m["a"].cast(dtypes.int32) * m["b"].cast(dtypes.int32)
  if not all(map(_is_const_rng, ks)): return None
  lo = sum(u.vmin for u in rest) + _size(ks)*min(0, mul.vmin)
  hi = sum(u.vmax for u in rest) + _size(ks)*max(0, mul.vmax)
  if fits is None and not -(1 << LANE_BITS-1) <= lo <= hi < 1 << LANE_BITS-1: return None
  for a, w in ((m["a"], m["b"]), (m["b"], m["a"])):
    if (wm:=_LOAD.match(w, {})) == []: continue
    for lane in _const_rngs(AxisType.UPCAST, w.ranges, ks):
      if _rlen(lane) != LANES or _stride(wm[0]["idx"], lane) != 1 or any(lane in r.ranges and r.op is not Ops.INDEX for r in rest): continue
      loads = [u for u in a.toposort() if u.op is Ops.INDEX and lane in u.ranges]
      if not all(_stride(u.src[1].get_idx(), lane) == 1 for u in loads): continue
      return LanePlan(a, w, lane, lane in a.ranges, ks, rest, int(s.val))
  return None

def _load_at(x:UOp, at:dict[UOp, UOp]) -> tuple[UOp, UOp, UOp]|None:
  """x with some axes fixed, as (gate, buffer, index): it is 0 where the gate is false. None if it is anything else"""
  x = graph_rewrite(graph_rewrite(x.substitute(at), sym), pm_gate)
  if x.op is Ops.CONST and x.val == 0: return UOp.const(False), x, x
  m = next(iter(UPat.any(_LOAD, UPat.var("gate").where(_LOAD, UPat.const(0).or_casted())).match(x, {})), None)
  return None if m is None else (m.get("gate", _TRUE), m["buf"], graph_rewrite(m["idx"], sym))

class Run(NamedTuple):
  gate: UOp
  a: UOp       # pointers
  w: UOp
  n: int       # how many taps or groups
  step: int    # bytes from one tap to the next

def _lane_runs(p:LanePlan) -> tuple[int, list[Run]]|None:
  """the sum as runs that read a with a constant step and w consecutively, and how many values of a are loaded at once"""
  zero = {p.lane: p.lane.const_like(0)}
  w_idx = _LOAD.match(p.w, {})[0]["idx"]
  ks = sorted(p.ks, key=lambda r: -abs(_stride(w_idx, r) or 0))
  # the innermost axis of a row is not split into single steps if a is consecutive there
  inner = ks[-1] if not p.own and _stride(w_idx, ks[-1]) == LANES else None
  steps: list[tuple[UOp, UOp, UOp, UOp, UOp, int]] = []  # gate, a: buffer, root, w: buffer, index, how many values of a
  offs: list[int] = []
  def visit(at:dict[UOp, UOp], n:int, k0:UOp|None) -> bool:
    a, w = _load_at(p.a, at | zero), _load_at(p.w, at | zero | ({} if k0 is None else {k0: k0.const_like(0)}))
    if a is None or w is None: return False
    gate, buf, idx = a
    if gate.op is Ops.CONST and not gate.val: return True
    if k0 is not None:
      if k0 in gate.ranges or _stride(idx, k0) != 1: return False
      idx = graph_rewrite(idx.substitute({k0: k0.const_like(0)}), sym)
    if p.own and idx.divides(LANES) is None: return False
    root, off = (UOp.const(0, dtypes.weakint), int(idx.val)) if idx.op is Ops.CONST else idx.pop_const()
    steps.append((gate, buf, root, w[1], w[2], n))
    offs.append(int(off))
    return True
  outer = ks if inner is None else ks[:-1]
  for vals in itertools.product(*(range(_rlen(r)) for r in outer)):
    at = {r: r.const_like(v) for r, v in zip(outer, vals)}
    if inner is None:
      if not visit(at, 1, None): return None
    elif not visit(at, _rlen(inner), inner):
      # e.g. a concat along this axis: groups of 8 come from one of the buffers
      if _rlen(inner) % 8 != 0: return None
      k0 = inner.replace(src=(inner.src[0].const_like(8),))
      if not all(visit(at | {inner: k0 + v}, 8, k0) for v in range(0, _rlen(inner), 8)): return None
  runs: list[Run] = []
  prev: tuple|None = None
  for (gate, buf, root, wbuf, widx, n), off in zip(steps, offs):
    if widx.divides(LANES) is None: return None
    key, w_at = (gate, buf, root, wbuf), widx.pop_const() if widx.op is not Ops.CONST else (None, widx.val)
    if prev is not None and prev[0] == key and prev[2][0] is w_at[0] and prev[2][1] + runs[-1].n*LANES == w_at[1]:
      step = off - prev[1]
      if (step == runs[-1].n) if not p.own else (runs[-1].n == 1 or step == runs[-1].n*runs[-1].step):
        runs[-1] = runs[-1]._replace(n=runs[-1].n + n, step=step if p.own and runs[-1].n == 1 else runs[-1].step)
        continue
    runs.append(Run(gate, _at(buf, root + off), _at(wbuf, widx), n, 0))
    prev = (key, off, w_at)
  if p.own: return 1, runs
  g = next(g for g in (16, 8, 1) if g == 1 or all(r.n % g == 0 and r.a.src[1].divides(g) is not None for r in runs))
  return g, runs

def _lower_lanes(ctx:LayoutCtx, acc:UOp, s:UOp, fits:UOp|None=None) -> UOp|None:
  if (p:=plan_lanes(acc, s, fits)) is None or (found:=_lane_runs(p)) is None: return None
  (g, runs), zero = found, {p.lane: p.lane.const_like(0)}
  # bias and rounding are packed once per kernel, for all groups of lanes
  loads, consts = partition(p.rest, lambda u: u.op is not Ops.CONST)
  if len(loads) > 1 or any(u.op is not Ops.INDEX or _stride(u.src[1], p.lane) != 1 for u in loads): return None
  groups = [r for r in (loads[0].ranges if loads else []) if r is not p.lane]
  if not all(map(_is_const_rng, groups)): return None
  key = ("qbias", *p.rest)
  if key not in ctx.cache:
    new = {r: UOp.range(_rlen(r), next(ctx.axis)) for r in groups}
    table = UOp.alloc((_size(groups)*12,), dtypes.uint32, addrspace=AddrSpace.REG)
    src = loads[0].src[0].index(graph_rewrite(loads[0].src[1].substitute(zero | new), sym)) if loads else None
    if src is None:
      none = UOp.alloc((LANES,), dtypes.int32, addrspace=AddrSpace.REG)
      src = none.after(_ncall("__esp32s3_zero({0}, 4);", none)).index(UOp.const(0, dtypes.weakint))
    fill = _ncall(f"__esp32s3_qbias({{0}}, {{1}}, {sum(int(c.val) for c in consts)});", _at(table, _flat_index(list(new.values()))*12), src)
    ctx.cache[key] = table.after(fill.end(*new.values()))
  out = UOp.alloc((LANES,), dtypes.int8, addrspace=AddrSpace.REG)
  outer = [r for r in acc.ranges if r is not p.lane]
  last = _ncall("__esp32s3_qinit({1});", out.after(*outer), _at(ctx.cache[key], _flat_index(groups)*12))
  for r in runs:
    call = f"__esp32s3_qtaps_{r.n}({{1}}, {{2}}, {r.step});" if p.own else f"__esp32s3_qrow_{g}({{1}}, {{2}}, {r.n//g});"
    gate = [] if r.gate is _TRUE else [r.gate.load() if r.gate.op is Ops.INDEX else r.gate]
    last = _ncall(("if ({3}) " if gate else "") + call, out.after(*outer, last), r.a, r.w, *gate, ops=2*LANES*r.n)
  last = _ncall(f"__esp32s3_qout({{0}}, {p.shift});", out.after(*outer, last))
  return out.after(last).index(p.lane).cast(dtypes.int32)

pm_lanes = PatternMatcher([
  (_REQUANT, _lower_lanes),
  (UPat.var("x", dtypes.int8).cast(dtypes.int32).cast(dtypes.int8), lambda x: x),
])

# a vector that is ready in memory is stored as a whole
_VEC = UPat(Ops.INDEX, dtypes.int8, src=(UPat(Ops.AFTER, src=(UPat(Ops.ALLOC), UPat(Ops.CALL))), UPat(Ops.RANGE, name="lane")), name="v")
def _store_lanes(end:UOp, o:UOp, v:UOp, lane:UOp, relu:UOp|None=None) -> UOp|None:
  buf, idx = o.src
  if lane not in end.src[1:] or _stride(idx.get_idx(), lane) != 1 or lane in idx.get_valid().ranges: return None
  at = graph_rewrite(idx.get_idx().substitute({lane: lane.const_like(0)}), sym)
  if at.divides(LANES) is None or idx.get_valid() is not _TRUE: return None
  call = _ncall(f"__esp32s3_qstore_{'copy' if relu is None else 'relu'}({{0}}, {{1}});", _at(buf, at), v.src[0].index(UOp.const(0, dtypes.weakint)))
  return call.end(*[r for r in end.src[1:] if r is not lane])
_OUT = UPat(Ops.INDEX, (dtypes.int8, dtypes.uint8), name="o")
_VALUE = UPat.any(_VEC, _VEC.maximum(UPat.const(0).or_casted("relu")))
pm_store_lanes = PatternMatcher([
  (UPat(Ops.END, src=(UPat(Ops.STORE, src=(_OUT, UPat.any(_VALUE, _VALUE.bitcast(dtypes.uint8)))),), allow_any_len=True, name="end"), _store_lanes)])

def _layout_ctx(sink:UOp) -> LayoutCtx:
  uops = sink.toposort()
  return LayoutCtx({u.src[0].buf_uop for u in uops if u.op is Ops.STORE}, {},
                   itertools.count(max((u.axis_id[0] for u in uops if u.op is Ops.RANGE), default=-1) + 1))

def _lower_pie(sink:UOp) -> UOp:
  ctx = _layout_ctx(sink)
  sink = graph_rewrite(graph_rewrite(sink, pm_lanes, ctx=ctx, name="pie lanes"), pm_store_lanes+pm_forget_fits, name="store lanes")
  return graph_rewrite(graph_rewrite(sink, pm_layout, ctx=ctx, name="pie layout", walk=True), pm_pie, name="lower pie")

# ***** the C helpers a kernel calls, by name *****

def _helper_def(name:str, mock:bool) -> str:
  kind, *args = name.split("_")
  if kind == "qld": return _pie_qld(int(args[0]), int(args[1]))
  if kind in ("qdot", "qdotz"): return _pie_qdot(kind, args[0], int(args[1]), int(args[2]), mock)
  if kind in ("qinit", "qout", "qstore", "qtaps", "qrow"): return _pie_lanes(kind, args)
  if kind == "rint": return _rint_clamp_def(args[0], *[int(a.replace("m", "-")) for a in args[1:]])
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
    had_pie = [r_i for r_i, r in enumerate(k.reduceops) if pm_plan.rewrite(r) is not None]
    tk = k.copy()
    try:
      tk.apply_opt(Opt(OptOps.PADTO, axis, nc))
      tk.apply_opt(Opt(OptOps.SPLIT, axis, (nc, AxisType.GLOBAL, True)))
      if all(pm_plan.rewrite(tk.reduceops[r_i]) is not None for r_i in had_pie): return tk
    except KernelOptError: pass
  return k

def _tile_dcache(k):
  """32KB D-Cache tiling: tile & hoist innermost exclusive weight loop when all outputs share the outer loops"""
  if len(axes:=k.upcastable_dims()) < 2: return k
  outer = [k.rngs[i] for i in axes]
  inner, n = outer[-1], _rlen(outer[-1])
  own = sum(x.src[0].max_numel() * x.src[0].dtype.itemsize for x in k.bufs
            if inner in x.src[1].ranges and not any(r in x.src[1].ranges for r in outer[:-1]))
  if (tile:=max(d for d in range(1, n + 1) if n % d == 0 and (d == 1 or own * d <= DCACHE_BYTES * n))) == n: return k
  tk = k.copy()
  try:
    if tile > 1: tk.apply_opt(Opt(OptOps.SPLIT, axes[-1], (tile, AxisType.LOOP)))
    for aa, bb in reversed(list(itertools.pairwise(axes))): tk.apply_opt(Opt(OptOps.SWAP, aa, bb))
  except KernelOptError: return k
  return tk

def _opt_simd_axis(ctx, r:UOp, a:UOp, b:UOp):
  """a reduce axis divisible by the 16B SIMD width (int8: 16, int16: 8)"""
  k, r_idx = ctx
  vlen = SIMD_BYTES // a.dtype.itemsize
  cands = [u for u in _const_rngs(AxisType.WEAK, r.src[1:])[::-1] if _rlen(u) % vlen == 0]
  if not cands: return None
  k_cand = next((u for u in cands if all(_consecutive(x, [u]) for x in k.bufs if u in x.src[1].ranges)), cands[0])
  tk = k.copy()
  kr_rem, kr_vec = tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(k_cand), (vlen, AxisType.UPCAST)))
  ops = [x for x in tk.bufs if kr_vec in x.src[1].ranges]
  vec_ok = len(ops) >= 2 and all(_consecutive(x, [kr_vec]) for x in ops)
  most, unrolled, reds = VEC_TILE if vec_ok else 4, 1, tk.reduceops[r_idx].src[1:]
  win = [u for u in _const_rngs(AxisType.WEAK, reds, [kr_rem])[::-1] if sum(u in x.src[1].ranges for x in tk.bufs) >= 2]
  for rng in [kr_rem, *win]:
    if not _is_const_rng(rng) or rng.vmax == 0: continue
    if (d:=_factor(_rlen(rng), most // unrolled)) > 1: tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(rng), (d, AxisType.UPCAST)))
    unrolled *= d
    if d <= rng.vmax: break
  # Upcast output rows when both int8 operands are contiguous along K
  if vec_ok and a.dtype == dtypes.int8:
    m = _INT_DOT.match(tk.reduceops[r_idx], {})[0]
    own_a, own_b = [_const_rngs(AxisType.WEAK, m[x].ranges, m[y].ranges, tk.reduce_ranges) for x, y in ("ab", "ba")]
    if (own:=own_b or own_a) and (d:=_factor(_rlen(own[-1]), OUT_TILE)) > 1:
      tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(own[-1]), (d, AxisType.UPCAST)))
  tk = _tile_dcache(tk)
  return tk if pm_plan.rewrite(tk.reduceops[r_idx]) is not None else None

def _opt_short_rows(ctx, r:UOp, a:UOp, b:UOp):
  """a short int8 reduction that is no multiple of 16B (e.g. 3x3x3 = 27) with contiguous weight rows"""
  k, r_idx = ctx
  reds, outer_i = _const_rngs(AxisType.WEAK, r.src[1:])[::-1], k.upcastable_dims()
  if not reds or not outer_i or a.dtype != dtypes.int8 or not SIMD_BYTES <= prod(_rlen(u) for u in reds) <= 2 * SIMD_BYTES: return None
  out = k.rngs[outer_i[-1]]
  rows = [x for x in k.bufs if out in x.src[1].ranges and any(u in x.src[1].ranges for u in reds)]
  if len(rows) != 1 or not _consecutive(rows[0], reds): return None
  tk = k.copy()
  for u in reds: tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(u), (0, AxisType.UPCAST)))
  if (d:=_factor(_rlen(out), OUT_TILE)) > 1: tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(out), (d, AxisType.UPCAST)))
  return tk if pm_plan.rewrite(tk.reduceops[r_idx]) is not None else None

def _opt_lanes(ctx, acc:UOp, s:UOp, fits:UOp|None=None):
  """16 output channels at a time: the sum is one loop nest inside of the instructions, its axes are not unrolled here"""
  for lane in reversed(_const_rngs(AxisType.WEAK, acc.ranges)):
    if _rlen(lane) % LANES != 0: continue
    tk = ctx.copy()
    tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(lane), (LANES, AxisType.UPCAST)))
    if any(_REQUANT.match(u, {}) and pm_lanes.rewrite(u, ctx=_layout_ctx(tk.ast)) is not None for u in tk.ast.toposort()): return _tile_dcache(tk)
  return None

pm_opt_lanes = PatternMatcher([(_REQUANT, _opt_lanes)])

# the first rule that finds a PIE plan for a dot product schedules the kernel
pm_opt = PatternMatcher([(_INT_DOT, _opt_simd_axis), (_INT_DOT, _opt_short_rows)])

def _optimize_esp32s3(k):
  k = k.copy()
  k.ast = graph_rewrite(k.ast, pm_narrow_gate, name="narrow gates")
  for u in k.ast.toposort():
    if (tk:=pm_opt_lanes.rewrite(u, ctx=k)) is not None: return _apply_multicore(tk)
  k.ast = graph_rewrite(k.ast, pm_forget_fits, name="no lanes")
  tks = (pm_opt.rewrite(r, ctx=(k, r_idx)) for r_idx, r in enumerate(k.reduceops))
  return _apply_multicore(next((tk for tk in tks if tk is not None), None) or hand_coded_optimizations(k))

# Programmatically derive _RINT from UOp.round() (single source of truth; zero new core IR ops, tracks elementwise.py automatically)
def _uop_to_upat(u:UOp, vmap:dict[UOp, UPat]) -> UPat:
  if u in vmap: return vmap[u]
  if u.op is Ops.CONST: return UPat.const(u.arg, u.dtype)
  return UPat(u.op, u.dtype, src=tuple(_uop_to_upat(s, vmap) for s in u.src), arg=u.arg)

_VX = UOp.variable("_esp_rx", -1e9, 1e9, dtypes.float32)
_RINT = _uop_to_upat(graph_rewrite(_VX.round(), sym), {_VX: UPat.var("x", dtypes.float32)})
_RINT_GATE = UPat(_RINT.op, dtypes.float32, src=tuple(UPat(s.op) for s in unwrap(_RINT.src)[0]), name="w")
_RINTF = UPat(Ops.CALL, src=(UPat(Ops.NATIVE, arg=_ncall("__esp32s3_rintf({0})", _VX, dtype=dtypes.float32).body.arg), UPat.var("x")))
_LO = (UPat.any(_RINTF, _RINTF + UPat.cvar("c")).named("v") < UPat.cvar("lo")).where(UPat.cvar("lo"), UPat.var("v"))

def _rint_clamp(x:UOp, lo:UOp, hi:UOp, v:UOp, out:UOp, c:UOp|None=None) -> UOp|None:
  if not all(float(u.arg).is_integer() for u in (lo, hi, c) if u is not None): return None
  lo_i, hi_i, c_i = int(lo.arg), int(hi.arg), 0 if c is None else int(c.arg)
  if not out.dtype.min <= lo_i <= hi_i <= out.dtype.max or abs(c_i) >= 1<<21: return None
  name = f"rint_{'s8' if out.dtype == dtypes.int8 else 's16'}_{lo_i}_{hi_i}".replace("-", "m")
  return _ncall(f"__esp32s3_{name}({{0}}, {c_i})", x, dtype=out.dtype)

class ESP32S3Renderer(ClangRenderer):
  has_shared, packed_args, supports_float4, view_align = False, False, False, SIMD_BYTES
  code_for_workitem = {"g": lambda x: f"__gidx{x}"}
  code_for_op = {k: v for k, v in ClangRenderer.code_for_op.items() if k not in (Ops.SQRT, Ops.TRUNC)}
  string_rewrite = TCCRenderer.string_rewrite
  pre_expand_matcher = PatternMatcher([
    (UPat(Ops.REDUCE, arg=(Ops.ADD, 0), src=(UPat(Ops.REDUCE, arg=(Ops.ADD, 0), name="inner"),), allow_any_len=True, name="outer"),
     lambda inner, outer: inner.replace(src=inner.src + outer.src[1:]) if inner.dtype == outer.dtype else None),
    (UPat(Ops.SINK, name="sink"), _lower_pie),
  ])
  extra_matcher = pm_narrow_uint + PatternMatcher([
    (_RINT_GATE, lambda w: next((_ncall("__esp32s3_rintf({0})", m["x"], dtype=dtypes.float32) for m in _RINT.match(w, {})), None)),
    ((UPat.cvar("hi") < _LO).where(UPat.cvar("hi"), _LO).cast(_I_OP, name="out"), _rint_clamp),
    # after the rules above: round() is made of trunc()
    (UPat(Ops.SINK, name="sink"), lambda sink: graph_rewrite(sink, pm_trunc_decomp)),
  ])

  def __init__(self, target:Target):
    from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler
    self.target = target
    cores = target.get("cores", 1 if ",1c" in target.arch else getenv("ESP32S3_CORES", 2))
    self.global_max = (max(1, min(2, cores)), 0, 0)
    self.suffix = f"{'MOCK_' if target.interface == 'MOCK' else ''}{self.global_max[0]}c"
    if target.get("aot", 0): self.kernel_typedef = "static __attribute__((noinline)) void"
    self.compiler = Compiler() if target.device == "NULL" else ESP32S3Compiler()

  def optimize(self, k): return _optimize_esp32s3(k)

  def supported_dtypes(self):
    return Renderer.supported_dtypes(self) - {*dtypes.fp8s, dtypes.bfloat16, dtypes.half, dtypes.double, dtypes.long, dtypes.ulong}

  def render_buffer(self, x:UOp): return super().render_buffer(x)[:-1] + " __attribute__((aligned(16)));"

  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None) -> str:
    names = {n for u in uops if u.op is Ops.CALL and u.body.op is Ops.NATIVE for n in re.findall(r"__esp32s3_(\w+)\(", str(u.body.arg.code))}
    hdr = [*(prefix or []), *(_helper_def(n, self.target.interface == "MOCK") for n in sorted(names))]
    self.extra_args = ["int __gidx0"] if any(u.op is Ops.SPECIAL for u in uops) else []
    return super().render_kernel(function_name, kernel, bufs, uops, hdr or None)

  def _render_entry(self, function_name:str, bufs:list[tuple[str, tuple[UOp, bool]]]) -> str:
    if self.target.get("aot", 0): return ""
    a = ", ".join([*(f"*(const {self.render_dtype(u.dtype)}*)(const void*)&a[{i}]" if u.addrspace is AddrSpace.ALU
                     else f"(void*)(unsigned int)a[{i}]" for i, (_, (u, _)) in enumerate(bufs)),
                   *(["gidx0"] if self.extra_args else [])])
    return (f'#ifdef TINYGRAD_ESP32S3_ENTRY\n__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int gidx0) {{ '
            f'(void)gidx0; {function_name}({a}); }}\n#endif')

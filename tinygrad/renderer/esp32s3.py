import itertools, math, re
from typing import Callable, Iterable, Iterator, NamedTuple, Sequence
from tinygrad.codegen.decomp.op import pm_trunc_decomp
from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import Target, getenv, prod, round_up, unwrap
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

def _lower_pie(sink:UOp) -> UOp:
  uops = sink.toposort()
  ctx = LayoutCtx({u.src[0].buf_uop for u in uops if u.op is Ops.STORE}, {},
                  itertools.count(max((u.axis_id[0] for u in uops if u.op is Ops.RANGE), default=-1) + 1))
  return graph_rewrite(graph_rewrite(sink, pm_layout, ctx=ctx, name="pie layout", walk=True), pm_pie, name="lower pie")

# ***** the C helpers a kernel calls, by name *****

def _helper_def(name:str, mock:bool) -> str:
  kind, *args = name.split("_")
  if kind == "qld": return _pie_qld(int(args[0]), int(args[1]))
  if kind in ("qdot", "qdotz"): return _pie_qdot(kind, args[0], int(args[1]), int(args[2]), mock)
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

# the first rule that finds a PIE plan for a dot product schedules the kernel
pm_opt = PatternMatcher([(_INT_DOT, _opt_simd_axis), (_INT_DOT, _opt_short_rows)])

def _optimize_esp32s3(k):
  k = k.copy()
  k.ast = graph_rewrite(k.ast, pm_narrow_gate, name="narrow gates")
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

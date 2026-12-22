import itertools, math
from typing import Callable, Iterable, NamedTuple, Sequence
from tinygrad.codegen.decomp.op import pm_trunc_decomp
from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
from tinygrad.dtype import AddrSpace, DType, Invalid, dtypes
from tinygrad.helpers import Target, getenv, prod, round_up, unwrap
from tinygrad.renderer import Compiler, Renderer
from tinygrad.renderer.cstyle import ClangRenderer, TCCRenderer, pm_narrow_uint
from tinygrad.uop.ops import AxisType, Ops, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.symbolic import sym, uop_given_valid

# ESP32-S3 Xtensa LX7 + 128-bit PIE SIMD hardware parameters
SIMD_BYTES, Q_HOLD_MAX, OUT_TILE, VEC_TILE, DCACHE_BYTES, PACK_MAX_BYTES, MULTICORE_MIN_WORK = 16, 6, 16, 24, 32768, 2048, 65536

# On-demand freestanding C/Xtensa helpers (no libm/libc; volatile prevents GCC from folding rintf or emitting memset)
_HELPERS: dict[str, tuple[str, str]] = {
  "rintf": ("float __esp32s3_rintf(float x)",
    "if (!(__builtin_fabsf(x) < 8388608.0f)) return x;\n"
    "  float t = __builtin_copysignf(8388608.0f, x);\n"
    "  volatile float y = x + t;\n"
    "  return __builtin_copysignf(y - t, x);"),
  "fill": ("void __esp32s3_fill(void *d, int v, int n)",
    "for (int i = 0; i < n / 4; i++) ((volatile unsigned int *)d)[i] = (unsigned int)(v & 0xFF) * 0x01010101u;"),
  "pack": ("void __esp32s3_pack(volatile signed char *d, const signed char *s, int m, int n, int nb)",
    "for (int i = 0; i < m; i++) for (int j = 0; j < nb; j++) *d++ = j < n ? *s++ : 0;"),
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

def _const(u:UOp) -> int|None: return int(c.val) if (c:=u.src[0] if u.op is Ops.CAST else u).op is Ops.CONST else None
def _is_const_rng(u:UOp) -> bool: return u.op is Ops.RANGE and u.src[0].op is Ops.CONST
def _rlen(u:UOp) -> int: return int(u.vmax) + 1
def _const_rngs(ax:AxisType, rngs:Iterable[UOp], *excl:Iterable[UOp]) -> list[UOp]:
  return sorted([u for u in rngs if _is_const_rng(u) and u.axis_type is ax and not any(u in e for e in excl)], key=lambda u: u.arg)
def _factor(n, most:int) -> int: return max(d for d in range(1, min(most, n)+1) if n % d == 0) if isinstance(n, int) and n > 0 else 1
def _consecutive(b:UOp, rngs:Sequence[UOp]) -> bool: return any(t in rngs for t in b.src[1].get_idx().split_uop(Ops.ADD))
def _ncall(code:tuple, *args:UOp, dtype:DType=dtypes.void, ops:int=0, read_only:bool=True) -> UOp:
  return UOp.native(code, dtype=dtype, fmt=True, ops=ops, read_only=read_only).call(*args)

# ***** Declarative pre-expand PIE lowering (no 2D TensorCore / WMMA) *****

_I_OP = (dtypes.int8, dtypes.int16)
_INT_DOT = UPat(Ops.REDUCE, dtypes.int32, arg=(Ops.ADD, 0), src=(UPat.any(*[
  dot for dt in _I_OP for a, b in [(UPat.var("a", dt), UPat.var("b", dt))]
  for dot in (a.cast(dtypes.int32) * b.cast(dtypes.int32), (a * b).cast(dtypes.int32))]),), allow_any_len=True, name="r")

class PIEPlan(NamedTuple):
  a: UOp
  b: UOp
  red_up: list[UOp]
  own_b: list[UOp]
  outer_up: list[UOp]
  red_weak: list[UOp]

def plan_pie(r:UOp, a:UOp, b:UOp) -> PIEPlan|None:
  """Single source of truth: return a PIEPlan iff the dot product r of a and b can be lowered to 128-bit PIE SIMD."""
  red_up = _const_rngs(AxisType.UPCAST, r.src[1:])
  red_weak = [u for u in r.src[1:] if u not in red_up and not (_is_const_rng(u) and _rlen(u) == 1)]
  own_a, own_b = [_const_rngs(AxisType.UPCAST, x.ranges, red_up, y.ranges) for x, y in ((a, b), (b, a))]
  if own_a and not own_b: a, b, own_b = b, a, own_a  # the rows are in b
  k_len, short_rows = prod(_rlen(u) for u in red_up), a.dtype == dtypes.int8 and bool(own_b) and not red_weak
  if not red_up or (k_len % (SIMD_BYTES // a.dtype.itemsize) != 0 and not (short_rows and k_len >= 8)): return None
  return PIEPlan(a, b, red_up, own_b, _const_rngs(AxisType.UPCAST, a.ranges | b.ranges, red_up, own_b), red_weak)

pm_plan = PatternMatcher([(_INT_DOT, plan_pie)])

# *** operands in memory: buf[idx] reads 0 where idx is invalid, gate.where(buf[idx], pad) reads the pad value where the gate is false ***

class Access(NamedTuple):
  buf: UOp
  idx: UOp
  gate: UOp
  pad: int = 0

_TRUE, _PAD = UOp.const(True), UPat.cvar().or_casted("pad")

def _implies(a:UOp, b:UOp) -> bool: return graph_rewrite(uop_given_valid(graph_rewrite(a, sym), b), sym) is _TRUE

# sym moved what it can: these bring the gates that are left to one of the two forms
pm_access = PatternMatcher([
  # the pad value is on the false side
  (UPat.var("a").where(_PAD, UPat((Ops.INDEX, Ops.WHERE), _I_OP, name="x")), lambda a,x,pad: a.logical_not().where(x, pad)),
  # where the outer gate decides the inner one, the inner one is not needed
  (UPat.var("a").where(UPat.var("b").where(UPat.var("x", _I_OP), UPat.var("y")), _PAD), lambda a,b,x,y,pad:
   a.where(x, pad) if _implies(a, b) else a.where(y, pad) if _implies(a, b.logical_not()) else None),
  (UPat.var("a").where(UPat.var("buf").index(UPat.var("b").where(UPat.var("idx"), UPat(Ops.CONST, arg=Invalid)), dtype=_I_OP), _PAD),
   lambda a,b,buf,idx,pad: a.where(buf.index(idx), pad) if _implies(a, b) else None),
  # two gates with the same pad value are one gate
  (UPat.var("a").where(UPat.var("b").where(UPat.var("x", _I_OP), _PAD), _PAD), lambda a,b,x,pad: (a & b).where(x, pad)),
  # a pad value of 0 is an invalid index
  (UPat.var("a").where(UPat.var("buf").index(UPat.var("idx"), dtype=_I_OP), UPat.const(0).or_casted()),
   lambda a,buf,idx: buf.index(idx.get_idx().valid(a & idx.get_valid()))),
])

# the pad value fills a block byte by byte: int8 only
pm_parse_access = PatternMatcher([
  (UPat.var("buf").index(UPat.var("idx")), lambda buf,idx: Access(buf, idx.get_idx(), idx.get_valid())),
  (UPat.var("gate").where(UPat.var("buf").index(UPat.var("idx"), dtype=dtypes.int8), _PAD),
   lambda gate,buf,idx,pad: Access(buf, idx, gate, unwrap(_const(pad))) if idx.get_idx() is idx else None),
])

def _parse_access(u:UOp) -> Access|None:
  acc = pm_parse_access.rewrite(graph_rewrite(u, pm_access, name="pie access"))
  return acc if acc is not None and acc.buf.addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL) else None

def _stride(idx:UOp, r:UOp) -> int|None:
  """sym has distributed idx into a sum of terms: the factor of r, None if idx is not linear in r"""
  terms = [t.pop_const(Ops.MUL) for t in idx.split_uop(Ops.ADD) if r in t.ranges]
  return sum(int(c) for _, c in terms) if all(x is r for x, _ in terms) else None

def _dense_tail(idx:UOp, rngs:Sequence[UOp], blocked:Iterable[UOp]=()) -> tuple[int, int]:
  """rngs[n:] walk size consecutive elements of idx: return (n, size)"""
  n, size = len(rngs), 1
  while n and rngs[n-1] not in blocked and _stride(idx, rngs[n-1]) == size: n, size = n - 1, size * _rlen(rngs[n-1])
  return n, size

# *** operands as 16-byte aligned vectors ***

class Vec(NamedTuple):
  """16-byte aligned slice in memory; key includes pad so different pad constants never merge into one qld run."""
  key: tuple
  off: int
  ptr: UOp
  gate: UOp
  pad: int

class PIECtx(NamedTuple):
  written: set[UOp]        # buffers the kernel stores to
  cache: dict[tuple, UOp]  # buffers that are filled once per kernel

def _vecs(buf:UOp, base:UOp, offs:Iterable[int], gate:UOp=_TRUE, pad:int=0) -> list[Vec]:
  terms = list(base.split_uop(Ops.ADD))
  key, coff = (buf, frozenset(t for t in terms if _const(t) is None), gate, pad), sum(_const(t) or 0 for t in terms)
  return [Vec(key, (coff + o) * buf.dtype.itemsize, buf.index(graph_rewrite(base + o, sym)), gate, pad) for o in offs]

def _flat_index(rngs:Sequence[UOp]) -> UOp:
  acc = UOp.const(0, dtypes.weakint)
  for r in rngs: acc = acc * _rlen(r) + r
  return acc

def _once(ctx:PIECtx, key:tuple, n:int, code:tuple, *args:UOp) -> UOp:
  if key not in ctx.cache:
    buf = UOp.alloc((n,), dtypes.int8, addrspace=AddrSpace.REG)
    ctx.cache[key] = buf.after(_ncall(code, buf, *args))
  return ctx.cache[key]

def _slices(acc:Access, k_rngs:list[UOp], n_rngs:list[UOp], allow_gate:bool) -> list[Vec]|None:
  """zero copy: the vectors are consecutive in memory and aligned"""
  vlen = SIMD_BYTES // acc.buf.dtype.itemsize
  n, size = _dense_tail(acc.idx, k_rngs, acc.gate.ranges)
  if size % vlen != 0: return None
  outer, zeros = n_rngs + k_rngs[:n], {r: r.const_like(0) for r in k_rngs[n:]}
  tiles = [zeros | {r: r.const_like(v) for r, v in zip(outer, vals)} for vals in itertools.product(*(range(_rlen(r)) for r in outer))]
  at = [tuple(graph_rewrite(u.substitute(t), sym) for u in (acc.idx, acc.gate)) for t in tiles]
  if any(base.divides(vlen) is None or not (allow_gate or gate is _TRUE) for base, gate in at): return None
  return [v for base, gate in at for v in _vecs(acc.buf, base, range(0, size, vlen), gate, acc.pad)]

def _packed_rows(ctx:PIECtx, acc:Access, k_rngs:list[UOp], n_rngs:list[UOp]) -> list[Vec]|None:
  """a small constant matrix with short rows (e.g. 3x3x3) is padded to whole vectors (32 bytes) once per kernel"""
  n_rows, k_len, total = prod(_rlen(r) for r in n_rngs), prod(_rlen(r) for r in k_rngs), acc.buf.max_numel()
  nk = round_up(k_len, SIMD_BYTES)
  if n_rows == 1 or acc.buf.dtype != dtypes.int8 or acc.gate is not _TRUE or acc.buf.op is not Ops.PARAM or acc.buf in ctx.written: return None
  if _dense_tail(acc.idx, n_rngs + k_rngs)[0] != 0 or total % k_len != 0 or (total // k_len) * nk > PACK_MAX_BYTES: return None
  row = graph_rewrite(acc.idx.substitute({r: r.const_like(0) for r in k_rngs + n_rngs}), sym).divides(k_len)
  if row is None: return None
  packed = _once(ctx, ("pack", acc.buf, k_len), (total // k_len) * nk, ("pack", total // k_len, k_len, nk), acc.buf)
  return _vecs(packed, graph_rewrite(row * nk, sym), range(0, n_rows * nk, SIMD_BYTES))

def _stack_pack(expr:UOp, k_rngs:list[UOp], n_rngs:list[UOp]) -> list[Vec]:
  """any other value (unaligned slices, strided matmul columns, 3x3x3 input windows, fused expressions) is stored to the stack first"""
  vlen, n_rows, k_len = SIMD_BYTES // expr.dtype.itemsize, prod(_rlen(r) for r in n_rngs), prod(_rlen(r) for r in k_rngs)
  nk = round_up(k_len, vlen)
  tmp = UOp.alloc((n_rows * nk,), expr.dtype, addrspace=AddrSpace.REG)
  if k_len != nk: tmp = tmp.after(_ncall(("zero", n_rows * nk // vlen), tmp))
  tmp = tmp.after(tmp.index(_flat_index(n_rngs) * nk + _flat_index(k_rngs)).store(expr))
  return _vecs(tmp, UOp.const(0, dtypes.weakint), range(0, n_rows * nk, vlen))

def _materialize(ctx:PIECtx, expr:UOp, k_rngs:list[UOp], n_rngs:list[UOp], allow_gate:bool) -> list[Vec]:
  acc = _parse_access(expr)
  return (acc and (_slices(acc, k_rngs, n_rngs, allow_gate) or _packed_rows(ctx, acc, k_rngs, n_rngs))) or _stack_pack(expr, k_rngs, n_rngs)

def _runs(vs:list[int], key:Callable[[int], Vec]) -> list[list[int]]:
  cuts = [i for i in range(len(vs)) if i == 0 or key(vs[i])[:2] != (key(vs[i-1]).key, key(vs[i-1]).off + SIMD_BYTES)]
  return [vs[i:j] for i, j in zip(cuts, [*cuts[1:], len(vs)])]

def _lower_pie_reduce(ctx:PIECtx, r:UOp, a:UOp, b:UOp) -> UOp|None:
  if (p:=plan_pie(r, a, b)) is None: return None
  a, b, k_rngs, own_b, outer_up, red_weak = p
  acc_a, acc_b = _parse_access(a), _parse_access(b)
  # only a can have gates
  if not own_b and acc_b is not None and acc_b.gate is not _TRUE and (acc_a is None or acc_a.gate is _TRUE): a, b, acc_b = b, a, acc_a
  # the K axes are in the order b has them in memory
  if acc_b is not None:
    strides = {u: math.inf if (s:=_stride(acc_b.idx, u)) is None else abs(s) for u in k_rngs}
    k_rngs = sorted(k_rngs, key=lambda u: (-strides[u], u.arg))

  dt_s, vlen = "s8" if a.dtype == dtypes.int8 else "s16", SIMD_BYTES // a.dtype.itemsize
  n_rows, m_tiles = prod(_rlen(u) for u in own_b), prod(_rlen(u) for u in outer_up)
  n_slots = round_up(2 * m_tiles * n_rows, 4)
  slots = UOp.alloc((n_slots,), dtypes.int32, addrspace=AddrSpace.REG)
  cur_slots = slots.after(*[u for u in a.ranges | b.ranges if u not in red_weak and u.axis_type is not AxisType.UPCAST])
  if red_weak: cur_slots = slots.after(_ncall(("zero", n_slots // 4), cur_slots), *red_weak)

  b_shared = None if any(u in b.ranges for u in outer_up) else _materialize(ctx, b, k_rngs, own_b, False)
  last_call: UOp|None = None
  for m_idx, m_vals in enumerate(itertools.product(*(range(_rlen(u)) for u in outer_up))):
    ms = {u: u.const_like(v) for u, v in zip(outer_up, m_vals)}
    va = _materialize(ctx, graph_rewrite(a.substitute(ms), sym) if ms else a, k_rngs, [], True)
    vb = b_shared or _materialize(ctx, graph_rewrite(b.substitute(ms), sym), k_rngs, own_b, False)
    per = len(vb) // n_rows
    order = sorted(range(per), key=lambda v: ([x.key for x in vb[:per]].index(vb[v].key), vb[v].off))
    stride = vb[per].off - vb[0].off if n_rows > 1 else 0
    regular = all(vb[row*per+v].key == vb[v].key and vb[row*per+v].off == vb[v].off + row*stride for row in range(n_rows) for v in range(per))
    for row, cnt_m in [(0, n_rows)] if regular else [(row, 1) for row in range(n_rows)]:
      runs = [(run, (len(run) + Q_HOLD_MAX - 1) // Q_HOLD_MAX) for run in _runs(order, lambda v: vb[row*per+v])]
      for ci, chunk in enumerate([run[len(run)*i//cnt:len(run)*(i+1)//cnt] for run, cnt in runs for i in range(cnt)]):
        qld_specs: list[tuple[int, int, bool]] = []
        a_args: list[UOp] = []
        at = 0
        for q in _runs(chunk, va.__getitem__):
          v0 = va[q[0]]
          qld_specs.append((at, len(q), gated:=v0.gate is not _TRUE))
          if gated:
            pad_buf = _once(ctx, ("pad", v0.pad), Q_HOLD_MAX * SIMD_BYTES, ("fill", v0.pad, Q_HOLD_MAX * SIMD_BYTES))
            # an INDEX is a pointer in a call's args
            a_args.extend((v0.gate.load() if v0.gate.op is Ops.INDEX else v0.gate, v0.ptr, pad_buf))
          else: a_args.append(v0.ptr)
          at += len(q)
        op, skip = ("qdot" if red_weak or ci > 0 else "qdotz"), ((stride - SIMD_BYTES * (at - 1)) if cnt_m > 1 else 0)
        s_base = cur_slots if last_call is None else cur_slots.after(last_call)
        last_call = _ncall(("pie_chunk", op, dt_s, at, cnt_m, skip, tuple(qld_specs)),
                           s_base.index(UOp.const(2 * (m_idx * n_rows + row), dtypes.weakint)), vb[row*per+chunk[0]].ptr, *a_args,
                           ops=2 * at * vlen * cnt_m, read_only=True)
  return slots.after(unwrap(last_call).end(*red_weak)).index(2 * (_flat_index(outer_up) * n_rows + _flat_index(own_b)))

pm_pie = PatternMatcher([(_INT_DOT, _lower_pie_reduce)])

def _lower_pie(sink:UOp) -> UOp:
  return graph_rewrite(sink, pm_pie, ctx=PIECtx({u.src[0].buf_uop for u in sink.toposort() if u.op is Ops.STORE}, {}), name="lower pie")

# ***** Structured C rendering for ESP32-S3 NativeInfo calls *****

def _fmt_pie_chunk(c:tuple, a:list[str]) -> str:
  _, op, dt_s, at, cnt_m, skip, qld_specs = c
  arg = iter(a[2:])
  qlds = [f"__esp32s3_qld_{q_at}_{q_len}(" + (f"{next(arg)} ? (const void*)({next(arg)}) : (const void*)({next(arg)})" if gated else next(arg)) + ");"
          for q_at, q_len, gated in qld_specs]
  return "\n".join([*qlds, f"__esp32s3_{op}_{dt_s}_{at}_{cnt_m}({a[0]}, {a[1]}, {skip});"])

_NATIVE_FMT: dict[str, Callable[[tuple, list[str]], str]] = {
  "rintf": lambda c, a: f"__esp32s3_rintf({a[0]})",
  "rint_clamp": lambda c, a: f"{f'__esp32s3_rint_{c[1]}_{c[2]}_{c[3]}'.replace('-', 'm')}({a[0]}, {c[4]})",
  "zero": lambda c, a: f"__esp32s3_zero({a[0]}, {c[1]});",
  "fill": lambda c, a: f"__esp32s3_fill({a[0]}, {c[1]}, {c[2]});",
  "pack": lambda c, a: f"__esp32s3_pack({a[0]}, {a[1]}, {c[1]}, {c[2]}, {c[3]});",
  "pie_chunk": _fmt_pie_chunk,
}

def _render_native(ctx, f:UOp, x:UOp) -> str|None:
  return fn(code, [ctx[u] for u in x.src[1:]]) if isinstance(code:=f.arg.code, tuple) and (fn:=_NATIVE_FMT.get(code[0])) else None

# ***** Scheduler policy (owned by ESP32S3Renderer, zero leakage into core heuristic.py) *****

def _apply_multicore(k):
  if k.ren.has_local or k.ren.global_max is None or (nc:=k.ren.global_max[0]) <= 1 or any(u.op is Ops.STAGE for u in k.ast.backward_slice): return k
  if prod(s for s in k.full_shape if isinstance(s, int)) < MULTICORE_MIN_WORK: return k
  if not k.ast.src or not all(s.op is Ops.END for s in k.ast.src): return k
  ends = [s.src[1:] for s in k.ast.src]
  shared = [i for i in k.axes_of(AxisType.WEAK, reduce=False) if _is_const_rng(k.rngs[i]) and all(k.rngs[i] in e for e in ends)]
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

def _tile_dcache(k) -> None:
  """32KB D-Cache tiling: tile & hoist innermost exclusive weight loop when all outputs share the outer loops"""
  outer = _const_rngs(AxisType.WEAK, k.rngs, k.reduce_ranges)
  ends = [s.src[1:] for s in k.ast.src if s.op is Ops.END]
  if not (len(outer) >= 2 and bool(ends) and len(ends) == len(k.ast.src) and all(r in e for r in outer for e in ends)
          and not any(u.op is Ops.STAGE for u in k.ast.backward_slice) and not any(r.src[0].ranges for r in k.rngs)): return
  inner, n, pos = outer[-1], _rlen(outer[-1]), [k.rngs.index(r) for r in outer]
  own = sum(x.src[0].max_numel() * x.src[0].dtype.itemsize for x in k.bufs
            if inner in x.src[1].ranges and not any(r in x.src[1].ranges for r in outer[:-1]))
  if (tile:=max(d for d in range(1, n + 1) if n % d == 0 and (d == 1 or own * d <= DCACHE_BYTES * n))) == n: return
  if tile > 1: k.apply_opt(Opt(OptOps.SPLIT, pos[-1], (tile, AxisType.LOOP)))
  for aa, bb in reversed(list(zip(pos, pos[1:]))): k.apply_opt(Opt(OptOps.SWAP, aa, bb))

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
  _tile_dcache(tk)
  return tk if pm_plan.rewrite(tk.reduceops[r_idx]) is not None else None

def _opt_short_rows(ctx, r:UOp, a:UOp, b:UOp):
  """a short int8 reduction that is no multiple of 16B (e.g. 3x3x3 = 27) with contiguous weight rows"""
  k, r_idx = ctx
  reds, outer_i = _const_rngs(AxisType.WEAK, r.src[1:])[::-1], [i for i in k.axes_of(AxisType.WEAK, reduce=False) if _is_const_rng(k.rngs[i])]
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
_RINTF = UPat(Ops.CALL, src=(UPat(Ops.NATIVE, arg=_ncall(("rintf",), _VX, dtype=dtypes.float32).body.arg), UPat.var("x")))
_LO = (UPat.any(_RINTF, _RINTF + UPat.cvar("c")).named("v") < UPat.cvar("lo")).where(UPat.cvar("lo"), UPat.var("v"))

def _rint_clamp(x:UOp, lo:UOp, hi:UOp, v:UOp, out:UOp, c:UOp|None=None) -> UOp|None:
  if not all(float(u.arg).is_integer() for u in (lo, hi, c) if u is not None): return None
  lo_i, hi_i, c_i = int(lo.arg), int(hi.arg), 0 if c is None else int(c.arg)
  if not out.dtype.min <= lo_i <= hi_i <= out.dtype.max or abs(c_i) >= 1<<21: return None
  return _ncall(("rint_clamp", "s8" if out.dtype == dtypes.int8 else "s16", lo_i, hi_i, c_i), x, dtype=out.dtype)

class ESP32S3Renderer(ClangRenderer):
  has_shared, packed_args, supports_float4, view_align = False, False, False, SIMD_BYTES
  code_for_workitem = {"g": lambda x: f"__gidx{x}"}
  code_for_op = {k: v for k, v in ClangRenderer.code_for_op.items() if k not in (Ops.SQRT, Ops.TRUNC)}
  string_rewrite = PatternMatcher([
    (UPat(Ops.CALL, src=(UPat(Ops.NATIVE, name="f"),), allow_any_len=True, name="x"), _render_native),
  ]) + TCCRenderer.string_rewrite
  pre_expand_matcher = PatternMatcher([
    (UPat(Ops.REDUCE, arg=(Ops.ADD, 0), src=(UPat(Ops.REDUCE, arg=(Ops.ADD, 0), name="inner"),), allow_any_len=True, name="outer"),
     lambda inner, outer: inner.replace(src=inner.src + outer.src[1:]) if inner.dtype == outer.dtype else None),
    (UPat(Ops.SINK, name="sink"), _lower_pie),
  ])
  extra_matcher = pm_narrow_uint + PatternMatcher([
    (_RINT_GATE, lambda w: next((_ncall(("rintf",), m["x"], dtype=dtypes.float32) for m in _RINT.match(w, {})), None)),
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

  def render_vector_prefix(self, dt:DType, count:int) -> str:
    return (f"typedef {self.render_dtype(dt)} {self._render_dtype(dt, count, AddrSpace.REG)} "
            f"__attribute__((aligned({dt.itemsize}), vector_size({dt.itemsize*count})));")

  def render_buffer(self, x:UOp): return super().render_buffer(x)[:-1] + " __attribute__((aligned(16)));"

  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None) -> str:
    has_gidx = any(u.op is Ops.SPECIAL for u in uops)
    tags = [u.body.arg.code for u in uops if u.op is Ops.CALL and u.body.op is Ops.NATIVE and isinstance(u.body.arg.code, tuple)]
    helpers = sorted({t[0] for t in tags if t[0] in _HELPERS})
    rints = sorted({(t[1], t[2], t[3]) for t in tags if t[0] == "rint_clamp"})
    qlds = sorted({(q_at, q_len) for t in tags if t[0] == "pie_chunk" for q_at, q_len, _ in t[6]})
    qdots = sorted({(t[1], t[2], t[3], t[4]) for t in tags if t[0] == "pie_chunk"})
    hdr = [
      *(prefix or []),
      *(_cdef(k.upper(), *_HELPERS[k]) for k in helpers),
      *(_rint_clamp_def(dt_s, lo, hi) for dt_s, lo, hi in rints),
      *(_pie_qld(i, n) for i, n in qlds),
      *(_pie_qdot(op, dt, n, m, mock=self.target.interface == "MOCK") for op, dt, n, m in qdots),
    ]
    defines = "\n".join(self._render_defines(uops))
    buftypes = [(name, ("volatile " if u.arg.volatile else "") + (self.var_prefix if u.addrspace == AddrSpace.ALU else "") +
                self._render_dtype(u.dtype, addrspace=u.addrspace, mutable=mutable, override_ptr=u.addrspace != AddrSpace.ALU, shape=u._shape) +
                (self.var_suffix if u.addrspace == AddrSpace.ALU else self.buffer_suffix)) for name, (u, mutable) in bufs]
    args = ", ".join([f"{t} {name}" for name, t in buftypes] + (["int __gidx0"] if has_gidx else []))
    body = ("\n".join(hdr) + "\n" if hdr else "") + f"{self.kernel_typedef} {function_name}({args}) {{\n" + "\n".join(kernel) + "\n}"
    return defines + "\n" + body + ("" if self.target.get("aot", 0) else "\n" + self._render_entry(function_name, bufs, has_gidx))

  def _render_entry(self, function_name:str, bufs:list[tuple[str, tuple[UOp, bool]]], has_gidx:bool=False) -> str:
    a = ", ".join([*(f"*(const {self.render_dtype(u.dtype)}*)(const void*)&a[{i}]" if u.addrspace is AddrSpace.ALU
                     else f"(void*)(unsigned int)a[{i}]" for i, (_, (u, _)) in enumerate(bufs)),
                   *(["gidx0"] if has_gidx else [])])
    return (f'#ifdef TINYGRAD_ESP32S3_ENTRY\n__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int gidx0) {{ '
            f'(void)gidx0; {function_name}({a}); }}\n#endif')

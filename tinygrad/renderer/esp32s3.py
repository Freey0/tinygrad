import itertools, math
from typing import Callable, NamedTuple, Sequence
from tinygrad.codegen.decomp.op import pm_trunc_decomp
from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
from tinygrad.dtype import AddrSpace, DType, dtypes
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
  if (lo, hi) == (-128, 127): clamp = '__asm__("clamps %0, %0, 7" : "+r"(r));'
  elif (lo, hi) == (-32768, 32767): clamp = '__asm__("clamps %0, %0, 15" : "+r"(r));'
  else: clamp = f"if (r < {lo}) r = {lo}; if (r > {hi}) r = {hi};"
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
def _factor(n, most:int) -> int: return max(d for d in range(1, min(most, n)+1) if n % d == 0) if isinstance(n, int) and n > 0 else 1
def _consecutive(b:UOp, rngs:Sequence[UOp]) -> bool: return any(t in rngs for t in b.src[1].get_idx().split_uop(Ops.ADD))
def _ncall(code:tuple, *args:UOp, dtype:DType=dtypes.void, ops:int=0, read_only:bool=True) -> UOp:
  return UOp.native(code, dtype=dtype, fmt=True, ops=ops, read_only=read_only).call(*args)

def _unwrap_dot(r:UOp) -> tuple[UOp, UOp, DType]|None:
  """Match REDUCE(ADD, int8/int16 * int8/int16 -> int32) whether cast is inside or outside MUL."""
  if r.arg != (Ops.ADD, 0) or r.dtype != dtypes.int32: return None
  u = r.src[0].src[0] if r.src[0].op is Ops.CAST else r.src[0]
  if u.op is not Ops.MUL: return None
  a, b = (s.src[0] if s.op is Ops.CAST and u.dtype == dtypes.int32 else s for s in u.src)
  return (a, b, a.dtype) if a.dtype == b.dtype and a.dtype in (dtypes.int8, dtypes.int16) else None

# ***** Pre-expand symbolic PIE lowering (no 2D TensorCore / WMMA) *****

class PIEPlan(NamedTuple):
  """Pure read-only PIE lowering plan shared by the scheduler (_optimize_esp32s3) and pre-expand lowering (_PIELower)."""
  a_expr: UOp
  b_expr: UOp
  dt: DType
  vlen: int
  k_rngs: list[UOp]
  own_b: list[UOp]
  outer_up: list[UOp]
  red_weak: list[UOp]

def plan_pie(r:UOp) -> PIEPlan|None:
  """Single source of truth: return a PIEPlan iff REDUCE r can be lowered to 128-bit PIE SIMD."""
  if (dot:=_unwrap_dot(r)) is None: return None
  a_expr, b_expr, dt = dot
  vlen = SIMD_BYTES // dt.itemsize
  red_up = sorted([u for u in r.src[1:] if _is_const_rng(u) and u.axis_type is AxisType.UPCAST], key=lambda u: u.arg)
  red_weak = [u for u in r.src[1:] if u not in red_up and not (_is_const_rng(u) and _rlen(u) == 1)]
  if not red_up: return None
  k_total = prod(_rlen(u) for u in red_up)

  only_a = sorted([u for u in a_expr.ranges if _is_const_rng(u) and u.axis_type is AxisType.UPCAST and u not in red_up and u not in b_expr.ranges],
                  key=lambda u: u.arg)
  only_b = sorted([u for u in b_expr.ranges if _is_const_rng(u) and u.axis_type is AxisType.UPCAST and u not in red_up and u not in a_expr.ranges],
                  key=lambda u: u.arg)
  if only_b: own_b = only_b
  elif only_a: a_expr, b_expr, own_b = b_expr, a_expr, only_a
  else: own_b = []

  if k_total % vlen != 0 and not (dt == dtypes.int8 and k_total >= 8 and not red_weak and bool(own_b)): return None
  outer_up = sorted([u for u in (set(a_expr.ranges) | set(b_expr.ranges))
                     if _is_const_rng(u) and u.axis_type is AxisType.UPCAST and u not in red_up and u not in own_b], key=lambda u: u.arg)
  if not own_b:
    pa, pb = _parse_access(a_expr), _parse_access(b_expr)
    if pb is not None and pb[2] is not UOp.const(True) and (pa is None or pa[2] is UOp.const(True)): a_expr, b_expr = b_expr, a_expr
  # Order k_rngs by b's descending memory stride so b's vectors are contiguous
  if (pb:=_parse_access(b_expr)) is not None:
    strides = {u: s if (s:=_linear_stride(pb[1], u)) is not None else 10**9 for u in red_up}
    k_rngs = sorted(red_up, key=lambda u: (-abs(strides[u]), u.arg))
  else:
    k_rngs = red_up
  return PIEPlan(a_expr, b_expr, dt, vlen, k_rngs, own_b, outer_up, red_weak)

class Vec(NamedTuple):
  """16-byte aligned slice in memory; key includes pad so different pad constants never merge into one qld run."""
  key: tuple
  off: int
  ptr: UOp
  gate: UOp|None = None
  pad: int = 0

def _parse_access(u:UOp) -> tuple[UOp, UOp, UOp, int]|None:
  """Extract (buf, raw_idx, gate, pad) from a memory INDEX optionally wrapped in constant-pad WHEREs."""
  cond, pad = UOp.const(True), 0
  while u.op is Ops.WHERE:
    c, t, f = u.src
    if cond is not UOp.const(True):
      if graph_rewrite(uop_given_valid(cond, c), sym) is UOp.const(True):
        u = t
        continue
      if graph_rewrite(uop_given_valid(cond, c.logical_not()), sym) is UOp.const(True):
        u = f
        continue
    if (p:=_const(f)) is not None:
      if cond is not UOp.const(True) and p != pad: return None
      cond, pad, u = graph_rewrite(cond & c, sym), p, t
    elif (p:=_const(t)) is not None:
      if cond is not UOp.const(True) and p != pad: return None
      cond, pad, u = graph_rewrite(cond & c.logical_not(), sym), p, f
    else: return None
  if u.op is not Ops.INDEX or len(u.src) != 2: return None
  buf, idx_u = u.src
  if buf.addrspace not in (AddrSpace.GLOBAL, AddrSpace.LOCAL) or (pad != 0 and u.dtype != dtypes.int8): return None
  raw_idx, valid = graph_rewrite(idx_u.get_idx(), sym), graph_rewrite(idx_u.get_valid(), sym)
  if pad == 0: gate = graph_rewrite(cond & valid, sym)
  else:
    if graph_rewrite(uop_given_valid(cond, valid), sym) is not UOp.const(True): return None
    gate = cond
  return buf, raw_idx, gate, pad

def _linear_stride(idx:UOp, r:UOp) -> int|None:
  if r not in idx.ranges: return 0
  if idx is r: return 1
  if idx.op is Ops.ADD:
    s = 0
    for t in idx.split_uop(Ops.ADD):
      if (st:=_linear_stride(t, r)) is None: return None
      s += st
    return s
  if idx.op is Ops.MUL:
    if (c:=_const(idx.src[1])) is not None: return None if (st:=_linear_stride(idx.src[0], r)) is None else st * c
    if (c:=_const(idx.src[0])) is not None: return None if (st:=_linear_stride(idx.src[1], r)) is None else st * c
  return None

def _runs(vs:list[int], key:Callable[[int], Vec]) -> list[list[int]]:
  cuts = [i for i in range(len(vs)) if i == 0 or key(vs[i])[:2] != (key(vs[i-1]).key, key(vs[i-1]).off + SIMD_BYTES)]
  return [vs[i:j] for i,j in zip(cuts, [*cuts[1:], len(vs)])]

def _flat_index(rngs:Sequence[UOp]) -> UOp:
  if not rngs: return UOp.const(0, dtypes.weakint)
  acc = rngs[-1]
  stride = rngs[-1].vmax + 1
  for r in reversed(rngs[:-1]):
    acc = r * stride + acc
    stride *= r.vmax + 1
  return acc

class _PIELower:
  def __init__(self, sink:UOp):
    uops = list(sink.toposort())
    self.written = {u.src[0].buf_uop for u in uops if u.op is Ops.STORE}
    self.cache: dict[tuple, UOp] = {}
    self.subs: dict[UOp, UOp] = {}
    for u in uops:
      if u.op is Ops.REDUCE: self.lower(u)

  def once(self, key:tuple, n:int, code:tuple, *args:UOp) -> UOp:
    if key not in self.cache:
      buf = UOp.alloc((n,), dtypes.int8, addrspace=AddrSpace.REG)
      self.cache[key] = buf.after(_ncall(code, buf, *args))
    return self.cache[key]

  def materialize(self, expr:UOp, k_rngs:list[UOp], n_rngs:list[UOp], dt:DType, allow_gate:bool) -> list[Vec]:
    """Turn an operand over (n_rngs, k_rngs) into 16-byte aligned Vecs: direct slice, once-packed weights, or stack pack."""
    vlen = SIMD_BYTES // dt.itemsize
    n_rows, k_len = prod(_rlen(r) for r in n_rngs), prod(_rlen(r) for r in k_rngs)
    nk = round_up(k_len, vlen)
    if (acc:=_parse_access(expr)) is not None:
      buf, raw_idx, gate, pad = acc
      # Path A: direct 16-byte aligned contiguous vector slices (zero copy)
      if k_len % vlen == 0:
        contig: list[UOp] = []
        expected = 1
        for r in reversed(k_rngs):
          if r in gate.ranges or _linear_stride(raw_idx, r) != expected: break
          contig.append(r)
          expected *= _rlen(r)
        contig.reverse()
        if expected > 1 and expected % vlen == 0:
          outer_k = k_rngs[:len(k_rngs) - len(contig)]
          zero_c = {r: r.const_like(0) for r in contig}
          vecs: list[Vec] = []
          ok = True
          for n_vals in itertools.product(*(range(_rlen(r)) for r in n_rngs)):
            ns = dict(zip(n_rngs, (r.const_like(v) for r, v in zip(n_rngs, n_vals))))
            for ok_vals in itertools.product(*(range(_rlen(r)) for r in outer_k)):
              subs = zero_c | ns | dict(zip(outer_k, (r.const_like(v) for r, v in zip(outer_k, ok_vals))))
              base = graph_rewrite(raw_idx.substitute(subs), sym)
              g = graph_rewrite(gate.substitute(subs), sym)
              if (not allow_gate and g is not UOp.const(True)) or base.divides(vlen) is None:
                ok = False
                break
              v_gate = None if g is UOp.const(True) else g
              terms = list(base.split_uop(Ops.ADD))
              nc = frozenset(t for t in terms if _const(t) is None)
              coff = sum(_const(t) or 0 for t in terms)
              for v in range(expected // vlen):
                v_idx = graph_rewrite(base + v * vlen, sym)
                vecs.append(Vec((buf, nc, v_gate, pad), (coff + v * vlen) * dt.itemsize, buf.index(v_idx), v_gate, pad))
            if not ok: break
          if ok: return vecs

      # Path B: small read-only short-row weight matrix packed once per kernel (e.g. 3x3x3 -> 32B rows)
      if n_rows > 1 and dt == dtypes.int8 and gate is UOp.const(True) and buf.op is Ops.PARAM and buf not in self.written:
        exp, dense = 1, True
        for r in reversed(n_rngs + k_rngs):
          if _linear_stride(raw_idx, r) != exp:
            dense = False
            break
          exp *= _rlen(r)
        if dense:
          base0 = graph_rewrite(raw_idx.substitute({r: r.const_like(0) for r in k_rngs + n_rngs}), sym)
          total = buf.max_numel()
          if total % k_len == 0 and (total // k_len) * nk <= PACK_MAX_BYTES and (row_idx:=base0.divides(k_len)) is not None:
            pbuf = self.once(("pack", buf, k_len), (total // k_len) * nk, ("pack", total // k_len, k_len, nk), buf)
            pbase = graph_rewrite(row_idx * nk, sym)
            terms = list(pbase.split_uop(Ops.ADD))
            nc, coff = frozenset(t for t in terms if _const(t) is None), sum(_const(t) or 0 for t in terms)
            return [Vec((pbuf, nc, None, 0), coff + r * nk + v * SIMD_BYTES,
                        pbuf.index(graph_rewrite(pbase + r * nk + v * SIMD_BYTES, sym)))
                    for r in range(n_rows) for v in range(nk // vlen)]

    # Path C: general stack pack (unaligned slices, strided matmul columns, 3x3x3 input window, fused expressions)
    tmp = UOp.alloc((n_rows * nk,), dt, addrspace=AddrSpace.REG)
    if k_len != nk: tmp = tmp.after(_ncall(("zero", n_rows * nk // vlen), tmp))
    tmp = tmp.after(tmp.index(_flat_index(n_rngs) * nk + _flat_index(k_rngs)).store(expr))
    return [Vec((tmp,), i * SIMD_BYTES, tmp.index(UOp.const(i * vlen, dtypes.weakint))) for i in range(n_rows * nk // vlen)]

  def lower(self, r:UOp):
    if (p:=plan_pie(r)) is None: return
    a_expr, b_expr, dt, vlen, k_rngs, own_b, outer_up, red_weak = p

    n_rows, m_tiles = prod(_rlen(u) for u in own_b), prod(_rlen(u) for u in outer_up)
    n_slots = round_up(2 * m_tiles * n_rows, 4)
    slots = UOp.alloc((n_slots,), dtypes.int32, addrspace=AddrSpace.REG)
    outer_ranges = tuple(u for u in (set(a_expr.ranges) | set(b_expr.ranges)) if u not in red_weak and u.axis_type is not AxisType.UPCAST)

    if red_weak:
      init = _ncall(("zero", n_slots // 4), slots.after(*outer_ranges))
      cur_slots = slots.after(init, *red_weak)
    else:
      cur_slots = slots.after(*outer_ranges)

    dt_s = "s8" if dt == dtypes.int8 else "s16"
    b_shared = self.materialize(b_expr, k_rngs, own_b, dt, allow_gate=False) if not (set(outer_up) & set(b_expr.ranges)) else None
    last_call: UOp|None = None
    for m_idx, m_vals in enumerate(itertools.product(*(range(_rlen(u)) for u in outer_up))):
      ms = dict(zip(outer_up, (u.const_like(v) for u, v in zip(outer_up, m_vals))))
      am = graph_rewrite(a_expr.substitute(ms), sym) if ms else a_expr
      a = self.materialize(am, k_rngs, [], dt, allow_gate=True)
      b = b_shared if b_shared is not None else self.materialize(graph_rewrite(b_expr.substitute(ms), sym), k_rngs, own_b, dt, allow_gate=False)
      per = len(b) // n_rows
      order = sorted(range(per), key=lambda v: ([x.key for x in b[:per]].index(b[v].key), b[v].off))
      stride = b[per].off - b[0].off if n_rows > 1 else 0
      regular = all(b[row*per+v].key == b[v].key and b[row*per+v].off == b[v].off + row*stride for row in range(n_rows) for v in range(per))
      for row, cnt_m in [(0, n_rows)] if regular else [(row, 1) for row in range(n_rows)]:
        runs = [(run, (len(run) + Q_HOLD_MAX - 1) // Q_HOLD_MAX) for run in _runs(order, lambda v: b[row*per+v])]
        for ci, chunk in enumerate([run[len(run)*i//cnt:len(run)*(i+1)//cnt] for run, cnt in runs for i in range(cnt)]):
          qld_specs: list[tuple[int, int, bool]] = []
          a_args: list[UOp] = []
          at = 0
          for q in _runs(chunk, a.__getitem__):
            v0 = a[q[0]]
            if v0.gate is None:
              qld_specs.append((at, len(q), False))
              a_args.append(v0.ptr)
            else:
              pad_buf = self.once(("pad", v0.pad), Q_HOLD_MAX * SIMD_BYTES, ("fill", v0.pad, Q_HOLD_MAX * SIMD_BYTES))
              qld_specs.append((at, len(q), True))
              g = v0.gate.load() if v0.gate.addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL, AddrSpace.REG) else v0.gate
              a_args.extend((g, v0.ptr, pad_buf))
            at += len(q)
          op = "qdot" if (bool(red_weak) or ci > 0) else "qdotz"
          skip = (stride - SIMD_BYTES * (at - 1)) if cnt_m > 1 else 0
          s_base = cur_slots if last_call is None else cur_slots.after(last_call)
          last_call = _ncall(("pie_chunk", op, dt_s, at, cnt_m, skip, tuple(qld_specs)),
                             s_base.index(UOp.const(2 * (m_idx * n_rows + row), dtypes.weakint)), b[row*per+chunk[0]].ptr, *a_args,
                             ops=2 * at * vlen * cnt_m, read_only=True)
    assert last_call is not None
    done = last_call.end(*red_weak) if red_weak else last_call
    out_idx = 2 * (_flat_index(outer_up) * n_rows + _flat_index(own_b))
    self.subs[r] = slots.after(done).index(out_idx)

def _lower_pie(sink:UOp) -> UOp|None:
  return sink.substitute(subs) if (subs:=_PIELower(sink).subs) else None

# ***** Structured C rendering for ESP32-S3 NativeInfo calls *****

def _render_native(ctx, f:UOp, x:UOp) -> str|None:
  if not isinstance(code:=f.arg.code, tuple): return None
  tag, args = code[0], x.src[1:]
  if tag == "rintf": return f"__esp32s3_rintf({ctx[args[0]]})"
  if tag == "rint_clamp":
    _, dt_s, lo, hi, c = code
    return f"{f'__esp32s3_rint_{dt_s}_{lo}_{hi}'.replace('-', 'm')}({ctx[args[0]]}, {c})"
  if tag == "zero": return f"__esp32s3_zero({ctx[args[0]]}, {code[1]});"
  if tag == "fill": return f"__esp32s3_fill({ctx[args[0]]}, {code[1]}, {code[2]});"
  if tag == "pack": return f"__esp32s3_pack({ctx[args[0]]}, {ctx[args[1]]}, {code[1]}, {code[2]}, {code[3]});"
  if tag == "pie_chunk":
    _, op, dt_s, at, cnt_m, skip, qld_specs = code
    lines: list[str] = []
    pos = 2
    for q_at, q_len, gated in qld_specs:
      if gated:
        lines.append(f"__esp32s3_qld_{q_at}_{q_len}({ctx[args[pos]]} ? (const void*)({ctx[args[pos+1]]}) : (const void*)({ctx[args[pos+2]]}));")
        pos += 3
      else:
        lines.append(f"__esp32s3_qld_{q_at}_{q_len}({ctx[args[pos]]});")
        pos += 1
    lines.append(f"__esp32s3_{op}_{dt_s}_{at}_{cnt_m}({ctx[args[0]]}, {ctx[args[1]]}, {skip});")
    return "\n".join(lines)
  return None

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
    had_pie = [r_i for r_i, r in enumerate(k.reduceops) if plan_pie(r) is not None]
    tk = k.copy()
    try:
      tk.apply_opt(Opt(OptOps.PADTO, axis, nc))
      tk.apply_opt(Opt(OptOps.SPLIT, axis, (nc, AxisType.GLOBAL, True)))
      if all(plan_pie(tk.reduceops[r_i]) is not None for r_i in had_pie): return tk
    except KernelOptError: pass
  return k

def _optimize_esp32s3(k):
  for r_idx, rop in enumerate(k.reduceops):
    if (dot:=_unwrap_dot(rop)) is None: continue
    a, b, dt = dot
    vlen = SIMD_BYTES // dt.itemsize
    reds = sorted([r for r in rop.src[1:] if _is_const_rng(r) and r.axis_type is AxisType.WEAK], key=lambda r: r.arg, reverse=True)
    if not reds: continue
    # Path 1: a reduce axis divisible by 16B SIMD width (int8: 16, int16: 8)
    k_cand = next((r for r in reds if _rlen(r) % vlen == 0 and all(_consecutive(x, [r]) for x in k.bufs if r in x.src[1].ranges)), None)
    if k_cand is None: k_cand = next((r for r in reds if _rlen(r) % vlen == 0), None)
    if k_cand is not None:
      tk = k.copy()
      kr_rem, kr_vec = tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(k_cand), (vlen, AxisType.UPCAST)))
      ops = [x for x in tk.bufs if kr_vec in x.src[1].ranges]
      vec_ok = len(ops) >= 2 and all(_consecutive(x, [kr_vec]) for x in ops)
      most, unrolled = VEC_TILE if vec_ok else 4, 1
      rop_now = tk.reduceops[r_idx]
      win = [r for r in tk.rngs if r in rop_now.src[1:] and _is_const_rng(r) and r.axis_type is AxisType.WEAK and r is not kr_rem
             and sum(r in x.src[1].ranges for x in tk.bufs) >= 2][::-1]
      for rng in [kr_rem, *win]:
        if not _is_const_rng(rng) or rng.vmax == 0: continue
        if (d:=_factor(_rlen(rng), most // unrolled)) > 1: tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(rng), (d, AxisType.UPCAST)))
        unrolled *= d
        if d <= rng.vmax: break
      # Upcast output rows when both int8 operands are contiguous along K
      if vec_ok and dt == dtypes.int8:
        a2, b2, _ = _unwrap_dot(tk.reduceops[r_idx]) or (a, b, dt)
        in1_own = sorted([u for u in b2.ranges if u not in a2.ranges and u not in tk.reduce_ranges and _is_const_rng(u)
                          and u.axis_type is AxisType.WEAK], key=lambda u: u.arg, reverse=True)
        in0_own = sorted([u for u in a2.ranges if u not in b2.ranges and u not in tk.reduce_ranges and _is_const_rng(u)
                          and u.axis_type is AxisType.WEAK], key=lambda u: u.arg, reverse=True)
        if (out_own:=in1_own or in0_own) and (d:=_factor(_rlen(out_own[0]), OUT_TILE)) > 1:
          tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(out_own[0]), (d, AxisType.UPCAST)))
      # 32KB D-Cache tiling: tile & hoist innermost exclusive weight loop when all outputs share the outer loops
      outer = [r for r in tk.rngs if _is_const_rng(r) and r.axis_type is AxisType.WEAK and r not in tk.reduce_ranges]
      ends = [s.src[1:] for s in tk.ast.src if s.op is Ops.END]
      can_swap = (len(outer) >= 2 and bool(ends) and len(ends) == len(tk.ast.src) and all(r in e for r in outer for e in ends)
                  and not any(u.op is Ops.STAGE for u in tk.ast.backward_slice) and not any(r.src[0].ranges for r in tk.rngs))
      if can_swap:
        inner, n, pos = outer[-1], _rlen(outer[-1]), [tk.rngs.index(r) for r in outer]
        own = sum(x.src[0].max_numel() * x.src[0].dtype.itemsize for x in tk.bufs
                  if inner in x.src[1].ranges and not any(r in x.src[1].ranges for r in outer[:-1]))
        if (tile:=max(d for d in range(1, n + 1) if n % d == 0 and (d == 1 or own * d <= DCACHE_BYTES * n))) < n:
          if tile > 1: tk.apply_opt(Opt(OptOps.SPLIT, pos[-1], (tile, AxisType.LOOP)))
          for aa, bb in reversed(list(zip(pos, pos[1:]))): tk.apply_opt(Opt(OptOps.SWAP, aa, bb))
      if plan_pie(tk.reduceops[r_idx]) is not None: return _apply_multicore(tk)

    # Path 2: short non-16B-aligned int8 reduction (e.g. 3x3x3 = 27) with contiguous weight rows
    outer_i = [i for i in k.axes_of(AxisType.WEAK, reduce=False) if _is_const_rng(k.rngs[i])]
    n_tot = prod(_rlen(r) for r in reds)
    if dt == dtypes.int8 and outer_i and vlen <= n_tot <= 2 * vlen:
      out = k.rngs[outer_i[-1]]
      rows = [x for x in k.bufs if out in x.src[1].ranges and any(r in x.src[1].ranges for r in reds)]
      if len(rows) == 1 and _consecutive(rows[0], reds):
        tk = k.copy()
        for r in reds: tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(r), (0, AxisType.UPCAST)))
        if (d:=_factor(_rlen(out), OUT_TILE)) > 1: tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(out), (d, AxisType.UPCAST)))
        if plan_pie(tk.reduceops[r_idx]) is not None: return _apply_multicore(tk)

  return _apply_multicore(hand_coded_optimizations(k))

# Programmatically derive _RINT from UOp.round() (single source of truth; zero new core IR ops, tracks elementwise.py automatically)
def _uop_to_upat(u:UOp, vmap:dict[UOp, UPat]) -> UPat:
  if u in vmap: return vmap[u]
  if u.op is Ops.CONST: return UPat.const(u.arg, u.dtype)
  return UPat(u.op, u.dtype, src=tuple(_uop_to_upat(s, vmap) for s in u.src), arg=u.arg)

_VX = UOp.variable("_esp_rx", -1e9, 1e9, dtypes.float32)
_RINT = _uop_to_upat(graph_rewrite(_VX.round(), sym), {_VX: UPat.var("x", dtypes.float32)})
_RINT_GATE = UPat(_RINT.op, dtypes.float32, src=tuple(UPat(s.op) for s in unwrap(_RINT.src)[0]), name="w")
_LO = (UPat.var("v", dtypes.float32) < UPat.cvar("lo")).where(UPat.cvar("lo"), UPat.var("v", dtypes.float32))

def _match_rint_clamp(v:UOp, lo:UOp, hi:UOp, out:UOp) -> UOp|None:
  r, cv = (v.src[0], v.src[1].arg) if v.op is Ops.ADD and v.src[1].op is Ops.CONST else \
          (v.src[1], v.src[0].arg) if v.op is Ops.ADD and v.src[0].op is Ops.CONST else (v, 0.0)
  if not (r.op is Ops.CALL and r.src[0].arg.code == ("rintf",) and math.isfinite(cv) and cv == int(cv) and abs(cv) < 1<<21): return None
  if not (math.isfinite(lo.arg) and math.isfinite(hi.arg)) or lo.arg != int(lo.arg) or hi.arg != int(hi.arg) or lo.arg > hi.arg: return None
  lo_i, hi_i = int(lo.arg), int(hi.arg)
  if lo_i < out.dtype.min or hi_i > out.dtype.max: return None
  return _ncall(("rint_clamp", "s8" if out.dtype == dtypes.int8 else "s16", lo_i, hi_i, int(cv)), r.src[1], dtype=out.dtype)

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
    ((UPat.cvar("hi") < _LO).where(UPat.cvar("hi"), _LO).cast((dtypes.int8, dtypes.int16), name="out"), _match_rint_clamp),
    (UPat(Ops.SINK, name="sink"), lambda sink: graph_rewrite(sink, pm_trunc_decomp) if any(u.op is Ops.TRUNC for u in sink.toposort()) else None),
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

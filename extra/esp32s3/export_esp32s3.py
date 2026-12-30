"""Export a tinygrad model as a standalone ESP32-S3 C/H component (ESP-IDF / Arduino / PlatformIO)."""
from __future__ import annotations
import pathlib, re, sys
from collections import Counter
from dataclasses import replace
from typing import Any, Callable, Iterable, Iterator
import numpy as np
from tinygrad import Context, Device, Tensor, dtypes
from tinygrad.codegen import create_linear, simplify_axes, to_program
from tinygrad.codegen.compile import compile_linear, lower_and_compile
from tinygrad.codegen.memory import _collect_bufs
from tinygrad.device import Buffer, renderer_name, select_renderer
from tinygrad.dtype import AddrSpace, DType
from tinygrad.engine.jit import JitError, _prepare_jit_inputs, prune_exports
from tinygrad.engine.realize import capturing, link_linear, run_linear
from tinygrad.helpers import DEBUG, DEV, Target, cpu_profile, dedup, disable_gc, flatten, merge_dicts, prod, round_up, unwrap
from tinygrad.renderer import Compiler, TinyELF
from tinygrad.renderer.esp32s3 import entry_args
from tinygrad.runtime.support.compiler_esp32s3 import CFLAGS
from tinygrad.tensor import all_tensors
from tinygrad.uop.ops import Ops, UOp
from extra.esp32s3.row_schedule import CACHE, interleave_rows, writes
from extra.esp32s3.sum_ranges import with_sum_ranges
from extra.export_model import compile_net, iter_kernel_calls

def _move(u:UOp, old:str, new:str) -> UOp:
  """the same for another device"""
  # the argument of a COPY is the device itself
  return u.substitute({x: x.replace(arg=new if x.op is Ops.COPY else replace(x.arg, device=new)) for x in u.toposort(enter_calls=True)
                       if old == (x.arg if x.op is Ops.COPY else getattr(x.arg, "device", None))}, enter_calls=True)

def targets(arch:str) -> tuple[Target, Target]:
  """The ESP32-S3 and NULL, both with the renderer that DEV names for one of them, or else the first one of the ESP32-S3. No device is opened: they have
  the arch"""
  t = next((t for t in DEV.value if t.device in {"ESP32S3", "NULL"} and t.renderer), Target("ESP32S3"))
  ren = type(select_renderer(Target(t.device, t.renderer, arch)))
  return Target("ESP32S3", renderer_name(ren, "ESP32S3"), arch), Target("NULL", renderer_name(ren, "NULL"), arch)

class Capture:
  """The kernels that a model realizes, scheduled for the ESP32-S3 and not compiled. What they read and write stays on the host"""
  def __init__(self, chip:Target):
    self.chip = chip
    self.exports: list[tuple[UOp, dict[UOp, UOp]]] = []

  def add_export(self, fn:UOp, externs:tuple[UOp, ...]):
    host = Device.DEFAULT
    # the schedule depends on the device: a kernel for the ESP32-S3 never gets a part of a buffer, which could be unaligned.
    with Context(DEV=self.chip, NO_MEMORY_PLANNER=1, PRUNE=1): linear = _move(create_linear(_move(fn, host, "ESP32S3")), "ESP32S3", host)
    self.exports.append((linear, {x.as_extern(i): x for i, x in enumerate(externs)}))

Exports = list[tuple[UOp, dict[UOp, UOp]]]

def _calls(exports:Exports) -> tuple[UOp, ...]:
  return link_linear(UOp(Ops.LINEAR, src=tuple(flatten(l.substitute(externs, walk=True).src for l, externs in exports)))).src
def _writes(c:UOp) -> list[UOp]:
  return dedup(b for u in c.body.toposort() if u.op is Ops.STORE for b in _collect_bufs(c.src[1+u.src[0].buf_uop.arg.slot]))
def _in_place(c:UOp, i:int, j:int) -> UOp:
  """the kernel of a call, if its argument i is the same buffer as j"""
  slots = [k - (k > i) for k in range(len(c.src) - 1)]
  slots[i] = slots[j]
  return c.body.substitute({p: p.replace(arg=replace(p.arg, slot=slots[p.arg.slot])) for p in c.body.toposort() if p.op is Ops.PARAM}, walk=True)

def first_values(first:tuple[UOp, ...], second:tuple[UOp, ...], inputs:Iterable[UOp]) -> list[UOp]:
  """The first call of a model can make state, like a cache or the counter of rand. These are the calls that give it the value that it has before it is
  changed. The last writes to it are the changes, as many as the second call has. Nothing is left out that would need an input or a change"""
  left, changes = [Counter(b for c in calls for b in _writes(c)) for calls in (first, second)]
  late, ret = set(inputs), list[UOp]()  # late: it depends on an input or a change
  for c in first:
    args, out = c.src[1:], _writes(c)
    if (b:=next((b for b in out if left[b] <= changes[b]), None)) is not None:
      # n = zeros, n.assign(n + 1) is a kernel that reads the zeros and writes n. In the second call it reads n: the zeros are the first value of n
      again = next(x.body for x in second if b in _writes(x))
      ret += [b.store_call(a) for i, a in enumerate(args) if a.op is Ops.BUFFER and a not in {*late, *out} and b in args
              and _in_place(c, i, args.index(b)) is again]
    elif late.isdisjoint(x for a in args for x in _collect_bufs(a)):
      ret.append(c)
      out = []
    late.update(out)
    left.subtract(_writes(c))
  return ret

def _state_bounds(kept:list[UOp], inputs:set[UOp]) -> list[UOp]:
  def _wr_of(si:UOp) -> list[UOp]:
    if si.body.op is Ops.SINK:
      return [x for u in si.body.toposort() if u.op is Ops.STORE and (p:=u.src[0].buf_uop).op is Ops.PARAM
              for x in _collect_bufs(si.src[1+p.arg.slot])]
    return _collect_bufs(si.src[1]) if si.body.op is Ops.STORE and len(si.src) > 1 else [x for s in si.src[1:] for x in _collect_bufs(s)]
  wr = {x.buffer for si in kept for x in _wr_of(si) if x.op is Ops.BUFFER}
  in_bufs = {x.buffer for u in inputs for x in _collect_bufs(u) if x.op is Ops.BUFFER}
  bounds, bad, out = dict[Any, tuple[int, int]](), set[Any](), list[UOp]()
  for si in kept:
    if si.body.op is not Ops.SINK:
      for x in _wr_of(si):
        if x.op is Ops.BUFFER: bad.add(x.buffer); bounds.pop(x.buffer, None)  # noqa: E702
      out.append(si); continue  # noqa: E702
    nodes, st_map = si.body.toposort(), dict[UOp, list[UOp]]()
    for u in nodes:
      if u.op is Ops.STORE and (p:=u.src[0].buf_uop).op is Ops.PARAM: st_map.setdefault(p, []).append(u)
    wr_now = {x.buffer for p in st_map for x in _collect_bufs(si.src[1+p.arg.slot]) if x.op is Ops.BUFFER}
    known: dict[UOp, UOp] = {}
    for u in nodes:
      if u.op is Ops.PARAM and u.dtype in dtypes.ints and u not in st_map and u.arg.vmin_vmax is None and (a:=si.src[1+u.arg.slot]).op is Ops.BUFFER:
        b = a.buffer
        if b in wr_now or b in bad: continue
        if b not in in_bufs|wr and b.is_allocated() and not b.device.startswith("NULL") and b.nbytes<=1<<20 and a.dtype.fmt and b not in bounds:
          if len(mv:=b.as_memoryview().cast(a.dtype.fmt)): bounds[b] = (int(min(mv)), int(max(mv)))
        if (vv:=bounds.get(b)) is not None: known[u] = u.replace(arg=replace(u.arg, vmin_vmax=vv))
    for p, sts in st_map.items():
      a = si.src[1+p.arg.slot]
      vs = [st.src[1].substitute(known) if known else st.src[1] for st in sts]
      if a.op is Ops.BUFFER and p.dtype in dtypes.ints and a.buffer not in in_bufs and not a.buffer.is_allocated() and a.buffer not in bad and \
         all(st.src[0].dtype == p.dtype and v.dtype == p.dtype and
             isinstance(v.vmin, int) and isinstance(v.vmax, int) for st, v in zip(sts, vs)):
        lo, hi = int(min(v.vmin for v in vs)), int(max(v.vmax for v in vs))
        bounds[a.buffer] = (lo, hi) if (o:=bounds.get(a.buffer)) is None else (min(lo, o[0]), max(hi, o[1]))
      else:
        for x in _collect_bufs(a):
          if x.op is Ops.BUFFER: bad.add(x.buffer); bounds.pop(x.buffer, None)  # noqa: E702
    def constant(p:UOp) -> np.ndarray|None:
      if (a:=si.src[1+p.arg.slot]).op is not Ops.BUFFER or (b:=a.buffer) in in_bufs|wr or not b.is_allocated() or b.device.startswith("NULL"): return None
      return np.asarray(b.as_memoryview().cast(a.dtype.fmt)) if a.dtype in dtypes.ints and a.dtype.fmt else None
    out.append(si.replace(src=(with_sum_ranges(si.body.substitute(known) if known else si.body, constant), *si.src[1:])))
  return out

@disable_gc()
def capture(fxn:Callable[..., list[Tensor]], chip:Target, args:list[Tensor|UOp]) -> tuple[UOp, list[UOp], list[Tensor]]:
  """The kernels of a call with the buffers that they use, a PARAM for each input, then the buffers that have a value before or after the call, and the
  outputs. As TinyJit(prune=True), but nothing of the model runs, except for what is the same in each call: its state is as it was. If the model reads
  a value its first call runs too, and what that has changed is set back"""
  if capturing: raise JitError("a model can not be exported inside of a TinyJit")
  inputs, var_vals, _ = _prepare_jit_inputs(tuple(args), {})
  unknown = JitError("the model makes state in its first call, and what it is before that call changes it is not known. "
                     "Export a new model that has its state: make it in __init__, or call the model once before")
  def call(cap:Capture) -> tuple[Exports, list[UOp]]:
    capturing.append(cap)
    try: Tensor.realize(*(outs:=fxn(*args)))
    finally: capturing.clear()
    return cap.exports, [x.uop for x in outs]
  def live() -> set[UOp]: return {u for ref in list(all_tensors) if (t:=ref()) is not None for u in t.uop.toposort() if u.op is Ops.BUFFER}
  def given(exports:Exports) -> tuple[set[UOp], dict[str, int]]:  # what is different in each call, and the values of the Variables
    xs = [x for _, externs in exports for x in externs.values() if x.is_variable]
    return {*inputs, *(x.unbound() for x in xs if x.expr in var_vals)}, merge_dicts([{x.expr: x.arg.val} for x in xs if x.is_bound_var])
  def pending(exports:Exports) -> set[UOp]:  # what a call has made. An empty buffer is never allocated, and has no value that could change
    return {u for _, externs in exports for u in externs.values() if u.op is Ops.BUFFER and u.max_numel() and not u.buffer.is_allocated()}
  try: exports, outs = call(cap:=Capture(chip))
  except JitError:
    # the model reads a value, like an ONNX model the shapes that it has as weights. A TinyJit allows that in the first call, that one only runs
    if pending(cap.exports) & live(): raise  # it has kept something that was captured and has no value
    before = {u: u.buffer.as_memoryview() for u in live() if u.device == Device.DEFAULT and u.buffer.is_allocated()}
    Tensor.realize(*fxn(*args))
    exports, outs = call(Capture(chip))
    for u in dedup(b for c in _calls(exports) for b in _writes(c) if b.buffer.is_allocated()):
      if u not in before: raise unknown
      u.buffer.copy_from(Buffer("NPY", u.buffer.nbytes, opaque=before[u]))
  made = pending(exports)
  if made & live():  # the model has kept something that this call has made, the calls after it are different. TinyJit captures the second one too
    first, (exports, outs) = exports, call(Capture(chip))
    needed, vals = given(first)
    run_linear(link_linear(compile_linear(UOp(Ops.LINEAR, src=tuple(first_values(_calls(first), _calls(exports), needed))))), vals)
    if any(u in made and not u.buffer.is_allocated() for _, externs in exports for u in externs.values()):
      raise unknown
  needed, vals = given(exports)
  (linear, bufs), = prune_exports(exports, needed, vals)
  now = live()
  held = [u for u in bufs.values() if u.op is Ops.BUFFER and u not in inputs and (u in now or u.buffer.is_allocated())]
  params = {u: UOp.param(i, u.dtype, u.max_numel(), u.device) for i, u in enumerate(inputs)}
  linear = linear.substitute({e: params.get(u, u) for e, u in bufs.items()}, walk=True)
  return linear.replace(src=tuple(_state_bounds(list(linear.src), set(inputs)))), held, [Tensor(x) for x in outs]

def ctype(dt:DType) -> str:
  if (name:={dtypes.float32: "float", dtypes.float64: "double", dtypes.bool: "bool"}.get(dt)) is not None: return name
  if not dtypes.is_int(dt): raise JitError(f"C has no type for {dt}, cast the inputs and outputs of the model")
  return f"{'' if dt in dtypes.sints else 'u'}int{8*dt.itemsize}_t"

def _hexdump(b:bytes) -> str:
  return ",\n".join("  " + ", ".join(f"0x{x:02x}" for x in b[i:i+16]) for i in range(0, len(b), 16)) or "  0x00"

def _place(pool:list[tuple[int, int, int, int]], sz:int, lo:int, hi:int, limit:int=sys.maxsize) -> int|None:
  off = 0
  while off + sz <= limit:
    nxt = max((b for a, b, s, e in pool if s <= hi and lo <= e and a < off + sz and off < b), default=off)
    if nxt == off:
      pool.append((off, off + sz, lo, hi))
      return off
    off = nxt
  return None

def _pack_tier(items:list[tuple[str, int, int, int]], budget:int) -> tuple[dict[str, tuple[str, int]], int, int]:
  """First-fit lifetime packer: hot/small intermediates in internal SRAM (up to budget), overflow in PSRAM."""
  sram_pool: list[tuple[int, int, int, int]] = []
  placed: dict[str, tuple[str, int]] = {}
  for name, sz, lo, hi in (small_first:=sorted(items, key=lambda x: (x[1], x[2]))):
    if (off:=_place(sram_pool, sz, lo, hi, budget)) is not None: placed[name] = ("sram", off)
  tries: list[tuple[int, dict[str, tuple[str, int]]]] = []
  # no order is always the best one. What ends highest is placed first in the next try
  for order in (small_first, sorted(items, key=lambda x: (-x[1], x[2]))):
    rest = [x for x in order if x[0] not in placed]
    for _ in range(32):
      pool: list[tuple[int, int, int, int]] = []
      offs = {name: ("psram", unwrap(_place(pool, sz, lo, hi))) for name, sz, lo, hi in rest}
      tries.append((size:=max((b for _, b, _, _ in pool), default=0), offs))
      rest.sort(key=lambda x: offs[x[0]][1] + x[1] < size)
  psram_bytes, best = min(tries, key=lambda x: x[0])
  return placed | best, max((b for _, b, _, _ in sram_pool), default=0), psram_bytes

_SMP_HELPER = (pathlib.Path(__file__).with_name("esp32s3_smp.h")).read_text().strip()

# copies a weight to PSRAM, if the constants are not there already
_COPY_HELPER = """#ifdef ESP_PLATFORM
#include "sdkconfig.h"
#endif
#ifdef CONFIG_SPIRAM_RODATA
#define _TG_NEAR(copy, a) (a)
#define _tg_copy(o, a, n)
#else
#define _TG_NEAR(copy, a) (copy)
static void _tg_copy(void *o, const void *a, int n) {
  __asm__ volatile("loopgtz %2,1f\\n ee.vld.128.ip q0,%1,16\\n ee.vst.128.ip q0,%0,16\\n1:" : "+r"(o), "+r"(a) : "r"((n + 15) >> 4) : "memory");
}
#endif"""

# the cycle counter of the core: esp_timer needs ESP-IDF, and a microsecond is long for a kernel that does one row
_CYCLES_HELPER = "static inline uint32_t _tg_cycles(void) { uint32_t r; __asm__ volatile(\"rsr.ccount %0\" : \"=a\"(r)); return r; }"

def _in_turns(calls:list[tuple[str, list[str], int]], call:Callable[[str, list[str], int], str]) -> str:
  """kernels that take turns to do one row each. The number of the row is their last argument, if they need it. A case counts rows that follow
  each other, there may be another kernel for some of them"""
  turns, order = list[tuple[tuple[str, list[str], int], int, int]](), list[int]()  # the call, the first row and the one after the last
  for fn, args, n in calls:
    one, row = ((fn, args[:-1], n), int(args[-1])) if args[-1].isdigit() else ((fn, args, n), -1)
    i = next((i for i, x in enumerate(turns) if x[0] == one and x[2] == row), len(turns))
    turns[i:i+1] = [(one, turns[i][1] if i < len(turns) else row, row + (row >= 0))]
    order.append(i)
  cases = "".join(f"      case {i}: {call(fn, [*args, *([f'row[{i}]++'] if first >= 0 else [])], n)} break;\n"
                  for i, ((fn, args, n), first, _) in enumerate(turns))
  return (f"  {{\n    static const unsigned char order[{len(order)}] = {{{','.join(map(str, order))}}};\n"
          + (f"    int row[{len(turns)}] = {{{','.join(str(x[1]) for x in turns)}}};\n" if any(x[1] >= 0 for x in turns) else "")
          + f"    for (int i = 0; i < {len(order)}; i++) switch (order[i]) {{\n{cases}    }}\n  }}\n")

def _products(body:UOp) -> Iterator[tuple[str, int]]:
  """how many values each sum of a kernel adds up, nearly all are products, and the type that the factors fit in"""
  for u in body.toposort():
    if u.op is not Ops.REDUCE or u.arg[0] is not Ops.ADD: continue
    def value(x:UOp) -> UOp: return value(x.src[1]) if x.op is Ops.CALL else x  # what is known about a sum is around its terms
    x = value(u.src[0])
    while x.op is Ops.CAST: x = value(x.src[0])
    small = all(-128 <= f.vmin and f.vmax <= 127 for f in map(value, x.src if x.op is Ops.MUL else (x,)))
    yield "float" if dtypes.is_float(x.dtype) else "int8" if small else "int16", prod(int(r.vmax)+1 for r in (*u.src[1:], *u.ranges))

def _accesses(body:UOp) -> Iterator[tuple[int, int, int, bool]]:
  """each access of a kernel to memory: the slot of the buffer, the first byte, the bytes of all steps of its loops, and if it writes them"""
  stores = {u.src[0] for u in body.toposort() if u.op is Ops.STORE}
  for u in body.toposort():
    if u.op is not Ops.INDEX or (b:=u.buf_uop).op is not Ops.PARAM: continue
    steps = prod(int(r.vmax)+1 for r in dedup([r for i in u.src[1:] for r in i.toposort() if r.op is Ops.RANGE]))
    yield b.arg.slot, max(0, int(u.src[1].vmin))*b.dtype.itemsize, steps*b.dtype.itemsize, u in stores

def export_esp32s3(model:Any, *inputs:Tensor|UOp, model_name:str="model", sram_budget:int=196608, cores:int=2,
                   profile_kernels:bool=False) -> tuple[str, str, dict[str, Any]]:
  """The model as C (header, source, stats): Flash weights, 16B-aligned SRAM/PSRAM arenas (sram_budget=0 spills all to PSRAM, <0 unlimited),
  and zero-malloc dual-core dispatch. A Tensor that the model assigns to is kept from call to call, it starts with the value that it has now.
  profile_kernels: one output more, the CPU cycles of each kernel in stats["kernels"]. The task has to stay on its core, and a kernel has to end
  within 2**32 cycles"""
  def forward(*xs) -> list[Tensor]:
    ret, new = model.forward(*xs) if hasattr(model, "forward") else model(*xs), dict[UOp, Tensor]()
    def own(x:Tensor) -> Tensor:
      # an output is memory of the caller: what is stored somewhere else is copied, like the state, or the same output again
      if (first:=new.get(x.uop)) is not None: return first.clone()
      return new.setdefault(x.uop, x.clone() if x.uop.is_virtual or x.uop.storage_base.op in {Ops.BUFFER, Ops.ALLOC} else x.contiguous())
    return [own(x) for x in ([ret] if isinstance(ret, Tensor) else ret)]
  chip, target = targets("xtensa-lx7-pie,1c" if cores == 1 else "xtensa-lx7-pie")  # NULL makes only the C of the kernels
  args = [x.clone() if isinstance(x, Tensor) else x for x in inputs]
  in_ts = [x for x in args if isinstance(x, Tensor)]
  with cpu_profile("esp32s3 linearize"): linked, held, outs = capture(forward, chip, args)
  if not linked.src: raise JitError("the outputs are the same in each call. A TinyJit in the model that has captured already can not be exported")
  if any(c.body.op is not Ops.SINK for c in linked.src): raise JitError("only kernels can be exported, this model copies between devices")
  written = {c.src[1+u.src[0].buf_uop.arg.slot].base for c in linked.src for u in c.body.toposort() if u.op is Ops.STORE}
  if any(x.op is Ops.PARAM for x in written): raise JitError("the model writes to its input")
  for x in (*in_ts, *outs): ctype(x.dtype)
  ren: Any = select_renderer(target)
  out_bufs = [o.uop.base.buffer for o in outs]
  # what a call writes and the next one reads
  state = {id(x.buffer.base): x.buffer for x in held if x in written and x.buffer not in out_bufs}
  # from here on nothing runs on the host, the device of a kernel says who compiles it
  linked = linked.replace(src=tuple(c.replace(src=(_move(c.body, Device.DEFAULT, "NULL"), *c.src[1:])) for c in linked.src))
  num_kernels = len(linked.src)
  def compiled(kernels:Iterable[UOp]) -> list[UOp]:
    """the programs of these kernels, compiled at the same time"""
    with Context(DEV=target): return [c.body for c in lower_and_compile(UOp(Ops.LINEAR, src=tuple(k.call() for k in kernels))).src]
  def instructions(kernels:list[UOp]) -> list[set[str]]: return [{*re.findall(r"ee\.[\w.]+", prg.src[2].arg)} for prg in compiled(kernels)]
  with cpu_profile("esp32s3 codegen"):
    linked, turns = interleave_rows(linked, [*out_bufs, *state.values()], instructions)
    compiled(c.body for c in linked.src)  # compile_net finds them in the cache
    functions, statements, bufs, weights = compile_net(linked, out_bufs, renderer=ren)
  ins, outs_n, syms = [f"input{i}" for i in range(len(in_ts))], [f"output{i}" for i in range(len(out_bufs))], {}
  io_info = {**{f"input{i}": (t.nbytes(), t.dtype) for i, t in enumerate(in_ts)},
             **{f"output{i}": (o.nbytes(), o.dtype) for i, o in enumerate(outs)}}
  for _, args, _, _ in statements:  # a symbolic Variable is a scalar arg of the forward function
    for j, v in enumerate(args):
      if isinstance(v, UOp): syms[v.expr], args[j] = v.dtype, v.expr
  kept = {k: state[key[0]] for k, (_, _, key) in bufs.items() if key[0] in state}
  made = {key for c in linked.src for key in writes(c)}
  weights = {k: b for k, b in weights.items() if id(b.base) not in made}
  # weights with the same bytes are one array, like the tables of layers with the same scales
  first = dict[bytes, str]()
  one = {k: first.setdefault(bytes(b.as_memoryview()), k) for k, b in weights.items()}
  statements = [(fn, [one.get(a, a) for a in args], *dims) for fn, args, *dims in statements]
  weights = {k: weights[k] for k in first.values()}
  inter = [k for k in bufs if k not in {*weights, *ins, *outs_n}]
  life: dict[str, list[int]] = {}
  for step, (_, args, _, _) in enumerate(statements):
    for a in args:
      if a in bufs: life[a] = [life.get(a, [step, step])[0], step]
  life |= {k: [0, len(statements) - 1] for k in kept}
  placed, sram_bytes, _ = _pack_tier([(k, round_up(bufs[k][0], 64), *life[k]) for k in inter if k in life],
                                               sram_budget if sram_budget >= 0 else sys.maxsize)
  # a weight that is used while more data than the cache holds goes by is loaded again and again, and flash takes four times as long as PSRAM:
  # it is copied there before its first use, or before the kernels that take turns with this one. This does not move the other values
  far = {a for _, args, _, _ in statements for a in args if a in weights and bufs[a][0] > 1024
         and sum(bufs[x][0] for x in {*args} - {a} if x in bufs and (x not in placed or placed[x][0] == "psram")) > 3*CACHE//2}
  copies = {a: next((at for at, n in turns if at <= life[a][0] < at + n), life[a][0]) for a in weights if a in far}
  pool = [(off, off + round_up(bufs[k][0], 64), *life[k]) for k, (tier, off) in placed.items() if tier == "psram"]
  for a in sorted(copies, key=lambda a: -bufs[a][0]):
    placed[a] = ("psram", unwrap(_place(pool, round_up(bufs[a][0], 64), copies[a], life[a][1])))
  psram_bytes = max((b for _, b, _, _ in pool), default=0)
  # what the state is before the first call, and the outputs that are the same in each call
  values = {k: bytes(b.as_memoryview()) for k, b in kept.items() if b.is_allocated()}
  same = {f"output{i}": bytes(b.as_memoryview()) for i, (o, b) in enumerate(zip(outs, out_bufs)) if o.uop.base not in written}
  flash = {**{k: bytes(b.as_memoryview()) for k, b in weights.items()}, **{k: v for k, v in values.items() if any(v)}, **same}
  flash_bytes, pfx = sum(map(len, flash.values())), model_name.upper()

  def arg(a:str) -> str:
    if a in placed:
      tier, off = placed[a]
      at = f"(void*)({model_name}_{'psram_' if tier == 'psram' else ''}arena + {off}u)"
      return f"_TG_NEAR({at}, (void*)(uintptr_t){a}_flash)" if a in copies else at
    if a in weights: return f"(void*)(uintptr_t){a}_flash"
    return f"(void*)(uintptr_t){a}" if a in ins else f"(void*){a}" if a in outs_n else a
  # what each kernel does, in their order. One that takes turns with others has one entry for all of its rows. bufs: the memory of each buffer (weights:
  # that is not known here), the array and the offset there where the kernel starts, the bytes that it needs at most, and if it writes them.
  # copied: the weights that go to PSRAM before it, and their offset there. swings: it goes through its data the other way than the last one that swings
  def place(a:str) -> tuple[str, str, int]:
    if a in placed: return (tier:=placed[a][0]), tier, placed[a][1]
    return "weights" if a in weights else "psram", a, 0
  kernels: dict[tuple, dict[str, Any]] = {}
  narrow, number = set[str](), list[int]()  # the place in kernels of each call
  turn = {step: at for at, n in turns for step in range(at, at + n)}
  for step, ((kfn, kargs, _, _), k) in enumerate(zip(statements, iter_kernel_calls(linked))):
    rec = kernels.setdefault(key:=(kfn, turn.get(step, -1 - step), *(arg(a) for a in kargs if a in bufs)), {
      "name": kfn, "calls": 0, "macs": {"int8": 0, "int16": 0, "float": 0}, "bufs": {}, "turn": turn.get(step),
      "swings": "const int __turn" in functions[kfn],
      "copied": [(a, placed[a][1], bufs[a][0]) for a, at in copies.items() if at == step]})
    rec["calls"] += 1
    number.append(list(kernels).index(key))
    names = {p.arg.slot: a for a, p in zip(kargs, to_program(k.body, ren).kernel_params) if a in bufs}
    # a program does not read everything that its kernel does: what is multiplied with weights that are all 0 is not needed
    narrow |= {names[u.arg.slot] for u in k.body.toposort() if u.op is Ops.PARAM and u.arg.slot in names and u.dtype in dtypes.int8s+dtypes.int16s}
    sbody = simplify_axes(k.body)
    for slot, begin, need, stores in _accesses(sbody):
      if slot not in names: continue
      tier, array, off = place(a:=names[slot])
      _, _, start, had, was = rec["bufs"].get(a, (tier, array, off + begin, 0, False))
      start = min(start, off + begin)
      rec["bufs"][a] = (tier, array, start, min(had + need, off + bufs[a][0] - start), was or stores)
    for fits, count in _products(sbody): rec["macs"][fits] += count
  if profile_kernels:
    outs_n.append("kernel_cycles")
    io_info["kernel_cycles"] = (4*len(kernels), dtypes.uint32)

  fwd_args = [*(f"const {ctype(io_info[n][1])}* {n}" for n in ins), *(f"{ctype(dt)} {n}" for n, dt in syms.items()),
              *(f"{ctype(io_info[n][1])}* {n}" for n in outs_n)]
  fwd = f"void {model_name}_forward({', '.join(fwd_args)})"
  # the SIMD unit ignores an address's low 4 bits: it would read an unaligned int8/int16 buffer from the 16-byte boundary below it, without a fault
  simd = [n for n in ins + outs_n if n in narrow]
  note = f"/* {', '.join(simd)}: must be 16-byte aligned (e.g. __attribute__((aligned(16)))), {model_name}_forward traps if not */\n" if simd else ""
  check = f"  if (({' | '.join(f'(uintptr_t){n}' for n in simd)}) & 15u) __builtin_trap();\n" if simd else ""
  io = "".join(f"#define {pfx}_{k.upper()}_BYTES {io_info[k][0]}u\n#define {pfx}_{k.upper()}_NUMEL {io_info[k][0] // io_info[k][1].itemsize}u\n"
               for k in ins + outs_n)
  swings = {kfn for kfn, src in functions.items() if "const int __turn" in src}
  wrappers: dict[str, str] = {}  # of the kernels for two cores
  def call(fn:str, args:list[str], n:int) -> str:
    if fn in swings: args = [*args, "__turn ^= 1"]
    ret = f"{fn}({', '.join(args)});" if fn not in wrappers else \
          f"_tg_run2(_tg_w_{fn}, (const uintptr_t[]){{{', '.join(f'(uintptr_t)({a})' for a in args)}}});"
    return f"{{ uint32_t t = _tg_cycles(); {ret} kernel_cycles[{n}] += _tg_cycles() - t; }}" if profile_kernels else ret
  calls: list[str] = []
  for (kfn, kargs, gs, _), n in zip(statements, number):
    if gs[0] > 1:
      uargs = ", ".join([*(f"(void*)a[{i}]" if a in bufs else f"({ctype(syms[a]) if a in syms else 'int'})a[{i}]" for i, a in enumerate(kargs)),
                         *([f"(int)a[{len(kargs)}]"] if kfn in swings else []), "g"])
      wrappers[kfn] = f"static void _tg_w_{kfn}(const uintptr_t *a, int g) {{ {kfn}({uargs}); }}"
    calls.append(f"  {call(kfn, [arg(a) for a in kargs], n)}\n")
  def copy(step:int) -> str: return "".join(f"  _tg_copy({arg(a)}, {a}_flash, {bufs[a][0]});\n" for a, at in copies.items() if at == step)
  calls = [copy(i) + c for i, c in enumerate(calls)]
  for at, n in reversed(turns):
    calls[at:at+n] = [copy(at) + _in_turns([(kfn, [arg(a) for a in kargs], i) for (kfn, kargs, _, _), i in
                                            zip(statements[at:at+n], number[at:at+n])], call)]
  calls += [f"  __builtin_memcpy({k}, {k}_flash, {len(v)});\n" for k, v in same.items()]
  if values:
    first = "".join(f"    __builtin_mem{f'cpy({arg(k)}, {k}_flash' if k in flash else f'set({arg(k)}, 0'}, {len(v)});\n" for k, v in values.items())
    calls.insert(0, f"  static int started;\n  if (!started) {{\n    started = 1;\n{first}  }}\n")
  if swings: calls.insert(0, "  int __turn = 0;\n")
  for n in ins:
    if n not in bufs and all(n not in c for c in calls): calls.insert(0, f"  (void){n};\n")
  body = "".join(calls)
  if profile_kernels: body = f"  for (int i = 0; i < {len(kernels)}; i++) kernel_cycles[i] = 0;\n" + body
  smp_note = "/* Not thread-safe / non-reentrant (uses static dual-core worker state) */\n" if wrappers else ""
  header = (f"#ifndef {pfx}_ESP32S3_H\n#define {pfx}_ESP32S3_H\n#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n"
            f"#define {pfx}_FLASH_WEIGHT_BYTES {flash_bytes}u\n#define {pfx}_SRAM_ARENA_BYTES {sram_bytes}u\n"
            f"#define {pfx}_PSRAM_ARENA_BYTES {psram_bytes}u\n{io}#ifdef __cplusplus\nextern \"C\" {{\n#endif\n{note}{smp_note}{fwd};\n"
            f"#ifdef __cplusplus\n}}\n#endif\n#endif\n")
  arenas = [
    *([f"static unsigned char {model_name}_arena[{sram_bytes}] {pfx}_ARENA_ATTR __attribute__((aligned(16)));"] if sram_bytes else []),
    *([f"static unsigned char {model_name}_psram_arena[{psram_bytes}] {pfx}_PSRAM_ATTR __attribute__((aligned(64)));"] if psram_bytes else []),
  ]
  source = "\n\n".join([
    f'#include "{model_name}.h"\n#ifndef {pfx}_ARENA_ATTR\n#define {pfx}_ARENA_ATTR\n#endif\n'
    f'#ifndef {pfx}_WEIGHT_ATTR\n#define {pfx}_WEIGHT_ATTR\n#endif\n'
    f'#ifndef {pfx}_PSRAM_ATTR\n#ifdef ESP_PLATFORM\n#include "esp_attr.h"\n#define {pfx}_PSRAM_ATTR EXT_RAM_BSS_ATTR\n#else\n'
    f'#define {pfx}_PSRAM_ATTR\n#endif\n#endif',
    *([_SMP_HELPER] if wrappers else []),
    *([_COPY_HELPER] if copies else []),
    *([_CYCLES_HELPER] if profile_kernels else []),
    *functions.values(),
    # whole vectors, _tg_copy and the kernels read them
    *(f"static const unsigned char {k}_flash[{round_up(len(b), 16)}] {pfx}_WEIGHT_ATTR __attribute__((aligned(64))) = {{\n{_hexdump(b)}\n}};"
      for k, b in flash.items()),
    *arenas, *wrappers.values(), f"{fwd} {{\n{check}{body}}}\n"])
  return header, source, {"flash_weight_bytes": flash_bytes, "sram_arena_bytes": sram_bytes, "psram_arena_bytes": psram_bytes,
                          "num_kernels": num_kernels, "kernels": list(kernels.values()), "io_bytes": sum(io_info[n][0] for n in ins + outs_n),
                          "signature": (*((n, AddrSpace.GLOBAL, io_info[n][1], (io_info[n][0] // io_info[n][1].itemsize,)) for n in ins),
                                        *((n, AddrSpace.ALU, dt, ()) for n, dt in syms.items()),
                                        *((n, AddrSpace.GLOBAL, io_info[n][1], (io_info[n][0] // io_info[n][1].itemsize,)) for n in outs_n))}

def esp32s3_program(header:str, source:str, signature:tuple, model_name:str="model", weights:str="flash",
                    compiler:Compiler|None=None) -> TinyELF:
  """An export as one program for the board, without ESP-IDF: Device["ESP32S3"].runtime(program)(*buffers, wait=True) runs it and gives the seconds.
  weights: flash, as in a firmware, or psram. compiler: the one of the device, QEMU has its own"""
  from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler
  assert weights in ("flash", "psram")
  pfx, include = model_name.upper(), f'#include "{model_name}.h"\n'
  assert source.startswith(include)
  # the second core belongs to the firmware, that has the function to use it in the argument after the last
  *args, run2 = entry_args([*((space, dt, ctype(dt)) for _, space, dt, _ in signature), (AddrSpace.GLOBAL, dtypes.void, "")])
  smp = "#define TINYGRAD_ESP32S3_SMP_H\nstatic void (*_tg_run2)(void (*)(const uintptr_t *, int), const uintptr_t *);\n" * ("_tg_run2" in source)
  src = (f'#define {pfx}_WEIGHT_ATTR __attribute__((section(".{weights}")))\n#define {pfx}_PSRAM_ATTR __attribute__((section(".arena")))\n'
         + ("#define CONFIG_SPIRAM_RODATA 1\n" if weights == "psram" else "") + header + smp + source.removeprefix(include) +
         '__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int g) { (void)g; '
         + (f"_tg_run2 = {run2}; " if smp else "") + f"{model_name}_forward({', '.join(args)}); }}\n")
  lib = (compiler:=compiler or ESP32S3Compiler()).compile_cached(src)
  # as for a kernel, but this is what runs: gcc knows the arguments of all calls here, and makes other code of a kernel than for the kernel alone
  if DEBUG >= 7: compiler.disassemble(lib)
  return TinyELF(lib, model_name, Target("ESP32S3"), signature)

def export_esp32s3_component(model:Any, *inputs:Tensor|UOp, out_dir:str|pathlib.Path, model_name:str="model", sram_budget:int=196608,
                             cores:int=2, profile_kernels:bool=False) -> dict[str, Any]:
  header, source, stats = export_esp32s3(model, *inputs, model_name=model_name, sram_budget=sram_budget, cores=cores, profile_kernels=profile_kernels)
  (out:=pathlib.Path(out_dir)).mkdir(parents=True, exist_ok=True)
  (h:=out / f"{model_name}.h").write_text(header)
  (c:=out / f"{model_name}.c").write_text(source)
  (cm:=out / "CMakeLists.txt").write_text(f'idf_component_register(SRCS "{model_name}.c" INCLUDE_DIRS ".")\n'
                                          f'target_compile_options(${{COMPONENT_LIB}} PRIVATE {CFLAGS} -Wno-unused-variable)\n')
  return {"header": h, "source": c, "cmake": cm, **stats}

if __name__ == "__main__":
  import argparse
  p = argparse.ArgumentParser()
  p.add_argument("--out", default="esp32s3_demo_model")
  p.add_argument("--name", default="tiny_mlp")
  p.add_argument("--int8", action="store_true")
  args = p.parse_args()
  with Context(DEV=[Target("CPU"), *DEV.value]):
    if args.int8:
      w, x = Tensor.randint(32, 16, low=-64, high=64, dtype=dtypes.int8).realize(), Tensor.zeros(4, 32, dtype=dtypes.int8)
      def demo_fn(x:Tensor) -> Tensor: return x.matmul(w, dtype=dtypes.int32)
    else:
      w1, b1, w2, b2 = Tensor.randn(16, 32).realize(), Tensor.zeros(32).realize(), Tensor.randn(32, 4).realize(), Tensor.zeros(4).realize()
      x = Tensor.zeros(1, 16)
      def demo_fn(x:Tensor) -> Tensor: return (x @ w1 + b1).relu() @ w2 + b2
    info = export_esp32s3_component(demo_fn, x, out_dir=args.out, model_name=args.name)
    print(f"Exported to {args.out}: flash={info['flash_weight_bytes']} B, sram_arena={info['sram_arena_bytes']} B, kernels={info['num_kernels']}")

import io, itertools, re, socket, struct, tempfile, threading, unittest
from contextlib import contextmanager, redirect_stdout, suppress
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Device, Tensor, TinyJit, Variable, dtypes
from tinygrad.codegen import do_to_program, to_program
from tinygrad.codegen.opt.postrange import Scheduler, optimize_scheduler
from tinygrad.codegen.opt.search import get_kernel_actions
from tinygrad.device import Compiled
from tinygrad.dtype import AddrSpace
from tinygrad.engine.realize import runtime_cache
from tinygrad.helpers import DEV, Target, prod, round_up
from tinygrad.renderer import TinyELF, esp32s3
from tinygrad.renderer.esp32s3 import ESP32S3Renderer, PIEOps, _native
from tinygrad.runtime.ops_esp32s3 import (CMD_ALLOC, CMD_EXEC, CMD_FREE, CMD_PING, CMD_READ, CMD_RESET, CMD_WRITE, ESP32S3Compiler, ESP32S3Device,
                                          RPC_VERSION, RPCIface, SERIALIface, TCPIface, _open_tcp, _xtensa_gcc, rpc_pack, rpc_read, xtensa_relocate)
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, PatternMatcher, UOp, UPat

needs_device = unittest.skipUnless(Device.DEFAULT == "ESP32S3", "needs DEV=MOCK+ESP32S3 (QEMU) or DEV=ESP32S3:::port=.. (a board)")
needs_gcc = unittest.skipIf(_xtensa_gcc() is None, "requires xtensa-esp32s3-elf-gcc")

class MockBoard:
  """the RPC firmware's (extra/esp32s3/rpc_firmware) buffers, served by a thread over a socket pair.
  It does not run kernels, it only says that each one took RUN_US"""
  RUN_US = 1234
  def __init__(self):
    self.sock, self.srv = socket.socketpair()
    self.bufs, self.top, self.psram = dict[int, bytearray](), 1 << 20, set[int]()  # by address, the next one, and those that are to be in PSRAM
    self.room = 1 << 30  # how many bytes there are for buffers
    threading.Thread(target=self._serve, daemon=True).start()
  def transport(self): return self.sock.recv, self.sock.sendall, self.sock.close
  def stop(self):
    self.sock.close()
    self.srv.close()

  def _serve(self):
    while True:
      try: cmd, _, seq, p = rpc_read(self.srv.recv)
      except (TimeoutError, OSError): return
      try: out = rpc_pack(cmd, self._dispatch(cmd, p), 0, seq)
      except Exception as e: out = rpc_pack(cmd, str(e).encode(), 1, seq)
      with suppress(OSError): self.srv.sendall(out)

  def _find(self, addr:int) -> tuple[bytearray, int]: return next((b, addr - at) for at, b in self.bufs.items() if at <= addr < at + len(b))
  def _dispatch(self, cmd:int, p:bytes) -> bytes:
    if cmd == CMD_PING: return struct.pack("<6I", RPC_VERSION, 512*1024, 0, 0, 0, 240)
    if cmd == CMD_RESET: self.bufs.clear()
    elif cmd == CMD_ALLOC:
      sz, _, psram = struct.unpack("<3I", p)
      at, sz = self.top, round_up(sz, 16)
      if sum(map(len, self.bufs.values())) + sz > self.room: raise RuntimeError("oom")
      self.bufs[at], self.top = bytearray(sz), at + sz
      if psram: self.psram.add(at)
      return struct.pack("<I", at)
    elif cmd == CMD_FREE: self.bufs.pop(struct.unpack("<I", p)[0])
    elif cmd == CMD_WRITE:
      buf, off = self._find(struct.unpack_from("<I", p)[0])
      buf[off:off+len(p)-4] = p[4:]
    elif cmd == CMD_READ:
      buf, off = self._find((req:=struct.unpack("<2I", p))[0])
      return bytes(buf[off:off+req[1]])
    elif cmd == CMD_EXEC: return struct.pack("<Q", self.RUN_US)
    else: raise RuntimeError(f"unknown cmd {cmd}")
    return b""

@contextmanager
def another_device(dev:str|Target):
  """Device["ESP32S3"] with other options, or one that the test ends. All other tests share the one of DEV"""
  def close():
    if "ESP32S3" in Device._opened_devices: Device._opened_devices.pop("ESP32S3").finalize()
    runtime_cache.clear()
  close()
  try:
    with Context(DEV=dev): yield
  finally: close()

@contextmanager
def mock_board(opts:str=""):
  board = MockBoard()
  try:
    with patch("tinygrad.runtime.ops_esp32s3._open_tcp", return_value=board.transport()) as tcp, another_device(f"TCP+ESP32S3:::addr=mock:1{opts}"):
      yield board
    tcp.assert_called_once_with("mock:1")
  finally: board.stop()

def E(*shape, dt=dtypes.int8) -> Tensor: return Tensor.empty(*shape, dtype=dt)
def conv(x:Tensor, w:Tensor, pad=-110, **kw) -> Tensor:  # an NHWC 3x3 conv, padded with the input zero point
  return x.permute(0, 3, 1, 2).pad(((0, 0), (0, 0), (1, 1), (1, 1)), value=pad).conv2d(w, dtype=dtypes.int32, **kw).permute(0, 2, 3, 1)
def conv_ref(x:np.ndarray, w:np.ndarray, pad:int, stride:int=1) -> np.ndarray:  # w: output channels, 3, 3, input channels
  xp, (_, h, wd, _) = np.pad(x.astype(np.int32), ((0, 0), (1, 1), (1, 1), (0, 0)), constant_values=pad), x.shape
  return np.array([[[np.einsum("abc,oabc->o", xp[0, i:i+3, j:j+3], w.astype(np.int32)) for j in range(0, wd, stride)] for i in range(0, h, stride)]])
def lookup(table:Tensor, x:Tensor) -> Tensor: return Tensor(table.uop.index(x.uop))
def assert_mm(a:Tensor, b:Tensor):
  np.testing.assert_array_equal(a.matmul(b, dtype=dtypes.int32).numpy(), a.numpy().astype(np.int32) @ b.numpy().astype(np.int32))

# *** what the renderer makes of a kernel, as values of tinygrad: the C and the names in it can change ***

def programs(t:Tensor) -> list[UOp]:  # t counts as calculated after this
  ren = Device.renderer_for(Device.DEFAULT)
  assert isinstance(ren, ESP32S3Renderer)
  return [to_program(c.body, ren) for c in t.schedule_linear().src]
def program(t:Tensor) -> UOp: return programs(t)[-1]
def code(prg:UOp) -> str: return prg.src[2].arg
# the assembly in it, each statement as one string
def statements(src:str) -> list[tuple[str, str]]:
  return re.findall(r'__asm__\s*(?:volatile)?\s*\(\s*"((?:[^"\\]|\\.)*)"([^;]*)\);', re.sub(r'"\s*\n\s*"', "", src))
# a branch is a loop with one step or none, and a loop of the hardware has no branch
def loops(prg:UOp) -> list[int]:
  no_branch = {u.src[1] for u in prg.src[1].src if _native(u) == esp32s3._LOOP_DONE}
  return [int(u.vmax)+1 for u in prg.src[1].src if u.op is Ops.RANGE and u.vmax > 0 and u not in no_branch]
def instructions(prg:UOp) -> set[str]:  # its vector instructions, and if it has a clamp
  return {x.name if isinstance(x, PIEOps) else "clamp" for u in prg.src[0].toposort() if (x:=_native(u)) is not None}
def macs(prg:UOp) -> set[str]: return {x.removesuffix("_ROW") for x in instructions(prg)} & {"AMAC", "QMAC", "QSMAC"}
def optimized(body:UOp) -> Scheduler: return optimize_scheduler(Scheduler(body, Device.renderer_for(Device.DEFAULT)))

class TestCodegen(unittest.TestCase):
  """the code of a kernel, without a device"""
  def setUp(self): self.enterContext(Context(DEV="NULL:ESP32S3"))

  def test_patterns_compile_fast(self):
    # every process compiles these on first use, BEAM's worker processes included (each candidate has a 10 s budget there). A pattern compiles to
    # every order of its commutative operands: one with 14 such nodes, the full round(), took 4.7 s
    def orders(p:UPat) -> int:
      if p.src is None: return 1
      if isinstance(p.src[0], itertools.repeat): return orders(next(p.src[0]))
      return sum(map(orders, p.src[0])) if p.is_any else sum(prod(map(orders, srcs)) for srcs in p.src)
    pats = [p for o in (ESP32S3Renderer, esp32s3) for pm in vars(o).values() if isinstance(pm, PatternMatcher) for p, _ in pm.patterns]
    self.assertGreater(len(ours:=[p for p in pats if p.location[0] == esp32s3.__file__]), 10)
    for p in ours: self.assertLess(orders(p), 100, f"the pattern at {p.location} has too many orders")

  def test_target(self):
    # the results of BEAM are not the same for QEMU and the chip, and for one core and two
    from test.mockgpu.esp32s3.qemu import MOCKS
    self.assertEqual([MOCKS["ESP32S3Renderer"](Target("ESP32S3", "", f"xtensa-lx7-pie{cores}", interface=iface)).suffix
                      for cores, iface in (("", ""), (",1c", ""), ("", "MOCK"))], ["2c", "1c", "MOCK_2c"])
    # a typo does not mean two cores
    for arch in ("1c", "xtensa-lx7-pie,1C", "xtensa-lx7-pie, 1c", "xtensa-lx7-pie,1core"):
      with self.assertRaisesRegex(RuntimeError, "only supports xtensa-lx7-pie"): ESP32S3Renderer(Target("ESP32S3", "ESP32S3", arch))

  def test_null_without_ops_import(self):
    """DEV=NULL:ESP32S3 and subclasses overriding __init__ still get PIE heuristics without importing ops_esp32s3"""
    import os, pathlib, subprocess, sys
    script = (
      "import sys\n"
      "from tinygrad import Tensor, dtypes\n"
      "from tinygrad.codegen import to_program\n"
      "from tinygrad.helpers import Target\n"
      "from tinygrad.renderer import Compiler\n"
      "from tinygrad.renderer.esp32s3 import ESP32S3Renderer\n"
      "ast = (Tensor.empty(8, 16, dtype=dtypes.int8).matmul(Tensor.empty(16, 32, dtype=dtypes.int8), dtype=dtypes.int32) >> 6)"
      ".clip(-128, 127).cast(dtypes.int8).schedule_linear().src[0].body\n"
      "class Custom(ESP32S3Renderer):\n"
      "  def __init__(self, target): self.target, self.global_max, self.compiler = target, (1, 0, 0), Compiler()\n"
      "for ren in (ESP32S3Renderer(Target('NULL', 'ESP32S3')), Custom(Target('NULL', 'ESP32S3'))):\n"
      "  src = to_program(ast, ren).src[2].arg\n"
      "  assert 'ee.vmulas.s8.qacc' in src or 'ee.vsmulas.s8.qacc' in src\n"
      "assert 'tinygrad.runtime.ops_esp32s3' not in sys.modules\n"
    )
    env = {**os.environ, "DEV": "NULL:ESP32S3", "PYTHONPATH": str(pathlib.Path(__file__).resolve().parents[3]), "CACHELEVEL": "0"}
    p = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60)
    self.assertEqual(p.returncode, 0, p.stderr)

  def test_cores(self):
    def cores(ast:UOp) -> int: return prod(int(r.vmax)+1 for r in optimized(ast).rngs if r.axis_type is AxisType.GLOBAL)
    def body(t:Tensor) -> UOp: return t.schedule_linear().src[0].body
    self.assertEqual(cores(body(conv(E(1, 10, 10, 32), E(8, 3, 3, 32).permute(0, 3, 1, 2)))), 2)
    self.assertEqual(cores(body(E(16, dt=dtypes.float) + E(16, dt=dtypes.float))), 1)  # to start the second core takes longer
    # both cores would do a store without a loop
    r, (a, b, x) = UOp.range(65536, 0, AxisType.WEAK), [UOp.param(i, dtypes.float32, n) for i, n in enumerate((65536, 1, 65536))]
    stores = a.index(r).store(x.index(r) + 1.0).end(r), b.index(UOp.const(0, dtypes.weakint)).store(UOp.const(1.0, dtypes.float32))
    self.assertEqual([cores(UOp.sink(*s, arg=KernelInfo())) for s in (stores[:1], stores)], [2, 1])

  def test_exact_dot_products(self):
    """an exact sum of products of rows that are consecutive in both operands is one instruction for all of its vectors, with a loop of the hardware:
    there are only the loops over the outputs, for each of the two cores"""
    i16, i32 = dtypes.int16, dtypes.int32
    for name, t, want in (
        ("matmul", E(8, 32).matmul(E(12, 32).T, dtype=i32), [8, 12]), ("one row", E(1, 32).matmul(E(12, 32).T, dtype=i32), [12]),
        ("long row", E(512).matmul(E(128, 512).T, dtype=i32), [64]), ("one vector", E(16).matmul(E(16), dtype=i32), []),
        ("one product", E(1024).matmul(E(1024), dtype=i32), []), ("int16", E(6, 24, dt=i16).matmul(E(10, 24, dt=i16).T, dtype=i32), [6, 10]),
        # the gate is read from memory, it is not the pointer. The products are in a branch
        ("gate", E(4, 1, dt=dtypes.bool).where(E(4, 32), 0).matmul(E(8, 32).T, dtype=i32), [4, 8])):
      with self.subTest(name):
        prg = program(t)
        self.assertIn("ee.vmulas.s16.accx" if name == "int16" else "ee.vmulas.s8.accx", code(prg))
        self.assertEqual((loops(prg), macs(prg)), (want, {"AMAC"}))

  def test_padded_conv(self):
    """No loop goes over the channels or the kernel one by one. Border columns are cut out so interior steps have no padding conditions. If the sum
    fits in QACC (e.g. 3 input channels) each value of the image is multiplied with a register of weights, larger sums stay on 40-bit AMAC, without
    a carry"""
    def layer(x:Tensor, co:int) -> Tensor:  # the cast to int32 comes before the pad, as in conv(x.int(), padding=1)
      return conv(x.int(), E(co, 3, 3, x.shape[3]).permute(0, 3, 1, 2), 0).rshift(8).clamp(-128, 127).cast(dtypes.int8)
    def one() -> Tensor: return layer(E(1, 10, 10, 32), 16)
    for name, prgs, copies, want, mac in (
      ("pad", programs(conv(E(1, 10, 10, 32), E(8, 3, 3, 32).permute(0, 3, 1, 2)).contiguous()), [], [[5, 8, 8, 8, 8]], [{"AMAC"}]),
      ("cast and pad", programs(one()), [], [first:=[5, 16, 8, 16, 16]], [{"AMAC"}]),
      ("3ch pad", programs(layer(E(1, 10, 10, 3), 16)), [[27]], [[5, 8]], [{"QMAC", "QSMAC"}]),
      ("two", programs(layer(one(), 32)), [], [first, [10, 16, 8, 16, 16]], [{"AMAC"}, {"AMAC"}])):
      with self.subTest(name):
        self.assertEqual([loops(p) for p in prgs], copies + want)
        self.assertEqual([macs(p) for p in prgs], [set()]*len(copies) + mac)

  def test_joined_input_of_a_sum(self):
    """each part of a joined output is a store of its own. If the input of a sum is joined, the weights are read once for all parts"""
    w, parts = E(32, 32), [E(4, 32) for _ in range(3)]
    def fc(x:Tensor) -> Tensor: return ((x.int().matmul(w.int()) + 64) >> 7).clip(-128, 127).cast(dtypes.int8)
    self.assertEqual(len(programs(fc(Tensor.cat(*parts)))), 1)
    self.assertEqual(len(programs(Tensor.cat(*[fc(x) for x in parts]))), 3)

  def test_more_products_than_an_accumulator_holds(self):
    """a lane of 20 bits holds 31 products of any int8 values. The next ones are added up after it was read, with the same instructions"""
    y = E(1, 8, 8, 16).permute(0, 3, 1, 2).int().conv2d(E(16, 1, 7, 7).int(), groups=16).permute(0, 2, 3, 1).contiguous()
    src = code(programs(y)[-1])
    self.assertEqual([src.count("  __pie_qread_20("), src.count("ee.vzip")], [2, 0])

  def test_sums_that_are_stored_as_int32(self):
    """one instruction reads 16 sums as int8, none reads them as int32. Then the sums are made one by one, each of them is read by one"""
    x, w = E(1, 8, 8, 16).permute(0, 3, 1, 2).int(), E(16, 16, 1, 3).int()
    for narrow in (False, True):
      y = x.conv2d(w)
      if narrow: y = ((y + 64) >> 7).clip(-128, 127).cast(dtypes.int8)
      src = code(programs(y.permute(0, 2, 3, 1).contiguous())[-1])
      with self.subTest(narrow=narrow): self.assertEqual(["ee.vmulas.s8.accx" in src, "__pie_qread_" in src], [not narrow, False])

  def test_names_without_the_range_of_the_values(self):
    """An export knows the smallest and the largest weight of a layer. Layers that differ in nothing else are one function: GCC puts two with the same
    machine code together, and the audit does not find the second one"""
    y = E(1, 8, 8, 32).int().permute(0, 3, 1, 2).conv2d(E(32, 1, 1, 32).permute(0, 3, 1, 2), E(32, dt=dtypes.int32))
    body = ((y + 32) >> 6).clip(-128, 127).cast(dtypes.int8).permute(0, 2, 3, 1).contiguous().schedule_linear().src[-1].body
    def with_range(n:int) -> UOp:
      return body.substitute({p: p.replace(arg=replace(p.arg, vmin_vmax=(-n, n))) for p in body.toposort() if p.op is Ops.PARAM and p.arg.slot})
    self.assertEqual(len({re.sub(r"\br_\w+", "", code(to_program(with_range(n), Device["NULL"].renderer))) for n in (100, 101, 102)}), 1)

  def test_floor_and_round_with_a_clamp(self):
    x = E(16, dt=dtypes.float)
    for t, op in ((x.add(0.5).floor().clip(-128, 127), "floor.s"), (x.round().add(-10).clip(-128, 127), "round.s")):
      self.assertIn(op, code(prg:=program(t.cast(dtypes.int8))))
      self.assertEqual(instructions(prg), {"clamp"})
    self.assertEqual(instructions(program(x + x)), set())

  def _kernels(self) -> dict[str, Tensor]:
    """what once did not compile, and what reaches every kind of helper that is made for certain numbers"""
    f, i16, i32 = E(16, dt=dtypes.float), dtypes.int16, dtypes.int32
    def n() -> UOp: return Variable("k", 1, 32).bind(16)
    def req(y:Tensor, dt=dtypes.int8, shift=6) -> Tensor: return (y >> shift).clip(dt.min, dt.max).cast(dt)
    ret = {"no libm": f.exp2() + f.log2() + f.sin() + f.sqrt() + f.trunc(), "half": E(16, dt=dtypes.half) * 2.0 + 1.0,
           "int64": E(8, dt=dtypes.int64) + E(8, dt=dtypes.int64),
           "variable": E(4, 32)[:, :n()].matmul(E(32, 8)[:n(), :], dtype=i32),
           "inf": f.floor().clip(-128.0, float("inf")).cast(dtypes.int8), "nan": f.floor().clip(float("nan"), 127.0).cast(dtypes.int8),
           "floor": f.floor().clip(-128, 127).cast(dtypes.int8), "round": f.round().clip(-5, 90).cast(dtypes.int8),
           "pad": conv(E(1, 10, 10, 32), E(8, 3, 3, 32).permute(0, 3, 1, 2)), "cut": req(E(4, 1024).matmul(E(1024, 32), dtype=i32), shift=9)}
    for dt, acc, n in (dtypes.int8, i32, 16), (i16, dtypes.int64, 8):  # n: the lanes of a vector
      def times(a:Tensor, *w:int) -> Tensor: return req(a.matmul(E(*w, dt=dt), dtype=acc), dt)
      ret |= {f"{name} {dt.name}": t for name, t in (
        ("dot", E(8, 32, dt=dt).matmul(E(12, 32, dt=dt).T, dtype=i32)), ("cores", E(7, 7, 128, dt=dt).matmul(E(15, 128, dt=dt).T, dtype=i32)),
        ("row", times(E(20, 16, dt=dt), 16, n)), ("long row", times(E(20, 64, dt=dt), 64, n)),
        ("any address", times(E(20, 64, dt=dt)[:, 1:18], 17, n)),
        ("column", times(E(16, 20, dt=dt).T, 16, n)), ("taps", req((E(9, 32, dt=dt).cast(acc) * E(9, 32, dt=dt).cast(acc)).sum(0), dt)))}
    return ret

  @needs_gcc
  def test_kernels_compile(self):
    with Context(DEV="ESP32S3::xtensa-lx7-pie"):
      for name, t in self._kernels().items():  # nothing but libgcc and libc is linked: a call of libm is an error
        with self.subTest(name): self.assertGreater(len(program(t).src[3].arg), 0)

  @needs_gcc
  def test_disassembly(self):
    """what DEBUG=7 and VIZ show of a kernel that stays C, nothing calls it"""
    prg = program(E(8, 32).matmul(E(8, 32).T, dtype=dtypes.int32))
    self.assertEqual(prg.src[3].arg, code(prg).encode())
    with redirect_stdout(out:=io.StringIO()): Device.renderer_for(Device.DEFAULT).compiler.disassemble(prg.src[3].arg)
    self.assertRegex(out.getvalue(), rf"<{prg.src[0].arg.function_name}>:\n(.*\n)*.*ee\.vmulas\.s8\.accx")

  def test_helpers_do_not_move_the_stack_pointer(self):
    """the compiler can give any pointer that is only an input in the stack pointer. If the helper moves it, an interrupt overwrites the stack"""
    kernels = [*self._kernels().values(), conv(E(1, 10, 10, 32), E(8, 3, 3, 32).permute(0, 3, 1, 2)),
               E(8, 512).matmul(E(512, 32), dtype=dtypes.int32),
               E(4, 128)[:, 3:67].matmul(E(64, 16), dtype=dtypes.int32).rshift(8).clip(-128, 127).cast(dtypes.int8),
               (E(8, 16).matmul(E(16, 32), dtype=dtypes.int32) + 128).rshift(8).clip(-128, 127).cast(dtypes.int8)]
    srcs, found, blocks = [code(p) for t in kernels for p in programs(t)], 0, 0
    self.assertTrue(any("ee.st.qacc_l.l.128.ip %0" in src for src in srcs))  # the helper that reads qacc moves a pointer
    for src in dict.fromkeys(srcs):
      asm = statements(src)
      self.assertEqual(len(asm), src.count("__asm__"), "an asm block that this test does not see")
      blocks += len(asm)
      for lines, operands in asm:
        named = re.findall(r'(?:\[(\w+)\]\s*)?"([^"]+)"\s*\(', operands)
        kinds = {f"%{i}": k for i, (_, k) in enumerate(named)} | {f"%[{n}]": k for n, k in named if n}
        for line in filter(None, lines.split("\\n")):
          op, *args = re.split(r"[ ,]+", line.strip())
          for i, a in enumerate(args):
            if a[0] != "%" or not (op.startswith("addi") and i == 0 or re.search(r"\.(xp|incp)\b", op) or ".ip" in op and args[i+1] != "0"): continue
            self.assertRegex(kinds[a], r"[+=a]", f"{line} in {lines}")
            found += 1
            break
    self.assertGreater(found, 50)

  def test_output_of_vector_code(self):
    """nothing but the calls writes the output of such a kernel. It is one of the outputs of the program all the same"""
    prg = program(E(8, 32, 16).maximum(3))
    self.assertIn("ee.vmax.s8", code(prg))
    self.assertIn(0, prg.arg.outs)

  def test_same_code_in_every_process(self):
    """the linearizer sorts by the text of the slots: with numbers of the process, 9 and 10, two vectors change places. In a process of its own
    a kernel always gets the same numbers: only other numbers show it"""
    body = ((E(8, 32, 16).int() * 37 + 500) >> 6).clamp(-128, 127).cast(dtypes.int8).schedule_linear().src[0].body
    srcs = set()
    for i in range(12):  # to_program remembers the first one
      with patch.object(UOp, "unique_num", itertools.count(10**9 - i)): srcs.add(code(do_to_program(body, Device["NULL"].renderer)))
    self.assertEqual(len(srcs), 1)

  def test_beam_has_vectors_and_cores(self):
    """a step of 16 and one for each core are actions of BEAM. Which one is the fastest is not tested: QEMU needs much longer for vector code"""
    ren = Device["NULL"].renderer
    for t, tokens in (((E(8, 16).matmul(E(16, 32), dtype=dtypes.int32) >> 6).clip(-128, 127).cast(dtypes.int8),
                       ("ee.vmulas.s8.qacc", "ee.vsmulas.s8.qacc")),
                      (E(64, 256).matmul(E(64, 256).T, dtype=dtypes.int32), ("__gidx0",))):
      k = Scheduler(t.schedule_linear().src[0].body, ren)
      ours, *actions = [code(to_program(x.get_optimized_ast(), ren)) for x in (optimize_scheduler(k), *get_kernel_actions(k).values())]
      self.assertTrue(any(tok in ours for tok in tokens))
      self.assertTrue(any(any(tok in a for tok in tokens) for a in actions))

  def test_widened_value_is_stored_narrow(self):
    """lossless cast staging applies to vector_bytes backends without changing official NULL/CPU staging"""
    with Context(SCACHE=0):
      x = Tensor.empty(8, 16, dtype=dtypes.int32).sum(1).clamp(-128, 127)
      for small, wide, stored in ((dtypes.int8, dtypes.int32, dtypes.int8), (dtypes.uint8, dtypes.int8, dtypes.int8)):
        y = x.cast(small).cast(wide)
        linear = (y.reshape(8, 1) * Tensor.empty(8, 32, dtype=dtypes.int32)).sum(1).schedule_linear()
        self.assertEqual(linear.src[0].src[1].dtype, stored)
      with Context(DEV="NULL"):
        y = Tensor.empty(8, 16, dtype=dtypes.int32).sum(1).clamp(-128, 127).cast(dtypes.int8).cast(dtypes.int32)
        self.assertEqual((y.reshape(8, 1) * Tensor.empty(8, 32, dtype=dtypes.int32)).sum(1).schedule_linear().src[0].src[1].dtype, dtypes.int32)

  def test_optimizer_replay_and_single_src_range(self):
    """optimize_esp32s3 replays cleanly via applied_opts without mutating dtypes, and a loop has one size"""
    for t in (E(4, 64).matmul(E(64, 16), dtype=dtypes.int16), E(5, 16).sum(0, dtype=dtypes.int8)):
      body = t.schedule_linear().src[-1].body
      k = optimized(body)
      k2 = Scheduler(body, Device.renderer_for(Device.DEFAULT))
      for opt in k.applied_opts: k2.apply_opt(opt)
      self.assertEqual(k.ast, k2.ast)
    for pixels in (100, 4, 800):
      y = (E(pixels, 256).reshape(-1, 1, 256, 1).int() * E(9, 256, 16).reshape(1, 9, 256, 16)).sum(2)
      prg = program(((y + 256) >> 9).clip(-128, 127).cast(dtypes.int8))
      self.assertTrue(all(len(u.src) == 1 for u in prg.src[1].src if u.op is Ops.RANGE))

  def test_vldx_memory_clobber_and_tail(self):
    """VLDX has a memory barrier; rows that end or begin between two registers are loaded and stored with no memcpy/memset"""
    lut_src = code(program(lookup(E(256), E(4, 16).bitcast(dtypes.uint8))))
    self.assertTrue(tables:=[operands for lines, operands in statements(lut_src) if "ee.ldxq.32" in lines])
    for operands in tables: self.assertTrue(operands.endswith(': "memory"'), operands)
    tail_src = code(program((E(3, 37)[:, 8:].int() * 2).clip(-128, 127).cast(dtypes.int8)))
    self.assertIn("ee.src.q", tail_src)
    self.assertNotRegex(tail_src, r"for \(int _k=0;")
    vldg_src = code(program((E(3, 20).int() + E(3, 20).int()).clip(-128, 127).cast(dtypes.int8)))
    self.assertNotRegex(vldg_src, r"for \(int _k=0;")
    if _xtensa_gcc() is not None:
      for src in (tail_src, vldg_src):
        elf = ESP32S3Compiler().link(src, "-fkeep-static-functions -Wl,--no-gc-sections")
        self.assertNotIn(b"memcpy", elf)
        self.assertNotIn(b"memset", elf)

@needs_device
class TestValues(unittest.TestCase):
  """what the vector code calculates. test/runtime/test_ops.py has the operations, here are the cases that this code tells apart"""
  def test_rows(self):
    rng = np.random.default_rng(3)
    def I(*s, hi=128, dt=np.int8): return rng.integers(-hi, hi, s, dtype=dt)
    # rows that are no multiple of 16 bytes, one at a time and unrolled together, consecutive in memory and strided (incl. n=1 odd m)
    for k, n in [(16, 1), (16, 3), (16, 5), (20, 7), (24, 16), (27, 12), (80, 24), (400, 5)]:
      with self.subTest(k=k, n=n):
        a, b = I(3, k), I(n, k)
        assert_mm(Tensor(a), Tensor(b).T)
        assert_mm(Tensor(a[0]), Tensor(b).T)
        assert_mm(Tensor(a), Tensor(b.T.copy()))
    for k, n in [(24, 16), (128, 32)]: assert_mm(Tensor(I(k, hi=3000, dt=np.int16)), Tensor(I(n, k, hi=3000, dt=np.int16)).T)
    assert_mm(Tensor(I(1024)), Tensor(I(1024)))
    # a slice that is not aligned
    x, w = I(35), I(16, 32)
    assert_mm(Tensor(x)[1:33], Tensor(w).T)
    assert_mm(Tensor(x).realize()[1:33].contiguous(), Tensor(w).T)
    # an odd number of rows, for two cores
    assert_mm(Tensor(I(7, 7, 128, hi=32)), Tensor(I(15, 128, hi=32)).T)
    # with a bias, that is the same for all rows
    for dt, shapes in (np.int8, [(4, 16, 4), (8, 32, 12), (5, 48, 7)]), (np.int16, [(4, 8, 4), (6, 24, 10), (3, 16, 5)]):
      for m, k, n in shapes:
        a, b, bias = I(m, k, hi=100, dt=dt), I(k, n, hi=100, dt=dt), I(n, hi=50, dt=np.int32)
        np.testing.assert_array_equal((Tensor(a).matmul(Tensor(b), dtype=dtypes.int32) + Tensor(bias)).numpy(), a.astype(np.int32) @ b + bias)

  def test_rows_at_any_address(self):
    """with numbers of channels that are no multiple of 8"""
    rng = np.random.default_rng(7)
    for dt in (np.int8, np.int16):
      for c, off in itertools.product((3, 7, 11, 17, 33, 45, 49, 51), (0, 1, 13)):
        with self.subTest(dt=dt.__name__, c=c, off=off):
          x, w = rng.integers(-128, 128, (20, 64), dtype=dt), rng.integers(-60, 60, (c, 16), dtype=dt)
          out = (Tensor(x)[:, off:off+c].int() @ Tensor(w).int() >> 9).clip(-128, 127).cast(Tensor(x).dtype)
          np.testing.assert_array_equal(out.numpy(), np.clip((x[:, off:off+c].astype(np.int32) @ w.astype(np.int32)) >> 9, -128, 127))

  def test_padded_convs(self):
    """int8 NHWC 3x3 convs padded with a zero point: vectors in runs of 6 and less, an odd number of them in one group and an odd number of rows,
    several groups and window loops, and 3 input channels (27 values packed into 2 vectors) for 1 or more loops of rows"""
    rng = np.random.default_rng(7)
    for h, w, ci, co, stride, pad in [
      (7, 5, 32, 4, 1, -110), (6, 6, 16, 3, 2, -128), (4, 5, 80, 32, 1, -110), (4, 4, 128, 16, 1, 5), (3, 3, 16, 7, 1, 0), (4, 4, 51, 16, 1, 5),
      (8, 7, 3, 16, 2, -128), (5, 6, 3, 32, 1, -128), (5, 4, 3, 5, 1, 7), (6, 6, 3, 12, 1, -110), (6, 5, 2, 16, 1, -1),
    ]:
      with self.subTest(h=h, w=w, ci=ci, co=co, stride=stride, pad=pad):
        x, k = rng.integers(-128, 128, (1, h, w, ci), dtype=np.int8), rng.integers(-128, 128, (co, 3, 3, ci), dtype=np.int8)
        np.testing.assert_array_equal(conv(Tensor(x), Tensor(k).permute(0, 3, 1, 2), pad, stride=stride).numpy(), conv_ref(x, k, pad, stride))
    # padded after the cast to int32, with a value that is an int8 and one that is not
    x, k = rng.integers(-128, 128, (1, 6, 6, 16), dtype=np.int8), rng.integers(-128, 128, (16, 3, 3, 16), dtype=np.int8)
    for pad in (0, 100, 200):
      with self.subTest("after the cast", pad=pad):
        np.testing.assert_array_equal(conv(Tensor(x).int(), Tensor(k).permute(0, 3, 1, 2), pad).numpy(), conv_ref(x, k, pad))
    # a window that is larger than the image: no output has all of it inside
    x, k = rng.integers(-128, 128, (4, 4, 16), dtype=np.int8), rng.integers(-128, 128, (7, 7, 16), dtype=np.int8)
    out = Tensor(x[None]).int().permute(0, 3, 1, 2).conv2d(Tensor(k).permute(2, 0, 1).unsqueeze(1), groups=16, padding=3).permute(0, 2, 3, 1)
    xp = np.pad(x.astype(int), ((3, 3), (3, 3), (0, 0)))
    ref = np.array([[(xp[i:i+7, j:j+7] * k.astype(int)).sum((0, 1)) for j in range(4)] for i in range(4)])
    np.testing.assert_array_equal((out >> 9).clip(-128, 127).cast(dtypes.int8).numpy()[0], np.clip(ref >> 9, -128, 127))

  def test_a_bound_that_is_always_true(self):
    """a cumulative sum in two levels: the loop of a sum has a condition that all of its steps fulfill"""
    x = np.arange(1022, dtype=np.float32)
    np.testing.assert_array_equal(Tensor(x).cumsum().numpy(), x.cumsum())

  def test_gates(self):
    """an operand that is something else in a part of the rows"""
    rng = np.random.default_rng(7)
    a, w = rng.integers(-64, 64, (4, 32), dtype=np.int8), rng.integers(-64, 64, (8, 32), dtype=np.int8)
    m, c = np.array([[True], [False], [True], [False]]), np.array([[True], [True], [False], [False]])
    assert_mm(Tensor(m).where(Tensor(a), 0), Tensor(w).T)
    # two bool buffers are one gate, with a pad value on either side; two pad values are not
    for p0, p1 in [(0, 0), (5, 5), (5, 0)]:
      for got, ref in [(Tensor(m).where(Tensor(c).where(Tensor(a), p1), p0), np.where(m, np.where(c, a, p1), p0)),
                       (Tensor(m).where(p0, Tensor(c).where(Tensor(a), p1)), np.where(m, p0, np.where(c, a, p1)))]:
        np.testing.assert_array_equal(got.cast(dtypes.int8).matmul(Tensor(w).T, dtype=dtypes.int32).numpy(), ref.astype(np.int32) @ w.T)
    # a choice between two buffers is not a gate with a pad value
    x, y, w = [rng.integers(-64, 64, s, dtype=np.int8) for s in ((40, 64), (40, 64), (12, 64))]
    assert_mm(Tensor(np.arange(40).reshape(40, 1) % 3 == 0).where(Tensor(x), Tensor(y)), Tensor(w).T)
    # an int16 pad value whose two bytes differ
    x, w = rng.integers(-3000, 3000, (30, 32), dtype=np.int16), rng.integers(-3000, 3000, (12, 32), dtype=np.int16)
    assert_mm(Tensor(x).pad(((1, 1), (0, 0)), value=300), Tensor(w).T)
    # both operands are padded with a value
    a, b = rng.integers(-128, 128, (2, 64), dtype=np.int8)
    assert_mm(Tensor(a).pad(((16, 16),), value=3), Tensor(b).pad(((0, 32),), value=-5))

  def test_sums(self):
    """over the image, over windows, from an address that is not aligned, and too many values for a lane"""
    rng = np.random.default_rng(7)
    x, many = rng.integers(-128, 128, (12, 16, 32), dtype=np.int8), np.full((5000, 16), -128, dtype=np.int8)
    x[:, :, :3] = [-128, 127, 0]
    for f in (lambda x: x.sum((0, 1)), lambda x: x.reshape(3, 4, 4, 4, 32).sum((1, 3)), lambda x: x.reshape(48, 128)[:, 5:101].sum(0)):
      np.testing.assert_array_equal(f(Tensor(x).int()).numpy(), f(x.astype(np.int32)))
    np.testing.assert_array_equal(Tensor(many).int().sum(0).numpy(), many.astype(np.int32).sum(0))
    # of values that are calculated, few and too many to store them
    for n, k, lo in ((64, 32, 0), (200, 16, -128)):
      a, w = rng.integers(-32, 32, (n, k), dtype=np.int8), rng.integers(-32, 32, (k, 32), dtype=np.int8)
      out = (Tensor(a).matmul(Tensor(w), dtype=dtypes.int32) >> 6).clip(lo, 127).cast(dtypes.int8).int().sum(0)
      np.testing.assert_array_equal(out.numpy(), np.clip((a.astype(np.int32) @ w) >> 6, lo, 127).sum(0))
    # one that is clamped to int16 in a kernel with int8 vectors
    a, w = rng.integers(-100, 100, (32, 24), dtype=np.int8), rng.integers(-100, 100, (24, 32), dtype=np.int8)
    for lo, hi in ((-32768, 32767), (-128, 127)):
      out = (Tensor(a).matmul(Tensor(w), dtype=dtypes.int32) >> 3).clip(lo, hi).sum(0)
      np.testing.assert_array_equal(out.numpy(), np.clip((a.astype(int) @ w) >> 3, lo, hi).sum(0), err_msg=f"clamp {lo} {hi}")

  def test_same_float_sum_every_time(self):
    """a loop can go backwards every second time, but float sums have other last bits then. The lengths are loops of up to 4096 steps"""
    rng = np.random.default_rng(0)
    x, y, z = [Tensor(rng.normal(size=s).astype(np.float32)).realize() for s in ((16384,), (128, 128), (2, 12288))]
    for f in (lambda: x.sum(), lambda: y.sum(), lambda: (z[0]*z[1]).sum()):
      jit = TinyJit(lambda f=f: f().realize())
      self.assertEqual(len({jit().item() for _ in range(5)}), 1)

  def test_rounding(self):
    # ties, signed zero, the 2^22..2^23 range, large ones, inf, nan
    x = np.array([-3.5, -2.5, -1.5, -0.5, -0.25, -0.0, 0.0, 0.25, 0.5, 1.5, 1.9, -1.9, 2.5, 3.5, 0.49999997, -0.49999997, 2.5000002,
                  4194303.5, -4194304.5, 6291455.5, 8388607.0, 8388608.0, 1e9, -1e9, np.inf, -np.inf, np.nan], dtype=np.float32)
    rng = np.random.default_rng(7)
    x = np.concatenate([x, (rng.standard_normal(4096) * 1000).astype(np.float32), rng.integers(-2000, 2000, 4096).astype(np.float32) / 4])
    for name in ("trunc", "floor", "round"): np.testing.assert_array_equal(getattr(Tensor(x), name)().numpy(), getattr(np, name)(x), name)
    self.assertEqual(np.signbit(Tensor(x[5:7]).trunc().numpy()).tolist(), [True, False])
    # and floor.s and round.s with clamps
    x = x[~np.isnan(x)]
    for lo, hi, dt in ((-128, 127, dtypes.int8), (-32768, 32767, dtypes.int16), (-5, 90, dtypes.int16), (0, 255, dtypes.uint8)):
      with self.subTest(lo=lo, hi=hi):
        np.testing.assert_array_equal(Tensor(x).add(0.5).floor().clip(lo, hi).cast(dt).numpy(), np.clip(np.floor(x + np.float32(0.5)), lo, hi))
        for zp in (0, -10, 128):
          np.testing.assert_array_equal(Tensor(x).round().add(zp).clip(lo, hi).cast(dt).numpy(), np.clip(np.round(x) + zp, lo, hi))

  def test_emulated_dtypes(self):
    for dt, x, y in ((dtypes.half, [1.5, -2.25, 0.0, 4.0], [2.0, -5.5, -1.0, 7.0]), (dtypes.bfloat16, [1.5, -2.0, 0.5, 4.0], [2.0, -5.0, 0.0, 7.0]),
                     (dtypes.fp8e4m3, [1.0, -2.0, 4.0, 0.5], [1.0, -5.0, 7.0, 0.0])):
      with self.subTest(dt.name): self.assertEqual((Tensor(x, dtype=dt) * 2.0 - 1.0).float().tolist(), y)
    a, b = np.array([10**12, -10**12, 42], dtype=np.int64), np.array([123456789, 10**12, -42], dtype=np.int64)
    np.testing.assert_array_equal((Tensor(a) + Tensor(b)).numpy(), a + b)

  def test_variables(self):
    def n(name:str, val:int, most:int) -> UOp: return Variable(name, 1, most).bind(val)
    self.assertEqual((Tensor([1.0, 2.0, 3.0, 4.0]).realize() * n("s", 3, 10)).tolist(), [3.0, 6.0, 9.0, 12.0])
    self.assertEqual(Tensor.ones(4, 10).contiguous().realize()[:, :n("n", 3, 10)].sum(axis=1).tolist(), [3, 3, 3, 3])
    rng, k = np.random.default_rng(7), n("k", 16, 32)
    a, b = rng.integers(-64, 64, (4, 32), dtype=np.int8), rng.integers(-64, 64, (32, 8), dtype=np.int8)
    np.testing.assert_array_equal(Tensor(a).realize()[:, :k].matmul(Tensor(b).realize()[:k, :], dtype=dtypes.int32).numpy(),
                                  a[:, :16].astype(np.int32) @ b[:16, :])

  def test_beam(self):
    a, w = np.random.default_rng(0).integers(-20, 20, (2, 32, 32), dtype=np.int8)
    with Context(BEAM=1, IGNORE_BEAM_CACHE=1):
      out = (Tensor(a).matmul(Tensor(w), dtype=dtypes.int32) >> 6).clip(-128, 127).cast(dtypes.int8).numpy()
    np.testing.assert_array_equal(out, np.clip((a.astype(int) @ w) >> 6, -128, 127))

  def test_tables(self):
    rng = np.random.default_rng(0)
    x, table = rng.integers(-128, 128, (4, 16), dtype=np.int8), rng.integers(-30000, 30000, (256,), dtype=np.int16)
    np.testing.assert_array_equal(Tensor(table)[Tensor(x).bitcast(dtypes.uint8)].numpy(), table[x.view(np.uint8)])
    # one for every 32 int16 values, from the smallest to the largest one
    x, table = np.linspace(-32768, 32767, 64).astype(np.int16), rng.integers(-32768, 32768, (2049,), dtype=np.int16)
    xt, tt = Tensor(x).realize(), Tensor(table).realize()
    def f() -> Tensor: return tt[(xt.int() + 32784) >> 5]
    self.assertIn("ee.ldxq.32", code(program(f())))
    np.testing.assert_array_equal(f().numpy(), table[(x.astype(int) + 32784) >> 5])

  def test_int8_and_uint8_as_int16(self):
    """the values of a table and of memory, and uint8 values between int16 values"""
    rng = np.random.default_rng(0)
    x, a, b = rng.integers(-128, 128, (4, 16), dtype=np.int8), *rng.integers(-3000, 3000, (2, 4, 16), dtype=np.int16)
    table, u = rng.integers(-128, 128, (256,), dtype=np.int8), x.view(np.uint8)
    xt, at, bt, tt = [Tensor(v).realize() for v in (x, a, b, table)]
    np.testing.assert_array_equal((xt.bitcast(dtypes.uint8) < 100).where(at, bt).numpy(), np.where(u < 100, a, b))
    ut = xt.bitcast(dtypes.uint8).contiguous().realize()
    def f() -> Tensor: return xt.int().lshift(8).cast(dtypes.int16).cat(tt[ut].int().lshift(8).cast(dtypes.int16), (ut < 200).where(at, bt), dim=1)
    self.assertIn("ee.ldxq.32", "".join(map(code, programs(f()))))  # each part is a kernel
    want = np.concatenate([x.astype(np.int16) * 256, table.astype(np.int16)[u] * 256, np.where(u < 200, a, b)], 1)
    np.testing.assert_array_equal(f().numpy(), want)

  def test_factors_that_are_not_int8(self):
    x = np.random.default_rng(0).integers(-128, 128, (4, 16), dtype=np.int8)
    for c in (-128, -129, -200, 200):
      out = ((Tensor(x).int() * c) >> 8).clip(-128, 127).cast(dtypes.int8)
      np.testing.assert_array_equal(out.numpy(), np.clip((x.astype(int) * c) >> 8, -128, 127), err_msg=f"factor {c}")

  def test_lanes_of_a_factor(self):
    """every lane has its own values of both factors, but only those of the weights are consecutive in memory"""
    rng = np.random.default_rng(0)
    for dt, shift in ((np.int8, 7), (np.int16, 14)):
      w, by_lane, half = [rng.integers(np.iinfo(dt).min, np.iinfo(dt).max, s, dtype=dt) for s in ((8, 16), (16, 8), (2, 8, 8))]
      wt, xt, (p, q) = Tensor(w).realize(), Tensor(by_lane).realize(), [Tensor(x).realize() for x in half]
      for name, a, want in (("far apart", xt.T, by_lane.T), ("two buffers", p.cat(q, dim=1), np.concatenate(half, 1)),
                            ("padding", p.pad(((0, 0), (0, 8))), np.pad(half[0], ((0, 0), (0, 8)))),
                            ("padding before", p.pad(((0, 0), (8, 0))), np.pad(half[0], ((0, 0), (8, 0))))):
        with self.subTest(name, dt=dt.__name__):
          out = (((a.int() * wt).sum(0) + (1 << shift-1)) >> shift).clip(np.iinfo(dt).min, np.iinfo(dt).max).cast(wt.dtype)
          want = (((want.astype(int) * w).sum(0).astype(np.int32) + (1 << shift-1)) >> shift).clip(np.iinfo(dt).min, np.iinfo(dt).max)
          np.testing.assert_array_equal(out.numpy(), want)

  def test_saturating_sums(self):
    """every value with every value, for each operation of a vector: also those that load the operand of the next one"""
    def clip(x:Tensor) -> Tensor: return x.clip(-128, 127).cast(dtypes.int8)
    x, y = np.repeat(np.arange(-128, 128, dtype=np.int8), 256), np.tile(np.arange(-128, 128, dtype=np.int8), 256)
    z = np.random.default_rng(0).integers(-128, 128, x.size, dtype=np.int8)
    xt, yt, zt = (Tensor(v).realize() for v in (x, y, z))
    for a in (1, -1):
      for b in (1, -1):
        with self.subTest(first=a, second=b):
          def f() -> Tensor: return clip(clip(xt.int() + yt.int() if a > 0 else xt.int() - yt.int()).int() + (zt.int() if b > 0 else -zt.int()))
          self.assertRegex(code(program(f())), r"ee\.v(adds|subs)\.s8")
          np.testing.assert_array_equal(f().numpy(), ((x.astype(int) + a*y.astype(int)).clip(-128, 127) + b*z.astype(int)).clip(-128, 127))

  def test_prelu(self):
    """every value with every factor, for every way to add the half"""
    def prelu(x:Tensor, a:Tensor, shift:int, times:int) -> Tensor:
      neg = ((x.int() * a.int() + (1 << shift-1)) >> shift).clip(-128, 127).cast(dtypes.int8)
      return (x < 0).where(neg, (x.int() * times).clip(-128, 127).cast(dtypes.int8) if times > 1 else x)
    x, a = np.repeat(np.arange(-128, 128, dtype=np.int8), 256), np.tile(np.arange(-128, 128, dtype=np.int8), 256)
    xt, at = Tensor(x).realize(), Tensor(a).realize()
    for shift, times in ((1, 1), (7, 2), (8, 1), (9, 1)):
      with self.subTest(shift=shift, times=times):
        prg = program(prelu(xt, at, shift, times))
        self.assertIn("ee.vcmp.lt.s8", code(prg))
        # for each core one loop over the vectors, the hardware may count it
        counted = [int(n) for n in re.findall(r'\[n\]"r"\((\d+)\)', code(prg))]
        self.assertEqual((loops(prg)+counted)[-1:], [4096 // prg.arg.global_size[0]])
        self.assertTrue(instructions(prg) & {"QMAC", "VMUL"})
        want = np.where(x < 0, (x.astype(int) * a + (1 << shift-1)) >> shift, x.astype(int) * times).clip(-128, 127)
        np.testing.assert_array_equal(prelu(xt, at, shift, times).numpy(), want)

  def test_float_compare(self):
    """there are no vectors of floats: the result has the size of an int32, but not its instruction"""
    x = np.array([0, -0.0, 1.5, -2, np.nan, 0.5, np.inf, -np.inf]*4, np.float32)
    for name, f in {"==": lambda a: a == 0, "<": lambda a: a < 0.5, "!=": lambda a: a != a}.items():
      for dt in (dtypes.int8, dtypes.int16, dtypes.int32):
        with self.subTest(name=name, dt=dt):
          np.testing.assert_array_equal(f(Tensor(x)).cast(dt).numpy(), f(x))
          np.testing.assert_array_equal(f(Tensor(x)).where(Tensor(3, dtype=dt), 2).numpy(), np.where(f(x), 3, 2))

  def test_padding_of_values_that_are_not_stored(self):
    """the steps of an index are looked at where a window has only padding: it has no value there"""
    def f() -> np.ndarray:
      Tensor.manual_seed(0)
      return Tensor.uniform(1, 1, 3, 3).conv2d(Tensor(np.float32([[[[1, 2, 4]]]])), padding=(2, 2, 0, 0), dilation=(1, 2)).numpy()
    with Context(DEV="CPU"): want = f()
    np.testing.assert_allclose(f(), want, rtol=1e-6)

  def test_trunc_of_a_double(self):
    """it keeps the bits that a float does not have"""
    x = np.array([-2.5, 0.3, 16777217.5, 123456789.123, -1e10-0.5, 2.0**52-0.5, 5e18, 1e300, -0.0, np.inf])
    np.testing.assert_array_equal(Tensor(x).trunc().numpy(), np.trunc(x))

  def test_variables_of_any_size(self):
    """a value of 64 bits takes two words of the arguments, what comes after it is at the right place"""
    @TinyJit
    def f(x, a, b, c): return (x*(Tensor(b).clone(x.device) >> 33).cast(dtypes.int32) + a*100 + c).realize()
    for i in range(4):
      a, b, c = [Variable(n, 0, hi, dtype=dt).bind(v) for n, hi, dt, v in
                 (("a", 9, dtypes.int8, i), ("b", 2**40, dtypes.long, 2**33*(i+3) + 5), ("c", 99, dtypes.int32, i*7))]
      np.testing.assert_array_equal(f(Tensor([1, 2, 3]).realize(), a, b, c).numpy(), np.array([1, 2, 3])*(i+3) + i*100 + i*7)

  def test_load_that_is_never_valid(self):
    # cut and joined twice at the same place: in the first part of the second concat is a load of the second part of the first one
    x = np.random.default_rng(0).integers(-128, 128, (100, 64), dtype=np.int8)
    xt = Tensor(x).realize()
    def twice() -> Tensor: return (y:=xt[:96].cat(xt[96:]))[:96].cat(y[96:]).contiguous()
    self.assertIn("ee.vst.128", code(program(twice())))
    np.testing.assert_array_equal(twice().numpy(), x)

  def test_more_than_the_cache_keeps(self):
    """the weights have 3 parts of 12 KB, and every part reads the input again. 800 pixels go in blocks that stay in the cache, with the weights"""
    def conv(x:Tensor, w:Tensor) -> Tensor:  # w: blocks of 16 output channels
      y = (x.reshape(-1, 1, w.shape[1], 1).int() * w.reshape(1, *w.shape)).sum(2)
      return ((y + 256) >> 9).clip(-128, 127).cast(dtypes.int8)
    rng = np.random.default_rng(0)
    for pixels in (100, 4, 800):
      x, w = rng.integers(-128, 128, (pixels, 256), dtype=np.int8), rng.integers(-128, 128, (9, 256, 16), dtype=np.int8)
      with self.subTest(pixels=pixels):
        want = ((np.einsum("pi,bio->pbo", x.astype(np.int32), w.astype(np.int32)) + 256) >> 9).clip(-128, 127)
        np.testing.assert_array_equal(conv(Tensor(x), Tensor(w)).numpy(), want)

  def test_loops_that_keep_their_order(self):
    """every step needs the one before, or the sum is another one in another order"""
    def horner(o:UOp, x:UOp) -> UOp:
      i, r, zero = UOp.range(3, 0), UOp.range(4000, 1), UOp.const(0, dtypes.weakint)
      acc = UOp.placeholder((1,), dtypes.int32, 5, AddrSpace.REG)
      acc = acc.after(acc.after(i).index(zero).store(UOp.const(0, dtypes.int32)), r)
      step = acc.index(zero).store(acc.index(zero)*3 + x.index(r*4)).end(r)
      return UOp.sink(o.index(i).store(acc.after(step).index(zero)).end(i), arg=KernelInfo(name="horner"))
    x, want = np.random.default_rng(0).integers(-1000, 1000, 16000, dtype=np.int32), 0
    for v in x[::4].tolist(): want = (want*3 + v) % 2**32
    xt = Tensor(x).realize()
    a, b, c = [Tensor(np.random.default_rng(i).normal(size=(n, 4000)).astype(np.float32)).realize() for i, n in enumerate((3, 1, 1))]
    sums = [(a*b*c).sum(1).numpy() for _ in range(2)]
    np.testing.assert_array_equal(*sums)
    for _ in range(2):
      out = Tensor.empty(3, dtype=dtypes.int32).custom_kernel(xt, fxn=horner)[0]
      np.testing.assert_array_equal(out.numpy().astype(np.uint32), [want]*3)

  def test_two_sums_in_a_kernel(self):
    # both would need ACCX, and there is no loop that keeps them apart
    def two(o1:UOp, o2:UOp, *ps:UOp) -> UOp:
      def dot(x:UOp, y:UOp, i:int) -> UOp:
        return (x.index(r:=UOp.range(64, i)).cast(dtypes.int32) * y.index(r).cast(dtypes.int32)).reduce(r, arg=(Ops.ADD, 0))
      stores = [o.index(UOp.const(0, dtypes.weakint)).store(dot(*ps[2*i:2*i+2], i)) for i, o in enumerate((o1, o2))]
      return UOp.sink(*stores, arg=KernelInfo(name="two"))
    a, b, c, d = np.random.default_rng(3).integers(-100, 100, (4, 64), dtype=np.int8)
    outs = [Tensor.empty(1, dtype=dtypes.int32) for _ in range(2)]
    outs = outs[0].custom_kernel(outs[1], *[Tensor(x).realize() for x in (a, b, c, d)], fxn=two)[:2]
    self.assertEqual([int(x.numpy()[0]) for x in outs], [int(a.astype(int) @ b), int(c.astype(int) @ d)])

  def test_two_sums_that_fit(self):
    """a kernel with two stores has no vector code. What fits_lanes says is not in its C either, also if nothing optimizes the kernel"""
    def two(o1:UOp, o2:UOp, x:UOp, *ws:UOp) -> UOp:
      stores = list[UOp]()
      for o, w in zip((o1, o2), ws):
        j, r = UOp.range(16, 2*len(stores)), UOp.range(32, 2*len(stores)+1)
        acc = (x.index(r).cast(dtypes.int32) * w.index(r*16 + j).cast(dtypes.int32)).reduce(r, arg=(Ops.ADD, 0))
        stores.append(o.index(j).store((acc >> 3).cast(dtypes.int8)).end(j))
      return UOp.sink(*stores, arg=KernelInfo(name="two"))
    x, *ws = [np.random.default_rng(i).integers(-5, 5, s, dtype=np.int8) for i, s in enumerate((32, (32, 16), (32, 16)))]
    for noopt in (0, 1):
      with self.subTest(noopt=noopt), Context(NOOPT=noopt):
        outs = [Tensor.empty(16, dtype=dtypes.int8) for _ in range(2)]
        outs = outs[0].custom_kernel(outs[1], *[Tensor(v.flatten()).realize() for v in (x, *ws)], fxn=two)[:2]
        for out, w in zip(outs, ws): np.testing.assert_array_equal(out.numpy(), (x.astype(int) @ w) >> 3)

  def test_two_matmuls_in_a_kernel(self):
    """each has its own accumulator: at one time only one of them can be in the register, and a negative one keeps its sign in the buffer"""
    rng, shapes = np.random.default_rng(1), ((4, 16, 16), (4, 16, 12), (5, 31, 4))
    for (m, k, n), dx, dws in itertools.product(shapes, (np.int8, np.int16), ((np.int8, np.int16), (np.int8, np.uint8))):
      x, *ws = [rng.integers(-127 if t is not np.uint8 else 0, 128, s, dtype=t) for s, t in (((m, k), dx), ((k, n), dws[0]), ((k, n), dws[1]))]
      a, b = [x.astype(int) @ w for w in ws]
      def narrow(v, lib): return lib.clip((v + 32) >> 6, -128, 127) if lib is np else ((v + 32) >> 6).clip(-128, 127).cast(dtypes.int8).int()
      for name, f in {"sum": lambda a, b, _: a + b, "product": lambda a, b, lib: narrow(a, lib) * narrow(b, lib)}.items():
        with self.subTest(shape=(m, k, n), x=dx, weights=dws, f=name):
          xt, *wt = [Tensor(v).realize() for v in (x, *ws)]
          out = f(*[xt.matmul(w, dtype=dtypes.int32) for w in wt], Tensor)
          self.assertEqual(sum(u.op is Ops.REDUCE for u in out.schedule_linear().src[-1].body.toposort()), 2)
          np.testing.assert_array_equal(f(*[xt.matmul(w, dtype=dtypes.int32) for w in wt], Tensor).numpy(), f(a, b, np))

  def test_sum_of_a_value_that_is_partly_a_vector(self):
    """PIE has no sum of uint8 that wraps: then the product is no vector either, also if its other parts are"""
    x, y, z = np.random.default_rng(3).integers(0, 256, (3, 3, 16), dtype=np.uint8)
    xt, yt, zt = (Tensor(v).realize() for v in (x, y, z))
    v, w = (yt < zt).where(yt, zt + 1), np.where(y < z, y, z + np.uint8(1))
    np.testing.assert_array_equal((xt.int()*v.int() >> 4).clip(0, 120).cast(dtypes.uint8).int().sum(-1).numpy(),
                                  (x.astype(int)*w >> 4).clip(0, 120).sum(-1))

  def test_cores_share_an_odd_loop(self):
    # one core does 23 rows and the other one 22: no step has a condition, that would be slow
    a, b = [np.random.default_rng(i).integers(-2000, 2000, (n, 256), dtype=np.int16) for i, n in enumerate((45, 16))]
    def mul(a:Tensor, b:Tensor) -> Tensor: return ((a.int() @ b.int().T + 16384) >> 15).clip(-32768, 32767).cast(dtypes.int16)
    with Context(DEV="NULL:ESP32S3"):
      body = mul(E(*a.shape, dt=dtypes.int16), E(*b.shape, dt=dtypes.int16)).schedule_linear().src[-1].body  # the one before stores b in a new order
      self.assertEqual([int(r.vmax)+1 for r in optimized(body).rngs[:3]], [2, 23, 2])
      prg = to_program(body, Device["NULL"].renderer)
      self.assertFalse(any(u.op is Ops.IF for u in prg.src[1].src))
      self.assertEqual(macs(prg), {"QSMAC"})
    want = ((a.astype(np.int64) @ b.T.astype(np.int64) + 16384) >> 15).clip(-32768, 32767)
    np.testing.assert_array_equal(mul(Tensor(a), Tensor(b)).numpy(), want)

  def test_conv_without_prune(self):
    # the weights are stored in the order of the input, or both in another one. That is done with every run, there is nothing that keeps it
    rng = np.random.default_rng(3)
    xn, wn = rng.integers(-128, 128, (1, 6, 5, 16), dtype=np.int8), rng.integers(-128, 128, (20, 16, 3, 3), dtype=np.int8)
    def nchw(x:Tensor, w:Tensor) -> Tensor: return x.int().conv2d(w.int(), padding=1)
    def nhwc(x:Tensor, w:Tensor) -> Tensor: return (nchw(x.permute(0, 3, 1, 2), w) >> 12).cast(dtypes.int8)
    ref = conv_ref(xn, wn.transpose(0, 2, 3, 1), 0)
    # with the channels first the 3 steps of the kernel and the 5 pixels of a row are no vector, so the input is transposed
    ref = ref.transpose(0, 3, 1, 2)
    for f, x, want in ((nhwc, xn, (ref >> 12).astype(np.int8)), (nchw, xn.transpose(0, 3, 1, 2).copy(), ref)):
      with self.subTest(f.__name__):
        xt, wt = Tensor(x).realize(), Tensor(wn).realize()
        np.testing.assert_array_equal(f(xt, wt).numpy(), want)
        prg = program(f(xt, wt))
        self.assertRegex(code(prg), r"ee\.vs?mulas\.s8")

  def test_prune_weights_of_one_value(self):
    # the second part of a concat has weights that are all the same: they are laid out like others, and the kernel has vectors
    rng = np.random.default_rng(12)
    xs = rng.integers(-128, 128, (3, 1, 24, 6, 6), dtype=np.int8)
    data = [(rng.integers(-32, 32, (32, 24, 1, 1), dtype=np.int8), np.arange(32, dtype=np.int32)),
            (np.full((48, 24, 1, 1), 3, np.int8), np.arange(48, dtype=np.int32))]
    parts = [(Tensor(w).realize(), Tensor(b).realize()) for w, b in data]
    @TinyJit(prune=True)
    def f(x:Tensor) -> Tensor:
      ys = [(x.int().conv2d(w, b) >> 7).clip(-128, 127).cast(dtypes.int8) for w, b in parts]
      return ys[0].cat(ys[1], dim=1).permute(0, 2, 3, 1).contiguous().realize()
    for x in xs:
      ys = [(np.einsum("ncyx,oc->nyxo", x.astype(int), w[:, :, 0, 0].astype(int)) + b) >> 7 for w, b in data]
      np.testing.assert_array_equal(f(Tensor(x).realize()).numpy(), np.concatenate(ys, 3).clip(-128, 127))
    self.assertTrue(any(re.search(r"ee\.vs?mulas\.s8\.(qacc|accx)", code(c.body)) for c in f.captured.src[0].src))

  def test_prune_small_products(self):
    # int8 weights are stored as int16 for a result of int16. If the data is int8 too, the product has no cast around its factors
    rng = np.random.default_rng(13)
    xs, wn = rng.integers(-128, 128, (3, 4, 64), dtype=np.int8), rng.integers(-3, 4, (64, 16), dtype=np.int8)
    w = Tensor(wn).realize()
    for dtype in (dtypes.int16, dtypes.int32):
      with self.subTest(dtype=dtype):
        @TinyJit(prune=True)
        def f(x:Tensor) -> Tensor: return ((x.matmul(w, dtype=dtype).int() + 4) >> 3).clip(-32768, 32767).cast(dtypes.int16).realize()
        for x in xs: np.testing.assert_array_equal(f(Tensor(x).realize()).numpy(), (x.astype(int) @ wn.astype(int) + 4) >> 3)
        macs = [len(re.findall(r"ee\.vs?mulas\.s(?:8|16)\.(?:qacc|accx)", code(c.body))) for c in f.captured.src[0].src]
        self.assertGreaterEqual(max(macs), 16)  # one for each vector of the weights, the shift alone needs one or two

  def test_prune_keeps_state(self):
    # a state is not a weight, and an input neither: these are not laid out once and for all, also if they are the factors of a matmul
    rng, state, ref = np.random.default_rng(11), Tensor(np.zeros((32, 32), dtype=np.int8)).realize(), np.zeros((32, 32), dtype=int)
    @TinyJit(prune=True)
    def f(x:Tensor) -> Tensor:
      state.assign(((state.int() + x.int() * 3) >> 1).clip(-128, 127).cast(dtypes.int8)).realize()
      return ((x.int().matmul(state.int()) + 128) >> 8).clip(-128, 127).cast(dtypes.int8).realize()
    for x in rng.integers(-128, 128, (4, 32, 32), dtype=np.int8):
      ref = np.clip((ref + x.astype(int) * 3) >> 1, -128, 127)
      np.testing.assert_array_equal(f(Tensor(x).realize()).numpy(), np.clip((x.astype(int) @ ref + 128) >> 8, -128, 127))

  def test_sar_clobbered_by_int64_shift(self):
    # GCC compiles 64-bit constant shifts into ssai+src, clobbering hardware SAR between two PIE VMULs in the same kernel
    def fxn(o:UOp, s_out:UOp, a:UOp, b:UOp, s:UOp) -> UOp:
      i, j, z = UOp.range(16, 0, AxisType.UPCAST), UOp.range(16, 1, AxisType.UPCAST), UOp.const(0, dtypes.weakint)
      st0 = o.index(i).store(a.index(i) * b.index(i)).end(i)
      st1 = s_out.index(z).store((s.index(z) + o.after(st0).index(z).cast(dtypes.int64)) >> 25)
      st2 = o.after(st0, st1).index(j + 16).store(a.after(st1).index(j + 16) * b.index(j + 16)).end(j)
      return UOp.sink(st2, arg=KernelInfo(name="sar_int64"))
    rng = np.random.default_rng(7)
    a, b = rng.integers(-128, 128, (2, 32), dtype=np.int8)
    s = np.array([123456789012345], dtype=np.int64)
    with Context(DEV="NULL:ESP32S3"):
      t = E(32).custom_kernel(E(1, dt=dtypes.int64), E(32), E(32), E(1, dt=dtypes.int64), fxn=fxn)[0]
      src = code(to_program(t.schedule_linear().src[0].body, Device["NULL"].renderer))
      self.assertEqual((src.count("ee.vmul.s8"), src.count("ssai 0")), (2, 2))
    o, so = Tensor.empty(32, dtype=dtypes.int8), Tensor.empty(1, dtype=dtypes.int64)
    o, so = o.custom_kernel(so, Tensor(a).realize(), Tensor(b).realize(), Tensor(s).realize(), fxn=fxn)[:2]
    want_o = (a.astype(np.int16) * b.astype(np.int16)).astype(np.int8)
    want_s = np.array([(int(s[0]) + int(want_o[0])) >> 25], dtype=np.int64)
    np.testing.assert_array_equal(o.numpy(), want_o)
    np.testing.assert_array_equal(so.numpy(), want_s)

  def test_prune_multi_store_bounds(self):
    # two STOREs to the same intermediate PARAM in one kernel must merge both ranges, never overwrite with the later narrow one
    def write_two(o:UOp, x:UOp) -> UOp:
      i, j = UOp.range(16, 0, AxisType.UPCAST), UOp.range(16, 1, AxisType.UPCAST)
      st0 = o.index(i).store(x.index(i)).end(i)
      st1 = o.after(st0).index(j + 16).store(UOp.const(1, dtypes.int8)).end(j)
      return UOp.sink(st1, arg=KernelInfo(name="two_stores"))
    @TinyJit(prune=True)
    def f(x:Tensor) -> Tensor:
      mid = Tensor.empty(32, dtype=dtypes.int8).custom_kernel(x, fxn=write_two)[0]
      return (mid + 100).realize()
    for v in (100, -100, 127, 100):
      x = np.full(16, v, dtype=np.int8)
      want = np.concatenate([np.full(16, np.array(v + 100, dtype=np.int32).astype(np.int8), dtype=np.int8), np.full(16, 101, dtype=np.int8)])
      np.testing.assert_array_equal(f(Tensor(x).realize()).numpy(), want)

class TestRuntime(unittest.TestCase):
  def test_rpc_frames(self):
    # after what the chip prints when it starts, and with an error in the last byte
    def read(stream:bytes): return rpc_read(io.BytesIO(stream).read)
    frame = rpc_pack(CMD_PING, b"hi", 0, 7)
    self.assertEqual(read(b"ESP-ROM:esp32s3\r\n" + frame), (CMD_PING, 0, 7, b"hi"))
    with self.assertRaisesRegex(RuntimeError, "CRC mismatch"): read(frame[:-1] + bytes([frame[-1] ^ 0xFF]))

  def test_rpc_client(self):
    """writes and reads in parts, and the board's errors"""
    self.addCleanup((board:=MockBoard()).stop)
    cli, big = RPCIface(*board.transport()), bytes(i & 0xFF for i in range(10000))
    self.assertEqual(cli.ping()[0], RPC_VERSION)
    cli.write(at:=cli.alloc(len(big)), big)
    self.assertEqual(cli.read(at, len(big)), big)
    cli.free(at)
    with self.assertRaisesRegex(RuntimeError, "ESP32S3 RPC error"): cli.read(at, 16)

  def test_late_answer(self):
    """a command that takes longer than we wait fails, the next one does not: the late answer still comes, and is not taken for its own"""
    board, done = MockBoard(), threading.Event()
    self.addCleanup(board.stop)
    def slow_echo(cmd:int, p:bytes) -> bytes: return p if done.wait(10) else b""
    with patch.object(board, "_dispatch", slow_echo):
      cli = RPCIface(*board.transport())
      # the program goes on, or it was stopped and the next one counts its commands from 0 again
      for after in (cli, RPCIface(*board.transport())):
        done.clear()
        board.sock.settimeout(0.1)
        with self.assertRaises(TimeoutError): cli.call(CMD_EXEC, b"late")
        board.sock.settimeout(10)
        done.set()
        self.assertEqual(after.call(CMD_EXEC, b"next"), b"next")

  def test_tcp_timeouts(self):
    """a host that is not there is noticed soon, but a kernel has the time that it has on every device"""
    host, port = self.enterContext(socket.create_server(("127.0.0.1", 0))).getsockname()
    with patch("socket.create_connection", side_effect=socket.create_connection) as connect: recv, _, close = _open_tcp(f"{host}:{port}")
    self.addCleanup(close)
    self.assertLessEqual(connect.call_args.kwargs["timeout"], 2)
    self.assertEqual(recv.__self__.gettimeout(), Compiled.wait_timeout_ms / 1000)

  def test_tcp(self):
    """the tensors are in the board's buffers"""
    with mock_board(): np.testing.assert_equal(Tensor(a:=np.arange(5000, dtype=np.float32)).numpy(), a)

  def test_options_in_dev(self):
    """DEV says where the board is, and which buffers are in PSRAM"""
    for opts, in_psram in (("", [False, False]), (",sram_max=4096", [False, True]), (",sram_max=0", [True, True])):
      with self.subTest(opts), mock_board(opts) as board:
        self.assertEqual([Tensor(np.zeros(n, dtype=np.uint8)).realize().uop.buffer._buf in board.psram for n in (4096, 4097)], in_psram)
    for iface, opt in ((SERIALIface, "port"), (TCPIface, "addr")):
      with Context(DEV="ESP32S3"), self.assertRaisesRegex(RuntimeError, f"no {opt} for ESP32S3: set it in DEV"): iface(None, 0)

  @needs_gcc
  def test_profile(self):
    """VIZ gets both copies, and for a kernel the time that the board measured, not how long we waited for the answer"""
    with mock_board(), patch("tinygrad.helpers.cpu_events", []) as events, Context(PROFILE=1):
      (Tensor(np.arange(4, dtype=np.int32)).realize() * 2).numpy()
    self.assertEqual([e.name for e in events if e.device == "ESP32S3:COPY"], ["TINY -> ESP32S3", "ESP32S3 -> TINY"])
    kernel, = [e for e in events if e.device == "ESP32S3"]
    self.assertEqual(kernel.en - kernel.st, MockBoard.RUN_US)
    self.assertIsNotNone(kernel.profile_key)  # VIZ finds the code of the kernel with it

  @needs_gcc
  def test_out_of_memory(self):
    """what is not in use makes room: first the freed buffers that the allocator keeps, then the programs that ran the longest ago"""
    with mock_board() as board:
      dev, size = Device["ESP32S3"], 64 << 10
      def used() -> int: return sum(map(len, board.bufs.values()))
      def zeros(n:int) -> Tensor: return Tensor(np.zeros(n, dtype=np.uint8)).realize()
      for n in (8, 12, 16): Tensor(np.arange(n, dtype=np.float32)).sin().realize()  # a program of its own for each n
      programs, before = [*dev.loaded], used()
      zeros(size)  # nothing uses it after this, but the allocator keeps it
      self.assertGreaterEqual(used(), before + size)
      board.room = before + size
      kept = zeros(size - 64)
      self.assertEqual([*dev.loaded], programs)
      # there is no room for the data of the next program: the first one goes, not the one that is loaded just now
      dev.allocator.free_cache()
      before, x = used(), Tensor(np.arange(20, dtype=np.float32)).realize()
      board.room = used() + (used() - before)
      y = x.sin().realize()
      self.assertEqual([p in dev.loaded for p in programs], [False, True, True])
      self.assertEqual(len(dev.loaded), 3)
      # more than there is at all
      with self.assertRaises(MemoryError): zeros(board.room)
      del kept, y

  def test_board_lock(self):
    """who opens the serial port has the board until it is closed. Another one fails at once, it does not wait"""
    def use(port:str) -> SERIALIface:
      with Context(DEV=f"SERIAL+ESP32S3:::port={port}"): return SERIALIface(None, 0)
    with tempfile.TemporaryDirectory() as td, patch("tempfile.tempdir", td):
      with patch(f"{(mod:='tinygrad.runtime.ops_esp32s3')}._open_serial", side_effect=lambda *_: (None, None, lambda: None)):
        iface = use("/dev/cu.usbmodem101")
        with self.assertRaisesRegex(RuntimeError, "Failed to acquire lock file esp32s3_usbmodem101"): use("/dev/tty.usbmodem101")
        use("/dev/cu.usbmodem102").device_fini()  # another board is free
        iface.device_fini()
        use("/dev/cu.usbmodem101").device_fini()
      # a port that does not open does not keep the lock
      with patch(f"{mod}._open_serial", side_effect=OSError), self.assertRaises(OSError): use("/dev/cu.usbmodem101")
      with patch(f"{mod}._open_serial", return_value=(None, None, lambda: None)): use("/dev/cu.usbmodem101").device_fini()

  # reads a constant and counts in .bss
  COUNTER = """static const unsigned char tbl[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    static int count[8];
    __attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int g) { *(int*)a[0] = tbl[g & 15] + count[g & 7]++; }"""
  @needs_gcc
  def test_relocate(self):
    """the sections are the same at other addresses, but for the pointers in them"""
    elf, at = ESP32S3Compiler().compile(self.COUNTER), [{".text": 0x40380000, ".data": 0x3FC80000}, {".text": 0x40381230, ".data": 0x3FC90000}]
    (e1, s1), (e2, s2) = [xtensa_relocate(elf, x) for x in at]
    self.assertEqual((e1 - at[0][".text"], {k: len(v) for k, v in s1.items()}), (e2 - at[1][".text"], {k: len(v) for k, v in s2.items()}))
    self.assertGreaterEqual(len(s1[".data"]), 48)
    self.assertNotEqual(s1[".text"], s2[".text"])

  @needs_device
  def test_data_of_a_program(self):
    """its constants are where the code looks for them, and what it writes stays there until the next call"""
    dev = Device["ESP32S3"]
    signature = (("out", AddrSpace.GLOBAL, dtypes.int32, (1,)),)
    prg = dev.runtime(TinyELF(dev.compiler.compile_cached(self.COUNTER), "counter", Target("ESP32S3"), signature))
    out, got = Tensor.zeros(1, dtype=dtypes.int32).contiguous().realize(), []
    for _ in range(3):
      prg(out.uop.buffer._buf)
      got.append(out.item())
    self.assertEqual(got, [1, 2, 3])
    dev.unload(prg)

  @needs_device
  def test_program_with_a_lot_of_code(self):
    """a constant that the code needs after more than 256 KB, that is as far as an instruction reaches"""
    src = """__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int g) {
      (void)g; __asm__ volatile(".rept 140000\\n nop\\n .endr"); *(int*)a[0] = 123456789; }"""
    lib, out = (dev:=Device["ESP32S3"]).compiler.compile_cached(src), Tensor.zeros(1, dtype=dtypes.int32).contiguous().realize()
    prg = dev.runtime(TinyELF(lib, "far", Target("ESP32S3"), (("out", AddrSpace.GLOBAL, dtypes.int32, (1,)),)))
    prg(out.uop.buffer._buf)
    self.assertEqual(out.item(), 123456789)
    dev.unload(prg)

  @needs_device
  def test_board_code_memory(self):
    # more programs than the board's 64 KB of code memory holds: the ones that ran the longest ago make room, and run again afterwards. The same in
    # flash, where each has a block of 64 KB. The data of a program in flash is in PSRAM if the buffers are
    target = DEV.target("ESP32S3")
    for flash in (0, 1):
      with self.subTest(flash=flash), another_device(replace(target, props=f"{target.props},flash={flash},sram_max=0")):
        xs = [Tensor(np.arange(n, dtype=np.float32)).realize() for n in range(20, 68)]
        with patch.object((dev:=Device["ESP32S3"]).iface, "alloc", wraps=dev.iface.alloc) as alloc:
          for _ in range(2):
            for x in xs: np.testing.assert_allclose(x.sin().numpy(), np.sin(np.arange(x.shape[0])), atol=1e-5)
        self.assertEqual(all(c.kwargs["psram"] for c in alloc.call_args_list), flash == 1)
        if not flash or target.interface == "MOCK": self.assertLess(len(dev.loaded), len(xs))  # a board can have more flash

  @needs_device
  def test_alignment(self):
    """a buffer starts where it was asked to, whatever is before it. The code of a program has 64 KB of its own, see ESP32S3Device"""
    iface = Device["ESP32S3"].iface
    asked = [(100, 16, False), (100, 4096, False), (16, 16, False), (100, 1024, True), (16, 16, True), (100, 65536, True)]
    addrs = [iface.alloc(size, psram, align) for size, align, psram in asked]
    try: self.assertEqual([a % align for a, (_, align, _) in zip(addrs, asked)], [0]*len(asked))
    finally:
      for a in addrs: iface.free(a)
    for align in (0, 48):
      with self.assertRaisesRegex(RuntimeError, "oom"): iface.alloc(100, align=align)

  @unittest.skipUnless(DEV.target("ESP32S3").interface == "MOCK", "only QEMU")
  def test_qemu(self):
    """what a program writes to stderr does not stop QEMU, and is in the error. The stack is not used up from the start"""
    from test.mockgpu.esp32s3.qemu import MOCKIface
    src = """__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int g) {
      static const char s[] = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcde\\n";
      for (int i = 0; i < 2048; i++)
        __asm__ volatile("movi a2,4\\n movi a3,2\\n mov a4,%0\\n movi a5,64\\n simcall" : : "a"(s) : "a2", "a3", "a4", "a5", "memory"); }"""
    iface = MOCKIface()
    self.addCleanup(iface.device_fini)
    used, left, *_ = iface.telemetry()
    self.assertLess(used, 4096)
    self.assertGreater(left, 16384)
    ESP32S3Device("ESP32S3", iface).runtime(TinyELF(ESP32S3Compiler().compile(src), "stderr", Target("ESP32S3"), ()))()
    iface.ping()
    with self.assertRaisesRegex(RuntimeError, "(?s)QEMU ended with code 82.*0123456789abcdef"): iface.call(CMD_EXEC, struct.pack("<2I", 0, 1))

  @needs_device
  def test_accx_from_a_buffer(self):
    """a sum that was in a buffer is still the same one for the next instruction, also if it is negative"""
    src = """__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int g) {
      static const signed char one[16] __attribute__((aligned(16))) = {1};
      for (int *o = (int *)a[0]; o < (int *)a[0] + 16; o += 2)
        __asm__ volatile("wur.accx_0 %0\\n wur.accx_1 %1\\n ee.vld.128.ip q0,%2,0\\n ee.vmulas.s8.accx q0,q0\\n rur.accx_0 %0\\n rur.accx_1 %1"
                         : "+r"(o[0]), "+r"(o[1]) : "r"(one), "m"(one) : "memory"); }"""
    dev, sums = Device["ESP32S3"], [0, 5, -1, -2, -240, 2**31, -2**31-7, -2**38]
    prg = dev.runtime(TinyELF(dev.compiler.compile_cached(src), "accx", Target("ESP32S3"), (("o", AddrSpace.GLOBAL, dtypes.int64, (8,)),)))
    out = Tensor(np.array(sums, np.int64)).realize()
    prg(out.uop.base.buffer._buf, wait=True)
    self.assertEqual([(int(x) & 0xffffffffff ^ 1 << 39) - (1 << 39) for x in out.numpy()], [x+1 for x in sums])

  @needs_device
  def test_telemetry_leaves_no_hole(self):
    # a yolo26n_640 needs nearly all of the PSRAM in one piece, also after somebody else has measured something
    with another_device(DEV.target("ESP32S3")):
      iface = Device["ESP32S3"].iface
      for _ in range(2):
        iface.alloc(1 << 20, psram=True)
        iface.telemetry()
      iface.reset()
      # not all of it: ESP-IDF sorts free blocks by size in steps of up to 1/32, and only takes one from a step where all are large enough
      iface.alloc(iface.ping()[2] * 31 // 32, psram=True)
      iface.reset()

if __name__ == "__main__":
  unittest.main()

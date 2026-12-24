import io, itertools, json, os, pathlib, re, socket, struct, subprocess, sys, tempfile, threading, time, unittest
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Device, Tensor, TinyJit, Variable, dtypes
from tinygrad.codegen import to_program
from tinygrad.device import Buffer, Compiler
from tinygrad.engine.realize import runtime_cache
from tinygrad.helpers import DEV, Target, round_up
from tinygrad.renderer.esp32s3 import ESP32S3Renderer
from tinygrad.runtime.ops_esp32s3 import (CMD_ALLOC, CMD_EXEC, CMD_FREE, CMD_PING, CMD_READ, CMD_RESET, CMD_WRITE,
                                          RPC_VERSION, SRAM_TO_CODE, RPCIface, SERIALIface, TCPIface, _xtensa_gcc, rpc_pack, rpc_read)

PSRAM = 0x3D000000  # its addresses are below the ones of the internal memory

class MockBoard:
  """the RPC firmware's (extra/esp32s3/rpc_firmware) buffers, served by a thread over a socket pair.
  It does not run kernels, it only says that each one took RUN_US"""
  RUN_US = 1234
  def __init__(self):
    self.sock, self.srv = socket.socketpair()
    self.bufs, self.top = dict[int, bytearray](), [0x3FC90000, PSRAM]  # by address, the next one in the internal memory and in PSRAM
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
      at, sz = self.top[psram], round_up(sz, 16)
      self.bufs[at], self.top[psram] = bytearray(sz), at + sz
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
def open_esp32s3(dev:str|Target):
  # the simulator and the board are the same device to tinygrad, that opens it once
  def close():
    if "ESP32S3" in Device._opened_devices: Device._opened_devices.pop("ESP32S3").finalize()
    runtime_cache.clear()
  close()
  try:
    with Context(DEV=dev): yield
  finally: close()

def E(*shape, dt=dtypes.int8) -> Tensor: return Tensor.empty(*shape, dtype=dt)
def conv(x:Tensor, w:Tensor, pad=-110, **kw) -> Tensor:  # an NHWC 3x3 conv, padded with the input zero point
  return x.permute(0, 3, 1, 2).pad(((0, 0), (0, 0), (1, 1), (1, 1)), value=pad).conv2d(w, dtype=dtypes.int32, **kw).permute(0, 2, 3, 1)
def lookup(table:Tensor, x:Tensor) -> Tensor: return Tensor(table.uop.index(x.uop))
def assert_mm(a:Tensor, b:Tensor):
  np.testing.assert_array_equal(a.matmul(b, dtype=dtypes.int32).numpy(), a.numpy().astype(np.int32) @ b.numpy().astype(np.int32))

def check_wmma_operands():
  rng = np.random.default_rng(3)
  def I(*s, hi=128, dt=np.int8): return rng.integers(-hi, hi, s, dtype=dt)
  # rows that are no multiple of 16 bytes, one at a time and unrolled together, consecutive in memory and strided (incl. n=1 odd m)
  for k, n in [(16, 1), (16, 3), (16, 5), (20, 7), (24, 16), (27, 12), (80, 24), (400, 5)]:
    a, b = I(3, k), I(n, k)
    assert_mm(Tensor(a), Tensor(b).T)
    assert_mm(Tensor(a[0]), Tensor(b).T)
    assert_mm(Tensor(a), Tensor(b.T.copy()))
  for k, n in [(24, 16), (128, 32)]: assert_mm(Tensor(I(k, hi=3000, dt=np.int16)), Tensor(I(n, k, hi=3000, dt=np.int16)).T)
  # both operands padded with a value
  a, b = I(64), I(64)
  pa, pb = [Tensor(x).pad(((p, 32-p),), value=v) for x, p, v in ((a, 16, 3), (b, 0, -5))]
  na, nb = np.pad(a, (16, 16), constant_values=3).astype(int), np.pad(b, (0, 32), constant_values=-5).astype(int)
  np.testing.assert_equal((pa.int()*pb.int()).sum().item(), (na*nb).sum())
  # a window of 27 values, for filters that fill whole vectors together and that do not
  for co in (16, 12):
    x, w = I(1, 6, 6, 3), I(co, 3, 3, 3)
    xp = np.pad(x[0].astype(int), ((1, 1), (1, 1), (0, 0)), constant_values=-110)
    ref = [[(xp[None, i:i+3, j:j+3]*w).sum((1, 2, 3)) for j in range(6)] for i in range(6)]
    np.testing.assert_array_equal(conv(Tensor(x), Tensor(w).permute(0, 3, 1, 2)).numpy()[0], ref)
  # padded after the cast to int32, with a value that is an int8 and one that is not
  x, w = I(1, 6, 6, 16), I(16, 3, 3, 16)
  for pad in (0, 100, 200):
    xp = np.pad(x[0].astype(int), ((1, 1), (1, 1), (0, 0)), constant_values=pad)
    ref = [[(xp[None, i:i+3, j:j+3]*w).sum((1, 2, 3)) for j in range(6)] for i in range(6)]
    np.testing.assert_array_equal(conv(Tensor(x).int(), Tensor(w).permute(0, 3, 1, 2), pad).numpy()[0], ref)

# what DEV says about the ESP32S3, all of it: also the number of cores. The tests set another DEV
TARGET = DEV.target("ESP32S3")
IS_MOCK, CORES = TARGET.interface == "MOCK", 1 if TARGET.arch.endswith(",1c") else 2
HAS_TARGET = bool(TARGET.interface or TARGET.props)  # DEV=ESP32S3:::port=.. is a board too, the runtime finds the interface
needs_target = unittest.skipUnless(HAS_TARGET, "requires DEV=MOCK+ESP32S3 (QEMU) or DEV=SERIAL+ESP32S3:::port=/dev/.. (a board)")

def kernel_body(src:str) -> str:
  """the kernels without the helpers that they call"""
  return "\n".join(re.findall(r"^(?:static __attribute__\(\(noinline\)\) )?void ([rE]_.*?^\})", src, re.M | re.S))

class TestESP32S3(unittest.TestCase):
  def _render(self, t:Tensor) -> str:
    ren = Device["NULL"].renderer
    self.assertIsInstance(ren, ESP32S3Renderer)
    return "\n".join(to_program(c.body, ren).src[2].arg for c in t.schedule_linear().src)

  def test_extra_matcher_compiles_fast(self):
    # every process compiles these on first use, BEAM's worker processes included (each candidate has a 10 s budget there):
    # a pattern with many commutative nodes compiles to every operand order (the full round() pattern alone took 4.7 s)
    from tinygrad.renderer import esp32s3
    from tinygrad.uop.upat import upat_compile
    pms = [ESP32S3Renderer.extra_matcher, ESP32S3Renderer.pre_expand_matcher, *(getattr(esp32s3, x) for x in dir(esp32s3) if x.startswith("pm_"))]
    for pat, fxn in [p for pm in pms for p in pm.patterns]:
      st = time.perf_counter()
      upat_compile(pat, fxn)
      self.assertLess(time.perf_counter() - st, 1.0, f"pattern at {pat.location} compiles slowly")

  def test_loop_opts(self):
    from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
    from tinygrad.codegen.opt.postrange import Scheduler
    from tinygrad.uop.ops import AxisType, KernelInfo, UOp
    with Context(DEV="NULL:ESP32S3"):
      ren = Device["NULL"].renderer
      # a loop whose size depends on another one can not be swapped with it
      i, p_out, p_in = UOp.range(8, 0, AxisType.WEAK), UOp.param(0, dtypes.float32, 64), UOp.param(1, dtypes.float32, 64)
      j = UOp.range(i + 1, 1, AxisType.WEAK)
      tri_ast = UOp.sink(p_out.index(i * 8 + j).store(p_in.index(i * 8 + j)).end(i, j), arg=KernelInfo(name="tri"))
      with self.assertRaises(KernelOptError): Scheduler(tri_ast, ren).apply_opt(Opt(OptOps.SWAP, 0, 1))
      k_rect = UOp.range(8, 1, AxisType.WEAK)
      rect_ast = UOp.sink(p_out.index(i * 8 + k_rect).store(p_in.index(i * 8 + k_rect)).end(i, k_rect), arg=KernelInfo(name="rect"))
      Scheduler(rect_ast, ren).apply_opt(Opt(OptOps.SWAP, 0, 1))
      # Multi-output kernel with bare scalar STORE must not split into dual-core GLOBAL(2)
      r0 = UOp.range(65536, 0, AxisType.WEAK)
      mo_ast = UOp.sink(UOp.param(0, dtypes.float32, 65536).index(r0).store(UOp.param(2, dtypes.float32, 65536).index(r0) + 1.0).end(r0),
                        UOp.param(1, dtypes.float32, 1).index(UOp.const(0, dtypes.weakint)).store(UOp.const(1.0, dtypes.float32)),
                        arg=KernelInfo(name="mo"))
      self.assertNotIn("__gidx0", to_program(mo_ast, ren).src[2].arg)
    # BEAM cache suffix isolates MOCK vs hardware and 1c vs 2c
    self.assertEqual(ESP32S3Renderer(Target("ESP32S3", "ESP32S3", "xtensa-lx7-pie")).suffix, "2c")
    self.assertEqual(ESP32S3Renderer(Target("ESP32S3", "ESP32S3", "xtensa-lx7-pie,1c")).suffix, "1c")
    self.assertEqual(ESP32S3Renderer(Target("ESP32S3", "ESP32S3", "xtensa-lx7-pie", interface="MOCK")).suffix, "MOCK_2c")
    # a typo does not mean two cores
    for arch in ("1c", "xtensa-lx7-pie,1C", "xtensa-lx7-pie, 1c", "xtensa-lx7-pie,1core"):
      with self.assertRaisesRegex(RuntimeError, "only supports xtensa-lx7-pie"): ESP32S3Renderer(Target("ESP32S3", "ESP32S3", arch))

  def test_codegen_pie_freestanding_and_gcc(self):
    with Context(DEV="NULL:ESP32S3"):
      s_i8 = self._render(E(8, 32).matmul(E(12, 32).T, dtype=dtypes.int32))
      s_gemv = self._render(E(512).matmul(E(128, 512).T, dtype=dtypes.int32))
      s_fc32 = self._render(E(1, 32).matmul(E(12, 32).T, dtype=dtypes.int32))
      s_dot = self._render(E(1024).matmul(E(1024), dtype=dtypes.int32))
      # Fused multi-reduce PW2 + GAP: inner reduceop[1] should match PIE TC
      s_pw_gap = self._render(E(64, 32).matmul(E(32, 32).T, dtype=dtypes.int32).sum(axis=0))
      s_i16 = self._render(E(6, 24, dt=dtypes.int16).matmul(E(10, 24, dt=dtypes.int16).T, dtype=dtypes.int32))
      x = E(16, dt=dtypes.float)
      s_f32 = self._render(x.exp2() + x.log2() + x.sin() + x.sqrt() + x.trunc())
      s_floor = self._render(x.add(0.5).floor().clip(-128, 127).cast(dtypes.int8))
      s_round = self._render(x.round().add(-10).clip(-128, 127).cast(dtypes.int8))
      # 3x3 int8 conv padded with the input zero point (NHWC): with OHWI weights the channels of a tap are consecutive in both operands
      s_chain = self._render(conv(E(1, 10, 10, 32), E(8, 3, 3, 32).permute(0, 3, 1, 2)).contiguous())
      # the same when the cast to int32 comes before the pad, as in conv(x.int(), padding=1), and between two convs in a row
      def layer(x, co): return conv(x.int(), E(co, 3, 3, x.shape[3]).permute(0, 3, 1, 2), 0).rshift(8).clamp(-128, 127).cast(dtypes.int8)
      s_pad_int, s_two = self._render(layer(E(1, 10, 10, 32), 16)), self._render(layer(layer(E(1, 10, 10, 32), 16), 32))
      s_half = self._render(E(16, dt=dtypes.half) * 2.0 + 1.0)
      s_i64 = self._render(E(8, dt=dtypes.int64) + E(8, dt=dtypes.int64))
      s_add = self._render(E(16, dt=dtypes.float) + E(16, dt=dtypes.float))
      # Regressions: bool-buffer gate loads memory; symbolic K & inf/nan clamp don't crash
      s_mask = self._render(E(4, 1, dt=dtypes.bool).where(E(4, 32), 0).matmul(E(8, 32).T, dtype=dtypes.int32))
      s_one = self._render(E(16).matmul(E(16), dtype=dtypes.int32))
      s_symk = self._render(E(4, 32)[:, :Variable("k", 1, 32).bind(16)].matmul(E(32, 8)[:Variable("k", 1, 32).bind(16), :], dtype=dtypes.int32))
      s_inf = self._render(x.floor().clip(-128.0, float("inf")).cast(dtypes.int8))
      s_nan = self._render(x.floor().clip(float("nan"), 127.0).cast(dtypes.int8))
      # Odd outer axes >= 3 split across both cores via PADTO + GLOBAL(2) while keeping PIE SIMD
      s_odd_smp = self._render(E(7, 7, 128).matmul(E(15, 128).T, dtype=dtypes.int32))
    # helpers are emitted strictly on demand; simple elementwise kernels have zero prelude and stay single-core
    self.assertNotIn("__esp32s3_", s_add)
    self.assertNotIn("__gidx0", s_add)
    # large convs split across both cores via gidx0
    self.assertIn("int __gidx0", s_chain)
    self.assertIn("int gidx0 = __gidx0;", s_chain)
    b_f32, b_chain = map(kernel_body, (s_f32, s_chain))
    # an exact sum of products is a call for up to 8 vectors that are consecutive in both operands. More of them are a loop
    for b, tok in ((s_i8, "qdot_2("), (s_i16, "qdot16_3("), (s_gemv, "qdot_8("), (s_fc32, "qdot_2("), (s_dot, "qdot_8("), (s_pw_gap, "qdot_2("),
                   (s_chain, "qdot_2("), (s_mask, "qdot_2("), (s_one, "qdot_1("), (s_odd_smp, "qdot_8(")):
      self.assertEqual(set(re.findall(r"__esp32s3_(\w+\()", kernel_body(b))), {tok})
    # no libm, and one instruction for floor() and round() with a clamp
    self.assertNotIn("truncf(", s_f32)
    self.assertIn("__esp32s3_floor_m128_127(", kernel_body(s_floor))
    self.assertIn("__esp32s3_round_m118_137(", kernel_body(s_round))
    # the taps are unrolled
    for b, n in ((kernel_body(s_pad_int), 1), (kernel_body(s_two), 2)):
      self.assertEqual([len(re.findall(x, b)) for x in (r"\w+\(signed char\* restrict data0_", r"__esp32s3_qdot_\d\(")], [n, 9*n])
    # every padded tap (the edge rows and columns too) is a pointer to the input or to a block of the pad value, never a per-lane select
    self.assertNotIn("((signed char)(-110)):", b_chain)
    self.assertRegex(b_chain, r"< 32; (\w+)\+\+\) \{\n *\*\((buf\d+)\+\1\) = \(\(signed char\)\(-110\)\);[^$]* \? \(data1_\w+\+[^?:]* : \(\2\+0\)\)")
    # bool-buffer gate loads from memory instead of testing pointer truthiness
    self.assertRegex(kernel_body(s_mask), r"\*\(data\d+_\d+\+[^)]+\)")
    self.assertNotIn("__esp32s3_floor_", s_inf + s_nan)
    self.assertIn("int __gidx0", s_odd_smp)
    for bad in ("__builtin_bit_cast", "__builtin_sqrtf", "__builtin_truncf", "ext_vector_type", "exp2(", "log2(", "sin(", "sqrt("):
      self.assertNotIn(bad, s_i8 + s_f32)
    # Compile every rendered kernel with xtensa-esp32s3-elf-gcc when available
    if (cc:=_xtensa_gcc()) is not None:
      with tempfile.TemporaryDirectory() as td:
        for i, src in enumerate((s_i8, s_gemv, s_dot, s_pw_gap, s_chain, s_i16, s_f32, s_floor, s_round, s_pad_int, s_two, s_half, s_i64, s_add,
                                 s_mask, s_one, s_symk, s_inf, s_nan, s_odd_smp)):
          # nothing calls them here, and the compiler leaves out a static function without a call
          self.assertGreater(len(re.findall(kernel:=r"static __attribute__\(\(noinline\)\) void (?=[rE]_)", src)), 0)
          p = subprocess.run([cc, "-c", "-x", "c", "-O2", "-ffreestanding", "-nostdlib", "-mlongcalls", "-", "-o", f"{td}/k{i}.o"],
                             input=re.sub(kernel, "void ", src).encode(), capture_output=True)
          self.assertEqual(p.returncode, 0, f"{cc} failed:\n{p.stderr.decode()}")

  @needs_target
  def test_wmma_operands(self):
    with open_esp32s3(TARGET): check_wmma_operands()

  def test_helpers_do_not_move_the_stack_pointer(self):
    """the compiler can give any pointer that is only an input in the stack pointer. If the helper moves it, an interrupt overwrites the stack"""
    from tinygrad.renderer.esp32s3 import _HELPERS, _qcol, _qdot, _qjoin, _qrow, _qrowu, _qtaps, _qwide
    from test.mockgpu.esp32s3.qemu import qemu_code
    made = [h(*args, wide) for wide in (False, True) for h, args in [(_qtaps, (1,)), (_qtaps, (5,)), (_qdot, (1,)), (_qdot, (8,)),
                                                                     (_qrowu, (3,)), (_qrowu, (99,)), (_qcol, (True,)), (_qrow, (8, None)),
                                                                     (_qrow, (8, 2))]]
    found = 0
    for h in [*_HELPERS.values(), *made, _qjoin(7, 2), _qjoin(9, 3), _qwide(9)]:
      for code in (h.code, qemu_code(h.code)):
        for lines, operands in re.findall(r'volatile\("(.*?)"\s*(:.*?): "memory"\)', code, re.S):
          kinds = re.findall(r'"([^"]+)"\s*\(', operands)
          for line in lines.split("\\n"):
            op, *args = re.split(r"[ ,]+", line)
            moved = [a for a in args if a[0] == "%"][:1] if op.startswith("addi") or op.endswith((".xp", ".incp")) or \
                    (op.endswith(".ip") and args[-1] != "0") else []
            for a in moved:
              self.assertRegex(kinds[int(a[1:])] if a[1:].isdigit() else "+", r"[+=a]", f"{h.name}: {line}")
              found += 1
    self.assertGreater(found, 100)

  def test_output_of_vector_code(self):
    """nothing but the calls writes the output of such a kernel. It is one of the outputs of the program all the same"""
    with Context(DEV="NULL:ESP32S3"):
      prg = to_program(E(8, 32, 16).maximum(3).schedule_linear().src[0].body, Device["NULL"].renderer)
    self.assertIn("ee.vmax.s8", prg.src[2].arg)
    self.assertIn(0, prg.arg.outs)

  def test_same_code_in_every_process(self):
    """the linearizer sorts by the text of the slots: with numbers of the process, 9 and 10, two vectors change places"""
    from tinygrad.codegen import do_to_program  # to_program remembers the first one
    from tinygrad.uop.ops import UOp
    srcs = set()
    with Context(DEV="NULL:ESP32S3"):
      body = ((E(8, 32, 16).int() * 37 + 500) >> 6).clamp(-128, 127).cast(dtypes.int8).schedule_linear().src[0].body
      for i in range(12):
        with patch.object(UOp, "unique_num", itertools.count(10**9 - i)): srcs.add(do_to_program(body, Device["NULL"].renderer).src[2].arg)
    self.assertEqual(len(srcs), 1)

  def test_beam_has_vectors_and_cores(self):
    """a step of 16 and one for each core are actions of BEAM. Which one is the fastest is not tested: QEMU needs much longer for vector code"""
    from tinygrad.codegen.opt.postrange import Scheduler
    from tinygrad.codegen.opt.search import get_kernel_actions
    with Context(DEV="NULL:ESP32S3"):
      ren = Device["NULL"].renderer
      k = Scheduler((E(8, 16).matmul(E(16, 32), dtype=dtypes.int32) >> 6).clip(-128, 127).cast(dtypes.int8).schedule_linear().src[0].body, ren)
      srcs = [to_program(x.get_optimized_ast(), ren).src[2].arg for x in (ren.optimize(k), *get_kernel_actions(k).values())]
      k = Scheduler(E(64, 256).matmul(E(64, 256).T, dtype=dtypes.int32).schedule_linear().src[0].body, ren)
      cores = [to_program(x.get_optimized_ast(), ren).src[2].arg for x in (ren.optimize(k), *get_kernel_actions(k).values())]
    self.assertIn("ee.vmulas.s8.qacc", srcs[0])
    self.assertIn(srcs[0], srcs[1:])
    self.assertIn("__gidx0", cores[0])
    self.assertIn(cores[0], cores[1:])

  @needs_target
  def test_same_float_sum_every_time(self):
    """a loop can go backwards every second time, but float sums have other last bits then. The lengths are loops of up to 4096 steps"""
    rng = np.random.default_rng(0)
    with open_esp32s3(TARGET):
      x, y, z = [Tensor(rng.normal(size=s).astype(np.float32)).realize() for s in ((16384,), (128, 128), (2, 12288))]
      for f in (lambda: x.sum(), lambda: y.sum(), lambda: (z[0]*z[1]).sum()):
        jit = TinyJit(lambda f=f: f().realize())
        self.assertEqual(len({jit().item() for _ in range(5)}), 1)

  @needs_target
  def test_beam(self):
    a, w = np.random.default_rng(0).integers(-20, 20, (2, 32, 32), dtype=np.int8)
    with open_esp32s3(TARGET), Context(BEAM=1, IGNORE_BEAM_CACHE=1):
      out = (Tensor(a).matmul(Tensor(w), dtype=dtypes.int32) >> 6).clip(-128, 127).cast(dtypes.int8).numpy()
    np.testing.assert_array_equal(out, np.clip((a.astype(int) @ w) >> 6, -128, 127))

  @needs_target
  def test_vector_values(self):
    """the values that a vector can not have: uint8 between int16 values, and factors that are not int8"""
    rng = np.random.default_rng(0)
    x, a, b = rng.integers(-128, 128, (4, 16), dtype=np.int8), *rng.integers(-3000, 3000, (2, 4, 16), dtype=np.int16)
    table = rng.integers(-30000, 30000, (256,), dtype=np.int16)
    with open_esp32s3(TARGET):
      xt, at, bt, tt = [Tensor(v).realize() for v in (x, a, b, table)]
      np.testing.assert_array_equal((xt.bitcast(dtypes.uint8) < 100).where(at, bt).numpy(), np.where(x.view(np.uint8) < 100, a, b))
      np.testing.assert_array_equal(tt[xt.bitcast(dtypes.uint8)].numpy(), table[x.view(np.uint8)])
      # a table for every 32 int16 values, from the smallest to the largest one
      wide, steps = np.linspace(-32768, 32767, 64).astype(np.int16), rng.integers(-32768, 32768, (2049,), dtype=np.int16)
      out = Tensor(steps).realize()[(Tensor(wide).realize().int() + 32784) >> 5]
      np.testing.assert_array_equal(out.numpy(), steps[(wide.astype(int) + 32784) >> 5])
      with Context(DEV="NULL:ESP32S3"):
        self.assertIn(" __esp32s3_vlut16((", self._render(E(2049, dt=dtypes.int16)[(E(64, dt=dtypes.int16).int() + 32784) >> 5]))
      # an int8 table in a kernel with int16 vectors, and uint8 values that are numbers there
      ut, small = xt.bitcast(dtypes.uint8).contiguous().realize(), rng.integers(-128, 128, (256,), dtype=np.int8)
      out = xt.int().lshift(8).cast(dtypes.int16).cat(Tensor(small).realize()[ut].int().lshift(8).cast(dtypes.int16), (ut < 200).where(at, bt), dim=1)
      u, wide = x.view(np.uint8), x.astype(np.int16)
      np.testing.assert_array_equal(out.numpy(), np.concatenate([wide * 256, small.astype(np.int16)[u] * 256, np.where(u < 200, a, b)], 1))
      with Context(DEV="NULL:ESP32S3"):
        found = E(256)[E(4, 16).bitcast(dtypes.uint8).contiguous()]
        src = self._render(E(4, 16).int().cat(found.int(), dim=1).lshift(8).cast(dtypes.int16))
        for name in ("vlutx", "vext", "vextu"): self.assertIn(f" __esp32s3_{name}((", src)
      for c in (-128, -129, -200, 200):
        out = ((xt.int() * c) >> 8).clip(-128, 127).cast(dtypes.int8)
        np.testing.assert_array_equal(out.numpy(), np.clip((x.astype(int) * c) >> 8, -128, 127), err_msg=f"factor {c}")
      # a sum that is clamped to int16 in a kernel with int8 vectors
      m, w = rng.integers(-100, 100, (32, 24), dtype=np.int8), rng.integers(-100, 100, (24, 32), dtype=np.int8)
      for lo, hi in ((-32768, 32767), (-128, 127)):
        out = (Tensor(m).matmul(Tensor(w), dtype=dtypes.int32) >> 3).clip(lo, hi).sum(0)
        np.testing.assert_array_equal(out.numpy(), np.clip((m.astype(int) @ w) >> 3, lo, hi).sum(0), err_msg=f"clamp {lo} {hi}")

  @needs_target
  def test_lanes_of_a_factor(self):
    """every lane has its own values of both factors, but only those of the weights are consecutive in memory"""
    rng = np.random.default_rng(0)
    for dt, shift in ((np.int8, 7), (np.int16, 14)):
      w, by_lane, half = [rng.integers(np.iinfo(dt).min, np.iinfo(dt).max, s, dtype=dt) for s in ((8, 16), (16, 8), (2, 8, 8))]
      with open_esp32s3(TARGET):
        wt, xt, (p, q) = Tensor(w).realize(), Tensor(by_lane).realize(), [Tensor(x).realize() for x in half]
        for name, a, want in (("far apart", xt.T, by_lane.T), ("two buffers", p.cat(q, dim=1), np.concatenate(half, 1)),
                              ("padding", p.pad(((0, 0), (0, 8))), np.pad(half[0], ((0, 0), (0, 8)))),
                              ("padding before", p.pad(((0, 0), (8, 0))), np.pad(half[0], ((0, 0), (8, 0))))):
          with self.subTest(name, dt=dt.__name__):
            out = (((a.int() * wt).sum(0) + (1 << shift-1)) >> shift).clip(np.iinfo(dt).min, np.iinfo(dt).max).cast(wt.dtype)
            want = (((want.astype(int) * w).sum(0).astype(np.int32) + (1 << shift-1)) >> shift).clip(np.iinfo(dt).min, np.iinfo(dt).max)
            np.testing.assert_array_equal(out.numpy(), want)

  @needs_target
  def test_prelu(self):
    """every value with every factor. The half that is added for a shift of 9 is no int8 factor: that PReLU is still selected"""
    def prelu(x:Tensor, a:Tensor, shift:int, times:int) -> Tensor:
      neg = ((x.int() * a.int() + (1 << shift-1)) >> shift).clip(-128, 127).cast(dtypes.int8)
      return (x < 0).where(neg, (x.int() * times).clip(-128, 127).cast(dtypes.int8) if times > 1 else x)
    x, a = np.repeat(np.arange(-128, 128, dtype=np.int8), 256), np.tile(np.arange(-128, 128, dtype=np.int8), 256)
    for shift, times, helper in ((1, 1, "vprelu"), (7, 2, "vprelu2"), (8, 1, "vprelu"), (9, 1, "vsel")):
      with self.subTest(shift=shift, times=times):
        with Context(DEV="NULL:ESP32S3"): self.assertIn(f" __esp32s3_{helper}((", self._render(prelu(E(64), E(64), shift, times)))
        want = np.where(x < 0, (x.astype(int) * a + (1 << shift-1)) >> shift, x.astype(int) * times).clip(-128, 127)
        with open_esp32s3(TARGET): np.testing.assert_array_equal(prelu(Tensor(x), Tensor(a), shift, times).numpy(), want)

  def test_load_that_is_never_valid(self):
    # cut and joined twice at the same place: in the first part of the second concat is a load of the second part of the first one
    with Context(DEV="NULL:ESP32S3"):
      x = E(100, 64)
      y = x[:96].cat(x[96:])
      self.assertIn("__esp32s3_vcopy(", kernel_body(self._render(y[:96].cat(y[96:]).contiguous())))

  def test_scalar_loops_follow_the_output(self):
    """the exporter changes the order of values in memory. A copy still writes one line of the cache after the other, whatever its loops are"""
    from tinygrad.uop import Ops
    with Context(DEV="NULL:ESP32S3"):
      ast = E(40, 64).permute(1, 0).contiguous().schedule_linear().src[0].body
      i, j = [u for u in ast.toposort() if u.op is Ops.RANGE]
      for body in (ast, ast.substitute({i: i.replace(arg=j.arg), j: j.replace(arg=i.arg)})):
        self.assertIn("void E_64_", to_program(body, Device["NULL"].renderer).src[2].arg)

  @needs_target
  def test_loop_goes_backwards(self):
    """the weights have 3 parts of 12 KB, and every part reads the input again: for 50 pixels that is more than the cache keeps, so the pixels go
    back and forth. For 2 pixels only the loop over the parts can use what is still in the cache. 800 pixels go in blocks that stay there, with the
    weights"""
    def conv(x:Tensor, w:Tensor) -> Tensor:  # w: blocks of 16 output channels
      y = (x.reshape(-1, 1, w.shape[1], 1).int() * w.reshape(1, *w.shape)).sum(2)
      return ((y + 256) >> 9).clip(-128, 127).cast(dtypes.int8)
    rng = np.random.default_rng(0)
    for pixels, turns in ((100, [50]), (4, [3]), (800, [3, 80])):  # two cores
      x, w = rng.integers(-128, 128, (pixels, 256), dtype=np.int8), rng.integers(-128, 128, (9, 256, 16), dtype=np.int8)
      with Context(DEV="NULL:ESP32S3"): src = self._render(conv(E(*x.shape), E(*w.shape)))
      self.assertEqual(re.findall(r"< (\d+); \w+ \+= \w+_by\)", src), list(map(str, turns)))
      want = ((np.einsum("pi,bio->pbo", x.astype(np.int32), w.astype(np.int32)) + 256) >> 9).clip(-128, 127)
      with open_esp32s3(TARGET): np.testing.assert_array_equal(conv(Tensor(x), Tensor(w)).numpy(), want)

  @needs_target
  def test_cores_share_an_odd_loop(self):
    # one core does 23 rows and the other one 22: no step has a condition, that would be slow
    a, b = [np.random.default_rng(i).integers(-2000, 2000, (n, 256), dtype=np.int16) for i, n in enumerate((45, 16))]
    def mul(a:Tensor, b:Tensor) -> Tensor: return ((a.int() @ b.int().T + 16384) >> 15).clip(-32768, 32767).cast(dtypes.int16)
    with Context(DEV="NULL:ESP32S3"): src = self._render(mul(E(*a.shape, dt=dtypes.int16), E(*b.shape, dt=dtypes.int16)))
    self.assertIn("void r_2_23_16_256(", src)
    self.assertIn("__esp32s3_qdot16_", kernel_body(src))
    self.assertNotIn("if (", kernel_body(src))
    want = ((a.astype(np.int64) @ b.T.astype(np.int64) + 16384) >> 15).clip(-32768, 32767)
    with open_esp32s3(TARGET): np.testing.assert_array_equal(mul(Tensor(a), Tensor(b)).numpy(), want)
    # the cores can not become the lanes of a vector then
    from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
    from tinygrad.codegen.opt.postrange import AxisType, Scheduler
    with Context(DEV="NULL:ESP32S3"): k = Scheduler((E(7, 3) + 1).schedule_linear().src[0].body, Device["NULL"].renderer)
    k.apply_opt(Opt(OptOps.SPLIT, 0, (2, AxisType.GLOBAL, True)))
    with self.assertRaises(KernelOptError): k.apply_opt(Opt(OptOps.SPLIT, k.axis_types.index(AxisType.GLOBAL), (0, AxisType.UPCAST)))

  @needs_target
  def test_conv_without_prune(self):
    # the weights are not laid out again: the window is stored in their order, once for all output channels
    rng = np.random.default_rng(3)
    xn, wn = rng.integers(-128, 128, (1, 6, 5, 16), dtype=np.int8), rng.integers(-128, 128, (20, 16, 3, 3), dtype=np.int8)
    def nchw(x:Tensor, w:Tensor) -> Tensor: return x.int().conv2d(w.int(), padding=1)
    def nhwc(x:Tensor, w:Tensor) -> Tensor: return (nchw(x.permute(0, 3, 1, 2), w) >> 12).cast(dtypes.int8)
    # the rows of an input with the channels first are consecutive too, but the 3 steps of the kernel are no vector
    for conv, xl in ((nhwc, xn), (nchw, xn.transpose(0, 3, 1, 2).copy())):
      with Context(DEV="CPU"): ref = conv(Tensor(xl), Tensor(wn)).numpy()
      with open_esp32s3(TARGET):
        x, w = Tensor(xl).realize(), Tensor(wn).realize()
        np.testing.assert_array_equal(conv(x, w).numpy(), ref)
        src = to_program(conv(x, w).schedule_linear().src[-1].body, Device[Device.DEFAULT].renderer).src[2].arg
      # the loop over the output channels, that are shared by two cores, starts after the window is stored
      self.assertRegex(kernel_body(src), r"(?s)\*\(buf0\+[^;]*;[ \n}]*for \(int (\w+) = 0; \1 < [12]0; \1\+\+\) \{[^}]*__esp32s3_qdot_3\(\(buf0")

  @needs_target
  def test_ops_pie_dtypes_trunc_var_and_sram(self):
    rng = np.random.default_rng(7)
    with open_esp32s3(TARGET):
      # MLP + SiLU + Softmax
      x_np, w1_np, b1_np, w2_np = [rng.standard_normal(s).astype(np.float32) * 0.2 for s in ((2, 16), (16, 24), (24,), (24, 8))]
      out = ((Tensor(x_np) @ Tensor(w1_np) + Tensor(b1_np)).silu() @ Tensor(w2_np)).softmax(axis=-1).numpy()
      h = x_np @ w1_np + b1_np
      lg = (h / (1 + np.exp(-h))) @ w2_np
      lg -= lg.max(axis=-1, keepdims=True)
      np.testing.assert_allclose(out, np.exp(lg) / np.exp(lg).sum(axis=-1, keepdims=True), rtol=1e-4, atol=1e-4)

      # __esp32s3_truncf edge cases (signed zero, inf, nan, large ints)
      tv = np.array([0.0, -0.0, 0.25, -0.25, 1.9, -1.9, 1e9, -1e9, np.inf, -np.inf, np.nan], dtype=np.float32)
      to = Tensor(tv).trunc().numpy()
      np.testing.assert_array_equal(np.isnan(to), np.isnan(np.trunc(tv)))
      np.testing.assert_array_equal(to[~np.isnan(tv)], np.trunc(tv)[~np.isnan(tv)])
      self.assertTrue(np.signbit(to[1]) and not np.signbit(to[0]))

      # ties, signed zero, the 2^22..2^23 range, inf, nan
      rv = np.array([-3.5, -2.5, -1.5, -0.5, -0.25, -0.0, 0.0, 0.25, 0.5, 1.5, 2.5, 3.5, 0.49999997, -0.49999997, 2.5000002,
                     4194303.5, -4194304.5, 6291455.5, 8388607.0, 8388608.0, 1e9, -1e9, np.inf, -np.inf, np.nan], dtype=np.float32)
      rv = np.concatenate([rv, (rng.standard_normal(4096) * 1000).astype(np.float32), rng.integers(-2000, 2000, 4096).astype(np.float32) / 4])
      with Context(DEV="CPU"): rounded, floored = Tensor(rv).round().numpy(), Tensor(rv).floor().numpy()
      np.testing.assert_array_equal(Tensor(rv).round().numpy(), rounded)
      np.testing.assert_array_equal(Tensor(rv).floor().numpy(), floored)
      # and floor.s and round.s with clamps
      nv = rv[~np.isnan(rv)]
      for lo, hi, fdt in ((-128, 127, dtypes.int8), (-32768, 32767, dtypes.int16), (-5, 90, dtypes.int16), (0, 255, dtypes.uint8)):
        np.testing.assert_array_equal(Tensor(nv).add(0.5).floor().clip(lo, hi).cast(fdt).numpy(), np.clip(np.floor(nv + np.float32(0.5)), lo, hi))
        for zp in (0, -10, 128):
          np.testing.assert_array_equal(Tensor(nv).round().add(zp).clip(lo, hi).cast(fdt).numpy(), np.clip(np.round(nv) + zp, lo, hi))

      # PIE int8 & int16 exact matmul (including fused broadcasted bias add)
      for dt, np_dt, shapes in [(dtypes.int8, np.int8, [(4, 16, 4), (8, 32, 12), (5, 48, 7)]),
                                (dtypes.int16, np.int16, [(4, 8, 4), (6, 24, 10), (3, 16, 5)])]:
        for M, K, N in shapes:
          a, b = rng.integers(-100, 100, (M, K), dtype=np_dt), rng.integers(-100, 100, (K, N), dtype=np_dt)
          bias = rng.integers(-50, 50, (N,), dtype=np.int32)
          np.testing.assert_array_equal((Tensor(a).matmul(Tensor(b), dtype=dtypes.int32) + Tensor(bias)).numpy(),
                                        a.astype(np.int32) @ b.astype(np.int32) + bias)
      # one dot product (hoisted ACCX), batch=1 GEMV, unrolled K=32 FC, fused PW+GAP multi-reduce, & unaligned-slice safety
      assert_mm(Tensor(rng.integers(-128, 128, (1024,), dtype=np.int8)), Tensor(rng.integers(-128, 128, (1024,), dtype=np.int8)))
      assert_mm(Tensor(rng.integers(-64, 64, (128,), dtype=np.int8)), Tensor(rng.integers(-64, 64, (128, 128), dtype=np.int8)).T)
      assert_mm(Tensor(rng.integers(-64, 64, (1, 32), dtype=np.int8)), Tensor(rng.integers(-64, 64, (12, 32), dtype=np.int8)).T)
      px, pw = rng.integers(-32, 32, (64, 32), dtype=np.int8), rng.integers(-32, 32, (32, 32), dtype=np.int8)
      np.testing.assert_array_equal((Tensor(px).matmul(Tensor(pw).T, dtype=dtypes.int32) >> 6).clip(0, 127).sum(axis=0).numpy(),
                                    np.clip((px.astype(np.int32) @ pw.T.astype(np.int32)) >> 6, 0, 127).sum(axis=0))
      # sums of int8 vectors: over the image, over windows, from an address that is not aligned, and too many of them for a lane
      gx = rng.integers(-128, 128, (12, 16, 32), dtype=np.int8)
      gx[:, :, :3] = [-128, 127, 0]
      np.testing.assert_array_equal(Tensor(gx).int().sum((0, 1)).numpy(), gx.astype(np.int32).sum((0, 1)))
      for f in (lambda x: x.reshape(3, 4, 4, 4, 32).sum((1, 3)), lambda x: x.reshape(48, 128)[:, 5:101].sum(0)):
        np.testing.assert_array_equal(f(Tensor(gx).int()).numpy(), f(gx.astype(np.int32)))
      # too many values that are calculated: they are not stored
      kx, kw = rng.integers(-32, 32, (200, 16), dtype=np.int8), rng.integers(-32, 32, (16, 32), dtype=np.int8)
      np.testing.assert_array_equal((Tensor(kx).matmul(Tensor(kw), dtype=dtypes.int32) >> 6).clip(-128, 127).cast(dtypes.int8).int().sum(0).numpy(),
                                    np.clip((kx.astype(np.int32) @ kw) >> 6, -128, 127).sum(0))
      lx = np.full((5000, 16), -128, dtype=np.int8)
      np.testing.assert_array_equal(Tensor(lx).int().sum(0).numpy(), lx.astype(np.int32).sum(0))
      # rows from addresses that are not aligned, with numbers of channels that are no multiple of 8, for int8 and int16
      for C, off, udt in itertools.product((3, 7, 11, 17, 33, 45, 49, 51), (0, 1, 13), (np.int8, np.int16)):
        ux, uw = rng.integers(-128, 128, (20, 64), dtype=udt), rng.integers(-60, 60, (C, 16), dtype=udt)
        np.testing.assert_array_equal((Tensor(ux)[:, off:off+C].int() @ Tensor(uw).int() >> 9).clip(-128, 127).cast(Tensor(ux).dtype).numpy(),
                                      np.clip((ux[:, off:off+C].astype(np.int32) @ uw.astype(np.int32)) >> 9, -128, 127))
      # int8 NHWC 3x3 convs padded with a nonzero zero point (stride 1 and 2): vectors in runs of 6 and less, an odd number of them in one group and
      # an odd number of rows, several groups and window loops, and 3 input channels (27 values packed into 2 vectors) for 1 or more loops of rows
      for (h, w, ci, co, st, pv) in [
        (7, 5, 32, 4, 1, -110), (6, 6, 16, 3, 2, -128), (4, 5, 80, 32, 1, -110), (4, 4, 128, 16, 1, 5), (3, 3, 16, 7, 1, 0), (4, 4, 51, 16, 1, 5),
        (8, 7, 3, 16, 2, -128), (5, 6, 3, 32, 1, -128), (5, 4, 3, 5, 1, 7), (6, 5, 2, 16, 1, -1),
      ]:
        cx, cw = rng.integers(-128, 128, (1, h, w, ci), dtype=np.int8), rng.integers(-128, 128, (co, 3, 3, ci), dtype=np.int8)
        got = conv(Tensor(cx), Tensor(cw).permute(0, 3, 1, 2), pad=pv, stride=st).numpy()
        xp = np.pad(cx.astype(np.int32), ((0, 0), (1, 1), (1, 1), (0, 0)), constant_values=pv)
        ref = np.array([[[np.einsum("abc,oabc->o", xp[0, i:i+3, j:j+3], cw.astype(np.int32)) for j in range(0, w, st)] for i in range(0, h, st)]])
        np.testing.assert_array_equal(got, ref)
      u_x = rng.integers(-64, 64, (35,), dtype=np.int8)
      u_w = rng.integers(-64, 64, (16, 32), dtype=np.int8)
      assert_mm(Tensor(u_x)[1:33], Tensor(u_w).T)
      assert_mm(Tensor(u_x).realize()[1:33].contiguous(), Tensor(u_w).T)
      # Bool-buffer gated PIE operand
      mb = np.array([[True], [False], [True], [False]])
      ma, mw = rng.integers(-64, 64, (4, 32), dtype=np.int8), rng.integers(-64, 64, (8, 32), dtype=np.int8)
      np.testing.assert_array_equal(Tensor(mb).where(Tensor(ma), 0).matmul(Tensor(mw).T, dtype=dtypes.int32).numpy(),
                                    np.where(mb, ma, 0).astype(np.int32) @ mw.T.astype(np.int32))
      # two bool buffers are one gate, with a pad value on either side; two pad values are not
      mc = np.array([[True], [True], [False], [False]])
      for p0, p1 in [(0, 0), (5, 5), (5, 0)]:
        for got, ref in [(Tensor(mb).where(Tensor(mc).where(Tensor(ma), p1), p0), np.where(mb, np.where(mc, ma, p1), p0)),
                         (Tensor(mb).where(p0, Tensor(mc).where(Tensor(ma), p1)), np.where(mb, p0, np.where(mc, ma, p1)))]:
          np.testing.assert_array_equal(got.cast(dtypes.int8).matmul(Tensor(mw).T, dtype=dtypes.int32).numpy(),
                                        ref.astype(np.int32) @ mw.T.astype(np.int32))
      # int16 operands with a pad value whose two bytes differ
      pa, pw = rng.integers(-3000, 3000, (30, 32), dtype=np.int16), rng.integers(-3000, 3000, (12, 32), dtype=np.int16)
      np.testing.assert_array_equal(Tensor(pa).pad(((1, 1), (0, 0)), value=300).matmul(Tensor(pw).T, dtype=dtypes.int32).numpy(),
                                    np.pad(pa.astype(np.int32), ((1, 1), (0, 0)), constant_values=300) @ pw.T.astype(np.int32))
      # a choice between two buffers is not a gate with a pad value
      ca, cb, cw = [rng.integers(-64, 64, sh, dtype=np.int8) for sh in ((40, 64), (40, 64), (12, 64))]
      cm = np.arange(40).reshape(40, 1) % 3 == 0
      assert_mm(Tensor(cm).where(Tensor(ca), Tensor(cb)), Tensor(cw).T)
      # Symbolic Variable K on int8 matmul + odd-axis dual-core PIE matmul (PADTO + GLOBAL)
      vk = Variable("vk", 1, 32).bind(16)
      sa, sb = rng.integers(-64, 64, (4, 32), dtype=np.int8), rng.integers(-64, 64, (32, 8), dtype=np.int8)
      np.testing.assert_array_equal(Tensor(sa).realize()[:, :vk].matmul(Tensor(sb).realize()[:vk, :], dtype=dtypes.int32).numpy(),
                                    sa[:, :16].astype(np.int32) @ sb[:16, :].astype(np.int32))
      assert_mm(Tensor(rng.integers(-32, 32, (7, 7, 128), dtype=np.int8)), Tensor(rng.integers(-32, 32, (15, 128), dtype=np.int8)).T)

      # Emulated half / bf16 / fp8 / int64 + symbolic Variable
      np.testing.assert_allclose((Tensor([1.5, -2.25, 0.0, 4.0], dtype=dtypes.half) * 3.0 - 0.5).float().numpy(), [4.0, -7.25, -0.5, 11.5], atol=1e-2)
      np.testing.assert_allclose((Tensor([1.5, -2.0, 0.5, 4.0], dtype=dtypes.bfloat16) + 1.5).float().numpy(), [3.0, -0.5, 2.0, 5.5], atol=1e-1)
      np.testing.assert_allclose((Tensor([1.0, -2.0, 4.0, 0.5], dtype=dtypes.fp8e4m3) * 2.0).float().numpy(), [2.0, -4.0, 8.0, 1.0], atol=0.5)
      i64a, i64b = np.array([10**12, -10**12, 42], dtype=np.int64), np.array([123456789, 10**12, -42], dtype=np.int64)
      np.testing.assert_array_equal((Tensor(i64a) + Tensor(i64b)).numpy(), i64a + i64b)
      np.testing.assert_allclose((Tensor([1.0, 2.0, 3.0, 4.0]).realize() * Variable("s", 1, 10).bind(3)).numpy(), [3.0, 6.0, 9.0, 12.0])
      np.testing.assert_equal(Tensor.ones(4, 10).contiguous().realize()[:, :Variable("n", 1, 10).bind(3)].sum(axis=1).numpy(), [3, 3, 3, 3])

  def test_aot_export_fuses_tables(self):
    from extra.esp32s3.export_esp32s3 import export_esp32s3
    rng = np.random.default_rng(7)
    with Context(DEV="CPU"):
      w, table = [Tensor(rng.integers(-32, 32, s, dtype=np.int8)).realize() for s in ((16, 16), (256,))]
      def conv(x:Tensor) -> Tensor: return (x.matmul(w, dtype=dtypes.int32) >> 6).clip(-128, 127).cast(dtypes.int8)
      def look(y:Tensor) -> Tensor: return lookup(table, y.bitcast(dtypes.uint8))
      def with_values(x:Tensor):  # the values before the table are an output of the model
        y = conv(x).contiguous()
        return y, look(y)
      def twice(x:Tensor): return look(y:=conv(x)) + y.flip(0) // 2
      for fn, kernels in ((lambda x: look(conv(x)), 1), (with_values, 2), (twice, 2)):
        _, src, stats = export_esp32s3(fn, Tensor(np.zeros((8, 16), dtype=np.int8)))
        self.assertEqual(stats["num_kernels"], kernels)
        for i in range(2 if fn is with_values else 1): self.assertIn(f"((void*)output{i},", src)

  def test_aot_export_mean(self):
    # the mean of an image adds vectors, from memory or as they are calculated
    from extra.esp32s3.export_esp32s3 import export_esp32s3
    with Context(DEV="CPU"):
      w = Tensor(np.random.default_rng(7).integers(-32, 32, (16, 32), dtype=np.int8)).realize()
      def mean(x:Tensor) -> Tensor: return (x.int().sum(0).float() * 0.03 + 0.5).floor().clip(-128, 127).cast(dtypes.int8)
      for f in (mean, lambda x: mean((x.matmul(w, dtype=dtypes.int32) >> 6).clip(0, 127).cast(dtypes.int8))):
        _, src, stats = export_esp32s3(f, Tensor(np.zeros((49, 16), dtype=np.int8)))
        self.assertEqual((stats["num_kernels"], len(re.findall(r"^ +__esp32s3_qadd\(", src, re.M))), (1, 1))

  def test_aot_export_window_inside(self):
    # where all of a padded window is inside, its rows are read with one call each
    from extra.esp32s3.export_esp32s3 import export_esp32s3
    with Context(DEV="CPU"):
      for groups, call in ((1, r"qrow_16\(.*, 3\);"), (16, r"qtaps_3\(")):
        w = Tensor(np.random.default_rng(7).integers(-32, 32, (16, 16//groups, 3, 3), dtype=np.int8)).realize()
        def f(x:Tensor):
          y = x.int().permute(0, 3, 1, 2).conv2d(w, padding=1, groups=groups)
          return (y >> 7).clip(-128, 127).cast(dtypes.int8).permute(0, 2, 3, 1)
        _, src, _ = export_esp32s3(f, Tensor(np.zeros((1, 8, 8, 16), dtype=np.int8)))
        self.assertEqual(len(re.findall(r"if \(\w+\) __esp32s3_" + call, src)), 3)

  def test_aot_export_table_after_concat(self):
    # the index of the table has the axis of the concat as r//16 and r%16. That is not a reason to split this axis of the weights
    from extra.esp32s3.export_esp32s3 import export_esp32s3
    rng = np.random.default_rng(3)
    with Context(DEV="CPU"):
      w, v, table = [Tensor(rng.integers(-32, 32, n, dtype=np.int8)).realize() for n in ((32, 16, 1, 1), (64, 48, 1, 1), (256,))]
      def req(y:Tensor, n:int) -> Tensor: return (y >> n).clip(-128, 127).cast(dtypes.int8)
      def f(x:Tensor):
        a, b = req(x.int().permute(0, 3, 1, 2).conv2d(w), 6).permute(0, 2, 3, 1).contiguous().split(16, dim=3)
        y = req(a.int() * 4, 1).cat(req(b.int() * 4, 1), x, dim=3)
        return lookup(table, req(y.int().permute(0, 3, 1, 2).conv2d(v), 7).permute(0, 2, 3, 1).bitcast(dtypes.uint8))
      _, src, _ = export_esp32s3(f, Tensor(np.zeros((1, 6, 5, 16), dtype=np.int8)))
    self.assertEqual(len(re.findall(r"void r_\w+\(", src)), 2)
    self.assertNotIn("ee.vmulas.s8.accx", src)

  def test_kernels_in_chains(self):
    # a value that one kernel reads is read right after it is written, if the output of that kernel is not larger and nothing else has to come first
    from extra.esp32s3.row_schedule import _in_chains
    from tinygrad.uop.ops import UOp
    def kernel(outs:tuple[UOp, ...], ins:tuple[UOp, ...]) -> UOp:
      r, ps = UOp.range(64, 0), [b.param_like(i) for i, b in enumerate((*outs, *ins))]
      value = sum((p.index(r) for p in ps[len(outs)+1:]), ps[len(outs)].index(r))
      return UOp.group(*(p.index(r).store(value) for p in ps[:len(outs)])).end(r).sink().call(*outs, *ins)
    x, a, b, c, d, e, f = [UOp.new_buffer("NULL", n, dtypes.int8) for n in (64, 64, 64, 64, 64, 128, 64)]
    def order(*args:tuple) -> list[int]:
      calls = [kernel(out if isinstance(out, tuple) else (out,), ins) for out, *ins in args]
      return [calls.index(k) for k in _in_chains(calls)]
    self.assertEqual(order((a, x), (b, x), (c, a), (d, b), (f, c, d)), [0, 2, 1, 3, 4])
    self.assertEqual(order((a, x), (b, x), (e, a), (d, b)), [0, 1, 3, 2])     # e is larger than a
    self.assertEqual(order((a, x), (b, a), (c, b), (d, a)), [0, 1, 2, 3])     # two kernels read a
    self.assertEqual(order((a, x), (b, c), (c, a), (d, c)), [0, 1, 2, 3])     # the old value of c is read first
    self.assertEqual(order((a, x), (b, c), ((d, c), a), (f, d)), [0, 1, 2, 3])  # also if it is the second output
    self.assertEqual(order(((a, e), x), (b, x), (c, e), (d, b)), [0, 2, 1, 3])  # a value is a second output

  def test_aot_export_padded_single_channel(self):
    # every vector of a padded input is read or it is zeros: the windows are not copied value by value, also if there are no output channels to unroll
    from extra.esp32s3.export_esp32s3 import export_esp32s3
    with Context(DEV="CPU"):
      w = Tensor(np.random.default_rng(7).integers(-32, 32, (1, 32, 5, 5), dtype=np.int8)).realize()
      def f(x:Tensor): return x.int().permute(0, 3, 1, 2).conv2d(w, padding=2)
      _, src, _ = export_esp32s3(f, Tensor(np.zeros((1, 16, 16, 32), dtype=np.int8)))
    self.assertRegex(src, r"__esp32s3_qdot_2\(\(.*\) \? \(data1_\w+\+.* : \(buf\d+\+0\)\)")
    self.assertNotIn("?*(data1", src)

  @needs_target
  def test_direct_run_is_the_export(self):
    # TinyJit(prune=True) knows the weights as the export does: it runs the same kernels. A state is not a weight, and an input neither
    from extra.esp32s3.export_esp32s3 import export_esp32s3
    rng = np.random.default_rng(11)
    data = [rng.integers(-32, 32, s, dtype=np.int8) for s in ((32, 16, 1, 1), (32, 1, 3, 3), (256,))]
    data.append(rng.integers(-500, 500, (32,), dtype=np.int32))
    def model():
      w1, w2, table, bias = [Tensor(d).realize() for d in data]
      def req(y:Tensor, n:int) -> Tensor: return ((y + (1 << n-1)) >> n).clip(-128, 127).cast(dtypes.int8)
      def f(x:Tensor):
        y = req(req(x.int().permute(0, 3, 1, 2).conv2d(w1, bias), 5).int().conv2d(w2, bias, groups=32, padding=1), 6)
        y = lookup(table, y.bitcast(dtypes.uint8)).contiguous()
        return ((y.float() * 0.05).softmax(1) * 127).round().cast(dtypes.int8).int().mul(y).sum((2, 3)).contiguous()
      return f
    def kernels(src:str) -> set[str]: return set(re.findall(r"void [rE]_\w+(\(.*?^\})", src, re.M | re.S))
    xs = rng.integers(-128, 128, (3, 1, 6, 5, 16), dtype=np.int8)
    with Context(DEV="CPU"):
      want, exported = [model()(Tensor(x)).numpy() for x in xs], kernels(export_esp32s3(model(), Tensor(xs[0]), cores=CORES)[1])
    with open_esp32s3(TARGET):
      f = TinyJit(model(), prune=True)
      for x, y in zip(xs, want): np.testing.assert_array_equal(f(Tensor(x).realize()).numpy(), y)
      direct = "\n".join(c.body.src[2].arg for c in f.captured.src[0].src)
      self.assertIn("ee.srcmb.s8.qacc", direct)
      self.assertEqual(kernels(direct), exported)
      state = Tensor(np.zeros((1, 32), dtype=np.int8)).realize()
      @TinyJit(prune=True)
      def g(x:Tensor):
        state.assign(((state.int() + x.int() * 3) >> 1).clip(-128, 127).cast(dtypes.int8)).realize()
        return (state.int() * 2).realize()
      ref = np.zeros((1, 32), dtype=int)
      for x in rng.integers(-128, 128, (4, 1, 32), dtype=np.int8):
        ref = np.clip((ref + x.astype(int) * 3) >> 1, -128, 127)
        np.testing.assert_array_equal(g(Tensor(x).realize()).numpy(), ref * 2)

  def test_prune_weights_of_one_value(self):
    # the second part of a concat has weights that are all the same: they are laid out like others, and the kernel has vectors
    rng = np.random.default_rng(12)
    xs = rng.integers(-128, 128, (3, 1, 24, 6, 6), dtype=np.int8)
    data = [(rng.integers(-32, 32, (32, 24, 1, 1), dtype=np.int8), np.arange(32, dtype=np.int32)),
            (np.full((48, 24, 1, 1), 3, np.int8), np.arange(48, dtype=np.int32))]
    def model():
      parts = [(Tensor(w).realize(), Tensor(b).realize()) for w, b in data]
      def f(x:Tensor):
        ys = [(x.int().conv2d(w, b) >> 7).clip(-128, 127).cast(dtypes.int8) for w, b in parts]
        return ys[0].cat(ys[1], dim=1).permute(0, 2, 3, 1).contiguous()
      return f
    with Context(DEV="CPU"): want = [model()(Tensor(x)).numpy() for x in xs]
    with open_esp32s3(TARGET):
      f = TinyJit(model(), prune=True)
      for x, y in zip(xs, want): np.testing.assert_array_equal(f(Tensor(x).realize()).numpy(), y)
      self.assertTrue(any("ee.srcmb.s8.qacc" in c.body.src[2].arg for c in f.captured.src[0].src))

  def test_prune_keeps_state(self):
    # of the official JIT: a kernel that reads or writes state is not the same in each call, also if it does not use the input
    with Context(DEV="CPU"):
      for prune in (False, True):
        n, a, b = [Tensor(np.full(4, v, dtype=np.float32)).realize() for v in (0, 1, 2)]
        def f(x:Tensor) -> Tensor:
          n.assign(n + 1).realize()
          Tensor.realize(na:=b + x, nb:=a * 0.5)
          Tensor.realize(a.assign(na), b.assign(nb))
          return (x * n + a - b).realize()
        jit, state = TinyJit(f, prune=prune), (0, 1, 2)
        for i in range(5):
          state = (state[0] + 1, state[2] + i, state[1] * 0.5)
          self.assertEqual(jit(Tensor(np.full(4, i, dtype=np.float32)).realize()).tolist(), [i * state[0] + state[1] - state[2]] * 4)

  def test_aot_export_memory(self):
    """what a model keeps from call to call, and outputs that are something else too: the C does what the model does, for some calls"""
    from extra.esp32s3.export_esp32s3 import esp32s3_program, export_esp32s3
    rng = np.random.default_rng(5)
    x8, w8 = rng.integers(-90, 90, (8, 16), dtype=np.int8), rng.integers(-30, 30, (16, 16), dtype=np.int8)
    xf = rng.standard_normal((8, 16)).astype(np.float32)
    def value(v, dtype=np.float32) -> Tensor: return Tensor(np.broadcast_to(np.asarray(v, dtype=dtype), (8, 16)).copy()).realize()
    def realize_inside():
      return lambda x: ((x * 2).realize() + 1).sum(0)
    def stream():  # more layers behind it, their values must not get the memory of the state
      s = value(3)
      return lambda x: ((s.assign(s * 0.5 + x) * 2).T.contiguous() + 1).contiguous().T + 1
    def counter():
      n = value(0)
      def f(x:Tensor):
        n.assign(n + 1).realize()
        return x * n
      return f
    def swap():
      a, b = value(1), value(2)
      def f(x:Tensor):
        Tensor.realize(na:=b + x, nb:=a * 0.5)
        Tensor.realize(a.assign(na), b.assign(nb))
        return a - b
      return f
    def cache():  # made in the first call
      made: list[Tensor] = []
      def f(x:Tensor):
        if not made: made.append(Tensor.zeros(4, 16).contiguous().realize())
        made[0].assign(made[0][1:].cat(x[:1])).realize()
        return made[0].sum(0)
      return f
    def part():
      s = value(np.arange(16))
      def f(x:Tensor):
        s[1:2].assign(x[:1])
        return s.sum(0), s
      return f
    def int8_state():
      s, w = value(np.arange(128).reshape(8, 16), np.int8), Tensor(w8).realize()
      def f(x:Tensor):
        s.assign(((s.matmul(w, dtype=dtypes.int32) + 64) >> 7).clip(-128, 127).cast(dtypes.int8) + x // 4).realize()
        return s.matmul(w, dtype=dtypes.int32)
      return f
    def outputs():
      w = value(np.arange(16))
      def f(x:Tensor):
        y = (x + 1).contiguous()
        return y, y, y[2:4], w, x, x[2:4], x.T, x.bitcast(dtypes.int32), Tensor.ones(4, 4)
      return f
    def computed_weight():
      w = Tensor(w8).realize()
      return lambda x: ((x.matmul((w.int() // 2).cast(dtypes.int8).contiguous(), dtype=dtypes.int32) + 64) >> 7).clip(-128, 127).cast(dtypes.int8)
    def jitted(): return TinyJit(lambda x: (x * 2 + 1).realize())
    # the kernels, and the bytes that are kept: of the weights and of the state, if it is not 0
    cases = [(realize_inside, xf, 2, 0), (stream, xf, 4, 512), (counter, xf, 2, 0), (swap, xf, 5, 1024), (cache, xf, 3, 0), (part, xf, 3, 512),
             (int8_state, x8, 3, 640), (outputs, xf, 7, 576), (computed_weight, x8, 1, 256), (jitted, xf, 2, 0)]
    for make, x, num_kernels, flash in cases:
      with self.subTest(make.__name__):
        with Context(DEV="CPU"):
          f, want = make(), []
          for i in range(3):
            y = f(Tensor(x + i).realize())
            want.append([t.numpy().copy() for t in (y if isinstance(y, tuple) else (y,))])
          model = make()
          header, src, stats = export_esp32s3(model, Tensor(x), cores=CORES)
          self.assertEqual((stats["num_kernels"], stats["flash_weight_bytes"]), (num_kernels, flash))
          # an export does not change the model
          if make is not jitted: self.assertEqual(export_esp32s3(model, Tensor(x), cores=CORES)[1], src)
        if HAS_TARGET and _xtensa_gcc() is not None:
          with open_esp32s3(TARGET):
            prg = Device["ESP32S3"].runtime(esp32s3_program(header, src, stats["signature"], mock=IS_MOCK))
            outs = [Tensor(np.full(y.shape, 77, y.dtype), device="ESP32S3").realize() for y in want[0]]
            for i in range(3):
              prg(*[t.uop.base.buffer._buf for t in (Tensor(x + i, device="ESP32S3").realize(), *outs)])
              for y, ref in zip(outs, want[i]): np.testing.assert_allclose(y.numpy(), ref, rtol=1e-5)

  def test_aot_export_rows_used_elsewhere(self):
    """a value between two kernels that take turns stays whole if any other kernel reads it: one without a loop, one with two outputs"""
    from extra.esp32s3.export_esp32s3 import esp32s3_program, export_esp32s3
    from tinygrad.uop.ops import KernelInfo, UOp
    rng = np.random.default_rng(1)
    data = [rng.integers(-32, 32, s, dtype=np.int8) for s in ((48, 16, 1, 1), (48, 1, 3, 3), (16, 48, 1, 1))]
    x = rng.integers(-128, 128, (1, 12, 10, 16), dtype=np.int8)
    def req(y:Tensor) -> Tensor: return (y >> 6).clip(-128, 127).cast(dtypes.int8).permute(0, 2, 3, 1).contiguous()
    def values(x:Tensor) -> tuple[Tensor, Tensor]:
      a = req(x.int().permute(0, 3, 1, 2).conv2d(ws[0]))
      return a, req(req(a.permute(0, 3, 1, 2).int().conv2d(ws[1], groups=48, padding=1)).permute(0, 3, 1, 2).int().conv2d(ws[2]))
    def two(*ps:UOp) -> UOp:
      vals = [p.flatten().index(UOp.const(i, dtypes.weakint)).cast(dtypes.int32) for i, p in enumerate(ps[2:], 3)]
      return UOp.sink(*(p.index(r:=UOp.range(1, i)).store(v).end(r) for i, (p, v) in enumerate(zip(ps, vals))), arg=KernelInfo(name="two"))
    def alone(x:Tensor): return values(x)[1:]
    def total(x:Tensor): return (v:=values(x))[1], v[0].int().sum()
    def element(x:Tensor): return (v:=values(x))[1], v[0].flatten()[7].int()
    def two_outputs(x:Tensor):
      a, c = values(x)
      return c, *Tensor.empty(1, dtype=dtypes.int32).custom_kernel(Tensor.empty(1, dtype=dtypes.int32), c, a, fxn=two)[:2]
    always = patch.multiple("extra.esp32s3.row_schedule", IN_CACHE=1, START=0, START_BIAS=0, START_TABLE=0)
    for f, rings in ((alone, 2), (total, 1), (element, 1), (two_outputs, 1)):
      with self.subTest(f.__name__):
        with Context(DEV="CPU"), always:
          ws = [Tensor(d).realize() for d in data]
          want = [y.numpy() for y in f(Tensor(x))]
          header, src, stats = export_esp32s3(f, Tensor(x), cores=CORES)
        self.assertGreater(sum(k["turn"] is not None for k in stats["kernels"]), 2)
        self.assertEqual(len({a for k in stats["kernels"] if k["turn"] is not None for a, (*_, size, stores) in k["bufs"].items()
                              if stores and size < 12*10*48 and size != x.nbytes}), rings)
        if HAS_TARGET and _xtensa_gcc() is not None:
          with open_esp32s3(TARGET):
            prg = Device["ESP32S3"].runtime(esp32s3_program(header, src, stats["signature"], mock=IS_MOCK))
            outs = [Tensor(np.full(y.size, 77, y.dtype), device="ESP32S3").realize() for y in want]
            prg(*[t.uop.base.buffer._buf for t in (Tensor(x, device="ESP32S3").realize(), *outs)])
            for y, ref in zip(outs, want): np.testing.assert_array_equal(y.numpy(), ref.flatten())

  def test_aot_export_types(self):
    """the C types of the inputs and outputs, and which of them have to be aligned: what the vectors read and write"""
    from extra.esp32s3.export_esp32s3 import export_esp32s3
    from tinygrad.engine.jit import JitError
    def export(f, x:np.ndarray) -> tuple[str, str]:
      header, src, _ = export_esp32s3(f, Tensor(x), cores=1)
      self.assertEqual("16-byte aligned" in header, "__builtin_trap()" in src)
      return re.findall(r"void model_forward\((.*)\);", header)[0], "".join(re.findall(r"if \((.*)\) __builtin_trap", src))
    in0, both = "((uintptr_t)input0) & 15u", "((uintptr_t)input0 | (uintptr_t)output0) & 15u"
    with Context(DEV="CPU"):
      w = Tensor(np.ones((8, 32), dtype=np.int8)).realize()
      for f, x, want in ((lambda x: x + 1, np.int8, ("const int8_t* input0, int8_t* output0", both)),
                         (lambda x: x.int(), np.uint8, ("const uint8_t* input0, int32_t* output0", in0)),
                         (lambda x: x + 1, np.uint16, ("const uint16_t* input0, uint16_t* output0", both)),
                         (lambda x: x + 1, np.int64, ("const int64_t* input0, int64_t* output0", "")),
                         (lambda x: x * 2, np.float32, ("const float* input0, float* output0", "")),
                         (lambda x: x * 2, np.float64, ("const double* input0, double* output0", "")),
                         (lambda x: x.logical_not(), np.bool_, ("const bool* input0, bool* output0", ""))):
        with self.subTest(x.__name__): self.assertEqual(export(f, np.zeros((4, 32), dtype=x)), want)
      # the kernel says what it reads, not the size of an element of the input
      with self.subTest("bitcast"):
        self.assertEqual(export(lambda x: x.bitcast(dtypes.int8).matmul(w.T, dtype=dtypes.int32), np.zeros((4, 8), dtype=np.float32))[1], "")
      for f in (lambda x: x * 2, lambda x: x.float()):
        with self.assertRaisesRegex(JitError, "no type for .*, cast"): export_esp32s3(f, Tensor(np.zeros((4, 32), dtype=np.float16)))

  def test_aot_export_compiles_in_parallel(self):
    from extra.esp32s3 import export_esp32s3 as ex
    from tinygrad.codegen import to_program_cache
    from tinygrad.renderer import esp32s3_model
    data = [np.random.default_rng(4).integers(-32, 32, s, dtype=np.int8) for s in ((32, 16), (24, 32), (8, 24))]
    def model(x:Tensor) -> Tensor:
      for w in ws: x = (x.matmul(w.T, dtype=dtypes.int32) >> 6).clip(-128, 127).cast(dtypes.int8).contiguous()
      return x
    srcs = []
    # on the device itself the JIT prepares the weights
    for dev, parallel in (("CPU", 0), ("CPU", 2), *([(TARGET, 0)] if HAS_TARGET else [])):
      with (open_esp32s3(dev) if dev is TARGET else Context(DEV=dev)), Context(PARALLEL=parallel), \
           patch.object(esp32s3_model, "prepare_model", side_effect=esp32s3_model.prepare_model) as prepare:
        to_program_cache.clear()
        ws = [Tensor(d).realize() for d in data]
        with patch.object(ex, "lower_and_compile", side_effect=ex.lower_and_compile) as compiled:
          srcs.append(ex.export_esp32s3(model, Tensor(np.zeros((4, 16), dtype=np.int8)), cores=CORES)[1])
        self.assertGreater(max(len(c.args[0].src) for c in compiled.call_args_list), 1)
        self.assertEqual(prepare.call_count, 1)
    self.assertEqual(len(set(srcs)), 1)
    # as a script, that the processes import too
    with tempfile.TemporaryDirectory() as td:
      env = {**os.environ, "PYTHONPATH": str(pathlib.Path(ex.__file__).parents[2]), "PARALLEL": "2", "CACHELEVEL": "0"}
      p = subprocess.run([sys.executable, ex.__file__, "--out", td, "--name", "m"], env=env, capture_output=True, timeout=120)
      self.assertEqual(p.returncode, 0, p.stderr.decode())
      self.assertIn("void m_forward(", pathlib.Path(td, "m.c").read_text())

  def test_aot_export_variable_and_errors(self):
    from extra.esp32s3.export_esp32s3 import export_esp32s3
    from tinygrad.engine.jit import JitError
    with Context(DEV="CPU"):
      x, n = Tensor(np.ones((8, 16), dtype=np.float32)).realize(), Variable("n", 1, 8).bind(3)
      _, src, stats = export_esp32s3(lambda x, n: x[:n].sum(0) * n, x, n)
      self.assertIn("void model_forward(const float* input0, int32_t n, float* output0) {", src)
      self.assertEqual([name for name, *_ in stats["signature"]], ["input0", "n", "output0"])
      captured = TinyJit(lambda x: (x + 1).realize())
      for _ in range(3): captured(x)
      with self.assertRaisesRegex(JitError, "TinyJit in the model"): export_esp32s3(captured, x)
      with self.assertRaisesRegex(JitError, "writes to its input"): export_esp32s3(lambda x: x.assign(x + 1).realize() * 2, x)

  def test_aot_export_compile_and_run(self):
    from extra.esp32s3.export_esp32s3 import esp32s3_program, export_esp32s3_component
    rng = np.random.default_rng(123)
    with Context(DEV="CPU"):
      # 1) Multi-layer float32 MLP (Flash weights + arena reuse + same-shape ReLU/linear kernel-name collision)
      ws = [Tensor(rng.standard_normal(s).astype(np.float32) * 0.25).realize() for s in ((16, 16), (16,), (16, 16), (16,), (16, 16))]
      def mlp(x:Tensor): return ((x @ ws[0] + ws[1]).relu() @ ws[2] + ws[3]).relu() @ ws[4]
      # 2) Multi-layer INT8 PIE model (#ifndef deduplication of PIE helpers + 16-byte alignment trap)
      wa, wb = Tensor(rng.integers(-32, 32, (32, 16), dtype=np.int8)).realize(), Tensor(rng.integers(-32, 32, (16, 16), dtype=np.int8)).realize()
      def i8net(x:Tensor): return (x.matmul(wa, dtype=dtypes.int32) // 64).clip(-128, 127).cast(dtypes.int8).matmul(wb, dtype=dtypes.int32)
      # 3) Dual-core INT8 matmul (static zero-malloc FreeRTOS worker + uniform uintptr_t wrapper, no per-statement structs)
      wc = Tensor(rng.integers(-32, 32, (16, 64), dtype=np.int8)).realize()
      def i8smp(x:Tensor): return x.matmul(wc.T, dtype=dtypes.int32)
      # 4) Unaligned slice view inside AOT model (it must be copied, the vector code needs aligned buffers)
      wd = Tensor(rng.integers(-32, 32, (16, 32), dtype=np.int8)).realize()
      def i8slice(x:Tensor): return x[1:33].contiguous().matmul(wd.T, dtype=dtypes.int32)
      # 5) NHWC convs with nn.Conv2d's OIHW filters, one of them depthwise: the export stores the filters in the order in which they are read
      we, wf = [Tensor(rng.integers(-32, 32, s, dtype=np.int8)).realize() for s in ((16, 16, 2, 2), (16, 1, 3, 3))]
      def i8conv(x:Tensor):
        y = (x.int().permute(0, 3, 1, 2).conv2d(we, padding=1) // 512).clip(-128, 127).cast(dtypes.int8)
        return y.int().conv2d(wf, groups=16, padding=1).permute(0, 2, 3, 1)
      # 6) a requantized 1x1 and a padded depthwise conv with a PReLU, that uses the clamped sum twice: 16 output channels at a time in QACC
      wg, wh, sl = [Tensor(rng.integers(-32, 32, s, dtype=np.int8)).realize() for s in ((32, 16, 1, 1), (32, 1, 3, 3), (1, 32, 1, 1))]
      bias = Tensor(rng.integers(-500, 500, (32,), dtype=np.int32)).realize()
      def i8lanes(x:Tensor):
        y = ((x.int().permute(0, 3, 1, 2).conv2d(wg, bias) + 16) >> 5).clip(-128, 127).cast(dtypes.int8)
        z = ((y.int().conv2d(wh, bias, groups=32, padding=1) + 32) >> 6).clip(-128, 127)
        return (z < 0).where(((z * sl.int() + 8) >> 4).clip(-128, 127), z).cast(dtypes.int8).permute(0, 2, 3, 1)
      # the sums can leave the 20 bits of a lane, so they are done in pieces. The second one wraps around, which the lanes do not
      wk = Tensor(rng.integers(-32, 32, (16, 32, 1, 1), dtype=np.int8)).realize()
      wi = Tensor(rng.integers(64, 128, (16, 128, 1, 1), dtype=np.int8)).realize()
      def i8wide(x:Tensor): return ((x.int().permute(0, 3, 1, 2).conv2d(wi) + 64) >> 7).clip(-128, 127).cast(dtypes.int8).permute(0, 2, 3, 1)
      wp = Tensor(rng.integers(-128, 128, (32, 64, 3, 3), dtype=np.int8)).realize()
      pb = Tensor(rng.integers(-2**18, 2**18, (32,), dtype=np.int32)).realize()
      def i8pieces(x:Tensor):
        return ((x.int().permute(0, 3, 1, 2).conv2d(wp, pb, padding=1) + 512) >> 10).clip(-128, 127).cast(dtypes.int8).permute(0, 2, 3, 1)
      # the sums reach the limit of a lane and come back, but never as far as the values of int8: no pieces
      lw = rng.choice([-60, 60], (32, 128)).astype(np.int8)
      xs = np.where(np.arange(128) < np.linspace(40, 128, 8, dtype=int)[:, None, None], lw, -lw).clip(-1, 1) * 127
      self.assertGreater(np.abs(np.cumsum(xs * lw.astype(int), axis=-1)).max(), 900000)
      wt = Tensor(lw.reshape(32, 128, 1, 1)).realize()
      def i8limit(x:Tensor): return ((x.int().permute(0, 3, 1, 2).conv2d(wt) + 128) >> 8).clip(-128, 127).cast(dtypes.int8).permute(0, 2, 3, 1)
      # biases that a lane cannot hold, and sums that bring them back into the range of int8: exact sums
      sb, row = rng.choice([-1, 1], (32, 1)), rng.choice([-60, 60], 128)
      xb = np.sign(row) * rng.integers(105, 128, (1, 4, 4, 128))
      wbig, bbig = Tensor((sb*row).astype(np.int8).reshape(32, 128, 1, 1)).realize(), Tensor((sb[:, 0]*-890000).astype(np.int32)).realize()
      def i8bias(x:Tensor):
        return ((x.int().permute(0, 3, 1, 2).conv2d(wbig, bbig) + 512) >> 10).clip(-128, 127).cast(dtypes.int8).permute(0, 2, 3, 1)
      def i8wrap(x:Tensor): return (x.int().permute(0, 3, 1, 2).conv2d(wg) >> 3).cast(dtypes.int8).permute(0, 2, 3, 1)
      # 7) the int8 operations between the convs, 16 values at a time: concat, sum, max pool, table, and a cast that must not wrap
      table = Tensor(rng.integers(-128, 128, 256, dtype=np.int8)).realize()
      def channels_last(y:Tensor) -> Tensor: return y.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)  # how a conv reads what is stored
      def i8ops(x:Tensor):
        a, b = channels_last(((x.int().permute(0, 3, 1, 2).conv2d(wg, bias) + 16) >> 5).clip(-128, 127).cast(dtypes.int8)).split(16, dim=1)
        pool = channels_last(b.max_pool2d((3, 3), 1, 1, 1))
        both = (a.int() + pool).clip(-128, 127).cast(dtypes.int8)
        return a.cat(lookup(table, both.bitcast(dtypes.uint8)), pool, dim=1).permute(0, 2, 3, 1)
      # the vectors are signed: uint8 values above 127 are not compared with them
      def u8ops(x:Tensor):
        y = x.bitcast(dtypes.uint8)
        pool = y.permute(0, 3, 1, 2).max_pool2d((3, 3), 1, 1, 1).permute(0, 2, 3, 1)
        return pool.cat(y.maximum(200), (x < 0).where(y, 200).cast(dtypes.uint8), dim=3)
      # 8) convs whose input or output is calculated in the same kernel: a scale per channel, one part of a concat, a quantized softmax in a matmul
      def i8fuse(x:Tensor):
        y = channels_last(((x.int().permute(0, 3, 1, 2).conv2d(wg, bias) + 16) >> 5).clip(-128, 127).cast(dtypes.int8))
        z = (((y.int() * sl.int() + 8) >> 4).clip(-128, 127).int().conv2d(wk, bias[:16]) + 64) >> 7
        u = z.clip(-128, 127).cast(dtypes.int8).relu().cat(y, dim=1).permute(0, 2, 3, 1).reshape(40, 48).contiguous()
        attn = (y.permute(0, 2, 3, 1).reshape(40, 32).float() * 0.05).softmax(1).mul(127).round().clip(-128, 127).cast(dtypes.int8)
        return ((attn.int().T.matmul(u.int()) + 32) >> 6).clip(-128, 127).cast(dtypes.int8)
      # 9) channels that are no multiple of 16: vectors at any address, the last one is written in part, and a concat is cut where its parts start
      odd = [Tensor(rng.integers(-32, 32, s, dtype=np.int8)).realize() for s in ((24, 16, 1, 1), (24, 1, 3, 3), (19, 24, 3, 3), (9, 59, 1, 1))]
      obias = [Tensor(rng.integers(-500, 500, (n,), dtype=np.int32)).realize() for n in (24, 24, 19, 9)]
      def i8odd(x:Tensor):
        def req(y:Tensor) -> Tensor: return channels_last(((y + 32) >> 6).clip(-128, 127).cast(dtypes.int8))
        a = req(x.int().permute(0, 3, 1, 2).conv2d(odd[0], obias[0]))
        b = req(a.int().conv2d(odd[1], obias[1], groups=24, padding=1))
        c = req(b.int().conv2d(odd[2], obias[2], padding=1))
        return req(x.permute(0, 3, 1, 2).cat(b, c, dim=1).int().conv2d(odd[3], obias[3])).permute(0, 2, 3, 1)
      # 10) the table of an activation is done in the kernel of the conv before it, but not if another read needs the values in between
      table = Tensor(rng.integers(-64, 64, (256,), dtype=np.int8)).realize()
      def i8table(x:Tensor):
        # the width is the number of channels: axes of the same size must not be mixed up
        y = ((x.int().permute(0, 3, 1, 2).conv2d(wf, bias[:16], groups=16, padding=1) + 32) >> 6).clip(-128, 127).cast(dtypes.int8)
        y = lookup(table, y.permute(0, 2, 3, 1).bitcast(dtypes.uint8)).int().permute(0, 3, 1, 2)
        z = ((y.conv2d(wg, bias) + 16) >> 5).clip(-128, 127).cast(dtypes.int8).permute(0, 2, 3, 1)
        return lookup(table, z.bitcast(dtypes.uint8)) + z.flip(1) // 2
      # 11) data times data, like Q times K, scaled by one value, and then times V: factors are stored for 16 lanes first, one is read by columns
      scale = Tensor(np.array([45], dtype=np.int8)).realize()
      def i8attn(x:Tensor):
        y = ((x.int().permute(0, 3, 1, 2).conv2d(wg, bias) + 16) >> 5).clip(-128, 127).cast(dtypes.int8)
        y, k = (y:=y.permute(0, 2, 3, 1).reshape(40, 32).contiguous()), y.permute(1, 0)
        a = ((y.int().matmul(k[:, :32].cat(k[:, 32:], dim=1).int()) + 64) >> 7).clip(-128, 127)  # 40, 40
        # one value for all: of a constant it is known, the other one is loaded
        a = ((((a * scale.int() + 32) >> 6).clip(-128, 127) * y[0, :1].int() + 32) >> 6).clip(-128, 127).cast(dtypes.int8).contiguous()
        return ((a.permute(1, 0).int().matmul(y.int()) + 64) >> 7).clip(-128, 127).cast(dtypes.int8)
      # 12) int16: 8 lanes of 40 bits, with int64 sums and int32 biases, a table between two convs, int8 weights and an int8 output, 20 channels
      sw = [Tensor(rng.integers(-2000, 2000, n, dtype=np.int16)).realize() for n in ((20, 16, 1, 1), (20, 1, 3, 3))]
      sb = [Tensor(rng.integers(-10**8, 10**8, (n,), dtype=np.int32)).realize() for n in (20, 20, 16)]
      sw.append(Tensor(rng.integers(-128, 128, (16, 20, 3, 3), dtype=np.int8)).realize())
      stable = Tensor(rng.integers(-32768, 32768, (2049,), dtype=np.int16)).realize()
      def i16conv(x:Tensor):
        def conv(x:Tensor, i:int, n:int, lo=-32768, hi=32767, **kwargs) -> Tensor:
          y = x.int().permute(0, 3, 1, 2).conv2d(sw[i].int(), dtype=dtypes.int64, **kwargs) + sb[i].reshape(1, -1, 1, 1)
          return ((y + (1 << (n-1))) >> n).clip(lo, hi).permute(0, 2, 3, 1)
        y = conv(conv(x, 0, 10).cast(dtypes.int16), 1, 13, groups=20, padding=1).cast(dtypes.int16)
        return conv(lookup(stable, (y.int() + 32784) // 32), 2, 17, -128, 127, padding=1).cast(dtypes.int8)
      # 13) channel first, like in DOANet: a matmul whose output is not consecutive for its channels, a table and floats behind it in the same kernel,
      # and the channels as two axes of the output
      cw, cv = [Tensor(rng.integers(-3000, 3001, n, dtype=np.int16)).realize() for n in ((40, 16), (32, 40))]
      cs, cb = Tensor(rng.normal(0, 9, (40, 1)).astype(np.float32)).realize(), Tensor(rng.integers(-10**8, 10**8, (40, 1), dtype=np.int32)).realize()
      def i16first(x:Tensor):
        def req(y:Tensor) -> Tensor: return ((y + (1 << 9)) >> 10).clip(-32768, 32767)
        y = (x.int() * 77).cast(dtypes.int16).permute(1, 0).contiguous()  # 16 channels, 9 steps
        z = lookup(stable, (req(cw.int().matmul(y.int(), dtype=dtypes.int64) + cb) + 32784) // 32)
        z = ((z.float() * 0.1 + cs) + 0.5).floor().clip(-32768, 32767).cast(dtypes.int16).contiguous()
        u = req(cv.int().matmul(z.int(), dtype=dtypes.int64)) + 1  # not int16 anymore
        return u.reshape(8, 4, 9).permute(1, 0, 2).contiguous()
      # 14) kernels that take turns to do a row each, with a few rows of the values between them: an inverted residual, a window with a stride,
      # a concat, a table, and the residual that is used later
      rw = [Tensor(rng.integers(-32, 32, s, dtype=np.int8)).realize() for s in ((48, 16, 1, 1), (48, 1, 3, 3), (16, 48, 1, 1), (32, 32, 3, 3))]
      def i8rows(x:Tensor):
        def req(y:Tensor, n:int) -> Tensor: return channels_last(((y + (1 << (n-1))) >> n).clip(-128, 127).cast(dtypes.int8))
        a = req(x.int().permute(0, 3, 1, 2).conv2d(rw[0]), 5)
        b = lookup(table, req(a.int().conv2d(rw[1], groups=48, padding=1), 6).bitcast(dtypes.uint8))
        c = req(b.int().conv2d(rw[2]), 6)
        d = (c.int() + x.permute(0, 3, 1, 2)).clip(-128, 127).cast(dtypes.int8)
        return req(d.cat(c, dim=1).int().conv2d(rw[3], stride=2, padding=1), 7).permute(0, 2, 3, 1)
      lanes = {"esp_wide", "esp_pieces", "esp_limit", "esp_lanes", "esp_ops", "esp_fuse", "esp_odd", "esp_table", "esp_attn", "esp_rows",
               "esp_rows_smp"}
      cases = [
        ("esp_lanes", i8lanes, rng.integers(-128, 128, (1, 6, 5, 16), dtype=np.int8), np.int8, "ee.srcmb.s8.qacc"),
        ("esp_wide", i8wide, np.full((1, 2, 2, 128), 127, dtype=np.int8), np.int8, "__esp32s3_qjoin_7_"),
        ("esp_pieces", i8pieces, rng.integers(-128, 128, (1, 5, 6, 64), dtype=np.int8), np.int8, "__esp32s3_qjoin_10_"),
        ("esp_bias", i8bias, xb.astype(np.int8), np.int8, "__esp32s3_qdot_"),
        ("esp_limit", i8limit, xs.reshape(1, 16, 16, 128).astype(np.int8), np.int8, "__esp32s3_qrow_16("),
        ("esp_ops", i8ops, rng.integers(-128, 128, (1, 6, 5, 16), dtype=np.int8), np.int8, "__esp32s3_qvlut("),
        ("esp_fuse", i8fuse, rng.integers(-128, 128, (1, 8, 5, 16), dtype=np.int8), np.int8, "__esp32s3_qvcopy("),
        ("esp_odd", i8odd, rng.integers(-128, 128, (1, 6, 5, 16), dtype=np.int8), np.int8, "__esp32s3_vput("),
        ("esp_table", i8table, rng.integers(-128, 128, (1, 4, 16, 16), dtype=np.int8), np.int8, "__esp32s3_qvlut("),
        ("esp_attn", i8attn, rng.integers(-128, 128, (1, 8, 5, 16), dtype=np.int8), np.int8, "__esp32s3_qcol_"),
        ("esp_int16", i16conv, rng.integers(-128, 128, (1, 6, 5, 16), dtype=np.int8), np.int8, "__esp32s3_qvlut16("),
        ("esp_first", i16first, rng.integers(-128, 128, (9, 16), dtype=np.int8), np.int64, "__esp32s3_qcol16_"),
        ("esp_rows", i8rows, rng.integers(-128, 128, (1, 12, 10, 16), dtype=np.int8), np.int8, "switch (order[i])"),
        ("esp_rows_smp", i8rows, rng.integers(-128, 128, (1, 12, 10, 16), dtype=np.int8), np.int8, ": _tg_run2("),
        ("esp_u8", u8ops, rng.integers(-128, 128, (1, 6, 5, 16), dtype=np.int8), np.uint8, "esp_u8_forward("),
        ("esp_wrap", i8wrap, rng.integers(-128, 128, (1, 6, 5, 16), dtype=np.int8), np.int8, "ee.vmulas.s8.accx"),
        ("esp_conv", i8conv, rng.integers(-64, 64, (1, 6, 5, 16), dtype=np.int8), np.int32, "__esp32s3_qdot_1("),
        ("esp_mlp", mlp, rng.standard_normal((2, 16)).astype(np.float32), np.float32, "esp_mlp_arena"),
        ("esp_i8", i8net, rng.integers(-64, 64, (4, 32), dtype=np.int8), np.int32, "ee.vmulas.s8.accx"),
        ("esp_smp", i8smp, rng.integers(-64, 64, (64, 64), dtype=np.int8), np.int32, "xTaskCreateStaticPinnedToCore"),
        ("esp_slc", i8slice, rng.integers(-64, 64, (48,), dtype=np.int8), np.int32, "ee.vmulas.s8.accx"),
      ]
      for name, fn, x_test, out_dt, check_tok in cases:
        y_ref = fn(Tensor(x_test)).numpy()
        cores = 1 if name in ("esp_rows", "esp_attn") else 2  # only on one core a loop starts where the one before it stopped
        no_cache = patch("extra.esp32s3.export_esp32s3.CACHE", 0)  # the large weights are copied to PSRAM
        # the kernels take turns if their values do not fit in the cache
        rows = [no_cache, patch.multiple("extra.esp32s3.row_schedule", IN_CACHE=1, START=0, START_BIAS=0, START_TABLE=0)]
        patches = {"esp_rows": rows, "esp_rows_smp": [patch("tinygrad.renderer.esp32s3.MULTICORE_MIN_WORK", 1), *rows],
                   "esp_pieces": [no_cache],
                   "esp_attn": [patch("tinygrad.renderer.esp32s3.DCACHE_BYTES", 256)]}.get(name, [])
        with tempfile.TemporaryDirectory() as td, ExitStack() as stack:
          for p in patches: stack.enter_context(p)
          if patches: stack.enter_context(Context(PARALLEL=0))  # the processes that compile do not have them
          info = export_esp32s3_component(fn, Tensor(np.zeros_like(x_test)), out_dir=td, model_name=name, cores=cores)
          src_txt = info["source"].read_text()
          if name in ("esp_rows", "esp_rows_smp"):
            # a value between two kernels is a ring of rows, and a kernel gets the number of its row
            self.assertRegex(src_txt, r"%\d+\)|&\d+\)")
            self.assertRegex(src_txt, r"row\[\d+\]\+\+")
          self.assertIn(check_tok, src_txt)
          self.assertEqual("__esp32s3_qsplit(" in src_txt, name in ("esp_wide", "esp_pieces"), name)
          self.assertEqual("  _tg_copy(" in src_txt, name in ("esp_rows", "esp_rows_smp", "esp_pieces"))
          self.assertEqual("ee.srcmb.s8" in src_txt, name in lanes)
          self.assertEqual("ee.srcmb.s16" in src_txt, name in ("esp_int16", "esp_first"))
          if name == "esp_first": self.assertEqual(len(re.findall(r"^ +__esp32s3_qvcopy16", src_txt, re.M)), 2)
          if name == "esp_attn":
            self.assertEqual(len(re.findall(r"^ +__esp32s3_vdup\(", src_txt, re.M)), 1)
            self.assertGreater(src_txt.count("static int __turn[2];"), 1)
          if name == "esp_table": self.assertIn("ee.ldxq.32", src_txt)  # 16 values of a table without a scalar register
          self.assertIn("static __attribute__((noinline)) void ", src_txt)
          self.assertNotIn("xTaskCreatePinnedToCore(", src_txt)
          self.assertNotIn("_tg_c0_t", src_txt)
          self.assertEqual("must be 16-byte aligned" in info["header"].read_text(), x_test.dtype == np.int8)
          self.assertEqual("__builtin_trap();" in src_txt, x_test.dtype == np.int8)
          if name == "esp_mlp":
            sp = export_esp32s3_component(fn, Tensor(np.zeros_like(x_test)), out_dir=td, model_name=name, sram_budget=64)
            self.assertGreater(sp["psram_arena_bytes"], 0)
            self.assertLessEqual(sp["sram_arena_bytes"], 64)
            self.assertIn("esp_mlp_psram_arena", sp["source"].read_text())
            sp0 = export_esp32s3_component(fn, Tensor(np.zeros_like(x_test)), out_dir=td, model_name=name, sram_budget=0)
            self.assertEqual(sp0["sram_arena_bytes"], 0)
            self.assertGreater(sp0["psram_arena_bytes"], 0)
            info = export_esp32s3_component(fn, Tensor(np.zeros_like(x_test)), out_dir=td, model_name=name)
          if (xt:=_xtensa_gcc()) is not None:
            px = subprocess.run([xt, "-c", "-O2", "-ffreestanding", "-nostdlib", "-mlongcalls", "-Wall", "-Werror", "-Wno-unused-variable",
                                 "-I", td, str(info["source"]), "-o", str(pathlib.Path(td) / f"{name}.o")], capture_output=True)
            self.assertEqual(px.returncode, 0, px.stderr.decode())
            if name == "esp_smp":
              # Also verify the ESP_PLATFORM static FreeRTOS worker (with StaticSemaphore_t) compiles cleanly under -Wall -Werror
              (pathlib.Path(td) / "freertos").mkdir(exist_ok=True)
              (pathlib.Path(td) / "esp_attr.h").write_text("#define EXT_RAM_BSS_ATTR\n")
              (pathlib.Path(td) / "freertos/FreeRTOS.h").write_text(
                "#include <stdint.h>\ntypedef uint8_t StackType_t; typedef int BaseType_t; typedef unsigned UBaseType_t;\n"
                "typedef struct { int d; } StaticTask_t; typedef struct { int d; } StaticSemaphore_t;\n"
                "typedef void *TaskHandle_t; typedef void *SemaphoreHandle_t; typedef void (*TaskFunction_t)(void *);\n"
                "#define pdTRUE 1\n#define portMAX_DELAY 0xFFFFFFFFu\nBaseType_t xPortGetCoreID(void);\n")
              (pathlib.Path(td) / "freertos/semphr.h").write_text(
                "SemaphoreHandle_t xSemaphoreCreateBinaryStatic(StaticSemaphore_t *);\n"
                "BaseType_t xSemaphoreGive(SemaphoreHandle_t); BaseType_t xSemaphoreTake(SemaphoreHandle_t, uint32_t);\n")
              (pathlib.Path(td) / "freertos/task.h").write_text(
                "uint32_t ulTaskNotifyTake(BaseType_t, uint32_t); BaseType_t xTaskNotifyGive(TaskHandle_t);\n"
                "UBaseType_t uxTaskPriorityGet(TaskHandle_t);\n"
                "TaskHandle_t xTaskCreateStaticPinnedToCore(TaskFunction_t, const char *, uint32_t, void *, UBaseType_t, "
                "StackType_t *, StaticTask_t *, BaseType_t);\n")
              ps = subprocess.run([xt, "-c", "-O2", "-ffreestanding", "-nostdlib", "-mlongcalls", "-DESP_PLATFORM", "-Wall", "-Werror",
                                   "-Wno-unused-variable", "-I", td, str(info["source"]), "-o", str(pathlib.Path(td) / f"{name}_idf.o")],
                                  capture_output=True)
              self.assertEqual(ps.returncode, 0, ps.stderr.decode())
          if HAS_TARGET and (xt:=_xtensa_gcc()) is not None:
            # the whole export as one program of the runtime, on QEMU or the board
            with open_esp32s3(TARGET):
              xin, yout = [Buffer("ESP32S3", dt.itemsize * shape[0]).allocate() for _, _, dt, shape in info["signature"]]
              xin.copy_from(Buffer("NPY", x_test.nbytes, opaque=memoryview(bytearray(x_test.tobytes()))))
              for weights in ("psram", "flash"):  # with the weights in flash, the code is there too
                prg = Device["ESP32S3"].runtime(esp32s3_program(info["header"].read_text(), src_txt, info["signature"], name, weights, IS_MOCK))
                yout.copy_from(Buffer("NPY", y_ref.nbytes, opaque=memoryview(bytearray(y_ref.nbytes))))
                prg(xin._buf, yout._buf)
                y_out = np.frombuffer(yout.as_memoryview(), dtype=out_dt).reshape(y_ref.shape)
                np.testing.assert_allclose(y_out, y_ref, rtol=1e-4, atol=1e-4)
              if x_test.dtype == np.int8 and IS_MOCK:
                # Unaligned int8 pointer must trap inside real Xtensa QEMU (exit code 81/82)
                with self.assertRaisesRegex(RuntimeError, "QEMU ended with code"): prg(xin._buf + 4, yout._buf)

      # Identity and unused-input AOT exports must not raise KeyError and must compile cleanly
      with tempfile.TemporaryDirectory() as td:
        edge_cases = [("esp_id", lambda x: x, (Tensor.zeros(16),)), ("esp_unused", lambda x, y: x + 1.0, (Tensor.zeros(16), Tensor.zeros(8)))]
        for nm, fn_edge, inps in edge_cases:
          ei = export_esp32s3_component(fn_edge, *inps, out_dir=td, model_name=nm)
          if (xt:=_xtensa_gcc()) is not None:
            pe = subprocess.run([xt, "-c", "-O2", "-ffreestanding", "-nostdlib", "-mlongcalls", "-Wall", "-Werror",
                                 "-Wno-unused-variable", "-I", td, str(ei["source"]), "-o", str(pathlib.Path(td) / f"{nm}.o")], capture_output=True)
            self.assertEqual(pe.returncode, 0, pe.stderr.decode())

  def test_rpc_codec_wire_protocol_and_xtensa_wrapper(self):
    # Frame sync past UART noise + CRC error check
    frame = rpc_pack(CMD_PING, b"hi", 0, 7)
    stream, pos = b"ESP-ROM:esp32s3\r\n" + frame, [0]
    def _rd(buf, p): return lambda n: (c := buf[p[0]:p[0]+n], p.__setitem__(0, p[0]+len(c)))[0]
    self.assertEqual(rpc_read(_rd(stream, pos)), (CMD_PING, 0, 7, b"hi"))
    bad = bytearray(frame)
    bad[-1] ^= 0xFF
    with self.assertRaisesRegex(RuntimeError, "CRC mismatch"): rpc_read(_rd(bytes(bad), [0]))

    # the entry of a kernel gets its arguments as words
    with Context(DEV="NULL:ESP32S3"): k = (E(96, dt=dtypes.int32) * Variable("n", 1, 10).bind(3)).contiguous().schedule_linear().src[0].body
    ren = ESP32S3Renderer(Target("ESP32S3"))
    ren.compiler = Compiler()  # only the C
    w = to_program(k, ren).src[2].arg
    self.assertIn('__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int gidx0) {', w)
    self.assertIn("((void*)a[0], (void*)a[1], *(const int*)&a[2]); }", w)

    # the client over the binary RPC wire protocol: chunked writes and reads, and the board's errors
    board = MockBoard()
    try:
      cli = RPCIface(*board.transport())
      self.assertEqual(cli.ping()[0], RPC_VERSION)
      big = bytes(i & 0xFF for i in range(10000))
      cli.write(at:=cli.alloc(len(big)), big)
      self.assertEqual(cli.read(at, len(big)), big)
      cli.free(at)
      with self.assertRaisesRegex(RuntimeError, "ESP32S3 RPC error"): cli.read(at, 16)
    finally: board.stop()

    # Pure-Python ELF relocator patches .rodata + .bss pointers cleanly to arbitrary (text_addr, data_addr) with zero ld subprocesses
    if _xtensa_gcc() is not None:
      from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler, xtensa_relocate
      elf = ESP32S3Compiler().compile(
        'static const unsigned char tbl[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};\n'
        'static int bss_acc[8];\n'
        '__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int g) {\n'
        '  ((int*)(unsigned int)a[0])[0] = tbl[g & 15] + bss_acc[g & 7]; bss_acc[g & 7]++;\n}\n')
      entry1, s1 = xtensa_relocate(elf, {".text": 0x40380000, ".data": 0x3FC80000})
      entry2, s2 = xtensa_relocate(elf, {".text": 0x40381230, ".data": 0x3FC90000})
      t1, d1, t2, d2 = s1[".text"], s1[".data"], s2[".text"], s2[".data"]
      self.assertEqual((len(t1), entry1 - 0x40380000, len(d1)), (len(t2), entry2 - 0x40381230, len(d2)))
      self.assertTrue(len(t1) > 0 and len(d1) >= 48 and t1 != t2)
      if HAS_TARGET:
        with open_esp32s3(TARGET):
          dev = Device["ESP32S3"]
          rpc = dev.iface
          for prg in list(dev.loaded): dev.unload(prg)
          code, data, out = dev.sram.base + 0x100, rpc.alloc(len(d1)), rpc.alloc(16)
          entry, secs = xtensa_relocate(elf, {".text": code + SRAM_TO_CODE, ".data": data})
          rpc.write(code, secs[".text"])
          # Run twice at g=0: first gives tbl[0]+0=1, second gives tbl[0]+1=2 (verifies .rodata read + .bss write!)
          rpc.write(data, secs[".data"])
          got_vals = []
          for _ in range(2):
            rpc.call(CMD_EXEC, struct.pack("<3I", entry, 1, out))
            got_vals.append(struct.unpack("<i", rpc.read(out, 4))[0])
          self.assertEqual(got_vals, [1, 2])

    # DEV=TCP+ESP32S3 keeps tensors in the board's buffers (running kernels needs the board itself)
    board = MockBoard()
    try:
      with patch("tinygrad.runtime.ops_esp32s3._open_tcp", return_value=board.transport()), open_esp32s3("TCP+ESP32S3:::addr=mock:1"):
        a = np.arange(5000, dtype=np.float32)
        np.testing.assert_equal(Tensor(a).numpy(), a)
    finally: board.stop()

  def test_options_in_dev(self):
    """DEV says where the board is, and which buffers are in PSRAM"""
    for opts, in_psram in (("", [False, False]), (",sram_max=4096", [False, True]), (",sram_max=0", [True, True])):
      board = MockBoard()
      try:
        with patch("tinygrad.runtime.ops_esp32s3._open_tcp", return_value=board.transport()) as tcp, \
             open_esp32s3(f"TCP+ESP32S3:::addr=mock:1{opts}"):
          addrs = [Tensor(np.zeros(n, dtype=np.uint8)).realize().uop.buffer._buf for n in (4096, 4097)]
        self.assertEqual(tcp.call_args.args, ("mock:1",))
        self.assertEqual([x < 0x3F000000 for x in addrs], in_psram, opts)
      finally: board.stop()
    for iface, opt in ((SERIALIface, "port"), (TCPIface, "addr")):
      with Context(DEV="ESP32S3"), self.assertRaisesRegex(RuntimeError, f"no {opt} for ESP32S3: set it in DEV"): iface(None, 0)

  @unittest.skipIf(_xtensa_gcc() is None, "requires xtensa-esp32s3-elf-gcc")
  def test_profile(self):
    """VIZ gets both copies, and for a kernel the time that the board measured, not how long we waited for the answer"""
    board = MockBoard()
    try:
      with patch("tinygrad.runtime.ops_esp32s3._open_tcp", return_value=board.transport()), open_esp32s3("TCP+ESP32S3:::addr=mock:1"), \
           patch("tinygrad.helpers.cpu_events", []) as events, Context(PROFILE=1):
        (Tensor(np.arange(4, dtype=np.int32)).realize() * 2).numpy()
    finally: board.stop()
    copies = [e.name for e in events if e.device == "ESP32S3:COPY"]
    self.assertEqual(copies, ["TINY -> ESP32S3", "ESP32S3 -> TINY"])
    kernel, = [e for e in events if e.device == "ESP32S3"]
    self.assertEqual(kernel.en - kernel.st, board.RUN_US)
    self.assertIsNotNone(kernel.profile_key)  # VIZ finds the code of the kernel with it

  def test_late_answer(self):
    """a command that takes longer than we wait fails, the next one does not: the late answer still comes, and is not taken for its own"""
    board, done = MockBoard(), threading.Event()
    def slow_echo(cmd:int, p:bytes) -> bytes: return p if done.wait(10) else b""
    try:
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
    finally: board.stop()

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

  def test_board_queue(self):
    """bench.py waits for its turn, not without end, and writes down how long the board was in use"""
    from extra.esp32s3.espdl_bench import bench
    board = bench.board
    with tempfile.TemporaryDirectory() as td, patch("tempfile.tempdir", td), patch("sys.stderr", new_callable=io.StringIO) as err, \
         patch.object(bench, "LOG", pathlib.Path(td, "log")):
      order = []
      def other():
        with board("port"): order.append("other")
      with board("port"):
        with self.assertRaisesRegex(RuntimeError, "Failed to acquire"), board("port", limit=0.2): pass
        (t:=threading.Thread(target=other, daemon=True)).start()
        t.join(0.5)
        self.assertEqual(order, [])
      t.join(10)
      self.assertEqual(order, ["other"])
      self.assertIn("waiting for the board", err.getvalue())
      log = [json.loads(x) for x in pathlib.Path(td, "log").read_text().splitlines()]
      self.assertEqual([x["field"] for x in log], ["board_wait", "board_wait", "board", "board_wait", "board"])
      self.assertGreater(log[2]["value"], 0.5)  # the first one had it while the others waited

  @needs_target
  def test_board_pie_asm_smoke(self):
    # Exercises the real Xtensa inline assembly primitives on hardware or QEMU (qdot, trunc.s)
    rng = np.random.default_rng(42)
    with open_esp32s3(TARGET):
      check_wmma_operands()
      assert_mm(Tensor(rng.integers(-64, 64, (1024,), dtype=np.int8)), Tensor(rng.integers(-64, 64, (1024,), dtype=np.int8)))
      assert_mm(Tensor(rng.integers(-128, 128, (4, 256), dtype=np.int8)), Tensor(rng.integers(-128, 128, (32, 256), dtype=np.int8)).T)
      assert_mm(Tensor(rng.integers(-64, 64, (128,), dtype=np.int8)), Tensor(rng.integers(-64, 64, (128, 128), dtype=np.int8)).T)
      assert_mm(Tensor(rng.integers(-64, 64, (6, 24), dtype=np.int16)), Tensor(rng.integers(-64, 64, (24, 10), dtype=np.int16)))
      for h, w, ci, co, st, pv in [(8, 8, 32, 32, 1, -110), (10, 10, 3, 16, 2, -128)]:
        cx, cw = rng.integers(-64, 64, (1, h, w, ci), dtype=np.int8), rng.integers(-64, 64, (co, 3, 3, ci), dtype=np.int8)
        got = conv(Tensor(cx), Tensor(cw).permute(0, 3, 1, 2), pad=pv, stride=st).numpy()
        xp = np.pad(cx.astype(np.int32), ((0, 0), (1, 1), (1, 1), (0, 0)), constant_values=pv)
        ref = np.array([[[np.einsum("abc,oabc->o", xp[0, i:i+3, j:j+3], cw.astype(np.int32)) for j in range(0, w, st)] for i in range(0, h, st)]])
        np.testing.assert_array_equal(got, ref)
      fv = np.array([-3.5, -2.5, -0.5, -0.0, 0.0, 0.5, 1.5, 2.5, 4194303.5], dtype=np.float32)
      np.testing.assert_array_equal(Tensor(fv).round().numpy(), np.round(fv))
      np.testing.assert_array_equal(Tensor(fv).trunc().numpy(), np.trunc(fv))
      rq = np.array([-500.0, -128.6, -127.5, -0.5, 0.5, 126.5, 127.4, 500.0], dtype=np.float32)
      np.testing.assert_array_equal(Tensor(rq).round().add(-10).clip(-128, 127).cast(dtypes.int8).numpy(),
                                    np.clip(np.round(rq) - 10, -128, 127).astype(np.int8))
      np.testing.assert_array_equal(Tensor(rq).round().add(5).clip(0, 127).cast(dtypes.int8).numpy(),
                                    np.clip(np.round(rq) + 5, 0, 127).astype(np.int8))
      rq16 = np.array([-40000.0, -32768.4, -0.5, 0.5, 32767.4, 40000.0], dtype=np.float32)
      np.testing.assert_array_equal(Tensor(rq16).round().clip(-32768, 32767).cast(dtypes.int16).numpy(),
                                    np.clip(np.round(rq16), -32768, 32767).astype(np.int16))

  @needs_target
  def test_board_code_memory(self):
    # more programs than the board's 64 KB of code memory holds: the ones that ran the longest ago make room, and run again afterwards. The same in
    # flash, where each has a block of 64 KB. The data of a program in flash is in PSRAM if the buffers are
    for flash in (0, 1):
      with open_esp32s3(replace(TARGET, props=f"{TARGET.props},flash={flash},sram_max=0")):
        xs = [Tensor(np.arange(n, dtype=np.float32)).realize() for n in range(20, 44)]
        for _ in range(2):
          for x in xs: np.testing.assert_allclose(x.sin().numpy(), np.sin(np.arange(x.shape[0])), atol=1e-5)
        loaded = (dev:=Device["ESP32S3"]).loaded.values()
        for code, _, (data,) in loaded:
          self.assertIs(code, dev.flash if flash else dev.sram)
          self.assertEqual(data < 0x3F000000, flash == 1)
        if not flash or IS_MOCK: self.assertLess(len(loaded), len(xs))  # a board can have more flash

if __name__ == "__main__":
  unittest.main()

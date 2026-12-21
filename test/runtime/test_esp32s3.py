import ctypes, itertools, os, pathlib, shutil, socket, struct, subprocess, tempfile, threading, time, unittest
from contextlib import suppress
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Device, Tensor, Variable, dtypes
from tinygrad.codegen import to_program
from tinygrad.helpers import round_up
from tinygrad.renderer.cstyle import ESP32S3Renderer
from tinygrad.runtime.ops_esp32s3 import (ARCH_HOST_MOCK, CAP_DATA, CMD_ALLOC, CMD_EXEC, CMD_FREE, CMD_PING, CMD_READ, CMD_RESET, CMD_WRITE,
                                          FMT_TO_CT, ESP32S3RPCClient, ESP32S3SimAllocator, _xtensa_gcc, rpc_pack, rpc_read)

class MockBoard:
  """the RPC firmware (extra/esp32s3/rpc_firmware) as a host mock board, served by a thread over a socket pair"""
  def __init__(self):
    self.sock, self.srv = socket.socketpair()
    self.bufs: dict[int, tuple[ctypes.Array, int]] = {}  # buffer id -> (memory, board address)
    self.libs: dict[int, tuple[ctypes._CFuncPtr, str]] = {}  # code buffer id -> (kernel, arg types)
    self.ids, self.vaddr = itertools.count(1), 0x3FC80000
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

  def _host(self, va:int) -> int: return next(ctypes.addressof(m) + va - base for m, base in self.bufs.values() if base <= va < base + len(m))
  def _dispatch(self, cmd:int, p:bytes) -> bytes:
    if cmd == CMD_PING: return struct.pack("<IIIIII", 1, 512*1024, 0, 128*1024, ARCH_HOST_MOCK, 240)
    if cmd == CMD_RESET:
      self.bufs.clear()
      self.libs.clear()
    elif cmd == CMD_ALLOC:
      bid, va, sz = next(self.ids), self.vaddr, round_up(struct.unpack_from("<I", p)[0], 16)
      self.bufs[bid], self.vaddr = ((ctypes.c_uint8 * sz)(), va), va + sz
      return struct.pack("<II", bid, va)
    elif cmd == CMD_FREE:
      self.bufs.pop(bid:=struct.unpack("<I", p)[0])
      self.libs.pop(bid, None)
    elif cmd == CMD_WRITE:
      bid, off = struct.unpack_from("<II", p)
      ctypes.memmove(ctypes.addressof(self.bufs[bid][0]) + off, p[8:], len(p) - 8)
    elif cmd == CMD_READ:
      bid, off, sz = struct.unpack("<III", p)
      return ctypes.string_at(ctypes.addressof(self.bufs[bid][0]) + off, sz)
    elif cmd == CMD_EXEC:
      cid, _, nargs, _ = struct.unpack_from("<IIII", p)
      if cid not in self.libs:  # the code is "<name> <arg types>" ('p' is a pointer), then the host library
        blob = bytes(self.bufs[cid][0])
        name, _, sig = blob[4:4+(n:=struct.unpack_from("<I", blob)[0])].decode().partition(" ")
        with tempfile.NamedTemporaryFile(suffix=".so") as f:
          f.write(blob[4+n:])
          f.flush()
          fn = getattr(ctypes.CDLL(f.name), name)
        fn.argtypes = [ctypes.c_void_p if c == "p" else FMT_TO_CT[c] for c in sig]
        self.libs[cid] = (fn, sig)
      fn, sig = self.libs[cid]
      args = [self._host(v) if c == "p" else struct.unpack(c, struct.pack("<I", v)[:struct.calcsize(c)])[0]
              for v, c in zip(struct.unpack_from(f"<{nargs}I", p, 16), sig)]
      st = time.perf_counter()
      fn(*args)
      return struct.pack("<iQ", 0, int((time.perf_counter() - st) * 1e6))
    else: raise RuntimeError(f"unknown cmd {cmd}")
    return b""

def reopen_esp32s3():
  if "ESP32S3" in Device._opened_devices: Device._opened_devices.pop("ESP32S3").finalize()
  Device._Device__get_canonicalized_item.cache_clear()

def E(*shape, dt=dtypes.int8) -> Tensor: return Tensor.empty(*shape, dtype=dt)
def conv(x:Tensor, w:Tensor, pad=-110, **kw) -> Tensor:  # an NHWC 3x3 conv, padded with the input zero point
  return x.permute(0, 3, 1, 2).pad(((0, 0), (0, 0), (1, 1), (1, 1)), value=pad).conv2d(w, dtype=dtypes.int32, **kw).permute(0, 2, 3, 1)
def assert_mm(a:Tensor, b:Tensor):
  np.testing.assert_array_equal(a.matmul(b, dtype=dtypes.int32).numpy(), a.numpy().astype(np.int32) @ b.numpy().astype(np.int32))

def kernel_body(src:str) -> str: return "\n".join(k.split("\nvoid ", 1)[1] for k in src.split("#ifdef TINYGRAD_ESP32S3_ENTRY") if "\nvoid " in k)

class TestESP32S3(unittest.TestCase):
  def _render(self, t:Tensor) -> str:
    ren = Device["NULL"].renderer
    self.assertIsInstance(ren, ESP32S3Renderer)
    return "\n".join(to_program(c.body, ren).src[2].arg for c in t.schedule_linear().src)

  def test_extra_matcher_compiles_fast(self):
    # every process compiles these on first use, BEAM's worker processes included (each candidate has a 10 s budget there):
    # a pattern with many commutative nodes compiles to every operand order (the full round() pattern alone took 4.7 s)
    from tinygrad.uop.upat import upat_compile
    for pat, fxn in ESP32S3Renderer.extra_matcher.patterns:
      st = time.perf_counter()
      upat_compile(pat, fxn)
      self.assertLess(time.perf_counter() - st, 1.0, f"pattern at {pat.location} compiles slowly")

  def test_beam_samples_outer_loop(self):
    # BEAM times an ESP32-S3 candidate on 1/8 of its outermost output loop and scales the time by the loop's n/m
    from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
    from tinygrad.codegen.opt.postrange import Scheduler
    from tinygrad.codegen.opt.search import _sample_outer_loop
    from tinygrad.uop.ops import Ops
    with Context(DEV="NULL:ESP32S3"):
      ren = Device["NULL"].renderer
      self.assertEqual(ren.beam_loop_div, 8)
      t = E(1, 12, 20, 16).permute(0, 3, 1, 2).pad(((0, 0), (0, 0), (1, 1), (1, 1)), value=-110)
      ast = t.conv2d(E(8, 16, 3, 3), dtype=dtypes.int32).schedule_linear().src[0].body
      oast = hand_coded_optimizations(Scheduler(ast, ren)).get_optimized_ast(name_override="test")
      sampled, factor = _sample_outer_loop(oast, 8)
      reduced = {r.arg for u in oast.toposort() if u.op is Ops.REDUCE for r in u.src[1:]}
      before, after = ({r.arg: r.src[0].arg for r in a.toposort() if r.op is Ops.RANGE} for a in (oast, sampled))
      changed = [k for k in before if before[k] != after[k]]
      self.assertEqual(len(changed), 1)
      self.assertNotIn(changed[0], reduced)
      self.assertEqual(changed[0], min(k for k in before if k not in reduced and before[k] > 1))
      self.assertEqual((after[changed[0]], factor), (max(1, before[changed[0]] // 8), before[changed[0]] / after[changed[0]]))
      self.assertIn("ee.vmulas.s8.accx", to_program(sampled, ren).src[2].arg)
      self.assertEqual(_sample_outer_loop(oast, 1), (oast, 1.0))

  def test_codegen_pie_freestanding_and_gcc(self):
    with Context(DEV="NULL:ESP32S3"):
      s_i8 = self._render(E(8, 32).matmul(E(32, 12), dtype=dtypes.int32))
      s_gemv = self._render(E(128).matmul(E(128, 128).T, dtype=dtypes.int32))
      s_fc32 = self._render(E(1, 32).matmul(E(12, 32).T, dtype=dtypes.int32))
      # Fused multi-reduce PW2 + GAP: inner reduceop[1] should match PIE TC + hoisted ACCX
      s_pw_gap = self._render(E(64, 32).matmul(E(32, 32).T, dtype=dtypes.int32).sum(axis=0))
      s_i16 = self._render(E(6, 24, dt=dtypes.int16).matmul(E(24, 10, dt=dtypes.int16), dtype=dtypes.int32))
      x = E(16, dt=dtypes.float)
      s_f32 = self._render(x.exp2() + x.log2() + x.sin() + x.sqrt() + x.trunc())
      s_round = self._render(x.round())
      # 3x3 int8 conv padded with the input zero point (NHWC): the pad value becomes the gated 16B load's alt value, no per-lane select
      s_pad = self._render(conv(E(1, 10, 10, 32), E(8, 32, 3, 3)).contiguous())
      # with OHWI weights an output's K chunks are contiguous in both operands: one asm chain per output (each MAC loads the next vector),
      # and the chains sharing an input pixel load its vectors into q registers once, each adding into its accumulator in ACCX
      s_chain = self._render(conv(E(1, 10, 10, 32), E(8, 3, 3, 32).permute(0, 3, 1, 2)).contiguous())
      s_half = self._render(E(16, dt=dtypes.half) * 2.0 + 1.0)
      s_i64 = self._render(E(8, dt=dtypes.int64) + E(8, dt=dtypes.int64))
    # the helpers are in every kernel, the calls show what the kernel uses
    b_i8, b_i16, b_f32, b_round, b_pad, b_chain = map(kernel_body, (s_i8, s_i16, s_f32, s_round, s_pad, s_chain))
    self.assertIn("__WMMA_1_1_16_i8_i32", b_i8)
    for src in (s_i8, s_i16): self.assertIn("vector_size(16)", src)
    # GEMV keeps its register accumulator in ACCX, the K=32 FC is one asm chain, and PW+GAP's chains share the held pixel
    for tok in ("__esp32s3_accx_zero(", "__WMMA_1_1_16_i8_i32_acc(", "__esp32s3_accx_read("): self.assertIn(tok, kernel_body(s_gemv))
    self.assertIn("__esp32s3_dot_s8_2(", kernel_body(s_fc32))
    for tok in ("__esp32s3_qhold_2(", "__esp32s3_dot_held_acc_s8_2("): self.assertIn(tok, kernel_body(s_pw_gap))
    self.assertIn("__WMMA_1_1_8_i16_i32", b_i16)
    self.assertIn("__esp32s3_truncf(", b_f32)
    # round() is recognized as a whole and lowered to the FPU (if Tensor.round's decomposition changes, update _rint_pat)
    self.assertIn("__esp32s3_rintf(", b_round)
    self.assertNotIn("__esp32s3_truncf(", b_round)
    self.assertIn("__WMMA_1_1_16_i8_i32", b_pad)
    self.assertNotIn("[15]", b_pad)
    # and gets an output tile (channels x pixels): one ACCX chain per output reuses each loaded input vector
    self.assertGreaterEqual(b_pad.count("__esp32s3_accx_zero(&"), 16)
    self.assertIn("ee.vmulas.s8.accx.ld.ip", s_chain)
    self.assertGreaterEqual(b_chain.count("__esp32s3_dot_held_acc_s8_2((buf"), 16)
    self.assertIn("wur.accx_0", s_chain)
    self.assertGreaterEqual(b_chain.count("__esp32s3_qhold_2("), 2)
    self.assertNotIn("__esp32s3_accx_zero(&_accx", b_chain)
    for bad in ("__builtin_bit_cast", "__builtin_sqrtf", "__builtin_truncf", "ext_vector_type", "exp2(", "log2(", "sin(", "sqrt("):
      self.assertNotIn(bad, s_i8 + s_f32)
    # Compile every rendered kernel with any available real GCC / 32-bit freestanding cross-compiler
    for cc, flags in [(shutil.which("gcc-16"), ["-Wall", "-Wno-unused-variable"]),
                      (shutil.which("arm-none-eabi-gcc"), ["-ffreestanding", "-nostdlib", "-Wall", "-Wno-unused-variable"]),
                      (_xtensa_gcc(), ["-ffreestanding", "-nostdlib", "-mlongcalls"])]:
      if cc is None: continue
      with tempfile.TemporaryDirectory() as td:
        for i, src in enumerate((s_i8, s_i16, s_f32, s_round, s_pad, s_half, s_i64)):
          p = subprocess.run([cc, "-c", "-x", "c", "-O2", *flags, "-", "-o", f"{td}/k{i}.o"], input=src.encode(), capture_output=True)
          self.assertEqual(p.returncode, 0, f"{cc} failed:\n{p.stderr.decode()}")

  def test_sim_ops_pie_dtypes_trunc_var_and_sram(self):
    rng = np.random.default_rng(7)
    with Context(DEV="ESP32S3"):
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

      # __esp32s3_rintf: round half to even (ties, signed zero, the 2^22..2^23 range, inf, nan) as numpy
      rv = np.array([-3.5, -2.5, -1.5, -0.5, -0.25, -0.0, 0.0, 0.25, 0.5, 1.5, 2.5, 3.5, 0.49999997, -0.49999997, 2.5000002,
                     4194303.5, -4194304.5, 6291455.5, 8388607.0, 8388608.0, 1e9, -1e9, np.inf, -np.inf, np.nan], dtype=np.float32)
      rv = np.concatenate([rv, (rng.standard_normal(4096) * 1000).astype(np.float32), rng.integers(-2000, 2000, 4096).astype(np.float32) / 4])
      ro, rr = Tensor(rv).round().numpy(), np.round(rv)
      np.testing.assert_array_equal(np.isnan(ro), np.isnan(rr))
      np.testing.assert_array_equal(ro[~np.isnan(rv)], rr[~np.isnan(rv)])
      np.testing.assert_array_equal(np.signbit(ro), np.signbit(rr))

      # PIE int8 & int16 exact matmul (including fused broadcasted bias add)
      for dt, np_dt, shapes in [(dtypes.int8, np.int8, [(4, 16, 4), (8, 32, 12), (5, 48, 7)]),
                                (dtypes.int16, np.int16, [(4, 8, 4), (6, 24, 10), (3, 16, 5)])]:
        for M, K, N in shapes:
          a, b = rng.integers(-100, 100, (M, K), dtype=np_dt), rng.integers(-100, 100, (K, N), dtype=np_dt)
          bias = rng.integers(-50, 50, (N,), dtype=np.int32)
          np.testing.assert_array_equal((Tensor(a).matmul(Tensor(b), dtype=dtypes.int32) + Tensor(bias)).numpy(),
                                        a.astype(np.int32) @ b.astype(np.int32) + bias)
      # Batch=1 GEMV (hoisted ACCX), unrolled K=32 FC, fused PW+GAP multi-reduce, & unaligned-slice safety
      assert_mm(Tensor(rng.integers(-64, 64, (128,), dtype=np.int8)), Tensor(rng.integers(-64, 64, (128, 128), dtype=np.int8)).T)
      assert_mm(Tensor(rng.integers(-64, 64, (1, 32), dtype=np.int8)), Tensor(rng.integers(-64, 64, (12, 32), dtype=np.int8)).T)
      px, pw = rng.integers(-32, 32, (64, 32), dtype=np.int8), rng.integers(-32, 32, (32, 32), dtype=np.int8)
      np.testing.assert_array_equal((Tensor(px).matmul(Tensor(pw).T, dtype=dtypes.int32) >> 6).clip(0, 127).sum(axis=0).numpy(),
                                    np.clip((px.astype(np.int32) @ pw.T.astype(np.int32)) >> 6, 0, 127).sum(axis=0))
      # int8 NHWC 3x3 convs padded with a nonzero zero point (stride 1 and 2)
      for (h, w, ci, co, st, pv) in [(7, 5, 32, 4, 1, -110), (6, 6, 16, 3, 2, -128)]:
        cx, cw = rng.integers(-128, 128, (1, h, w, ci), dtype=np.int8), rng.integers(-128, 128, (co, 3, 3, ci), dtype=np.int8)
        got = conv(Tensor(cx), Tensor(cw).permute(0, 3, 1, 2), pad=pv, stride=st).numpy()
        xp = np.pad(cx.astype(np.int32), ((0, 0), (1, 1), (1, 1), (0, 0)), constant_values=pv)
        ref = np.array([[[np.einsum("abc,oabc->o", xp[0, i:i+3, j:j+3], cw.astype(np.int32)) for j in range(0, w, st)] for i in range(0, h, st)]])
        np.testing.assert_array_equal(got, ref)
      assert_mm(Tensor(rng.integers(-64, 64, (35,), dtype=np.int8))[1:33], Tensor(rng.integers(-64, 64, (16, 32), dtype=np.int8)).T)

      # Emulated half / bf16 / fp8 / int64 + symbolic Variable
      np.testing.assert_allclose((Tensor([1.5, -2.25, 0.0, 4.0], dtype=dtypes.half) * 3.0 - 0.5).float().numpy(), [4.0, -7.25, -0.5, 11.5], atol=1e-2)
      np.testing.assert_allclose((Tensor([1.5, -2.0, 0.5, 4.0], dtype=dtypes.bfloat16) + 1.5).float().numpy(), [3.0, -0.5, 2.0, 5.5], atol=1e-1)
      np.testing.assert_allclose((Tensor([1.0, -2.0, 4.0, 0.5], dtype=dtypes.fp8e4m3) * 2.0).float().numpy(), [2.0, -4.0, 8.0, 1.0], atol=0.5)
      i64a, i64b = np.array([10**12, -10**12, 42], dtype=np.int64), np.array([123456789, 10**12, -42], dtype=np.int64)
      np.testing.assert_array_equal((Tensor(i64a) + Tensor(i64b)).numpy(), i64a + i64b)
      np.testing.assert_allclose((Tensor([1.0, 2.0, 3.0, 4.0]).realize() * Variable("s", 1, 10).bind(3)).numpy(), [3.0, 6.0, 9.0, 12.0])

      # SRAM budget guard
      alloc = ESP32S3SimAllocator(Device["ESP32S3"])
      alloc.max_mem = 64
      b1, b2 = alloc.alloc(32), alloc.alloc(32)
      with self.assertRaises(MemoryError): alloc.alloc(16)
      alloc.free(b1, 32)
      alloc.free(b2, 32)

  def test_aot_export_compile_and_run(self):
    from extra.esp32s3.export_esp32s3 import export_esp32s3_component
    rng, cc = np.random.default_rng(123), shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    with Context(DEV="ESP32S3"):
      # 1) Multi-layer float32 MLP (Flash weights + arena reuse + same-shape ReLU/linear kernel-name collision)
      ws = [Tensor(rng.standard_normal(s).astype(np.float32) * 0.25).realize() for s in ((16, 16), (16,), (16, 16), (16,), (16, 16))]
      def mlp(x:Tensor): return ((x @ ws[0] + ws[1]).relu() @ ws[2] + ws[3]).relu() @ ws[4]
      # 2) Multi-layer INT8 PIE model (#ifndef deduplication of __WMMA helpers)
      wa, wb = Tensor(rng.integers(-32, 32, (32, 16), dtype=np.int8)).realize(), Tensor(rng.integers(-32, 32, (16, 16), dtype=np.int8)).realize()
      def i8net(x:Tensor): return (x.matmul(wa, dtype=dtypes.int32) // 64).clip(-128, 127).cast(dtypes.int8).matmul(wb, dtype=dtypes.int32)
      for name, fn, x_test, out_dt, check_tok in [
        ("esp_mlp", mlp, rng.standard_normal((2, 16)).astype(np.float32), np.float32, "esp_mlp_arena"),
        ("esp_i8", i8net, rng.integers(-64, 64, (4, 32), dtype=np.int8), np.int32, "ee.vmulas.s8.accx"),
      ]:
        with tempfile.TemporaryDirectory() as td:
          info = export_esp32s3_component(fn, Tensor(np.zeros_like(x_test)), out_dir=td, model_name=name)
          src_txt = info["source"].read_text()
          self.assertIn(check_tok, src_txt)
          self.assertIn("static __attribute__((noinline)) void ", src_txt)
          self.assertLessEqual(info["sram_arena_bytes"], info["unplanned_sram_bytes"])
          so = pathlib.Path(td) / f"{name}.so"
          p = subprocess.run([cc, "-O2", "-fPIC", "-shared", "-Wall", "-Wno-unused-variable",
                              "-I", td, str(info["source"]), "-o", str(so)], capture_output=True)
          self.assertEqual(p.returncode, 0, p.stderr.decode())
          dll = ctypes.CDLL(str(so))
          fwd = getattr(dll, f"{name}_forward")
          fwd.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
          y_ref = fn(Tensor(x_test)).numpy()
          y_out = np.zeros(y_ref.shape, dtype=out_dt)
          fwd(x_test.ctypes.data, y_out.ctypes.data)
          np.testing.assert_allclose(y_out, y_ref, rtol=1e-4, atol=1e-4)

  def test_rpc_codec_wire_protocol_and_xtensa_wrapper(self):
    # Frame sync past UART noise + CRC error check
    frame = rpc_pack(CMD_PING, b"hi", 0, 7)
    stream, pos = b"ESP-ROM:esp32s3\r\n" + frame, [0]
    def _rd(buf, p): return lambda n: (c := buf[p[0]:p[0]+n], p.__setitem__(0, p[0]+len(c)))[0]
    self.assertEqual(rpc_read(_rd(stream, pos)), (CMD_PING, 0, 7, b"hi"))
    bad = bytearray(frame)
    bad[-1] ^= 0xFF
    with self.assertRaisesRegex(RuntimeError, "CRC mismatch"): rpc_read(_rd(bytes(bad), [0]))

    # Xtensa flat-binary entry, rendered with the kernel and compiled in only for the RPC board
    with Context(DEV="NULL:ESP32S3"):
      w = self._render((E(96, dt=dtypes.int32) * Variable("n", 1, 10).bind(3)).contiguous())
    self.assertIn('#ifdef TINYGRAD_ESP32S3_ENTRY\n__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a)', w)
    self.assertIn("(void*)(unsigned int)a[0]", w)
    self.assertIn("(void*)(unsigned int)a[1], *(const int*)(const void*)&a[2]); }", w)

    # Full chunked client + DEV=SERIAL+ESP32S3 execution over the binary RPC wire protocol
    board = MockBoard()
    try:
      cli = ESP32S3RPCClient(*board.transport())
      self.assertEqual(cli.ping()[4], ARCH_HOST_MOCK)
      big = bytes(i & 0xFF for i in range(10000))
      bid, _ = cli.alloc(len(big), CAP_DATA)
      cli.write(bid, 0, big)
      self.assertEqual(cli.read(bid, 0, len(big)), big)
      cli.free(bid)
    finally: board.stop()

    board = MockBoard()
    reopen_esp32s3()
    try:
      with patch("tinygrad.runtime.ops_esp32s3._open_tcp", return_value=board.transport()), \
           patch.dict(os.environ, {"ESP32S3_ADDR": "mock:1"}), Context(DEV="SERIAL+ESP32S3"):
        a = np.arange(64, dtype=np.float32).reshape(4, 16)
        b = np.ones((16, 4), dtype=np.float32)
        np.testing.assert_allclose((Tensor(a) @ Tensor(b) + 1.0).numpy(), a @ b + 1.0)
        rng = np.random.default_rng(99)
        a8, b8 = Tensor(rng.integers(-100, 100, (4, 32), dtype=np.int8)), Tensor(rng.integers(-100, 100, (32, 8), dtype=np.int8))
        assert_mm(a8, b8)
        # Hardware-in-the-loop BEAM over RPC frees temporary CAP_EXEC slots via __del__ (no IRAM leak)
        with Context(BEAM=1, IGNORE_BEAM_CACHE=1): assert_mm(a8, b8)
        self.assertLessEqual(len(board.libs), 4)
    finally:
      reopen_esp32s3()
      board.stop()

if __name__ == "__main__":
  unittest.main()

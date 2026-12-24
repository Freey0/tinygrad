"""Tests of the benchmark: the rules without any tools, the rest needs xtensa-esp32s3-elf-gcc, and Espressif's QEMU for what runs on the board"""
import contextlib, os, pathlib, re, struct, subprocess, sys, tempfile, unittest, zlib
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from tinygrad import Context, Tensor, dtypes
from tinygrad.renderer import TinyELF
from tinygrad.runtime.ops_esp32s3 import CMD_EXEC, CMD_TELEMETRY, ESP32S3Compiler, ESP32S3Device, MOCKIface, _xtensa_gcc
from extra.esp32s3.espdl_bench import bench
from extra.esp32s3.espdl_bench.audit import PROFILES, audit, disassemble_functions, find_kernel, parse_objdump
from extra.esp32s3.espdl_bench.calibrate import by_memory, roofline
from extra.esp32s3.espdl_bench.espdl_to_tinygrad import INT8
from extra.esp32s3.export_esp32s3 import esp32s3_program, export_esp32s3
from test.mockgpu.esp32s3.qemu import qemu

ROOT = pathlib.Path(__file__).resolve().parents[3]
OBJDUMP = """
k.elf:     file format elf32-xtensa-le

00000000 <__tiny_entry>:
       0:\tentry\ta1, 32
       3:\tcall8\t200 <model_forward>
       6:\tretw.n

00000010 <helper>:
      10:\tentry\ta1, 48
      13:\tee.vsmulas.s8.qacc\tq0, q1, 2
      16:\tretw.n

00000020 <r_16_64$constprop$0>:
      20:\tentry\ta1, 0x100
      23:\tcall8\t10 <helper>
      26:\tretw.n

00000040 <r_8_3$constprop$0>:
      40:\tentry\ta1, 128
      43:\tmovsp\ta1, a8
      46:\tee.vld.128.ip\tq0, a2, 16
      49:\tretw.n

00000200 <model_forward>:
     200:\tentry\ta1, 64
     203:\tcall8\t20 <r_16_64$constprop$0>
     206:\tcall8\t40 <r_8_3$constprop$0>
     209:\tj\t203 <model_forward+0x3>
"""

class TestRules(unittest.TestCase):
  def test_objdump(self):
    funcs = parse_objdump(OBJDUMP)
    # GCC has renamed the kernels. The one without PIE does not get it from model_forward, that calls the other one
    self.assertEqual([f["uses_pie"] for n in ("r_16_64", "r_8_3") for f in find_kernel(funcs, n)], [True, False])
    self.assertEqual([f["uses_alloca"] for n in ("r_16_64", "r_8_3") for f in find_kernel(funcs, n)], [False, True])
    self.assertEqual(find_kernel(funcs, "r_16"), [])
    self.assertEqual(funcs["__tiny_entry"]["depth_bytes"], 32 + 64 + 256 + 48)
    # a function that calls itself counts once
    self.assertEqual(parse_objdump(OBJDUMP.replace("10 <helper>", "20 <r_16_64$constprop$0>"))["r_16_64$constprop$0"]["depth_bytes"], 256)

  def test_bytes_by_memory(self):
    kernels = [{"bytes": {"io": 1, "sram": 10, "psram": 100}}, {"bytes": {"weights": 1000, "copied": 10000}}]
    self.assertEqual(by_memory(kernels, "psram"), {"sram": 10, "psram": 11101, "flash": 0})
    # the copy reads the flash once and writes the PSRAM
    self.assertEqual(by_memory(kernels, "flash", 10000), {"sram": 10, "psram": 20101, "flash": 11000})

  def test_roofline(self):
    cal = {"pie_gmac_s": 4.0, "mb_s": {"sram": 1000.0, "psram": 100.0, "flash": 50.0}}
    def kernel(macs:int, **where:int) -> list: return [{"macs": macs, "bytes": {"sram": 100000, **where}}]
    self.assertEqual(roofline(kernel(2_000_000, io=1000), "psram", 0, 1000, 1, cal), ("compute", 50.0))
    self.assertEqual(roofline(kernel(2_000_000, io=1000), "psram", 0, 1000, 2, cal), ("compute", 25.0))
    self.assertEqual(roofline(kernel(2_000, io=90000), "psram", 0, 1000, 1, cal), ("psram", 90.0))

  def test_numbers(self):
    self.assertEqual([bench.best(us) for us in ([900, 7, 5, 6], [900])], [5, 900])
    x = np.array([-128, 5], np.int8)
    self.assertEqual(bench.wrong_by([x], [np.array([127, 5], np.int8)]), (255, 255/127))
    # each tensor for itself: a large one does not hide the error of a small one
    big, small = np.array([10000, 1]), np.array([100, 1])
    self.assertEqual([bench.wrong_by(got, [big, small]) for got in ([big + 100, small], [big, small + 100])], [(100, 0.01), (100, 1.0)])
    with self.assertRaises(AssertionError): bench.wrong_by([x], [x[:1]])
    self.assertEqual(PROFILES["coexist"].over(sram=98304, psram=4194305), "psram 4194305 B > 4194304 B")

  def test_espdl(self):
    # there is no ESP-DL without a board: what it says, and what comes out of that
    model = Mock(inputs=[], outputs=[SimpleNamespace(name=n, dt=INT8, nbytes=size) for n, size in (("b", 2), ("a", 1))])
    def board(fits:int) -> Mock:
      times = iter([900, 800, 700])
      def call(cmd, payload):
        arg = struct.unpack_from("<3I", payload.ljust(12, b"\0"))
        if cmd == bench.CMD_LOAD and arg[1] > fits: raise RuntimeError("ESP32S3 RPC error 1 on cmd 0x50: the model does not fit")
        if cmd == bench.CMD_GET: return [b"\7", b"\1\2"][arg[0]]
        return struct.pack("<I", {bench.CMD_FLASH_CRC: zlib.crc32(b"model"), bench.CMD_RUN: next(times) if cmd == bench.CMD_RUN else 0}.get(cmd, 0))
      # without the model, and with it
      return Mock(call=Mock(side_effect=call), ping=Mock(return_value=(2, 300000, 8000000, 0, 0, 240)),
                  telemetry=Mock(return_value=(1200, 14800, 230000, 7000000)))
    def loads(iface:Mock) -> list[int]: return [struct.unpack("<3I", c.args[1])[1] for c in iface.call.call_args_list if c.args[0] == bench.CMD_LOAD]
    with patch.multiple(bench, Model=Mock(return_value=model), model_file=Mock(return_value=Mock(read_bytes=Mock(return_value=b"model")))):
      m = bench.measure_espdl(iface:=board(180224), "m", bench.Setup(profile="standalone"), 3)
      # the same as tinygrad gets, or as much as there is in one piece
      self.assertEqual(loads(iface), [196608, 180224])
      self.assertEqual((m.us, m.sram, m.psram, [x.tolist() for x in m.outs]), ([900, 800, 700], 70000 + 1200, 1000000, [[7], [1, 2]]))
      # what is free without the model comes after it
      self.assertEqual([c[0] for c in iface.method_calls if c[0] != "call"], ["reset", "telemetry"]*2 + ["telemetry", "reset", "ping"])
      with self.assertRaisesRegex(RuntimeError, "does not fit"): bench.measure_espdl(iface:=board(-1), "m", bench.Setup(profile="coexist"), 3)
      self.assertEqual(loads(iface), [65536, 49152, 32768, 16384, 0])

  def test_open_board(self):
    events = []
    @contextlib.contextmanager
    def lock(port):
      events.append("lock")
      yield
      events.append("unlock")
    def use(telemetry=None, fails=None):
      events.clear()
      iface = Mock(telemetry=Mock(side_effect=telemetry), device_fini=lambda: events.append("close"))
      with patch.multiple(bench, board=lock, connect=Mock(return_value=iface)), bench.open_board("p", "tinygrad") as i:
        events.append("use")
        i.device_fini()  # as a device that does not start
        if fails: raise fails
    use()
    self.assertEqual(events, ["lock", "use", "close", "unlock"])
    with self.assertRaisesRegex(RuntimeError, "firmware 3"): use(fails=RuntimeError("the board has firmware 3"))
    self.assertEqual(events, ["lock", "use", "close"])
    with self.assertRaisesRegex(RuntimeError, "build it again"): use(RuntimeError("unknown command"))

  def test_run_keeps_what_it_does_not_measure(self):
    # a time of ESP-DL takes minutes, most of them to write the model to flash
    names = list(bench.MODELS)[:2]
    with tempfile.TemporaryDirectory() as td, patch.multiple(
         bench, OUT=(out:=pathlib.Path(td)), log=Mock(), open_board=lambda *_: contextlib.nullcontext()):
      results = [(s:=bench.Setup(out)).folder(n)/"espdl.npz" for n in names]
      for f in results:
        f.parent.mkdir()
        np.savez(f, us=[9, 8])
      def run() -> int: return bench.run(names, s, ["espdl"], "p", 2, 1, False)
      with self.assertRaisesRegex(SystemExit, "bench.py build --only espdl"): run()
      (out/"espdl.bin").touch()
      with patch.object(bench, "measure_espdl", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt): run()
      self.assertEqual([f.exists() for f in results], [False, True])
      with patch.object(bench, "measure_espdl", side_effect=[RuntimeError("no answer"), bench.Measured([5, 4], 1, 2, [np.zeros(3)])]):
        self.assertEqual(run(), 1)
      self.assertEqual([f.exists() for f in results], [False, True])
      self.assertEqual((results[0].with_suffix(".txt").read_text(), np.load(results[1])["us"].tolist()), ("RuntimeError: no answer", [5, 4]))

  def test_report(self):
    with tempfile.TemporaryDirectory() as td, patch("builtins.print") as out:
      (d:=(s:=bench.Setup(pathlib.Path(td))).folder("l1_matmul_64x64")).mkdir()
      np.savez(d/"espdl.npz", us=[9000, 2000, 3000], psram=2000000, out=np.array([1, 2, 3]))  # one from before SRAM was measured
      bench.report(["l1_matmul_64x64"], s)
      self.assertIn("| 2.0 | not run | - |", out.call_args.args[0])
      np.savez(d/"tinygrad.npz", us=[5000, 1000], sram=2048, psram=1000000, out=np.array([1, 2, 5]))
      bench.report(["l1_matmul_64x64"], s)
      self.assertIn("| 2.0 | 1.0 | 0.50x | - / 2.00 | 2.00 / 1.00 | 1 of 3 differ, by at most 2 |", out.call_args.args[0])

@unittest.skipIf(_xtensa_gcc() is None, "needs xtensa-esp32s3-elf-gcc")
class TestCommands(unittest.TestCase):
  def setUp(self):
    self.dir = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
  def bench(self, *args) -> tuple[int, str]:
    p = subprocess.run([sys.executable, "extra/esp32s3/espdl_bench/bench.py", *map(str, args)], capture_output=True, text=True, cwd=ROOT,
                       env={**os.environ, "PYTHONPATH": "."})
    return p.returncode, p.stdout + p.stderr

  def test_audit(self):
    src = """__attribute__((noinline)) static int r_1(int n) { volatile char x[1000]; for (int i = 0; i < 1000; i++) x[i] = n; return x[n]; }
      __attribute__((section(".text.entry"), used)) int __tiny_entry(const unsigned int *a, int g) { (void)g; return r_1(a[0]) + 1; }"""
    funcs = disassemble_functions(lib:=ESP32S3Compiler().compile(src))
    self.assertGreaterEqual(find_kernel(funcs, "r_1")[0]["frame_bytes"], 1000)
    prg, stats = TinyELF(lib, "m", None, ()), {"kernels": [{"name": "r_1"}], "io_bytes": 5000}
    a, b = [audit(prg, stats, PROFILES[p]) for p in ("coexist", "psram_only")]
    self.assertGreaterEqual(a.stack, 1032)
    self.assertEqual((a.pie, a.sums, a.alloca), (0, 1, False))
    # .data is a word at least, it is where the intermediates are
    self.assertEqual((a.sram - b.sram, b.psram - a.psram, a.psram), (4, 4, 5000))
    # a kernel that is not in the machine code is an error of the audit, not one that lost PIE
    with self.assertRaisesRegex(RuntimeError, "not found in the machine code: r_2"):
      audit(prg, {**stats, "kernels": [{"name": "r_2"}]}, PROFILES["coexist"])

  @unittest.skipIf(qemu() is None, "needs Espressif's qemu-system-xtensa")
  def test_streaming(self):
    # the output of every run needs the state of the one before it, and the first one finds nothing in the caches
    w = (lambda x, s: ((x.int()*3 + s).contiguous(), (s*2 + x.int()).contiguous()),
         [np.arange(16, dtype=np.int8).reshape(1, 16), np.zeros((1, 16), np.int32)], 1)
    s = bench.Setup(self.dir, qemu=True)
    with patch.dict(bench.L1, {"stream": lambda: w}), bench.open_board("qemu", "tinygrad") as iface:
      b, calls, call = bench.build_target("stream", s, 4, False), [], iface.call
      iface.call = lambda cmd, payload=b"": (calls.append(cmd), call(cmd, payload))[1]
      m = bench.measure_tinygrad(iface, b.prg, b.inputs, b.n_states, s, 4)
    self.assertEqual(bench.wrong_by(m.outs, b.ref), (0, 0))
    self.assertEqual(b.ref[1][0, 1], 15)
    # touch the input, empty the caches, the model, then for each run: touch, the model
    last = len(calls) - calls[::-1].index(CMD_TELEMETRY) - 1
    self.assertEqual(calls[last-9:last+1], [CMD_EXEC, CMD_TELEMETRY, CMD_EXEC, *[CMD_EXEC, CMD_EXEC]*3, CMD_TELEMETRY])

  @unittest.skipIf(qemu() is None, "needs Espressif's qemu-system-xtensa")
  def test_telemetry_leaves_no_hole(self):
    # a yolo26n_640 needs nearly all of the PSRAM in one piece, also after somebody else has measured something
    iface = MOCKIface(None, 0)
    self.addCleanup(iface.device_fini)
    for _ in range(2):
      iface.alloc(1 << 20, psram=True)
      iface.telemetry()
    iface.reset()
    iface.alloc(iface.ping()[2], psram=True)

  @unittest.skipIf(qemu() is None, "needs Espressif's qemu-system-xtensa")
  def test_intermediates_in_sram(self):
    w = (lambda x: ((x.int()*3).contiguous() + 1).contiguous(), [np.arange(8192).astype(np.int8)], 0)
    setups = [bench.Setup(self.dir, profile=p, qemu=True) for p in ("coexist", "psram_only")]
    with patch.dict(bench.L1, {"large": lambda: w}): built = [bench.build_target("large", s, 1, False) for s in setups]
    for b, s in zip(built, setups):
      with bench.open_board("qemu", "tinygrad") as iface:
        at, alloc = [], iface.alloc
        iface.alloc = lambda *args, **kwargs: (at.append(alloc(*args, **kwargs)), at[-1])[1]
        m = bench.measure_tinygrad(iface, b.prg, b.inputs, b.n_states, s, 1)
      # the first one is the place for code that the device takes, it is given back. psram_only has nothing else there, also no small tables
      self.assertEqual(any(a >= 0x3F000000 for a in at[1:]), s.profile == "coexist", list(map(hex, at)))
      self.assertEqual(bench.wrong_by(m.outs, b.ref), (0, 0))
      self.assertEqual(m.sram > 32768, s.profile == "coexist")
      # what a check says without a board is what the board has. The firmware needs some of the stack too
      a = audit(b.prg, b.stats, PROFILES[s.profile])
      self.assertTrue(0 <= m.sram - a.sram < 1500, (m, a))
      self.assertLessEqual(abs(m.psram - a.psram), 256)
    # the board gives PSRAM if there is not enough of the internal memory: that is not what was asked for
    with bench.open_board("qemu", "tinygrad") as iface, self.assertRaisesRegex(RuntimeError, "went to PSRAM"):
      alloc = iface.alloc
      iface.alloc = lambda sz, psram=False, align=64: alloc(sz, psram or 32768 <= sz < 65536, align)
      bench.measure_tinygrad(iface, built[0].prg, built[0].inputs, 0, setups[0], 1)

  @unittest.skipIf(qemu() is None, "needs Espressif's qemu-system-xtensa")
  def test_check_and_run(self):
    args = ("l1_conv1x1", "l1_matmul", "--jobs", 2, "--out", self.dir)
    code, text = self.bench("check", *args, "--profile", "coexist")
    self.assertEqual(code, 0, text)
    self.assertRegex(text, r"l1_matmul_64x64 \| new \| 0.1 \| 0.1 / 9.0 \| 1 of 1 \|")
    self.assertIn("to measure: run --only tinygrad --profile coexist l1_matmul_64x64 l1_conv1x1_32x64", text)
    code, text = self.bench("run", *args, "--profile", "coexist", "--port", "qemu", "--kernels", "--iters", 2)
    self.assertEqual(code, 0, text)
    for n in ("l1_matmul_64x64", "l1_conv1x1_32x64"):
      self.assertRegex(text, rf"{n} \| tinygrad \| ok \|.*\| 0 \| (compute|sram|psram|flash) \d+% \|")
      self.assertEqual(sorted(np.load(self.dir/f"{n}_1core_coexist_qemu/tinygrad.npz")), ["out", "psram", "sram", "us"])
    self.assertEqual(len(re.findall(r"^\| r_\w+ \| [\d.]+ \| 100.0 \| 1 \|", text, re.M)), 2, text)
    # these are not the results of a board, and two cores have their own too
    self.assertNotIn("| 0 |", self.bench("report", *args[:2], "--out", self.dir)[1])
    self.assertEqual(self.bench("run", "l1_matmul", "--port", "qemu", "--cores", 2, "--iters", 1, "--out", self.dir)[0], 0)
    self.assertTrue((self.dir/"l1_matmul_64x64_2core_qemu/tinygrad.npz").exists())

  def test_check_against_the_last_run(self):
    s, large = bench.Setup(self.dir), (lambda k: lambda: (lambda x: x.int()*k, [np.arange(8192).astype(np.int8)], 0))
    def check(k:int) -> tuple:
      with patch.dict(bench.L1, {"m": large(k)}): return bench.check_target("m", s)
    self.assertEqual(check(3)[::2], (False, None))
    with patch.dict(bench.L1, {"m": large(3)}), Context(DEV="CPU"): bench.compile_target("m", s, "model")
    self.assertEqual([check(k)[0] for k in (3, 5)], [True, False])
    self.assertEqual(*check(3)[1:])
    def shown(ret) -> tuple[int, str]:
      with patch.object(bench, "in_pool", return_value=[("m", ret)]), patch("builtins.print") as out:
        return bench.check(["m"], s, 1), str(out.mock_calls)
    a = check(3)[1]
    self.assertIn("| m | changed | ", (ret:=shown((False, a._replace(pie=0, sums=1), a._replace(pie=1, sums=1))))[1])
    self.assertIn("| 1 of 1 -> 0 of 1 |", ret[1])
    self.assertEqual(ret[0], 0)
    # what does not compile or does not fit ends with 1
    for bad, says in ((RuntimeError("no\nway"), "FAILED: RuntimeError: no way"),
                      ((False, a._replace(sram=40000), None), "OVER THE BUDGET: sram 40000 B")):
      code, text = shown(bad)
      self.assertEqual(code, 1)
      self.assertIn(says, text)
      self.assertIn("to measure: nothing", text)

@unittest.skipIf(_xtensa_gcc() is None or qemu() is None, "needs xtensa-esp32s3-elf-gcc and Espressif's qemu-system-xtensa")
class TestKernelTimes(unittest.TestCase):
  @Context(DEV="CPU")
  def test_every_kernel_has_its_time(self):
    rng = np.random.default_rng(0)
    w = [Tensor(rng.integers(-32, 32, s, np.int8)).realize() for s in ((48, 16, 1, 1), (48, 1, 3, 3), (16, 48, 1, 1))]
    def req(y:Tensor) -> Tensor:  # how a conv reads what is stored
      return (y >> 6).clip(-128, 127).cast(dtypes.int8).permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
    def model(x:Tensor) -> Tensor:
      a = req(x.int().permute(0, 3, 1, 2).conv2d(w[0].int()))
      return req(req(a.int().conv2d(w[1].int(), groups=48, padding=1)).int().conv2d(w[2].int())).permute(0, 2, 3, 1)
    x = rng.integers(-128, 128, (1, 12, 10, 16), np.int8)
    ref = model(Tensor(x)).numpy()
    # the kernels take turns to do a row each if their values do not fit in the cache
    with patch.multiple("extra.esp32s3.row_schedule", IN_CACHE=1, START=0, START_BIAS=0, START_TABLE=0), Context(CCACHE=0):
      plain, timed = [export_esp32s3(model, Tensor(x), sram_budget=0, cores=1, profile_kernels=p) for p in (False, True)]
    self.assertNotIn("kernel_cycles", plain[0] + plain[1])
    self.assertEqual(sum(k["macs"] for k in timed[2]["kernels"]), 120*(48*16 + 48*9 + 16*48))
    kernels, sig = timed[2]["kernels"], timed[2]["signature"]
    self.assertEqual([k["macs"] for k in kernels], [k["macs"] for k in plain[2]["kernels"]])
    self.assertTrue(any(k["interleaved"] and k["calls"] == 12 for k in kernels), kernels)
    self.assertEqual(sig[-1][0::3], ("kernel_cycles", (len(kernels),)))
    # the time of all rows
    self.assertEqual(sorted(map(int, re.findall(r"kernel_cycles\[(\d+)\] \+=", timed[1]))), list(range(len(kernels))))
    # the board gets the array as one output more
    iface = MOCKIface(None, 0)
    self.addCleanup(iface.device_fini)
    prg = ESP32S3Device("ESP32S3", iface).runtime(esp32s3_program(*timed[:2], sig, mock=True))
    x_buf, out, cycles = iface.alloc(x.nbytes), iface.alloc(ref.nbytes), iface.alloc(4*len(kernels))
    iface.write(x_buf, x.tobytes())
    prg(x_buf, out, cycles, wait=True)
    np.testing.assert_array_equal(np.frombuffer(iface.read(out, ref.nbytes), np.int8).reshape(ref.shape), ref)
    self.assertGreater(np.frombuffer(iface.read(cycles, 4*len(kernels)), np.uint32).min(), 0)

if __name__ == "__main__": unittest.main()

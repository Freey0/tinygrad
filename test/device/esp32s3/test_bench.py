"""Tests of the benchmark: the rules without any tools, the rest needs xtensa-esp32s3-elf-gcc, and Espressif's QEMU for what runs on the board"""
import contextlib, copy, io, json, pathlib, re, shutil, subprocess, sys, tempfile, unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from tinygrad import Context, Tensor, dtypes
from tinygrad.runtime.ops_esp32s3 import CMD_EXEC, CMD_TELEMETRY, ESP32S3Compiler, ESP32S3Device, MOCKIface, _xtensa_gcc
from extra.esp32s3.bench import engines, run
from extra.esp32s3.bench.audit import audit, by_memory, disassemble_functions, find_kernel, parse_objdump
from extra.esp32s3.bench.calibrate import roofline
from extra.esp32s3.bench.engines import run_espdl
from extra.esp32s3.bench.profiles import PROFILES, accuracy, build_manifest, check_gate, latency
from extra.esp32s3.espdl_bench.espdl_to_tinygrad import INT8
from extra.esp32s3.export_esp32s3 import esp32s3_program, export_esp32s3
from test.mockgpu.esp32s3.qemu import qemu, qemu_code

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

def kernel(name:str, **where:int) -> dict: return {"name": name, "calls": 1, "ops": 1000, "macs": 400, "lds_bytes": 0, "bytes": where,
                                                   "interleaved": False}
STATS = {"kernels": [kernel("r_16_64", weights=4096, io=1024), kernel("r_8_3", copied=2048, sram=512)], "copied_bytes": 2048, "io_bytes": 5120,
         "sram_arena_bytes": 512, "compile_ms": {"linearize": 10.0, "prepare": 20.0, "codegen": 30.0}}

ELF = SimpleNamespace(lib=b"", sizes={".text": 10000, ".data": 512, ".flash": 0, ".psram": 4096, ".arena": 2048})

def manifest(runtime:dict|None=None, error:str|None=None, objdump:str=OBJDUMP) -> dict:
  static = audit(ELF, parse_objdump(objdump), STATS, "psram", PROFILES["coexist"], 100.0)
  return build_manifest(name="m", level="L1", engine="tinygrad", cores=1, profile=PROFILES["coexist"], weights_tier="psram",
                        static=None if error else static, runtime=runtime, error=error)

def measured(median:int=1000, mhz:int=240, firmware:str="0123", **memory:int) -> dict:
  return {"cpu_mhz": mhz, "firmware": firmware, "latency_us": latency([2000, median]), "memory": {"sram": 0, "psram": 0, **memory},
          "accuracy": accuracy([np.array([1])], [np.array([1])], 0)}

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

  def test_audit(self):
    s = manifest()["static"]
    self.assertEqual((s["pie"]["kernels"], s["pie"]["of"], s["pie"]["without"], s["pie"]["not_found"]), (1, 2, ["r_8_3"], []))
    self.assertEqual((s["stack"]["depth_bytes"], s["stack"]["alloca_kernels"], s["compile_ms"]["total"]), (400, ["r_8_3"], 160.0))
    self.assertEqual((s["total_macs"], [k["uses_copy"] for k in s["kernels"]]), (800, [False, True]))
    self.assertEqual(s["bytes"], {"sram": 512, "psram": 4096 + 1024 + 2048, "flash": 0})
    self.assertEqual(s["memory"], {"sram": 512 + 400, "psram": 4096 + 2048 + 5120})
    # a kernel that is not in the machine code is an error of the audit, not one that lost PIE
    m = manifest(objdump=OBJDUMP.replace("r_16_64", "r_9"))
    self.assertEqual((m["static"]["pie"]["not_found"], m["static"]["pie"]["without"]), (["r_16_64"], ["r_8_3"]))
    self.assertEqual(check_gate(manifest(), m), ("FAIL", ["not found in the machine code: r_16_64"]))

  def test_bytes_by_memory(self):
    where = {"io": 1, "sram": 10, "psram": 100, "weights": 1000, "copied": 10000}
    self.assertEqual(by_memory(where, "psram"), {"sram": 10, "psram": 11101, "flash": 0})
    # the copy reads the flash once and writes the PSRAM
    self.assertEqual(by_memory(where, "flash", 10000), {"sram": 10, "psram": 20101, "flash": 11000})

  def test_roofline(self):
    cal = {"pie_gmac_s": 4.0, "mb_s": {"sram": 1000.0, "psram": 100.0, "flash": 50.0}}
    used = {"sram": 100000, "psram": 1000, "flash": 0}
    self.assertEqual(roofline(2_000_000, used, 1000, 1, cal)["percent"], {"compute": 50.0, "sram": 10.0, "psram": 1.0, "flash": 0.0})
    self.assertEqual(roofline(2_000_000, used, 1000, 2, cal)["percent"]["compute"], 25.0)
    self.assertEqual(roofline(2_000, {**used, "psram": 90000}, 1000, 1, cal)["bound"], "psram")

  def test_numbers(self):
    self.assertEqual(latency([900, *range(100, 0, -1)]), {"cold": 900, "min": 1, "median": 50.5, "p95": 95, "stddev": 29.0})
    self.assertEqual(latency([7])["median"], 7)
    x = np.array([-128, 5], np.int8)
    acc = accuracy([x], [np.array([127, 5], np.int8)], 0)
    self.assertEqual((acc["max_abs_err"], acc["mean_abs_err"], acc["ok"]), (255, 127.5, False))
    # each tensor for itself: a large one does not hide the error of a small one
    big, small = np.array([10000, 1]), np.array([100, 1])
    self.assertTrue(accuracy([big + 100, small], [big, small], 0.02)["ok"])
    self.assertFalse(accuracy([big, small + 100], [big, small], 0.02)["ok"])
    with self.assertRaises(AssertionError): accuracy([x], [x[:1]], 0)

  def test_gate(self):
    base = manifest()
    def changed(*path, value, of=base):
      m = at = copy.deepcopy(of)
      for p in path[:-1]: at = at[p]
      at[path[-1]] = value
      return m
    self.assertEqual(check_gate(base, base), ("PASS", []))
    self.assertEqual(check_gate(None, base), ("NEW", []))
    self.assertEqual(check_gate(base, changed("static", "elf_bytes", "text", value=12000))[0], "WARN")
    slower = changed("static", "compile_ms", "total", value=1000.0)
    self.assertEqual(check_gate(base, slower)[0], "WARN")
    self.assertEqual(check_gate(base, changed("static", "compile_ms", "total", value=250.0))[0], "PASS")
    self.assertEqual(check_gate(base, changed("env", "jobs", value=4, of=slower))[0], "PASS")
    for bad in (None, manifest(error="does not compile"), changed("static", "pie", "ratio", value=0.0), changed("target", "cores", value=2)):
      self.assertEqual(check_gate(base, bad)[0], "FAIL", bad)
    over = manifest(measured(sram=200000))
    self.assertEqual((over["verdict"]["status"], check_gate(None, over)[0]), ("FAIL", "FAIL"))
    run = manifest(measured())
    self.assertEqual([check_gate(run, x)[0] for x in (run, manifest(measured(1100)), manifest(measured(mhz=160)), base)],
                     ["PASS", "WARN", "FAIL", "FAIL"])
    status, reasons = check_gate(run, manifest(measured(firmware="4567")))
    self.assertEqual((status, len(reasons)), ("WARN", 1))
    self.assertRegex(reasons[0], "other firmware, 0123 -> 4567")
    # the times of QEMU mean nothing
    qemu_run = manifest(measured(firmware="qemu"))
    self.assertEqual([check_gate(qemu_run, x)[0] for x in (manifest(measured(5000, firmware="qemu")), run)], ["PASS", "FAIL"])
    self.assertEqual(manifest({**measured(), "accuracy": accuracy([np.array([3])], [np.array([1])], 0)})["verdict"]["status"], "FAIL")
    # another kernel has PIE now, so the ratio is the same
    self.assertIn("r_16_64", check_gate(base, manifest(objdump=OBJDUMP.replace("ee.vsmulas.s8.qacc\tq0, q1, 2", "nop").replace(
      "ee.vld.128.ip\tq0, a2, 16", "ee.vmulas.s8.accx\tq0, q1")))[1][0])
    # it did not compile before
    self.assertEqual(check_gate(manifest(error="does not compile"), base)[0], "PASS")

  def test_espdl(self):
    # there is no ESP-DL without a board: what it says, and what comes out of that
    iface, model = Mock(), Mock(outputs=[SimpleNamespace(name="b", dt=INT8, dims=[1, 2]), SimpleNamespace(name="a", dt=INT8, dims=[1])])
    iface.ping.return_value = (2, 300000, 8000000, 0, 0, 240)  # without the model
    iface.telemetry.side_effect = [(5000, 11000, 1, 1), (5000, 11000, 1, 1), (1200, 14800, 230000, 7000000)]
    def measure(rpc, name, m, cores, iters, sram):
      if sram > 180224: raise RuntimeError("ESP32S3 RPC error 1 on cmd 0x50: the model does not fit")
      return [900] + [800]*(iters - 1), 0, [bytes([7]), bytes([1, 2])]
    with patch.multiple("extra.esp32s3.bench.engines", Model=Mock(return_value=model), model_file=Mock(), measure_espdl=Mock(side_effect=measure)):
      ret = run_espdl(iface, "m", 1, PROFILES["standalone"], 4, [np.array([7], np.int8), np.array([[1, 5]], np.int8)], 0)
      # the same as tinygrad gets, or as much as there is in one piece
      self.assertEqual([c.kwargs["sram"] for c in engines.measure_espdl.call_args_list], [196608, 180224])
      engines.measure_espdl.side_effect = RuntimeError("the model does not fit")
      with self.assertRaises(RuntimeError): run_espdl(Mock(), "m", 1, PROFILES["coexist"], 4, [], 0)
    self.assertEqual(ret["sram_budget"], 180224)
    self.assertEqual(ret["memory"], {"sram": 70000 + 1200, "psram": 1000000, "stack_used": 1200, "stack_left": 14800})
    self.assertEqual((ret["accuracy"]["max_abs_err"], ret["latency_us"]["cold"], ret["latency_us"]["median"]), (3, 900, 800))
    self.assertEqual([c[0] for c in iface.method_calls], ["reset", "telemetry"]*2 + ["telemetry", "reset", "ping"])

  def test_open_board(self):
    events = []
    @contextlib.contextmanager
    def lock(port):
      events.append("lock")
      yield
      events.append("unlock")
    def opened(telemetry=None, flash=1 << 20) -> Mock:
      iface = Mock(telemetry=Mock(side_effect=telemetry), ping=Mock(return_value=(2, 0, 0, 0, flash, 240)))
      iface.device_fini.side_effect = lambda: events.append("close")
      return iface
    def use(iface, fails=None, **kwargs):
      events.clear()
      with patch.multiple(run, board=lock, RPCIface=Mock(return_value=iface), _open_serial=Mock(return_value=())), \
           run.open_board("p", None, **kwargs) as i:
        events.append("use")
        i.device_fini()  # as a device that does not start
        if fails: raise fails
    use(opened())
    self.assertEqual(events, ["lock", "use", "close", "unlock"])
    with self.assertRaisesRegex(RuntimeError, "firmware 3"): use(opened(), RuntimeError("the board has firmware 3"))
    self.assertEqual(events, ["lock", "use", "close"])
    with self.assertRaisesRegex(RuntimeError, "can not measure memory"): use(opened(RuntimeError("unknown command")))
    # ESP-DL's firmware has no place for a program
    with self.assertRaisesRegex(RuntimeError, "ESP-DL"): use(opened(flash=0))
    use(opened(flash=0), espdl=True)

  def test_old_manifests(self):
    with tempfile.TemporaryDirectory() as td:
      a, b = pathlib.Path(td)/"a", pathlib.Path(td)/"b"
      for d in (a, b):
        d.mkdir()
        for n in ("x", "y"): (d/f"{n}.json").write_text(json.dumps(manifest()))
      self.assertEqual({s for *_, s, _ in run.compare(a, b)}, {"PASS"})
      # the code changed, and only one of them was checked again
      new = manifest()
      new["env"].update(code="changed", time=new["env"]["time"] + 1)
      (b/"x.json").write_text(json.dumps(new))
      with contextlib.redirect_stderr(io.StringIO()) as err: self.assertEqual([s for *_, s, _ in run.compare(a, b)], ["PASS", "FAIL"])
      self.assertIn("not from the code of this checkout", err.getvalue())
      with self.assertRaises(SystemExit): list(run.compare(a, a))
      # a run that fails leaves nothing from before
      old = run.manifest_path(a, "m", "tinygrad", 1, PROFILES["coexist"])
      old.write_text(json.dumps(manifest()))
      run.start(["m"], "tinygrad", 1, PROFILES["coexist"], a, False)
      self.assertFalse(old.exists())

@unittest.skipIf(_xtensa_gcc() is None, "needs xtensa-esp32s3-elf-gcc")
class TestCommands(unittest.TestCase):
  def setUp(self):
    self.dir = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
  def bench(self, *args) -> tuple[int, str]:
    p = subprocess.run([sys.executable, "-m", "extra.esp32s3.bench.run", *map(str, args)], capture_output=True, text=True, cwd=ROOT)
    return p.returncode, p.stdout + p.stderr

  def test_check_and_compare(self):
    a, b, empty = self.dir/"a", self.dir/"b", self.dir/"empty"
    empty.mkdir()
    code, out = self.bench("check", "l1_matmul", "l1_dw", "--jobs", 2, "--out", a)
    self.assertEqual(code, 0, out)
    files = sorted(f.name for f in a.iterdir())
    self.assertEqual(files, ["l1_dwconv3x3_32.tinygrad.coexist.1c.json", "l1_matmul_64x64.tinygrad.coexist.1c.json"])
    static = json.loads((a/files[1]).read_text())["static"]
    self.assertEqual((static["pie"]["kernels"], static["pie"]["of"], static["pie"]["not_found"]), (1, 1, []))
    self.assertEqual((static["total_macs"], static["bytes"]["psram"]), (16*64*64, 16*64 + 64*64 + 16*64*4))
    shutil.copytree(a, self.dir/"same")
    self.assertEqual(self.bench("gate", "--baseline", a, "--current", self.dir/"same")[0], 0)
    for cmd in (("diff", a, self.dir/"same"), ("report", a)): self.assertIn("l1_matmul_64x64", self.bench(*cmd)[1])
    # one is missing, there is nothing, there is no directory
    b.mkdir()
    (b/files[0]).write_text((a/files[0]).read_text())
    for cur in (b, empty, self.dir/"typo"): self.assertNotEqual(self.bench("gate", "--baseline", a, "--current", cur)[0], 0)
    self.assertEqual(self.bench("gate", "--baseline", b, "--current", a)[0], 0)

  def test_objdump_of_a_large_frame(self):
    src = """__attribute__((noinline)) static int r_1(int n) { volatile char x[1000]; for (int i = 0; i < 1000; i++) x[i] = n; return x[n]; }
      __attribute__((section(".text.entry"), used)) int __tiny_entry(const unsigned int *a, int g) { (void)g; return r_1(a[0]) + 1; }"""
    funcs = disassemble_functions(ESP32S3Compiler().compile(src))
    self.assertGreaterEqual(find_kernel(funcs, "r_1")[0]["frame_bytes"], 1000)
    self.assertGreaterEqual(funcs["__tiny_entry"]["depth_bytes"], 1032)

  @unittest.skipIf(qemu() is None, "needs Espressif's qemu-system-xtensa")
  def test_streaming(self):
    # the output of every run needs the state of the one before it, and the first one finds nothing in the caches
    w = (lambda x, s: ((x.int()*3 + s).contiguous(), (s*2 + x.int()).contiguous()),
         [np.arange(16, dtype=np.int8).reshape(1, 16), np.zeros((1, 16), np.int32)], 1)
    with patch.dict(run.L1, {"stream": lambda: w}), run.open_board("qemu", None) as iface:
      b, calls, call = run.compile_target("stream", 1, PROFILES["psram_only"], runs=4, qemu=True), [], iface.call
      iface.call = lambda cmd, payload=b"": (calls.append(cmd), call(cmd, payload))[1]
      runtime = run.measure(iface, b, PROFILES["psram_only"], 4)
    self.assertTrue(runtime["accuracy"]["ok"], runtime)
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
    with patch.dict(run.L1, {"large": lambda: w}):
      b = {p: run.compile_target("large", 1, PROFILES[p], runs=1, qemu=True) for p in ("coexist", "psram_only")}
    for p, x in b.items():
      with run.open_board("qemu", None) as iface:
        at, alloc = [], iface.alloc
        iface.alloc = lambda *args, **kwargs: (at.append(alloc(*args, **kwargs)), at[-1])[1]
        got = run.measure(iface, x, PROFILES[p], 1)
      # the first one is the place for code that the device takes, it is given back. psram_only has nothing else there, also no small tables
      self.assertEqual(any(a >= 0x3F000000 for a in at[1:]), p == "coexist", list(map(hex, at)))
      self.assertTrue(got["accuracy"]["ok"])
      self.assertEqual(got["memory"]["sram"] > 32768, p == "coexist")
      self.assertTrue(0 <= got["memory"]["sram"] - x.static["memory"]["sram"] < 1500, (got["memory"], x.static["memory"]))
    # the board gives PSRAM if there is not enough of the internal memory: that is not what was asked for
    with run.open_board("qemu", None) as iface, self.assertRaisesRegex(RuntimeError, "went to PSRAM"):
      alloc = iface.alloc
      iface.alloc = lambda sz, psram=False, align=64: alloc(sz, psram or 32768 <= sz < 65536, align)
      run.measure(iface, b["coexist"], PROFILES["coexist"], 1)

  @unittest.skipIf(qemu() is None, "needs Espressif's qemu-system-xtensa")
  def test_run(self):
    # the first one needs much more memory: nothing of that may be counted for the second
    for profile, out in (("coexist", self.dir/"c"), ("psram_only", self.dir/"p")):
      code, text = self.bench("run", "l1_conv1x1", "l1_matmul", "--port", "qemu", "--kernels", "--iters", 2, "--jobs", 2, "--profile", profile,
                              "--out", out)
      self.assertEqual(code, 0, text)
      for f in out.iterdir():
        m = json.loads(f.read_text())
        static, got = m["static"], m["runtime"]
        self.assertEqual(m["verdict"], {"status": "PASS", "violations": []})
        self.assertEqual((got["accuracy"]["max_abs_err"], got["iters"], len(got["kernels_us"])), (0, 3, 1))
        self.assertGreater(got["kernels_us"][0], 0)
        # what a check says without a board is what the board has. The firmware needs some of the stack too
        self.assertLessEqual(abs(got["memory"]["psram"] - static["memory"]["psram"]), 256)
        self.assertTrue(0 <= got["memory"]["sram"] - static["memory"]["sram"] < 1500, (got["memory"], static["memory"]))
    # two cores, and what the board can do
    code, text = self.bench("calibrate", "--port", "qemu")
    self.assertEqual((code, json.loads(text).keys()), (0, {"cpu_mhz", "firmware", "pie_gmac_s", "mb_s"}))
    code, text = self.bench("run", "l1_matmul", "--port", "qemu", "--cores", 2, "--iters", 1, "--out", self.dir/"two")
    self.assertEqual(code, 0, text)
    got = json.loads((self.dir/"two/l1_matmul_64x64.tinygrad.coexist.2c.json").read_text())["runtime"]
    self.assertEqual(got["ceilings"]["firmware"], got["firmware"])
    self.assertIn(got["roofline"]["bound"], ("compute", "sram", "psram", "flash"))
    # a check does not delete times
    self.assertNotEqual(self.bench("check", "l1_matmul", "--out", self.dir/"c")[0], 0)
    self.assertIsNotNone(json.loads((self.dir/"c/l1_matmul_64x64.tinygrad.coexist.1c.json").read_text())["runtime"])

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
    self.assertEqual([k["ops"] for k in kernels], [k["ops"] for k in plain[2]["kernels"]])
    self.assertTrue(any(k["interleaved"] and k["calls"] == 12 for k in kernels), kernels)
    self.assertEqual(sig[-1][0::3], ("kernel_cycles", (len(kernels),)))
    # the time of all rows
    self.assertEqual(sorted(map(int, re.findall(r"kernel_cycles\[(\d+)\] \+=", timed[1]))), list(range(len(kernels))))
    # the board gets the array as one output more
    iface = MOCKIface(None, 0)
    self.addCleanup(iface.device_fini)
    prg = ESP32S3Device("ESP32S3", iface).runtime(esp32s3_program(timed[0], qemu_code(timed[1]), sig))
    x_buf, out, cycles = iface.alloc(x.nbytes), iface.alloc(ref.nbytes), iface.alloc(4*len(kernels))
    iface.write(x_buf, x.tobytes())
    prg(x_buf, out, cycles, wait=True)
    np.testing.assert_array_equal(np.frombuffer(iface.read(out, ref.nbytes), np.int8).reshape(ref.shape), ref)
    self.assertGreater(np.frombuffer(iface.read(cycles, 4*len(kernels)), np.uint32).min(), 0)

if __name__ == "__main__": unittest.main()

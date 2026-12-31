import ast, pathlib, subprocess, unittest
from extra.esp32s3.special_cases import KNOWN_HOOKS, assembly, compare, oversized, private_hooks

ROOT = pathlib.Path(__file__).resolve().parents[3]
RENDERER, MODEL, RUNTIME, COMPILER = (
  "tinygrad/renderer/esp32s3.py", "tinygrad/runtime/support/esp32s3.py", "tinygrad/runtime/ops_esp32s3.py",
  "tinygrad/runtime/support/compiler_esp32s3.py")
# everything outside of our own directories that may know about this backend
SHARED = {".github/workflows/test.yml", ".github/workflows/esp32s3.yml", ".github/workflows/esp32s3-hw.yml",
          ".github/actions/setup-esp32s3/action.yml", ".pre-commit-config.yaml", "test/README", "extra/hcq/hcq_smi.py",
          "tinygrad/runtime/ops_null.py", "tinygrad/uop/ops.py", "tinygrad/codegen/late/coalesce.py",
          "test/testextra/test_export_esp32s3.py", "test/testextra/test_esp32s3_bench.py"}

def tree(path:str, root:pathlib.Path=ROOT) -> ast.Module: return ast.parse((root / path).read_text())
def git(*args:str) -> list[str]: return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
def names(path:str) -> set[str]: return {n.name for n in tree(path).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
def imports(path:str) -> set[str]:
  out = set[str]()
  for n in ast.walk(tree(path)):
    if isinstance(n, ast.Import): out |= {a.name for a in n.names}
    elif isinstance(n, ast.ImportFrom) and n.module: out |= {n.module, *(f"{n.module}.{a.name}" for a in n.names)}
  return out

class TestBoundary(unittest.TestCase):
  """What the backend consists of. If this fails: see how the official backends do it (ops_dsp.py, x86.py) and do it like them.
  The lists only get shorter, the user decides about anything new"""
  def test_files(self):
    ours = ("extra/esp32s3/", "test/device/esp32s3/", "test/mockgpu/esp32s3/")
    found = {f for f in git("grep", "-il", "esp32") if not f.startswith(ours)}
    self.assertLessEqual(found, SHARED | {RENDERER, MODEL, RUNTIME, COMPILER})
    self.assertLessEqual({f.removeprefix("extra/esp32s3/") for f in git("ls-files", "extra/esp32s3/*.md")},
                         {"README.md", "espdl_bench/README.md", "espdl_bench/results.md"},
                         "no development logs in the repo")

  def test_concepts(self):
    """of the runtime. How the renderer is built is free, special_cases.py says what it may not do"""
    self.assertLessEqual(names(RUNTIME) | names(COMPILER),
                         {"ESP32S3Compiler", "ESP32S3Allocator", "ESP32S3Program", "ESP32S3Device", "RPCIface", "SERIALIface", "TCPIface",
                          "rpc_pack", "rpc_read", "lock_name", "_open_serial", "_open_tcp", "_xtensa_gcc", "xtensa_relocate"})

  def test_imports(self):
    for path in (RENDERER, MODEL):
      self.assertFalse({m for m in imports(path) if m.split(".")[0] in {"test", "extra", "numpy", "subprocess", "os"}}, path)
    self.assertFalse({m for m in imports("tinygrad/renderer/__init__.py")
                      if m.startswith(("tinygrad.codegen", "tinygrad.device", "tinygrad.engine", "tinygrad.runtime"))})
    self.assertFalse({m for m in imports(RENDERER) if m.startswith((
      "tinygrad.codegen", "tinygrad.device", "tinygrad.engine", "tinygrad.runtime.ops_", "tinygrad.runtime.support.esp32s3"))}, RENDERER)
    self.assertFalse({m for m in imports(COMPILER) if m.startswith((
      "tinygrad.codegen", "tinygrad.device", "tinygrad.engine", "tinygrad.runtime.ops_", "tinygrad.renderer.esp32s3",
      "tinygrad.runtime.support.esp32s3"))}, COMPILER)

  def test_settings(self):
    for path in (RENDERER, MODEL, RUNTIME, COMPILER):
      used = {ast.unparse(n) for n in ast.walk(tree(path)) if isinstance(n, (ast.Name, ast.Attribute))}
      self.assertFalse(used & {"getenv", "ContextVar", "os.getenv", "os.environ"}, f"{path}: settings are options in DEV")

  def test_rewrites_have_names(self):
    unnamed = [n for p in (RENDERER, MODEL, RUNTIME) for n in ast.walk(tree(p)) if isinstance(n, ast.Call)
               and ast.unparse(n.func) == "graph_rewrite" and not any(k.arg == "name" for k in n.keywords)]
    self.assertLessEqual(len(unnamed), 8, "graph_rewrite needs name=, for VIZ")

class TestSpecialCases(unittest.TestCase):
  """What extra/esp32s3/special_cases.py takes for a special case, the gate asks it about the whole backend"""
  def changed(self, renderer="", base="", **more:str) -> set[str]:
    r, b = (ROOT / RENDERER).read_text(), (ROOT / (path:="tinygrad/renderer/__init__.py")).read_text()
    ours, all_of_them = "class ESP32S3Renderer(ClangRenderer, ISARenderer):\n", "  has_local: bool = True\n"
    self.assertEqual([r.count(ours), b.count(all_of_them)], [1, 1])
    files = {RENDERER: r.replace(ours, ours + renderer), path: b.replace(all_of_them, all_of_them + base)}
    files |= {f"tinygrad/{k}.py": (ROOT / f"tinygrad/{k}.py").read_text() + v for k,v in more.items()}
    return private_hooks(files) - KNOWN_HOOKS

  def test_private_hooks(self):
    self.assertEqual(self.changed("  my_pass = 1\n", "  my_pass: object = None\n"), {"Renderer.my_pass"})
    self.assertEqual(self.changed("  def fix(self, x): return x\n", "  def fix(self, x): return None\n"), {"Renderer.fix"})
    self.assertEqual(self.changed("  secret = 1\n", device="\ndef f(ren): return getattr(ren, 'secret', None)\n"), {"ESP32S3Renderer.secret"})
    for test in ("d == 'ESP32S3'", "d.startswith(('ESP32S3',))", "'ESP32S3' in d", "isinstance(d, ESP32S3Renderer)", "isinstance(d, esp32s3.PIEOps)"):
      self.assertEqual(self.changed(device=f"\ndef f(d): return {test}\n"), {"tinygrad/device.py has a branch for esp32s3"})

  def test_general_hooks(self):
    self.assertEqual(self.changed(), set())
    self.assertEqual(self.changed("  lanes = 16\n", "  lanes: int = 0\n", device="\nclass Other(Renderer):\n  lanes = 4\n"), set())
    # the matchers of the official ISARenderer are for whoever has instructions to select
    self.assertEqual(self.changed("  isel_matcher = pm_pre_isel\n"), set())
    for others in ("('WEBGPU', 'ESP32S3')", "[X86Renderer, ESP32S3Renderer]"):
      self.assertEqual(self.changed(device=f"\ndef f(d): return d in {others}\n"), set())

  def test_only_a_few_are_fast(self):
    cost = {"3x3": 1.0, "3x4": 1.2, "2x3": 1.4, "without conv2d": 30.0}
    self.assertIsNone(compare(cost, {"without conv2d"})[0])
    self.assertIn("without conv2d", compare(cost)[0] or "")
    self.assertIn("3x3", compare({"3x3": 0.3, "3x4": 1.2, "2x3": 1.4, "dilated": 1.1})[0] or "")

  def test_oversized(self):
    def wrong(*lines:str, front:str="") -> int: return len(oversized(list(lines), front + "\n".join(lines)))
    one, five = r'__asm__ volatile("ee.zero.q q0" :  : );', r'__asm__ volatile("ee.a\nee.b\nee.c\nee.d\nee.e" :  : );'
    self.assertEqual(wrong(one, five), 0)
    self.assertEqual(wrong(five + one), 1)
    self.assertEqual([wrong(f"if (a) {{ {x} }} else {{ {one} }}") for x in (five, five + one)], [0, 1])
    copy = "for (int i = 0; i < 9; i++) t[i] = x[i];"
    self.assertEqual(wrong(f"if (a) {{ {one} }} else {{ {copy} {one} }}", f"{{ {one} {copy} }}"), 0)
    self.assertEqual(wrong(f"for (int i = 0; i < 9; i++) {{ t[i] = x[i]; }} {one}"), 0)
    self.assertEqual([wrong(f"for (int i = 0; i < 9; i++) {x}") for x in (one, f"{{ {one} }}", f"{{ if (i) {{ a(); }} {one} }}")], [1, 1, 1])
    self.assertEqual(wrong(r'__asm__ volatile("loopnez %0, 1f\nee.zero.q q0\n1:" :  : );'), 1)
    # what was merged counts for each UOp in it
    def merged(x:str, parts:list[str], loop:bool=False) -> int: return len(oversized([x], x, {assembly(x): (parts, loop)}))
    many, (a, b) = r'__asm__ volatile("ee.a\nee.b\nee.c\nee.d\nee.e\nee.f" : "=r"(x) : );', ("ee.a\nee.b\nee.c", "ee.d\nee.e\nee.f")
    self.assertEqual([wrong(many), merged(many, [a, b]), merged(many, [f"{a}\n{b}"]), merged(many, ["ee.a"])], [1, 0, 1, 1])
    loop = r'__asm__ volatile("loopgtz %[n], 1f\nee.a\n1:" :  : [n]"r"(9));'
    self.assertEqual([merged(loop, ["ee.a"], True), merged(loop, ["ee.a"]), merged(loop, ["loopgtz %[n], 1f\nee.a\n1:"], True)], [0, 1, 1])
    self.assertEqual(wrong(one, front=f"static void f(void) {{\n{five}\n}}\n"), 0)
    self.assertEqual(wrong(one, front=f"static void f(void) {{\n{five}\n{one}\n}}\n"), 1)

if __name__ == "__main__": unittest.main()

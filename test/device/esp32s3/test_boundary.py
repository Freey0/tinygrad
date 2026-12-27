import ast, pathlib, re, subprocess, unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
RENDERER, MODEL, RUNTIME, COMPILER = (
  "tinygrad/renderer/esp32s3.py", "tinygrad/runtime/support/esp32s3.py", "tinygrad/runtime/ops_esp32s3.py",
  "tinygrad/runtime/support/compiler_esp32s3.py")
# everything outside of our own directories that may know about this backend
SHARED = {".github/workflows/test.yml", ".pre-commit-config.yaml", "test/README", "extra/hcq/hcq_smi.py", "tinygrad/runtime/ops_null.py",
          "tinygrad/uop/ops.py", "tinygrad/codegen/late/coalesce.py", "test/testextra/test_export_esp32s3.py", "test/testextra/test_esp32s3_bench.py"}

# Anti-op-library architectural invariants (shared by TestBoundary and test_compiler_gate.py Layer 2a)
LEGACY_FORBIDDEN_TOKENS = ("_vsmulas", "_qtap", "_amac_row", "prepare_model", "fits_lanes", "_lower_sink")
OP_LIB_FUNC_SUBSTRS = ("conv2d", "dwconv", "depthwise", "matmul", "gemm", "maxpool", "avgpool", "prelu")
MAX_PIE_OPS = 40
MAX_ASM_INSNS_PER_PIE_OP = 4

def tree(path:str, root:pathlib.Path=ROOT) -> ast.Module: return ast.parse((root / path).read_text())
def git(*args:str) -> list[str]: return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
def names(path:str) -> set[str]: return {n.name for n in tree(path).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
def classes(path:str) -> set[str]: return {n.name for n in tree(path).body if isinstance(n, ast.ClassDef)}
def imports(path:str) -> set[str]:
  out = set[str]()
  for n in ast.walk(tree(path)):
    if isinstance(n, ast.Import): out |= {a.name for a in n.names}
    elif isinstance(n, ast.ImportFrom) and n.module: out |= {n.module, *(f"{n.module}.{a.name}" for a in n.names)}
  return out

def check_no_op_library_invariants(root:pathlib.Path=ROOT, renderer_src:str|None=None, support_src:str|None=None) -> list[str]:
  """Verify structural compiler invariants that prevent regression into a hand-written op library."""
  violations: list[str] = []
  r_src = (root / RENDERER).read_text() if renderer_src is None else renderer_src
  s_src = (root / MODEL).read_text() if support_src is None else support_src

  # 1. No legacy macro / weight-peeking tokens
  for rel, src in ((RENDERER, r_src), (MODEL, s_src)):
    for tok in LEGACY_FORBIDDEN_TOKENS:
      if tok in src:
        violations.append(f"forbidden legacy token '{tok}' in {rel}")

  # 2. Runtime check: no graph-external weight-peeking / model_preparer backdoor
  from tinygrad.renderer.esp32s3 import ESP32S3Renderer, PIEOps
  if getattr(ESP32S3Renderer, "model_preparer", None) is not None:
    violations.append(f"ESP32S3Renderer.model_preparer must be None, got {ESP32S3Renderer.model_preparer!r}")

  # 3. ISA primitive budget: PIEOps must remain a compact hardware primitive set, not per-op macros
  pie_op_count = len(list(PIEOps))
  if pie_op_count > MAX_PIE_OPS:
    violations.append(f"PIEOps count={pie_op_count} exceeds budget {MAX_PIE_OPS}")

  # 4. AST check on renderer & support: no op-named special-case functions
  for rel, src in ((RENDERER, r_src), (MODEL, s_src)):
    mod = ast.parse(src)
    for node in ast.walk(mod):
      if isinstance(node, ast.FunctionDef):
        low = node.name.lower()
        for sub in OP_LIB_FUNC_SUBSTRS:
          if sub in low:
            violations.append(f"op-specific function '{node.name}' (matches '{sub}') in {rel}:{node.lineno}")

  # 5. AST check on _render_pie: each PIEOp emits a small fixed asm sequence, never an op-level loop/macro blob
  r_mod = ast.parse(r_src)
  render_pie_fn = next((n for n in r_mod.body if isinstance(n, ast.FunctionDef) and n.name == "_render_pie"), None)
  if render_pie_fn is None:
    violations.append(f"missing _render_pie in {RENDERER}")
  else:
    for node in ast.walk(render_pie_fn):
      if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_asm":
        if node.args and isinstance(node.args[0], ast.List):
          if len(node.args[0].elts) > MAX_ASM_INSNS_PER_PIE_OP:
            violations.append(f"_render_pie _asm() emits {len(node.args[0].elts)} insns > max {MAX_ASM_INSNS_PER_PIE_OP} at line {node.lineno}")
      if isinstance(node, ast.Constant) and isinstance(node.value, str):
        val = node.value
        if "while (" in val or "while(" in val:
          violations.append(f"_render_pie emits while-loop template at line {node.lineno}")
        if re.search(r"\b(loop|loopnez|loopgtz)\b", val):
          violations.append(f"_render_pie emits Xtensa hardware loop asm at line {node.lineno}")
        if ("for (" in val or "for(" in val) and ("ee." in val or "__asm__" in val):
          violations.append(f"_render_pie emits vector asm inside C for-loop at line {node.lineno}")
  return violations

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
    self.assertLessEqual(classes(RENDERER) | classes(MODEL),
                         {"ESP32S3Renderer", "PIEOps", "VecContext", "VectorLinearContext", "Factor"})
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

  def test_no_op_library_architecture(self):
    violations = check_no_op_library_invariants()
    self.assertEqual(violations, [], "Anti-op-library architectural invariant violated:\n" + "\n".join(violations))

if __name__ == "__main__": unittest.main()

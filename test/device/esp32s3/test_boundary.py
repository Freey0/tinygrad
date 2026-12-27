import ast, pathlib, subprocess, unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
RENDERER, MODEL, RUNTIME = "tinygrad/renderer/esp32s3.py", "tinygrad/renderer/esp32s3_model.py", "tinygrad/runtime/ops_esp32s3.py"
# everything outside of our own directories that may know about this backend
SHARED = {".github/workflows/test.yml", ".pre-commit-config.yaml", "test/README", "extra/hcq/hcq_smi.py", "tinygrad/runtime/ops_null.py",
          "tinygrad/uop/ops.py", "test/testextra/test_export_esp32s3.py", "test/testextra/test_esp32s3_bench.py"}
# official files that we changed
OFFICIAL = {
  ".github/workflows/test.yml", ".pre-commit-config.yaml", "extra/export_model.py", "extra/hcq/hcq_smi.py", "test/README",
  "test/null/test_helpers.py", "test/null/test_postrange.py", "test/null/test_schedule.py", "test/runtime/test_jit.py",
  "test/runtime/test_rangeify.py", "test/runtime/test_search.py", "tinygrad/codegen/__init__.py", "tinygrad/codegen/opt/postrange.py",
  "tinygrad/codegen/opt/search.py", "tinygrad/codegen/rangeify.py", "tinygrad/engine/jit.py", "tinygrad/helpers.py", "tinygrad/renderer/__init__.py",
 "tinygrad/runtime/ops_null.py", "tinygrad/runtime/support/system.py", "tinygrad/uop/ops.py"}

def tree(path:str) -> ast.Module: return ast.parse((ROOT / path).read_text())
def git(*args:str) -> list[str]: return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
def names(path:str) -> set[str]: return {n.name for n in tree(path).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
def classes(path:str) -> set[str]: return {n.name for n in tree(path).body if isinstance(n, ast.ClassDef)}

class TestBoundary(unittest.TestCase):
  """What the backend consists of. If this fails: see how the official backends do it (ops_dsp.py, x86.py) and do it like them.
  The lists only get shorter, the user decides about anything new"""
  def test_files(self):
    ours = ("extra/esp32s3/", "test/device/esp32s3/", "test/mockgpu/esp32s3/")
    found = {f for f in git("grep", "-il", "esp32") if not f.startswith(ours)}
    self.assertLessEqual(found, SHARED | {RENDERER, MODEL, RUNTIME})
    self.assertLessEqual({f.removeprefix("extra/esp32s3/") for f in git("ls-files", "extra/esp32s3/*.md")},
                         {"README.md", "espdl_bench/README.md", "espdl_bench/results.md"},
                         "no development logs in the repo")

  def test_official_files(self):
    merging = ["MERGE_HEAD"] if (ROOT / git("rev-parse", "--git-path", "MERGE_HEAD")[0]).exists() else []
    try: base = git("merge-base", "master", "HEAD", *merging)
    except subprocess.CalledProcessError: self.skipTest("no master here")
    self.assertLessEqual(set(git("diff", "--name-only", "--no-renames", "--diff-filter=MD", *base)), OFFICIAL)

  def test_concepts(self):
    self.assertLessEqual(classes(RENDERER) | classes(MODEL),
                         {"ESP32S3Renderer", "PIEOps", "VectorContext", "QAccSpec", "VectorLinearContext", "Factor"})
    self.assertLessEqual(names(RUNTIME),
                         {"ESP32S3Compiler", "ESP32S3Allocator", "ESP32S3Program", "ESP32S3Device", "RPCIface", "SERIALIface", "TCPIface",
                          "rpc_pack", "rpc_read", "lock_name", "_open_serial", "_open_tcp", "_xtensa_gcc", "xtensa_relocate"})

  def test_imports(self):
    for path in (RENDERER, MODEL):
      mods = {m for n in ast.walk(tree(path)) for m in ([a.name for a in n.names] if isinstance(n, ast.Import) else
                                                        [n.module or ""] if isinstance(n, ast.ImportFrom) else [])}
      self.assertFalse({m for m in mods if m.split(".")[0] in {"test", "extra", "numpy", "subprocess", "os"}}, path)

  def test_settings(self):
    for path in (RENDERER, MODEL, RUNTIME):
      used = {ast.unparse(n) for n in ast.walk(tree(path)) if isinstance(n, (ast.Name, ast.Attribute))}
      self.assertFalse(used & {"getenv", "ContextVar", "os.getenv", "os.environ"}, f"{path}: settings are options in DEV")

  def test_rewrites_have_names(self):
    unnamed = [n for p in (RENDERER, MODEL, RUNTIME) for n in ast.walk(tree(p)) if isinstance(n, ast.Call)
               and ast.unparse(n.func) == "graph_rewrite" and not any(k.arg == "name" for k in n.keywords)]
    self.assertLessEqual(len(unnamed), 8, "graph_rewrite needs name=, for VIZ")

if __name__ == "__main__": unittest.main()

"""
Is something in the backend written by hand for one operation? Nothing here looks at names, and how the compiler is built is free.

- neighbours: the same work with another window, batch or formula has to cost about the same. If only a few are fast, somebody wrote those by hand
- oversized: one UOp is a few machine instructions, not a loop or a whole kernel in assembly
- private_hooks: the shared code has no attribute and no branch that only this backend uses, a hook is for all of them
- architecture: numbers that only say how far this is from the official backends. They are printed, nothing fails because of them
"""
import ast, collections, contextlib, functools, pathlib, re
from enum import Enum
from typing import Any, Callable, Collection, Iterator, NamedTuple
import numpy as np
from tinygrad import Context, Tensor, dtypes
from tinygrad.uop.ops import Ops, PatternMatcher, UOp

ROOT = pathlib.Path(__file__).resolve().parents[2]
MOST_INSTRUCTIONS = 5   # of the vector unit in one UOp, half a vector that is not aligned needs that many: 3 to load it, 2 to set the rest to 0
# there when this check was written, they have to go: made general or replaced by what the other backends use. Nothing is added here without the user
KNOWN_HOOKS = {"Renderer.opt_heuristic", "Renderer.vector_bytes", "tinygrad/codegen/late/coalesce.py has a branch for esp32s3"}
SLOWER_THAN_USUAL = 4.0
# sums that are written out, and those that need the outputs side by side in a vector, are scalar. These gaps have to go too
KNOWN_SLOW = {"sums over a window": {"4 groups"}, "sums of a channel": {"without conv2d"}}
FASTER_THAN_USUAL = 2.0  # the fastest of a group against its median, 1.0 to 1.4 when this was written (2026-12-27)

# ***** the same work, written or shaped in another way *****

class Case(NamedTuple):
  name: str
  inputs: list[np.ndarray]
  f: Callable
  ref: Callable
  ops: int  # multiply-adds, or values that are compared

def _requantize(y:Tensor) -> Tensor: return ((y+64) >> 7).clip(-128, 127).cast(dtypes.int8).contiguous()
def _requantized(y:np.ndarray) -> np.ndarray: return np.clip((y+64) >> 7, -128, 127).astype(np.int8)
def _shifts(kh:int, kw:int) -> list[tuple[int, int]]: return [(a, b) for a in range(kh) for b in range(kw)]
def _add(xs:list[Tensor]) -> Tensor: return sum(xs[1:], xs[0])

def _windows(x:np.ndarray, kh:int, kw:int, d:int=1) -> np.ndarray:
  """batch, y, x, height and width of the window, channel"""
  view = np.lib.stride_tricks.sliding_window_view(x, ((kh-1)*d+1, (kw-1)*d+1), axis=(1, 2))[..., ::d, ::d]
  return np.moveaxis(view, 3, 5).astype(np.int64)

def groups() -> dict[str, list[Case]]:
  rng = np.random.default_rng(11)
  def i8(*shape:int) -> np.ndarray: return rng.integers(-64, 64, shape, dtype=np.int8)

  def window_sum(name:str, kh:int, kw:int, batch:int=1, d:int=1, form:str="conv", n:int=10, c:int=16, ci:int=16,
                 g:int=1) -> Case:
    def f(x:Tensor, w:Tensor) -> Tensor:
      if form == "conv": return _requantize(x.permute(0, 3, 1, 2).int().conv2d(w.int(), dilation=d, groups=g).permute(0, 2, 3, 1))
      parts = [(x[:, a:a+n-kh+1, b:b+n-kw+1].unsqueeze(3).int(), w[:, :, a, b].reshape(1, 1, 1, c, ci).int()) for a,b in _shifts(kh, kw)]
      return _requantize(_add([(p*q).sum(-1) for p,q in parts]))
    def ref(x:np.ndarray, w:np.ndarray) -> np.ndarray:
      win = _windows(x, kh, kw, d)
      parts = zip(np.split(win, g, -1), np.split(w.astype(np.int64), g))
      return _requantized(np.concatenate([np.einsum("byxhwc,ochw->byxo", p, q) for p,q in parts], -1))
    out = batch * (n-(kh-1)*d) * (n-(kw-1)*d) * c
    return Case(name, [i8(batch, n, n, ci), i8(c, ci//g, kh, kw)], f, ref, out*(ci//g)*kh*kw)

  def matmul(name:str, f:Callable, n:int=48, k:int=32, m:int=32) -> Case:
    return Case(name, [i8(n, k), i8(m, k)], lambda a,b: _requantize(f(a.int(), b.int())),
                lambda a,b: _requantized(a.astype(np.int64) @ b.T.astype(np.int64)), n*k*m)

  def channel_sum(name:str, kh:int, kw:int, form:str="conv", n:int=10, c:int=32) -> Case:
    def f(x:Tensor, w:Tensor) -> Tensor:
      if form == "conv": return _requantize(x.permute(0, 3, 1, 2).int().conv2d(w.unsqueeze(1).int(), groups=c).permute(0, 2, 3, 1))
      return _requantize(_add([x[:, a:a+n-kh+1, b:b+n-kw+1].int() * w[:, a, b].reshape(1, 1, 1, c).int() for a,b in _shifts(kh, kw)]))
    return Case(name, [i8(1, n, n, c), i8(c, kh, kw)], f,
                lambda x,w: _requantized(np.einsum("byxhwc,chw->byxc", _windows(x, kh, kw), w.astype(np.int64))), (n-kh+1)*(n-kw+1)*c*kh*kw)

  def window_max(name:str, kh:int, kw:int, form:str="pool", n:int=10, c:int=32) -> Case:
    def f(x:Tensor) -> Tensor:
      if form == "pool":
        assert isinstance(y:=x.permute(0, 3, 1, 2).max_pool2d((kh, kw), stride=1), Tensor)
        return y.permute(0, 2, 3, 1).contiguous()
      parts = [x[:, a:a+n-kh+1, b:b+n-kw+1] for a,b in _shifts(kh, kw)]
      ret = parts[0]
      for p in parts[1:]: ret = ret.maximum(p)
      return ret.contiguous()
    return Case(name, [i8(1, n, n, c)], f, lambda x: _windows(x, kh, kw).max((3, 4)).astype(np.int8), (n-kh+1)*(n-kw+1)*c*kh*kw)

  return {
    "sums over a window": [
      window_sum("3x3", 3, 3), window_sum("3x4", 3, 4), window_sum("4x3", 4, 3), window_sum("2x3", 2, 3), window_sum("two images", 3, 3, batch=2),
      window_sum("dilated", 3, 3, d=2), window_sum("without conv2d", 3, 3, form="shifts", n=6), window_sum("3 channels in", 3, 3, ci=3, n=6),
      window_sum("4 groups", 3, 3, g=4, n=6)],
    "matmuls": [matmul("matmul", lambda a,b: a @ b.T), matmul("sum of products", lambda a,b: (a.unsqueeze(1)*b.unsqueeze(0)).sum(-1)),
                matmul("factors swapped", lambda a,b: (b.unsqueeze(0)*a.unsqueeze(1)).sum(-1)), matmul("transposed", lambda a,b: (b @ a.T).T),
                matmul("1x1 conv", lambda a,b: a.T.reshape(1, 32, 48, 1).conv2d(b.reshape(32, 32, 1, 1)).reshape(32, 48).T)],
    "sums of a channel": [channel_sum("3x3", 3, 3), channel_sum("3x4", 3, 4), channel_sum("2x3", 2, 3), channel_sum("5x3", 5, 3),
                          channel_sum("without conv2d", 3, 3, form="shifts", n=6)],
    "maxima of a window": [window_max("3x3", 3, 3), window_max("3x2", 3, 2), window_max("2x3", 2, 3), window_max("4x3", 4, 3),
                           window_max("without max_pool2d", 3, 3, form="shifts")],
  }

def compare(cost:dict[str, float], known_slow:Collection[str]=()) -> tuple[str|None, str]:
  """a group: what is wrong with it, and what it costs. Either a few shapes are fast because of code for them, or all but some formulas"""
  usual, (fastest, least) = float(np.median(list(cost.values()))), min(cost.items(), key=lambda x: x[1])
  slow = {n: f"{n} {c/usual:.0f}x" for n,c in cost.items() if c > usual*SLOWER_THAN_USUAL}
  text = f"{least:.2f} to {max(cost.values()):.2f} instructions for one step, usually {usual:.2f}" + (f". Slow: {', '.join(slow.values())}" if slow else "")
  if usual > least*FASTER_THAN_USUAL:
    return f"only {[n for n,c in cost.items() if c*FASTER_THAN_USUAL < usual]} fast, {fastest} is {usual/least:.1f}x faster than the usual one", text
  if new:=[x for n,x in slow.items() if n not in known_slow]: return f"the same work, but slower than the usual one: {', '.join(new)}", text
  return None, text

# ***** what one UOp becomes *****

def _vector_instructions(code:str) -> int: return len(re.findall(r"\bee\.", code.replace("\\n", "\n")))  # \\n separates them in one __asm__

def _statement(code:str) -> str:
  depth = 0
  for i,c in enumerate(code):
    depth += {"(": 1, "{": 1, ")": -1, "}": -1}.get(c, 0)
    if depth == 0 and c in ";}": return code[:i]
  return code

def _vector_loop(code:str) -> bool:
  """a loop around vector instructions, in C or in assembly. A loop that copies the bytes of a part of a vector is none"""
  if any(_vector_instructions(_statement(code[m.start():])) for m in re.finditer(r"\b(for|while) ?\(", code)): return True
  assembly = "\n".join(re.findall(r'"([^"]*)"', code)).replace("\\n", "\n")
  return _vector_instructions(assembly) > 0 and re.search(r"^\s*(loop\w*|j|b[a-z]+)\s", assembly, re.M) is not None

def assembly(code:str) -> str:
  """what a statement tells the assembler, without its operands"""
  return "".join(re.findall(r'"([^"]*)"', code[:code.find('" :')+1]))

def oversized(lines:list[str], src:str, merged:dict[str, tuple[list[str], bool]]|None=None) -> list[str]:
  """lines: the C of a kernel, one entry for each UOp. src: all of it, with the functions in front.
  merged: the instructions of some UOps in a row are one statement. For its assembly those of each UOp, and if they are all that is in a loop"""
  ret = []
  for x in lines:
    if (found:=(merged or {}).get(assembly(x))) is not None:
      # to move a value to another register, or to set a vector to 0 that is loaded under a condition, are instructions too
      if (n:=_vector_instructions(x)) > (most:=sum(_vector_instructions(p) + 2 for p in found[0])):
        ret.append(f"{len(found[0])} UOps are {n} vector instructions, more than {most}: {x.strip()[:90]}")
      if (loops:=len(re.findall(r"\bloop\w*", assembly(x)))) > found[1]: ret.append(f"{loops} loops for {int(found[1])}: {x.strip()[:90]}")
      ret += oversized(parts:=[f'"{p}"' for p in found[0]], "\n".join(parts))
      continue
    # of the two sides of a condition only one is used
    if (n:=max(_vector_instructions(way) for way in x.split(" else "))) > MOST_INSTRUCTIONS:
      ret.append(f"one UOp is {n} vector instructions, more than {MOST_INSTRUCTIONS}: {x.strip()[:90]}")
    if _vector_loop(x): ret.append(f"one UOp is a loop: {x.strip()[:90]}")
  helpers = re.split(r"\n}", src[:src.rindex("\n".join(lines))])
  return ret + [f"a C function in front of the kernel has {n} vector instructions, more than {MOST_INSTRUCTIONS}"
                for x in helpers if (n:=_vector_instructions(x)) > MOST_INSTRUCTIONS]

# ***** hooks of the shared code *****

BACKEND = "esp32s3"

class _Class(NamedTuple):
  path: str
  bases: tuple[str, ...]
  attrs: dict[str, ast.AST]  # and what they are

def _classes(path:str, tree:ast.Module) -> Iterator[tuple[str, _Class]]:
  for c in ast.walk(tree):
    if not isinstance(c, ast.ClassDef): continue
    attrs: dict[str, ast.AST] = {n.attr: n for n in ast.walk(c)
                                 if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and ast.unparse(n.value) == "self"}
    for n in c.body:
      if isinstance(n, ast.FunctionDef): attrs[n.name] = n
      elif isinstance(n, (ast.Assign, ast.AnnAssign)):
        for t in n.targets if isinstance(n, ast.Assign) else [n.target]: attrs |= {x.id: n.value or n for x in ast.walk(t) if isinstance(x, ast.Name)}
    yield c.name, _Class(path, tuple(ast.unparse(b).split(".")[-1] for b in c.bases), attrs)

def _does_nothing(x:ast.AST) -> bool:
  """what a hook is for those who do not use it: None, 0, nothing in it, or a function that only returns that"""
  if isinstance(x, ast.FunctionDef):
    body = [n for n in x.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    return all(isinstance(n, (ast.Pass, ast.Raise)) or isinstance(n, ast.Return) and (n.value is None or _does_nothing(n.value)) for n in body)
  if isinstance(x, ast.Constant): return not x.value
  if isinstance(x, (ast.Tuple, ast.List, ast.Set)): return not x.elts
  if isinstance(x, ast.Dict): return not x.keys
  return isinstance(x, ast.Call) and all(_does_nothing(a) for a in x.args)

def _name(n:ast.AST) -> str:
  if isinstance(n, ast.Constant): return n.value.lower() if isinstance(n.value, str) else ""
  return (n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute) else "").lower()

def _names_only_us(tree:ast.Module) -> bool:
  """a string or a class with the name of the backend, alone or not in a list with those of others"""
  docs = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
  lists = [[x for x in n.elts if _name(x)] for n in ast.walk(tree) if isinstance(n, (ast.Tuple, ast.List, ast.Set))]
  shared = {id(x) for xs in lists if any(BACKEND not in _name(x) for x in xs) for x in xs}
  return any(BACKEND in _name(n) and id(n) not in shared | docs for n in ast.walk(tree))

def _asks_for(tree:ast.Module) -> set[Any]:
  return {n.args[1].value for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and
          n.func.id in {"getattr", "hasattr"} and len(n.args) > 1 and isinstance(n.args[1], ast.Constant)}

@functools.cache
def _read(path:str, src:str) -> tuple[list[tuple[str, _Class]], bool, set[Any]]:
  tree = ast.parse(src)
  return list(_classes(path, tree)), _names_only_us(tree), _asks_for(tree)

def private_hooks(changed:dict[str, str]|None=None) -> set[str]:
  """changed: other sources for some files, for the tests of this"""
  sources = {str(f.relative_to(ROOT)): f.read_text() for f in (ROOT / "tinygrad").rglob("*.py") if "autogen" not in f.parts} | (changed or {})
  files = {p: _read(p, src) for p,src in sources.items()}
  every = [x for cs,_,_ in files.values() for x in cs]  # two files can have a class of the same name
  classes = dict(every)
  @functools.cache
  def above(name:str) -> frozenset[str]: return frozenset({name}).union(*[above(b) for b in classes[name].bases if b in classes and b != name])
  shared = {p: f for p,f in files.items() if BACKEND not in p}
  asked = {x for _,_,xs in shared.values() for x in xs}
  ret = {f"{p} has a branch for {BACKEND}" for p,(_,branch,_) in shared.items() if branch}
  for name,c in classes.items():
    if BACKEND not in c.path: continue
    for a in c.attrs:
      owner = next((b for b in above(name) if classes[b].path in shared and a in classes[b].attrs), None)
      others = [o for n,o in every if o.path in shared and n != owner and (owner is None or owner in above(n)) and a in o.attrs]
      if not others and (a in asked if owner is None else _does_nothing(classes[owner].attrs[a])): ret.add(f"{owner or name}.{a}")
  return ret

# ***** how the compiler is built *****

def _is_instruction(u:UOp) -> bool:
  return u.op is Ops.CALL and u.body.op is Ops.NATIVE and (
    isinstance(c:=u.body.arg.code, Enum) or (isinstance(c, tuple) and bool(c) and c[0] in {"sum", "vst", "gather"}))

@contextlib.contextmanager
def _made_by() -> Iterator[dict[tuple[Ops, tuple], list[int]]]:
  """every rule that makes instructions: how many, each time it was applied"""
  made, depth, orig = collections.defaultdict[tuple[Ops, tuple], list[int]](list), 0, PatternMatcher.rewrite
  def rewrite(self, uop:UOp, ctx:Any=None):
    nonlocal depth
    for p,match,early_reject in self.pdict.get(uop.op, []):
      if not early_reject.issubset({u.op for u in uop.src}): continue
      depth += 1
      try: ret = match(uop, ctx)
      finally: depth -= 1
      if ret is None or ret is uop: continue
      # the rewrites inside of a rule are its own work. The one of the program puts the instructions in a list
      if depth == 0 and isinstance(ret, UOp) and uop.op is not Ops.PROGRAM:
        if n:=sum(_is_instruction(u) for u in ret.toposort().keys() - uop.toposort().keys()): made[(uop.op, p.location)].append(n)
      return ret
    return None
  PatternMatcher.rewrite = rewrite  # type: ignore[method-assign]
  try: yield made
  finally: PatternMatcher.rewrite = orig  # type: ignore[method-assign]

def _walkers(path:str) -> list[str]:
  """functions that go through whole graphs, or replace things in them, without a rule"""
  def walks(f:ast.AST) -> bool:
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in {"toposort", "substitute"} for n in ast.walk(f))
  return [f.name for f in ast.parse((ROOT / path).read_text()).body if isinstance(f, (ast.FunctionDef, ast.ClassDef)) and walks(f)]

def architecture() -> dict[str, str]:
  """numbers of the official x86 backend from the same programs, 2026-12-27"""
  from tinygrad.codegen import to_program
  from tinygrad.renderer.esp32s3 import ESP32S3Renderer
  with _made_by() as made, Context(DEV="NULL:ESP32S3:xtensa-lx7-pie,1c", SCACHE=0, CCACHE=0, PARALLEL=0):
    for case in (g[0] for g in groups().values()):
      for call in case.f(*[Tensor(x).realize() for x in case.inputs]).schedule_linear().src:
        if call.body.op is Ops.SINK: to_program(call.body, ESP32S3Renderer())
  walkers = [w for p in ("tinygrad/renderer/esp32s3.py", "tinygrad/runtime/support/esp32s3.py") for w in _walkers(p)]
  return {
    "rules that make instructions": f"{len(made)} (x86: 16)",
    "most instructions by one use of a rule": f"{max((max(x) for x in made.values()), default=0)} (x86: 2)",
    "rules for a whole kernel": str(sum(op is Ops.SINK for op,_ in made)) + " (x86: 0)",
    "functions that walk whole graphs": f"{len(walkers)} (x86: 0) {', '.join(walkers)}",
  }

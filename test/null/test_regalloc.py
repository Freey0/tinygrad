import unittest
from tinygrad.codegen.late.regalloc import LinearScanRegallocContext
from tinygrad.dtype import dtypes
from tinygrad.helpers import Target
from tinygrad.renderer.x86 import LinearContext, X86Ops, X86Renderer, RAX, RCX, RDX, vreg
from tinygrad.uop.ops import Ops, UOp

class SlotContext(LinearContext):
  def assign_spill_slot(self, r:UOp) -> int: return 0

def ins(*src:UOp, regs:tuple[UOp, ...]=()) -> UOp: return UOp(Ops.NOOP).ins(X86Ops.MOV, *src, dtype=dtypes.int64, regs=regs)
def allocate(*uops:UOp) -> tuple[list[list[UOp]], int]:
  """the registers of the results of each instruction, and how many values go to the stack"""
  ra = LinearScanRegallocContext(SlotContext(X86Renderer(Target(device="CPU", arch="x86_64")), list(uops)), list(uops))
  return [[ra.reals[i][v] for v in defs] for i,defs in enumerate(ra.defs)], len(ra.spills)

class TestRegalloc(unittest.TestCase):
  """an instruction reads its sources, and then it writes all of its results"""
  def test_results_are_alive_together(self):
    a, b, value, tmp = (vreg(-1-i, dtypes.int64, (RAX, RCX, RDX)) for i in range(4))
    # there are three registers for four values, and the first result has the furthest next use of all
    uops = (x:=ins(regs=(a,)), y:=ins(regs=(b,)), two:=ins(regs=(value, tmp)), ins(x), ins(y), ins(two))
    results, spills = allocate(*uops)
    self.assertIsNot(*results[2])
    self.assertEqual(spills, 1)

  def test_results_that_nothing_reads(self):
    # they are written too
    value, tmp = (vreg(-1-i, dtypes.int64, (RAX, RCX)) for i in range(2))
    self.assertIsNot(*allocate(ins(regs=(value, tmp)))[0][0])

  def test_result_takes_register_of_last_read(self):
    a, b = (vreg(-1-i, dtypes.int64, (RAX,)) for i in range(2))
    self.assertEqual(allocate(x:=ins(regs=(a,)), y:=ins(x, regs=(b,)), ins(y)), ([[RAX], [RAX], []], 0))

if __name__ == "__main__":
  unittest.main()

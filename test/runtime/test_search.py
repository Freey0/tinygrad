import unittest
from unittest.mock import patch

from tinygrad import Tensor, UOp
from tinygrad.codegen.compile import compile_linear
from tinygrad.codegen.opt.search import _time_program
from tinygrad.helpers import Context
from tinygrad.uop.ops import Ops


class TestSearch(unittest.TestCase):
  def _beam_opts(self, out:Tensor, no_opt:float) -> tuple:
    """the opts that BEAM finds if the kernel without any takes `no_opt` times as long as it does"""
    def time_program(prg, *args, **kwargs):
      return [tm * (1 if prg.src[0].arg.applied_opts else no_opt) for tm in _time_program(prg, *args, **kwargs)]
    linear, _ = out.linear_with_externs()
    with Context(BEAM=1, IGNORE_BEAM_CACHE=1, CACHELEVEL=0), patch("tinygrad.codegen.opt.search._time_program", time_program):
      compiled = compile_linear(linear, beam=1)
    return next(u for u in compiled.toposort(enter_calls=True) if u.op is Ops.PROGRAM).src[0].arg.applied_opts

  def test_beam_symbolic_kernel(self):
    size = UOp.variable("size", 1, 8)
    self.assertNotEqual(self._beam_opts(Tensor.empty(8, 8, device="CPU")[:size.bind(4)] + 1, 1000), ())

  def test_beam_no_opt_is_the_fastest(self):
    self.assertEqual(self._beam_opts(Tensor.empty(8, 9, device="CPU") + 1, 1/1000), ())


if __name__ == "__main__":
  unittest.main()

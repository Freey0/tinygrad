import unittest
from unittest.mock import patch
from tinygrad import Tensor, UOp, dtypes
from tinygrad.codegen.opt import Opt, OptOps, KernelOptError
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.renderer.cstyle import ClangRenderer
from tinygrad.renderer.llvmir import AMDLLVMRenderer
from tinygrad.helpers import Target
from tinygrad.runtime.ops_python import PythonRenderer
from tinygrad.uop.ops import AxisType, KernelInfo, Ops

class TestReductionAxes(unittest.TestCase):
  def scheduler(self, ast): return Scheduler(ast, AMDLLVMRenderer(Target("AMD", arch="gfx1100")))

  def reduction(self, size=64):
    # Reduction role, not numeric id, determines optimizer axis order.
    i, r = UOp.range(size, 1, AxisType.WEAK), UOp.range(size, 0, AxisType.WEAK)
    inp, out = UOp.param(0, dtypes.float, (size, size)), UOp.param(1, dtypes.float, (size,))
    return self.scheduler(out[i].store(inp[i, r].reduce(r, arg=Ops.ADD)).end(i).sink(arg=KernelInfo())), i, r

  def test_weak_reduction_membership(self):
    k, i, r = self.reduction()
    self.assertIs(i.axis_type, AxisType.WEAK)
    self.assertIs(r.axis_type, AxisType.WEAK)
    self.assertEqual(k.rngs, [i, r])
    self.assertEqual(k.reduce_ranges, {r})
    self.assertEqual(k.upcastable_dims(), [0])
    self.assertEqual(k.upcastable_dims(reduce=True), [1])
    self.assertEqual(k.upcastable_dims(reduce=None), [0, 1])
    k.convert_weak_to_global()
    self.assertEqual(k.axis_types, [AxisType.GLOBAL, AxisType.WEAK])
    self.assertEqual(k.reduce_ranges, {r})

  def test_reduction_bound_is_not_reduced(self):
    i = UOp.range(4, 0)
    r = UOp.range(i+1, 1)
    inp, out = UOp.param(0, dtypes.float, (4, 4)), UOp.param(1, dtypes.float, (4,))
    k = self.scheduler(out[i].store(inp[i, r].reduce(r, arg=Ops.ADD)).end(i).sink(arg=KernelInfo()))
    self.assertEqual(k.reduce_ranges, {r})
    self.assertEqual(k.axes_of(reduce=True), [1])
    k.apply_opt(Opt(OptOps.PADTO, 0, 8))
    self.assertIs(k.reduceop.src[0].op, Ops.INDEX)  # padding a bound dependency must not mask the reduction's input

  def test_upcast_both_roles(self):
    k, _, _ = self.reduction()
    k.apply_opt(Opt(OptOps.SPLIT, 1, (4, AxisType.UPCAST)))
    k.apply_opt(Opt(OptOps.SPLIT, 0, (2, AxisType.UPCAST)))
    self.assertEqual(k.axis_types, [AxisType.WEAK, AxisType.UPCAST, AxisType.WEAK, AxisType.UPCAST])
    self.assertEqual(k.axes_of(AxisType.UPCAST, reduce=False), [1])
    self.assertEqual(k.axes_of(AxisType.UPCAST, reduce=True), [3])
    self.assertEqual(k.colors()[1::2], ["yellow", "yellow"])

  def test_upcast_limits_follow_reduction_role(self):
    for axis, amount, allowed in [(0, 16, True), (0, 32, False), (1, 32, True), (1, 64, False)]:
      with self.subTest(axis=axis, amount=amount):
        k, _, _ = self.reduction()
        opt = Opt(OptOps.SPLIT, axis, (amount, AxisType.UPCAST))
        if allowed: k.apply_opt(opt)
        else:
          with self.assertRaises(KernelOptError): k.apply_opt(opt)

  def test_group_shared_memory_excludes_reduction_upcasts(self):
    k, _, _ = self.reduction()
    k.apply_opt(Opt(OptOps.SPLIT, 0, (2, AxisType.UPCAST)))
    k.apply_opt(Opt(OptOps.SPLIT, k.axes_of(AxisType.WEAK, reduce=True)[0], (32, AxisType.UPCAST)))
    # Two output lanes times two local lanes times sizeof(float), not times the 32 reduction lanes.
    k.ren.shared_max = 16
    k.apply_opt(Opt(OptOps.SPLIT, k.axes_of(AxisType.WEAK, reduce=True)[0], (2, AxisType.LOCAL)))
    self.assertEqual(k.group_for_reduces, 1)

  def test_nested_reduction_group_refused(self):
    i, r = UOp.range(8, 0, AxisType.WEAK), UOp.range(8, 1, AxisType.WEAK)
    inp, out = UOp.param(0, dtypes.float, (8, 8)), UOp.param(1, dtypes.float, (1,))
    ast = out[0].store(inp[i, r].reduce(r, arg=Ops.ADD).reduce(i, arg=Ops.ADD)).sink(arg=KernelInfo())
    for upcast_outer in (False, True):
      with self.subTest(upcast_outer=upcast_outer):
        k = self.scheduler(ast)
        if upcast_outer: k.apply_opt(Opt(OptOps.SPLIT, k.rngs.index(i), (0, AxisType.UPCAST)))
        with self.assertRaisesRegex(KernelOptError, "inside another reduce"):
          k.apply_opt(Opt(OptOps.SPLIT, k.rngs.index(r), (2, AxisType.LOCAL)))

  def test_execute_upcast_reduction(self):
    def kernel(out, inp):
      i, r = UOp.range(4, 0, AxisType.WEAK), UOp.range(8, 1, AxisType.WEAK)
      return out[i].store(inp[i, r].reduce(r, arg=Ops.ADD)).end(i).sink(arg=KernelInfo(opts_to_apply=(
        Opt(OptOps.SPLIT, 1, (4, AxisType.UPCAST)), Opt(OptOps.SPLIT, 0, (2, AxisType.UPCAST)))))
    inp = Tensor([float(i) for i in range(32)], device="PYTHON").reshape(4, 8).contiguous().realize()
    out = Tensor.empty(4, device="PYTHON").custom_kernel(inp, fxn=kernel)[0]
    self.assertEqual(out.tolist(), [float(sum(range(i*8, (i+1)*8))) for i in range(4)])

class TestLoopsWithoutLocals(unittest.TestCase):
  def scheduler(self, size:int|None) -> Scheduler:  # None: a triangle
    i = UOp.range(8, 0, AxisType.WEAK)
    j = UOp.range(i + 1 if size is None else size, 1, AxisType.WEAK)
    out, inp = [UOp.param(n, dtypes.float, 64) for n in range(2)]
    ren = ClangRenderer(Target("CPU", arch="arm64,generic"))
    ren.global_max = (2, 1, 1)
    self.assertFalse(ren.has_local)
    return Scheduler(out.index(i*8 + j).store(inp.index(i*8 + j)).end(i, j).sink(arg=KernelInfo()), ren)

  def test_swap(self):
    k = self.scheduler(4)
    self.assertEqual(k.full_shape, [8, 4])
    k.apply_opt(Opt(OptOps.SWAP, 0, 1))
    self.assertEqual(k.full_shape, [4, 8])

  def test_swap_with_a_size_that_depends_on_the_other_loop(self):
    with self.assertRaisesRegex(KernelOptError, "swap only for outer loops"): self.scheduler(None).apply_opt(Opt(OptOps.SWAP, 0, 1))

  def test_uneven_global_split(self):
    # the last one does fewer steps, so they can not become the lanes of a vector
    for size, lanes in ((8, True), (7, False)):
      with self.subTest(size=size):
        k = self.scheduler(size)
        k.apply_opt(Opt(OptOps.SPLIT, 1, (2, AxisType.GLOBAL, True)))
        self.assertIn(2, k.full_shape)
        opt = Opt(OptOps.SPLIT, k.axis_types.index(AxisType.GLOBAL), (0, AxisType.UPCAST))
        if lanes: k.apply_opt(opt)
        else:
          with self.assertRaisesRegex(KernelOptError, "all lanes have the same loops"): k.apply_opt(opt)

class TestConditionsOfLoops(unittest.TestCase):
  """a sum over a padded input: out[i] = sum of x[c + 4*(i*stride + k - pad)] * w[k*4 + c], where x is 0 outside of its size"""
  def kernel(self, opts, size=9, taps=3, stride=1, pad=1, form="where"):
    n = (size + 2*pad - taps)//stride + 1
    def f(out, x, w):
      i, c, k = UOp.range(n, 0, AxisType.WEAK), UOp.range(4, 1, AxisType.WEAK), UOp.range(taps, 2, AxisType.WEAK)
      at = i*stride + k - pad
      inside = (at >= 0) & (at < size)
      val = x[(at*4 + c).valid(inside)].cast(dtypes.int)
      if form == "where": val = inside.where(val, 0)
      if form == "not": val = inside.logical_not().where(0, val)
      return out[i].store((val * w[k*4 + c]).reduce(c, k, arg=Ops.ADD)).end(i).sink(arg=KernelInfo(opts_to_apply=opts))
    return n, f

  def scheduler(self, opts=(), **kwargs) -> Scheduler:
    size, taps = kwargs.get("size", 9), kwargs.get("taps", 3)
    n, f = self.kernel((), **kwargs)
    k = Scheduler(f(UOp.param(0, dtypes.int, n), UOp.param(1, dtypes.char, size*4), UOp.param(2, dtypes.int, taps*4)),
                  ClangRenderer(Target("CPU", arch="arm64,generic")))
    for o in opts: k.apply_opt(o)
    return k

  def values(self, opts, **kwargs) -> list[int]:
    size, taps = kwargs.get("size", 9), kwargs.get("taps", 3)
    n, f = self.kernel(opts, **kwargs)
    x = Tensor([(v*37 + 11) % 256 - 128 for v in range(size*4)], dtype=dtypes.char, device="PYTHON").contiguous().realize()
    w = Tensor([(v*29 + 5) % 23 - 11 for v in range(taps*4)], dtype=dtypes.int, device="PYTHON").contiguous().realize()
    with patch.object(PythonRenderer, "has_local", False):
      return Tensor.empty(n, dtype=dtypes.int, device="PYTHON").custom_kernel(x, w, fxn=f)[0].tolist()

  def test_bound(self):
    # the last taps of the first step and the first ones of the last step
    k = self.scheduler([Opt(OptOps.BOUND, 2)])
    self.assertEqual([r.src[0].op is Ops.CONST for r in k.rngs], [True, True, False])
    self.assertFalse(any(u.op is Ops.CMPLT and any(r in k.reduce_ranges for r in u.ranges) for u in k.reduceops[0].src[0].toposort()))
    with self.assertRaisesRegex(KernelOptError, "no condition"): k.apply_opt(Opt(OptOps.BOUND, 1))

  def test_cut(self):
    k = self.scheduler([Opt(OptOps.CUT, 0, (1, 8))])
    ends = [u for u in k.ast.toposort() if u.op is Ops.END]
    self.assertEqual([int(r.vmax)+1 for u in ends for r in u.src[1:]], [7])  # the first and the last step are no loops
    # the part in the middle has no condition, there the taps and the channels are one loop
    self.assertFalse(any(u.op in {Ops.CMPLT, Ops.WHERE} for u in ends[0].toposort()))
    self.assertEqual([int(r.vmax)+1 for u in ends[0].toposort() if u.op is Ops.REDUCE for r in u.src[1:]], [12])

  def test_cut_a_sum(self):
    # out[i] = sum of cat(a[i], b[i])[r] * w[r]
    out, a, b, w = (UOp.param(i, dtypes.int, n) for i, n in enumerate((3, 3*4, 3*8, 12)))
    i, r = UOp.range(3, 0, AxisType.WEAK), UOp.range(12, 1, AxisType.WEAK)
    cat = (r < 4).where(a[(i*4 + r).valid(r < 4)], b[(i*8 + r - 4).valid((r < 4).logical_not())])
    k = Scheduler(out[i].store((cat * w[r]).reduce(r, arg=Ops.ADD)).end(i).sink(arg=KernelInfo()), ClangRenderer(Target("CPU", arch="arm64,generic")))
    k.apply_opt(Opt(OptOps.CUT, 1, (4,)))
    self.assertEqual([[int(r.vmax)+1 for r in u.src[1:]] for u in k.reduceops], [[4], [8]])
    self.assertEqual([len([x for x in u.toposort() if x.op is Ops.INDEX]) for u in k.reduceops], [2, 2])
    self.assertFalse(any(u.op in {Ops.CMPLT, Ops.WHERE} for u in k.ast.toposort()))

  def test_swap_loops_of_a_sum(self):
    k = self.scheduler([Opt(OptOps.SWAP, 1, 2)], pad=0)
    self.assertEqual([int(r.vmax)+1 for u in k.reduceops for r in u.src[1:]], [12])
    with self.assertRaisesRegex(KernelOptError, "swap only"): self.scheduler([Opt(OptOps.SWAP, 0, 1)])

  def test_refused(self):
    for opt, why in (*((Opt(OptOps.CUT, 0, x), "invalid cuts") for x in ((0, 3), (9,), (3, 2), (), 2)),
                     (Opt(OptOps.BOUND, 0), "one sum"), (Opt(OptOps.BOUND, 1), "no condition")):
      with self.subTest(opt=opt), self.assertRaisesRegex(KernelOptError, why): self.scheduler([opt])

  def test_values(self):
    cut, bound, swap = Opt(OptOps.CUT, 0, (1, 2)), Opt(OptOps.BOUND, 2), Opt(OptOps.SWAP, 1, 2)
    for kwargs in ({}, {"stride": 2, "pad": 3}, {"stride": 3, "taps": 5, "pad": 2}, {"size": 3, "taps": 5, "pad": 2}, {"form": "not"},
                   {"form": "index"}):
      want = self.values((), **kwargs)
      for opts in ((cut,), (bound,), (swap,), (swap, Opt(OptOps.BOUND, 1)), (Opt(OptOps.CUT, 1, (1, 3)),), (Opt(OptOps.CUT, 2, (1,)), cut),
                   (Opt(OptOps.SPLIT, 1, (2, AxisType.UPCAST)), bound)):
        with self.subTest(opts=opts, **kwargs): self.assertEqual(self.values(opts, **kwargs), want)

  def test_merge_with_a_size_that_depends_on_a_loop(self):
    # the loop around the sum is not one of the loops that the sum ends
    self.assertEqual(self.values((Opt(OptOps.BOUND, 2),), pad=2), self.values((), pad=2))

if __name__ == '__main__':
  unittest.main()

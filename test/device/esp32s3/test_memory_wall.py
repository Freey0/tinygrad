"""The benchmark in extra/esp32s3/memory_wall: nothing is downloaded, a small random network with every kind of layer takes the place of the four"""
import contextlib, io, pathlib, tempfile, unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Tensor, nn
from extra.esp32s3.espdl_bench import bench
from extra.esp32s3.memory_wall import memory_wall
from extra.esp32s3.memory_wall.int8 import PIXEL, quantize
from extra.esp32s3.memory_wall.networks import NETWORKS, Network, structure
from test.testextra.test_export_esp32s3 import ExportTest, needs_gcc

class TestPaper(unittest.TestCase):
  def test_structure(self):
    """our networks are those of Table 2. The paper counts up to 11% more MACs"""
    for name, define in NETWORKS.items():
      with self.subTest(name):
        ours, paper = structure(define()), memory_wall.PAPER[name].table2
        self.assertEqual((round(ours.params, 2), round(ours.peak), round(ours.weights, 2), round(ours.acts, 2), ours.convs, ours.shares),
                         (paper.params, paper.peak, paper.weights, paper.acts, paper.convs, paper.shares))
        self.assertTrue(0.88 < ours.mmac/paper.mmac < 1.01, ours.mmac)

  def test_growth(self):
    """Table 4, for the chips without an NPU, comes from the times in Table 3 and our count of the MACs"""
    of = {n: structure(define()) for n, define in NETWORKS.items()}
    for chip, want in {"STM32U5": (0.68, 1.00, -0.70, -0.35), "ESP32-S3": (0.75, 0.85, 0.73, 0.53), "STM32V8": (0.17, 0.95, -0.03, -0.06),
                       "Apollo510B": (0.67, 0.70, 1.14, 0.76), "RA8M2": (1.18, 0.84, 0.01, 0.01)}.items():
      ms = {n: p.ms[chip] for n, p in memory_wall.PAPER.items() if chip in p.ms}
      got = [x for by in ("mmac", "traffic") for x in memory_wall.growth(ms, {n: getattr(s, by) for n, s in of.items()})]
      np.testing.assert_allclose(got, want, atol=0.015, err_msg=chip)

  def test_report(self):
    def rows() -> dict[str, list[str]]:
      with contextlib.redirect_stdout(io.StringIO()) as out: memory_wall.report(s)
      return {(c:=[x.strip() for x in line.split("|")])[1]: c[2:-1] for line in out.getvalue().splitlines() if line.startswith("|")}
    with tempfile.TemporaryDirectory() as td:
      s = bench.Setup(pathlib.Path(td), 1, "standalone")
      self.assertEqual(rows()["mobilenetv3"][:3], ["34.8", "not measured", "-"])
      for name, us in (("mobilenetv3", [90000, 17000, 17800]), ("mcunet", [80000, 75900]), ("squeezenet", [1, 65000])):
        s.folder(name).mkdir()
        np.savez(s.folder(name) / "tinygrad.npz", us=us)
      # the mean of all runs but the first
      self.assertEqual(rows()["mobilenetv3"][:3], ["34.8", "17.4", "2.00x"])
      self.assertEqual(rows()["efficientnet"][1], "not measured")
      self.assertEqual(rows()["tinygrad (Xtensa LX7)"][:5], ["240", "17.4", "75.9", "-", "65.0"])

  @needs_gcc
  def test_bench_has_the_networks(self):
    with tempfile.TemporaryDirectory() as td, patch.object(memory_wall, "workload", side_effect=lambda _: bench.L1["l1_matmul_64x64"]()) as f, \
         Context(DEV="CPU"): bench.compile_target("mcunet", bench.Setup(pathlib.Path(td)), "model")
    f.assert_called_once_with("mcunet")

def every_layer(n:Network) -> int:
  x = n.maxpool(n.conv(0, ("a", "a_norm"), 24, 3, 2, act="relu6"))
  y = n.conv(x, ("b", "b_norm"), 24, 5, 1, 24, act="hardswish")
  y = n.mul(y, n.conv(n.conv(n.pool(y), "c", 8, act="relu"), "d", 24, act="hardsigmoid"))
  x = n.maxpool(n.add(x, n.conv(y, "e", 24)))
  y = n.conv(x, "f", 40, 3, 2, act="silu")
  y = n.mul(y, n.conv(n.conv(n.pool(y), "g", 16, act="silu"), "h", 40, act="sigmoid"))
  y = n.conv(n.cat(y, n.conv(y, "i", 8, 7, act="relu")), "j", 48, 7, 1, 48, act="relu6")  # 7x7 for an image of 4x4
  return n.fc(n.fc(n.pool(y), "k", 32, "hardswish"), "l", 5)

class TestInt8(ExportTest):
  # these need no multiply-add: two max pools, and the means of 24 and of 40 channels, which are no whole vectors
  SCALAR = 4
  def setUp(self):
    super().setUp()
    self.net = Network(every_layer)
    for x in self.net.layers.values():
      if isinstance(x, nn.BatchNorm): continue
      x.weight.assign(Tensor(self.rng.normal(0, np.sqrt(2/np.prod(x.weight.shape[1:])), x.weight.shape).astype(np.float32))).realize()
      if x.bias is not None: x.bias.assign(Tensor(self.rng.normal(0, 0.1, x.bias.shape).astype(np.float32))).realize()
    self.x = (self.rng.integers(-128, 128, (64, 1, 1, 3)) * self.rng.uniform(0, 1, (64, 64, 64, 3))).astype(np.int8)
    self.int8 = quantize(self.net, self.x[:32])

  def test_close_to_float(self):
    x = self.x[32:]
    want, got = self.net(Tensor(x.astype(np.float32) * PIXEL).permute(0, 3, 1, 2))[-1].numpy(), self.int8(Tensor(x)).numpy()
    # what is different between the images, for each class
    want, got = [v - v.mean(0) for v in (want, got.astype(np.float64))]
    self.assertGreater(got.std(0).min(), 5)
    for a, b in zip(want.T, got.T): self.assertGreater(np.corrcoef(a, b)[0, 1], 0.99)

  def test_dead_channels(self):
    """a ReLU that is always 0: the next layer gets weights that are all 0"""
    self.net.layers["c"].bias.assign(Tensor.full((8,), -1e3)).realize()
    self.check(quantize(self.net, self.x[:8]), self.x[:1], scalar=self.SCALAR + 1)

  def test_export(self):
    self.check(self.int8, *[self.x[i:i+1] for i in range(4)], weights=("flash", "psram"), scalar=self.SCALAR)

  def test_every_value(self):
    def values(x:Tensor) -> tuple[Tensor, ...]:
      v = [x]
      for o, q in zip(self.int8.ops, self.int8.int8): v.append(q(o, *[v[s] for s in o.src]).contiguous())
      return tuple(v[1:])
    self.check(values, *[self.x[i:i+1] for i in range(2)], scalar=self.SCALAR)

if __name__ == "__main__": unittest.main()

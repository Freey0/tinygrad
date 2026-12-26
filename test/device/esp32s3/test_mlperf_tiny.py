"""extra/esp32s3/mlperf_tiny: small random networks with every kind of layer as int8 models, and what goes into a submission. Nothing is downloaded"""
import contextlib, io, json, os, pathlib, tempfile, unittest
from unittest import mock
import numpy as np
from tinygrad import Context, Device, Tensor
from tinygrad.helpers import unwrap
from extra.esp32s3.mlperf_tiny import mlperf_tiny, submission
from extra.esp32s3.mlperf_tiny.data import detections
from extra.esp32s3.mlperf_tiny.models import Int8Model, Layer, Model, quantize, run_float

def network(scale:float, over_time:bool=False) -> tuple[Model, np.ndarray, np.ndarray]:
  """with its inputs as int8, and its classes for them. over_time: like the wakeword, without padding, and its fc reads all frames that are left"""
  rng = np.random.default_rng(2)
  def conv(src:int, dst:int, shape:tuple[int, ...], **kwargs) -> Layer:
    return Layer("conv", [src], dst, rng.normal(0, 1 / np.sqrt(np.prod(shape[1:])), shape), rng.normal(0, 0.1, shape[0]), **kwargs)
  if over_time:
    m = Model((1, 9, 1, 6), 0, 4, [
      conv(0, 1, (6, 1, 4, 1), groups=6), conv(1, 2, (8, 6, 1, 1), relu=True),
      Layer("fc", [2], 3, rng.normal(0, 1, (4, 48)), rng.normal(0, 1, 4)), Layer("softmax", [3], 4)], {})
  else:
    m = Model((1, 16, 16, 3), 0, 7, [
      conv(0, 1, (8, 3, 3, 3), relu=True, stride=(2, 2), pads=(0, 1, 0, 1)), conv(1, 2, (8, 1, 3, 3), relu=True, pads=(1, 1, 1, 1), groups=8),
      conv(2, 3, (8, 8, 1, 1)), Layer("add", [1, 3], 4, relu=True), Layer("pool", [4], 5, stride=(8, 8)),
      Layer("fc", [5], 6, rng.normal(0, 5, (4, 8)), rng.normal(0, 1, 4)), Layer("softmax", [6], 7)], {})
  m.layers[0].w = unwrap(m.layers[0].w) / (scale * 64)  # the same values in the network for each scale
  x = (rng.integers(0, 128, (64, 1, 1, m.shape[3])) * rng.uniform(0, 1, (64, *m.shape[1:]))).astype(np.int8)
  return m, x, run_float(m, x * float(scale))[m.dst].reshape(64, 4)

class TestInt8(unittest.TestCase):
  def close(self, m:Model, x:np.ndarray, want:np.ndarray) -> None:
    self.assertGreater(want.std(0).max(), 0.1)  # it does not say the same about each input
    self.assertLess(np.abs(Int8Model(m)(Tensor(x)).numpy() - want).mean(), 0.02)

  @Context(DEV="CPU")
  def test_with_samples(self):
    for scale, over_time in ((2, False), (2/255, False), (1/127, True)):  # an int as well: int8 * int is int8 in numpy
      with self.subTest(scale=scale, over_time=over_time):
        m, x, want = network(scale, over_time)
        self.close(quantize(m, scale, x[:4]), x, want)  # so few that others are too large and have to be clipped

  @Context(DEV="CPU")
  def test_with_batchnorms(self):
    m, x, want = network(2)
    real = run_float(m, x * 2.0)
    for l in m.layers:
      if l.op == "conv": l.top = float(np.abs(real[l.dst]).max()) * 1.2
    self.close(quantize(m, 2), x, want)

  @unittest.skipUnless(Device.DEFAULT == "ESP32S3", "needs DEV=MOCK+ESP32S3 (QEMU) or DEV=ESP32S3:::port=.. (a board)")
  def test_chip_and_cpu_agree(self):  # else the accuracy that the CPU calculates says nothing about the firmware
    for over_time in (False, True):
      with self.subTest(over_time=over_time):
        with Context(DEV="CPU"):
          m, x, _ = network(2, over_time)
          want = Int8Model(m:=quantize(m, 2, x[:32]))(Tensor(x[:4])).numpy()
        np.testing.assert_allclose(Int8Model(m)(Tensor(x[:4])).numpy(), want, atol=1e-6)

class TestDetections(unittest.TestCase):
  def test_count(self):
    p = np.full(600, 0.95)  # not sure enough
    for second in (2.1, 2.2, 12.4, 12.6, 15, 15.5, 17): p[round(second/0.032) - 30] = 0.96
    # it hears the first word, misses the second, and hears the third just in time: 12.6 is a false alarm. 15 and 15.5 are one together
    self.assertEqual(detections(p, [[2, 2.5], [6, 6.5], [10, 10.5]]), (1, 3))

class TestSubmission(unittest.TestCase):
  def test_only_what_was_measured(self):
    with tempfile.TemporaryDirectory() as d, mock.patch.object(mlperf_tiny, "OUT", out:=pathlib.Path(d)), mock.patch.object(submission, "OUT", out), \
         mock.patch.object(submission, "official", lambda path: mlperf_tiny.HERE / "start_runner.py"):  # any file
      def put(path:str, content:str|bytes, age:int) -> None:
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        (out / path).write_bytes(content if isinstance(content, bytes) else content.encode())
        os.utime(out / path, (1e9 - age, 1e9 - age))
      for n, firmware_age, modes in (("kws", 9, ("performance", "accuracy")), ("ic", 1, ("performance", "accuracy")), ("ad", 9, ("performance",))):
        put(f"{n}/{n}.bin", bytes(0x10000 + 32 + 16) + b"v1-2-gabc".ljust(96, b"\0") + b"v5.5.7".ljust(32, b"\0"), firmware_age)
        put(f"{n}/model/model.c", n, firmware_age)
        for mode in modes:
          put(f"results/esp32s3/{n}/{mode}/results.txt", "Median throughput is    400.0 inf./sec.\nTop 1% = 91.7\nAUC = 0.996\n", 5)
          for f in ("log.txt", "results.json", "tests.yaml", "devices.yaml"): put(f"results/esp32s3/{n}/{mode}/{f}", mode, 5)
      with contextlib.redirect_stdout(io.StringIO()) as said: root = submission.submission("me", "rdi") / "closed/me"
      # the firmware of ic is newer than its results, ad has no accuracy, and the others were never measured
      self.assertEqual([line.split(":")[0] for line in said.getvalue().splitlines()], ["vww", "ic", "ic2", "ad"])
      self.assertEqual([f.name for f in (root / "results/esp32s3").iterdir()], ["kws"])
      self.assertEqual((root / "code/kws/model/model.c").read_text(), "kws")
      self.assertIn("| kws | 2.500 | 400.00 | 91.7% | 0.996 | 0.90 |", (root / "README.md").read_text())
      self.assertEqual(json.loads((root / "systems/esp32s3.json").read_text())["Inference Framework"], "tinygrad v1-2-gabc")

if __name__ == "__main__": unittest.main()

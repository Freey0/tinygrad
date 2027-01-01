"""Random kernels of integers against the CPU. What is calculated in lanes of 8, 16 and 32 bits, and which lanes of which vectors it takes, is another
mix in each of them: no other test has had the faults that they found.

python test/device/esp32s3/test_random.py 1000 500     500 more of them, from seed 1000
Not always the compiler is wrong, but QEMU 9.2.2, and the chip is right: an unsigned product that is added to a negative sum in ACCX makes it 0,
and a loop with many of the instructions that QEMU_FIXES replaces is too long for gcc ("out of range")"""
import sys, unittest
import numpy as np
from tinygrad import Tensor, Device, dtypes

TYPES = ("int8", "int8", "int8", "uint8", "int16", "int16", "uint16", "int32")
def limited(x:Tensor, name:str) -> Tensor: return x.clip((dt:=getattr(dtypes, name)).min, dt.max).cast(dt)

class RandomKernel:
  """the same seed is the same kernel on each device"""
  def __init__(self, seed:int, device:str): self.rng, self.device = np.random.default_rng(seed), device
  def num(self, low:int, high:int) -> int: return int(self.rng.integers(low, high))
  def one_of(self, *xs): return xs[self.num(0, len(xs))]

  def leaf(self, rows:int, n:int) -> Tensor:
    dt = getattr(dtypes, name:=self.one_of(*TYPES))
    low, high = (-1000, 1000) if name == "int32" else (int(dt.min), int(dt.max)+1)
    if self.num(0, 3) == 0: low, high = max(low, -20), min(high, 20)
    return Tensor(self.rng.integers(low, high, size=(rows, n)).astype(name), device=self.device).realize()

  def value(self, depth:int, rows:int, n:int) -> Tensor:
    if depth == 0 or n == 1 or self.num(0, 7) == 0: return self.leaf(rows, n)
    def part(size:int=n) -> Tensor: return self.value(depth-1, rows, size)
    match self.num(0, 15):
      case 0: return limited(part().int() + part().int(), self.one_of("int8", "int16", "int32"))
      case 1: return limited(part().int() - part().int(), self.one_of("int8", "int16", "int32"))
      case 2:
        y = limited(part(), "int16").int() * limited(part(), "int16").int()
        return limited(y >> self.num(0, 12), self.one_of("int8", "int16", "int32"))
      case 3: return (a:=part()).minimum(part().cast(a.dtype))
      case 4: return (a:=part()).maximum(part().cast(a.dtype))
      case 5: return part().int().minimum(part().int())
      case 6: return ((a:=part()).int() < (b:=part()).int()).where(a, b.cast(a.dtype))
      case 7: return (part().int() == part().int()).cast(getattr(dtypes, self.one_of("int8", "int16", "int32")))
      case 8: return part().cast(dtypes.int16) ^ part().cast(dtypes.int16)
      case 9: return part().int() >> self.num(1, 8)
      case 10: return part().int().clip(self.num(-100, 0), self.num(0, 100)).cast(getattr(dtypes, self.one_of("int8", "int16")))
      case 11: return part().cast(getattr(dtypes, self.one_of(*TYPES)))
      case 12: return (a:=part(k:=self.num(1, n))).cat(part(n-k).cast(a.dtype), dim=1)
      case 13: return part(n + (k:=self.num(1, 5)))[:, k:]
      case _: return part()[:, (k:=self.num(1, n)):].pad(((0, 0), (k, 0)), value=self.num(-5, 5))

  def result(self) -> Tensor:
    rows, n = self.one_of(1, 2, 3, 5), self.one_of(8, 16, 24, 32, 48, 7, 20)
    x = self.value(self.num(1, 4), rows, n)
    match self.num(0, 8):
      case 0 | 1: x = (limited(x, "int16").int() * limited(self.value(1, rows, n), "int16").int()).sum(self.num(0, 2))
      case 2: x = x.int().sum(self.num(0, 2))
      case 3: x = limited((limited(x, "int8").int() @ limited(self.value(1, n, 16), "int8").int()) >> 7, "int8")
    return x.contiguous()

def wrong(seed:int) -> str|None:
  want = RandomKernel(seed, "CPU").result().numpy()
  try: got = RandomKernel(seed, Device.DEFAULT).result().numpy()
  except Exception as e: return f"{type(e).__name__} {str(e)[-200:]}"
  return None if want.dtype == got.dtype and np.array_equal(want, got) else f"{(want != got).sum()} of {want.size} values differ"

@unittest.skipUnless(Device.DEFAULT.startswith("ESP32S3"), "for the board, or QEMU")
class TestRandomKernels(unittest.TestCase):
  def test_random_kernels(self):
    for seed in SEEDS:
      with self.subTest(seed=seed): self.assertIsNone(wrong(seed))

# the first ones failed: lanes that lie in both halves of a register or in two registers, and a constant as the first operand
SEEDS = (99, 199, 243, 270, 635, 1000, 1026, 1067, 1168, *range(20))

if __name__ == "__main__":
  first, n = map(int, sys.argv[1:])
  bad = {seed: why for seed in range(first, first+n) if (why:=wrong(seed)) is not None}
  for seed, why in bad.items(): print(seed, why)
  print(f"{len(bad)} of {n} are wrong")

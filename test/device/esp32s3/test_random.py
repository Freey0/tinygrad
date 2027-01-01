"""Random kernels of integers, and random networks of a few quantized layers, against the CPU. What is calculated in lanes of 8, 16 and 32 bits,
which lanes of which vectors it takes, and which loops are next to each other, is another mix in each of them: no other test has had their faults.

python test/device/esp32s3/test_random.py kernel 1000 500     500 more of them, from seed 1000
python test/device/esp32s3/test_random.py network 1000 100
Not always the compiler is wrong, but QEMU 9.2.2, and the chip is right: an unsigned product that is added to a negative sum in ACCX makes it 0,
and a loop with many of the instructions that QEMU_FIXES replaces is too long for gcc ("out of range")"""
import sys, unittest
import numpy as np
from tinygrad import Tensor, Device, Context, dtypes

TYPES = ("int8", "int8", "int8", "uint8", "int16", "int16", "uint16", "int32")

class Random:
  """the same seed is the same calculation on each device"""
  def __init__(self, seed:int, device:str): self.rng, self.device = np.random.default_rng(seed), device
  def num(self, low:int, high:int) -> int: return int(self.rng.integers(low, high))
  def one_of(self, *xs): return xs[self.num(0, len(xs))]
  def data(self, low:int, high:int, shape:tuple[int, ...], name:str) -> Tensor:
    return Tensor(self.rng.integers(low, high, size=shape).astype(name), device=self.device).realize()

class RandomKernel(Random):
  def limited(self, x:Tensor, name:str) -> Tensor: return x.clip((dt:=getattr(dtypes, name)).min, dt.max).cast(dt)
  def leaf(self, rows:int, n:int) -> Tensor:
    dt = getattr(dtypes, name:=self.one_of(*TYPES))
    low, high = (-1000, 1000) if name == "int32" else (int(dt.min), int(dt.max)+1)
    if self.num(0, 3) == 0: low, high = max(low, -20), min(high, 20)
    return self.data(low, high, (rows, n), name)

  def value(self, depth:int, rows:int, n:int) -> Tensor:
    if depth == 0 or n == 1 or self.num(0, 7) == 0: return self.leaf(rows, n)
    def part(size:int=n) -> Tensor: return self.value(depth-1, rows, size)
    match self.num(0, 15):
      case 0: return self.limited(part().int() + part().int(), self.one_of("int8", "int16", "int32"))
      case 1: return self.limited(part().int() - part().int(), self.one_of("int8", "int16", "int32"))
      case 2:
        y = self.limited(part(), "int16").int() * self.limited(part(), "int16").int()
        return self.limited(y >> self.num(0, 12), self.one_of("int8", "int16", "int32"))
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
      case 0 | 1: x = (self.limited(x, "int16").int() * self.limited(self.value(1, rows, n), "int16").int()).sum(self.num(0, 2))
      case 2: x = x.int().sum(self.num(0, 2))
      case 3: x = self.limited((self.limited(x, "int8").int() @ self.limited(self.value(1, n, 16), "int8").int()) >> 7, "int8")
    return x.contiguous()

class RandomWrapped(RandomKernel):
  """what does not fit in the type of a result wraps around"""
  def limited(self, x:Tensor, name:str) -> Tensor: return x.cast(getattr(dtypes, name))

class RandomNetwork(Random):
  def weights(self, *shape:int) -> Tensor: return self.data(-(most:=self.one_of(128, 128, 60, 12)), most, shape, "int8")
  def requantized(self, x:Tensor) -> Tensor:
    return ((x + (1 << (shift:=self.num(4, 11))-1)) >> shift).clip(self.one_of(-128, -128, 0), 127).cast(dtypes.int8)

  def conv(self, x:Tensor) -> Tensor:
    _, c, h, w = x.shape
    kh, kw, stride, out = min(self.one_of(1, 1, 2, 3, 3, 5), h), min(self.one_of(1, 3, 3, 2), w), self.one_of(1, 1, 2), self.one_of(8, 10, 16, 24, 32)
    kind = self.one_of("conv", "conv", "conv", "depthwise", "groups", "transposed")
    if kind == "transposed": return self.requantized(x.int().conv_transpose2d(self.weights(c, out, kh, kw).int(), stride=stride))
    groups = c if kind == "depthwise" else 2 if kind == "groups" and c % 2 == 0 else 1
    if kind == "depthwise": out = c*self.one_of(1, 1, 2)
    pad = self.num(0, 2)
    y = x.int().conv2d(self.weights(out, c//groups, kh, kw).int(), groups=groups, stride=stride, padding=(min(pad, kw-1), min(pad, kh-1)))
    return self.requantized(y + self.data(-2000, 2000, (1, out, 1, 1), "int32") if self.num(0, 2) else y)

  def layer(self, xs:list[Tensor]) -> Tensor:
    x = xs[self.num(max(0, len(xs)-3), len(xs))]
    _, c, h, w = x.shape
    match self.num(0, 14 if c*h*w <= 6000 else 10):
      case 0:
        k, stride = min(self.one_of(2, 3, 5), h, w), self.one_of(1, 2)
        return x.max_pool2d((k, k), stride, padding=self.num(0, k//2+1))
      case 1:
        k, stride = min(self.one_of(2, 3), h, w), self.one_of(1, 2)
        return ((x.int()._pool((k, k), stride).sum((-1, -2))*self.num(20, 60) + 128) >> 8).clip(-128, 127).cast(dtypes.int8)
      case 2:
        y = self.one_of(*[y for y in xs if y.shape == x.shape])
        return ((x.int()*self.num(1, 64) + y.int()*self.num(-64, 64) + 32) >> 6).clip(-128, 127).cast(dtypes.int8)
      case 3: return x[:, (at:=self.num(0, max(1, c//2))):at+self.one_of(8, c)]
      case 4: return x.maximum(self.num(-5, 1))
      case 5 if c % 2 == 0: return x.reshape(1, 2, c//2, h, w).permute(0, 2, 1, 3, 4).reshape(1, c, h, w)
      case 10 | 11:
        same = [y for y in xs if y.shape[2:] == (h, w)] + [self.weights(1, self.one_of(4, 8, 16), h, w)]
        return x.cat(*[self.one_of(*same) for _ in range(self.num(1, 4))], dim=1)
      case 12: return x.pad(((0, 0), (0, 0), (self.num(0, 2), self.num(0, 3)), (self.num(0, 2), self.num(0, 2))), value=self.num(-3, 3))
      case 13: return x.reshape(1, c, h, 1, w, 1).expand(1, c, h, 2, w, 2).reshape(1, c, h*2, w*2)
      case _: return self.conv(x)

  def result(self) -> Tensor:
    xs = [self.weights(1, self.one_of(3, 8, 16, 16, 24, 32), h:=self.one_of(4, 6, 8, 9, 12), self.one_of(h, h, 5))]
    for _ in range(self.num(1, 7)): xs.append(self.layer(xs))
    return self.one_of(xs[-1], xs[-1], xs[-1].permute(0, 2, 3, 1), xs[-1].int().sum((2, 3))).contiguous()

def wrong(kind:type[RandomKernel]|type[RandomNetwork], seed:int) -> str|None:
  want = kind(seed, "CPU").result().numpy()
  try:
    # a rule that makes a UOp of wrong types or shapes fails there, not where it is read. What is in the cache would not be checked
    with Context(SPEC=3, SCACHE=0): got = kind(seed, Device.DEFAULT).result().numpy()
  except Exception as e: return f"{type(e).__name__} {str(e)[-200:]}"
  return None if want.dtype == got.dtype and np.array_equal(want, got) else f"{(want != got).sum()} of {want.size} values differ"

@unittest.skipUnless(Device.DEFAULT.startswith("ESP32S3"), "for the board, or QEMU")
class TestRandom(unittest.TestCase):
  def _test(self, kind, *seeds:int):
    for seed in seeds:
      with self.subTest(seed=seed): self.assertIsNone(wrong(kind, seed))

  # the first ones failed: lanes that lie in both halves of a register or in two registers, and a constant as the first operand
  def test_kernels(self): self._test(RandomKernel, 99, 199, 243, 270, 635, 1000, 1026, 1067, 1168, 23433, 23735, 30295, *range(20))
  def test_wrapped(self): self._test(RandomWrapped, *range(30))
  # a store that was changed with the one that reads it, two sums in the same loops, a loop of one step
  def test_networks(self): self._test(RandomNetwork, 87, 343, 495, *range(8))

if __name__ == "__main__":
  cls, first, n = {"kernel": RandomKernel, "wrapped": RandomWrapped, "network": RandomNetwork}[sys.argv[1]], *map(int, sys.argv[2:])
  bad = {seed: why for seed in range(first, first+n) if (why:=wrong(cls, seed)) is not None}
  for seed, why in bad.items(): print(seed, why)
  print(f"{len(bad)} of {n} are wrong")

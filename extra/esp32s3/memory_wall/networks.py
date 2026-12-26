"""The four CNNs of "TinyML Hits the Memory Wall" (https://arxiv.org/abs/2611.03392). Each is defined once, as a list of layers: these can be counted,
trained in float, and run as int8 (int8.py).

The paper does not publish its models, only their names and Table 2 with their structure. These networks have the same weights, traffic, number of
convs, peak memory and shares of the layer types: mobilenet_v3_small, efficientnet_b0 and squeezenet1_0 of torchvision with 10 classes, and MIT's
mcunet-in4 with its 1000 classes. `memory_wall.py models` compares them. The names of the weights are the ones of their public checkpoints."""
from __future__ import annotations
import itertools
from collections.abc import Callable
from typing import NamedTuple
import numpy as np
from tinygrad import Tensor, nn

SIZE = 64  # of the images, height and width

class Op(NamedTuple):
  op:str               # conv, fc, pool (the mean of each channel), maxpool, add, mul or cat
  src:tuple[int, ...]  # numbers of the values that it reads: 0 is the image, 1 what the first op gives, ..
  out:int              # channels
  name:str = ""        # of its weights
  norm:str = ""        # of its batchnorm, if it has one
  k:int = 1
  stride:int = 1
  pad:int = 0
  groups:int = 1
  act:str = ""         # a method of Tensor

class Network:
  def __init__(self, define:Callable[[Network], object], eps:float=1e-5, momentum:float=0.1):
    self.ops, self.shapes = list[Op](), [(3, SIZE)]  # shapes: channels, and height = width, of each value
    define(self)
    self.layers:dict[str, nn.Conv2d|nn.Linear|nn.BatchNorm] = {}
    for o in self.ops:
      if not o.name: continue
      c = self.shapes[o.src[0]][0]
      self.layers[o.name] = nn.Linear(c, o.out) if o.op == "fc" else nn.Conv2d(c, o.out, o.k, o.stride, o.pad, groups=o.groups, bias=not o.norm)
      if o.norm: self.layers[o.norm] = nn.BatchNorm(o.out, eps, momentum=momentum)

  # *** to define it: each of these gives the number of its result ***

  def _add(self, size:int, *args, **kwargs) -> int:
    self.ops.append(o:=Op(*args, **kwargs))
    self.shapes.append((o.out, size))
    return len(self.ops)
  def conv(self, x:int, name:str|tuple[str, str], out:int, k:int=1, stride:int=1, groups:int=1, act:str="", pad:int|None=None) -> int:
    """name: of the conv, or of the conv and its batchnorm"""
    weights, norm, p = *((name, "") if isinstance(name, str) else name), k//2 if pad is None else pad
    return self._add((self.shapes[x][1] + 2*p - k)//stride + 1, "conv", (x,), out, weights, norm, k, stride, p, groups, act)
  def fc(self, x:int, name:str, out:int, act:str="") -> int: return self._add(1, "fc", (x,), out, name, act=act)
  def pool(self, x:int) -> int: return self._add(1, "pool", (x,), self.shapes[x][0])
  def maxpool(self, x:int) -> int: return self._add(-(-(self.shapes[x][1] - 3)//2) + 1, "maxpool", (x,), self.shapes[x][0], k=3, stride=2)
  def add(self, x:int, y:int) -> int: return self._add(self.shapes[x][1], "add", (x, y), self.shapes[x][0])
  def mul(self, x:int, y:int) -> int: return self._add(self.shapes[x][1], "mul", (x, y), self.shapes[x][0])
  def cat(self, *xs:int) -> int: return self._add(self.shapes[xs[0]][1], "cat", xs, sum(self.shapes[x][0] for x in xs))

  # *** float ***

  def __call__(self, x:Tensor, sums:dict[int, Tensor]|None=None) -> list[Tensor]:
    """x: NCHW, (pixel - 128) * int8.PIXEL. Gives all values, the last one is the result. sums: gets those of conv and fc before the activation"""
    v = [x]
    for i, o in enumerate(self.ops, 1):
      y, *more = [v[s] for s in o.src]
      match o.op:
        case "pool": y = y.mean((2, 3), keepdim=True)
        case "maxpool": y = y.max_pool2d((o.k, o.k), o.stride, ceil_mode=True)
        case "add": y = y + more[0]
        case "mul": y = y * more[0]
        case "cat": y = y.cat(*more, dim=1)
        case _:
          y = self.layers[o.name](y.flatten(1) if o.op == "fc" else y)
          if o.norm: y = self.layers[o.norm](y)
          if sums is not None: sums[i] = y
          if o.act: y = getattr(y, o.act)()
      v.append(y)
    return v

  def weights(self, o:Op) -> tuple[np.ndarray, np.ndarray]:
    """The weights (OIHW) and biases of a conv or fc, with its batchnorm in them"""
    w, b = self.layers[o.name].weight.numpy().astype(np.float64), self.layers[o.name].bias
    if not o.norm: return w.reshape(*w.shape[:2], o.k, o.k), b.numpy().astype(np.float64)
    n = self.layers[o.norm]
    gamma, beta, mean, var = [getattr(n, x).numpy().astype(np.float64) for x in ("weight", "bias", "running_mean", "running_var")]
    gain = gamma / np.sqrt(var + n.eps)
    return w * gain[:, None, None, None], beta - mean*gain

# *** the networks ***

def _inverted(n:Network, x:int, name:str, k:int, wide:int, out:int, stride:int, act:str, squeeze:int, se:tuple[str, str]) -> int:
  """The block of torchvision's MobileNetV3 and EfficientNet: more channels, a depthwise conv, a factor for each channel, fewer channels"""
  part = (f"{name}.block.{i}" for i in itertools.count())
  c = n.shapes[x][0]
  y = n.conv(x, ((p:=next(part)) + ".0", p + ".1"), wide, act=act) if wide != c else x
  y = n.conv(y, ((p:=next(part)) + ".0", p + ".1"), wide, k, stride, wide, act)
  if squeeze: y = n.mul(y, n.conv(n.conv(n.pool(y), (p:=next(part)) + ".fc1", squeeze, act=se[0]), p + ".fc2", wide, act=se[1]))
  y = n.conv(y, ((p:=next(part)) + ".0", p + ".1"), out)
  return n.add(x, y) if stride == 1 and c == out else y

def _mobilenetv3(n:Network) -> int:
  x = n.conv(0, ("features.0.0", "features.0.1"), 16, 3, 2, act="hardswish")
  for i, (k, wide, out, squeeze, act, stride) in enumerate((
    (3, 16, 16, 8, "relu", 2), (3, 72, 24, 0, "relu", 2), (3, 88, 24, 0, "relu", 1), (5, 96, 40, 24, "hardswish", 2),
    (5, 240, 40, 64, "hardswish", 1), (5, 240, 40, 64, "hardswish", 1), (5, 120, 48, 32, "hardswish", 1), (5, 144, 48, 40, "hardswish", 1),
    (5, 288, 96, 72, "hardswish", 2), (5, 576, 96, 144, "hardswish", 1), (5, 576, 96, 144, "hardswish", 1)), 1):
    x = _inverted(n, x, f"features.{i}", k, wide, out, stride, act, squeeze, ("relu", "hardsigmoid"))
  x = n.pool(n.conv(x, ("features.12.0", "features.12.1"), 576, act="hardswish"))
  return n.fc(n.fc(x, "classifier.0", 1024, "hardswish"), "classifier.3", 10)

def _efficientnet(n:Network) -> int:
  x = n.conv(0, ("features.0.0", "features.0.1"), 32, 3, 2, act="silu")
  for i, (times, k, stride, out, repeats) in enumerate(((1, 3, 1, 16, 1), (6, 3, 2, 24, 2), (6, 5, 2, 40, 2), (6, 3, 2, 80, 3), (6, 5, 1, 112, 3),
                                                        (6, 5, 2, 192, 4), (6, 3, 1, 320, 1)), 1):
    for j in range(repeats):
      c = n.shapes[x][0]
      x = _inverted(n, x, f"features.{i}.{j}", k, c*times, out, stride if j == 0 else 1, "silu", c//4, ("silu", "sigmoid"))
  return n.fc(n.pool(n.conv(x, ("features.8.0", "features.8.1"), 1280, act="silu")), "classifier.1", 10)

def _squeezenet(n:Network) -> int:
  x = n.maxpool(n.conv(0, "features.0", 96, 7, 2, act="relu", pad=0))
  for i, squeeze, out in ((3, 16, 64), (4, 16, 64), (5, 32, 128), (7, 32, 128), (8, 48, 192), (9, 48, 192), (10, 64, 256), (12, 64, 256)):
    if i in (7, 12): x = n.maxpool(x)
    s = n.conv(x, f"features.{i}.squeeze", squeeze, act="relu")
    x = n.cat(n.conv(s, f"features.{i}.expand1x1", out, act="relu"), n.conv(s, f"features.{i}.expand3x3", out, 3, act="relu"))
  return n.pool(n.conv(x, "classifier.1", 10, act="relu"))

def _mcunet(n:Network) -> int:
  x = n.conv(0, ("first_conv.conv", "first_conv.bn"), 32, 3, 2, act="relu6")
  for i, (k, wide, out, stride) in enumerate((
    (3, 32, 16, 1), (7, 48, 24, 2), (3, 120, 24, 1), (5, 96, 24, 1), (7, 120, 40, 2), (3, 160, 40, 1), (7, 160, 40, 1), (7, 120, 80, 2),
    (3, 240, 80, 1), (7, 240, 80, 1), (3, 320, 96, 1), (5, 288, 96, 1), (5, 288, 96, 1), (7, 384, 192, 2), (7, 576, 192, 1), (5, 576, 192, 1),
    (5, 768, 320, 1))):
    def names(part:str) -> tuple[str, str]: return f"blocks.{i}.mobile_inverted_conv.{part}.conv", f"blocks.{i}.mobile_inverted_conv.{part}.bn"
    y = n.conv(x, names("inverted_bottleneck"), wide, act="relu6") if wide != n.shapes[x][0] else x
    y = n.conv(n.conv(y, names("depth_conv"), wide, k, stride, wide, "relu6"), names("point_linear"), out)
    x = n.add(x, y) if n.shapes[x] == n.shapes[y] else y
  return n.fc(n.pool(x), "classifier.linear", 1000)

NETWORKS:dict[str, Callable[[], Network]] = {
  "mobilenetv3": lambda: Network(_mobilenetv3, 1e-3, 0.01),
  "mcunet": lambda: Network(_mcunet),
  "efficientnet": lambda: Network(_efficientnet),
  "squeezenet": lambda: Network(_squeezenet)}

# *** what Table 2 of the paper says about a network ***

class Structure(NamedTuple):
  params:float      # millions, the batchnorms are in the convs
  peak:float        # KB of int8 values that are needed at the same time
  weights:float     # MB, this and the next one are what a run has to move at least
  acts:float        # MB
  mmac:float
  convs:int
  shares:tuple[int, int, int, int]  # percent of the MACs: k x k convs, 1x1, depthwise, fc
  @property
  def traffic(self) -> float: return self.weights + self.acts

def structure(n:Network) -> Structure:
  macs, biases, weights, acts, peak = [0, 0, 0, 0], 0, 0, 0, 0
  size = [c*s*s for c, s in n.shapes]
  for i, o in enumerate(n.ops, 1):
    # the paper counts a graph where an activation is an op of its own, that needs its input and its result. SiLU is two: x * sigmoid(x)
    live = sum(size[v] for v in range(i) if any(v in later.src for later in n.ops[i:]))
    peak = max(peak, live + sum(size[v] for v in o.src if not any(v in later.src for later in n.ops[i:])) + size[i],
               live + size[i]*{"": 1, "silu": 3}.get(o.act, 2))
    if o.op not in ("conv", "fc"): continue
    c, (_, to) = n.shapes[o.src[0]][0], n.shapes[i]
    count = o.out * c//o.groups * o.k**2
    macs[3 if o.op == "fc" else 2 if o.groups > 1 else 1 if o.k == 1 else 0] += count * to**2
    weights, biases, acts = weights + count, biases + o.out, acts + size[o.src[0]] + size[i]
  a, b, c, d = [round(100*m/sum(macs)) for m in macs]
  return Structure((weights + biases)/1e6, peak/1024, weights/1e6, acts/1e6, sum(macs)/1e6, sum(o.op == "conv" for o in n.ops), (a, b, c, d))

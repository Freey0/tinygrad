"""L0: what the board can do at most, one core. The kernels are compared with this"""
from __future__ import annotations
import itertools, statistics
from typing import Any
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import Target, prod, round_up
from tinygrad.renderer import TinyELF
from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler, ESP32S3Device, RPCIface
from extra.esp32s3.row_schedule import CACHE, LINE

# a[0]: memory, a[1]: loops, a[2]: passes. The clock of the board counts microseconds: 32 KB of the internal memory are only 9
def _probe(name:str, asm:str) -> TinyELF:
  src = ('__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int g) {\n  (void)g;\n'
         '  for (unsigned int i = 0; i < a[2]; i++) {\n    const unsigned char *p = (const unsigned char *)a[0];\n'
         f'    __asm__ volatile("{asm}" : "+a"(p) : "a"(a[1]) : "memory");\n  }}\n}}\n')
  return TinyELF(ESP32S3Compiler().compile_cached(src), name, Target("ESP32S3"),
                 (("buf", AddrSpace.GLOBAL, dtypes.uint8, (1,)), *((n, AddrSpace.ALU, dtypes.uint32, ()) for n in ("n", "passes"))))

# nothing but the multiply-add: 16 products of int8 each, 8 of int16, one of float. That one takes some cycles, so none waits for the one before
MACS = {"int8": (64, ["ee.vmulas.s8.accx q0, q1"]*4), "int16": (32, ["ee.vmulas.s16.accx q0, q1"]*4),
        "float": (8, [f"madd.s f{i}, f8, f9" for i in range(8)])}
READ, WRITE = "ee.vld.128.ip q0, %0, 16", "ee.vst.128.ip q0, %0, 16"

def calibrate_board(iface:RPCIface, iters:int=5) -> dict[str, Any]:
  dev = ESP32S3Device("ESP32S3", iface)
  def probe(name:str, *lines:str): return dev.runtime(_probe(f"l0_{name}", r"loopgtz %1, 1f\n " + r"\n ".join(lines) + r"\n1:"))
  sram, psram = iface.alloc(32768), iface.alloc(524288, psram=True)
  if sram < 0x3F000000: raise RuntimeError("there are no 32 KB of internal memory left")
  def speed(prg, at:int, n:int, per_loop:int, passes:int=1) -> float:
    prg(at, 1, 1, wait=True)  # loads it
    ts = []
    for _ in range(iters):
      iface.telemetry()  # empties the caches
      ts.append(prg(at, n, passes, wait=True))
    return n * passes * per_loop / statistics.median(ts)
  read, write = probe("read", READ), probe("write", WRITE)
  # the flash partition is always mapped, what is in it does not matter. What is written to PSRAM is loaded first and goes back when the cache needs its
  # place: that is never the case for the last 64 KB, so some passes
  mbs = {n: round(speed(prg, at, size // 16, 16, passes) / 1e6, 1) for n, prg, at, size, passes in (
    ("sram", read, sram, 32768, 64), ("psram", read, psram, 524288, 1), ("psram write", write, psram, 524288, 4),
    ("flash", read, dev.flash.base, min(524288, dev.flash.size), 1))}
  return {"cpu_mhz": iface.ping()[5], "gmac_s": {n: round(speed(probe(n, *lines), sram, 100_000, k) / 1e9, 3) for n, (k, lines) in MACS.items()},
          "mb_s": mbs}

def traffic(kernels:list[dict[str, Any]], weights:str, signature:tuple) -> list[dict[str, int]]:
  """The bytes that each kernel moves in a warm run, by memory. kernels, signature: of export_esp32s3. weights: the memory where these are.
  What is in the data cache is not loaded again, and what was written goes back to PSRAM when its place is needed: that counts for the kernel that needs
  it. The cache of the chip does not forget in exactly this order, and a kernel that reads something again and again can move more than this"""
  cache: dict[tuple[str, int], bool] = {}  # the lines, and if they were written. The one that came first goes first
  def touch(moved:dict[str, int], tier:str, array:str, line:int, written:bool=False) -> None:
    if (key:=(array, line)) not in cache:
      moved[tier] += LINE
      if len(cache) == CACHE//LINE and cache.pop(next(iter(cache))): moved["back"] += LINE
    cache[key] = cache.get(key, False) or written
  for _ in range(2):  # a warm run finds what the one before has left, and then the inputs: bench.py reads them
    ret, way = [dict.fromkeys(("sram", "psram", "back", "flash"), 0) for _ in kernels], 1
    for name, _, dt, shape in signature:
      size = prod(shape)*dt.itemsize if name.startswith("input") else 0
      for line in range(round_up(size, LINE)//LINE): touch({"psram": 0, "back": 0}, "psram", name, line)
    for _, turns in itertools.groupby(enumerate(kernels), lambda x: x[0] - len(kernels) if x[1]["turn"] is None else x[1]["turn"]):
      steps = []
      for i, k in turns:
        if k["swings"]: way = -way
        for name, to, size in k["copied"] if weights == "flash" else ():
          for line in range(round_up(size, LINE)//LINE):
            touch(ret[i], "flash", name, line)
            touch(ret[i], "psram", "psram", to//LINE + line, True)
        for tier, array, off, size, written in k["bufs"].values():
          if tier == "sram": ret[i]["sram"] += size
          else: steps += [(line*LINE/size * (way if k["swings"] else 1), i, weights if tier == "weights" else tier, array, off//LINE + line, written)
                          for line in range(round_up(off%LINE + size, LINE)//LINE)]
      # all buffers from the start to the end at the same time, also those of the kernels that take turns
      for _, i, *step in sorted(steps): touch(ret[i], *step)
  return ret

def roofline(kernels:list[dict[str, Any]], moved:list[dict[str, int]], us:float, cores:int, cal:dict[str, Any]) -> tuple[str, float]:
  """What needs the largest part of the time at least, the products or a memory, and how many percent. moved: the traffic of these kernels"""
  mb_s, total = cal["mb_s"], {m: sum(x[m] for x in moved) for m in ("sram", "psram", "back", "flash")}
  need = {"compute": sum(n / cal["gmac_s"][fits] for k in kernels for fits, n in k["macs"].items()) / 1e3 / cores,
          **{m: total[m] / mb_s[m] for m in ("sram", "psram", "flash")}}
  need["psram"] += total["back"] * max(0, 1/mb_s["psram write"] - 1/mb_s["psram"])  # to write a line it is loaded too
  return (most:=max(need, key=lambda k: need[k])), need[most] / max(us, 1e-9) * 100

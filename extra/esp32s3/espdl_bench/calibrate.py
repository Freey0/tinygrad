"""L0: what the board can do at most, one core. The kernels are compared with this"""
from __future__ import annotations
import statistics
from typing import Any
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import Target
from tinygrad.renderer import TinyELF
from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler, ESP32S3Device, RPCIface

# a[0]: memory, a[1]: loops, a[2]: passes. The clock of the board counts microseconds: 32 KB of the internal memory are only 9
def _probe(name:str, asm:str) -> TinyELF:
  src = ('__attribute__((section(".text.entry"), used)) void __tiny_entry(const unsigned int *a, int g) {\n  (void)g;\n'
         '  for (unsigned int i = 0; i < a[2]; i++) {\n    const unsigned char *p = (const unsigned char *)a[0];\n'
         f'    __asm__ volatile("{asm}" : "+a"(p) : "a"(a[1]) : "memory");\n  }}\n}}\n')
  return TinyELF(ESP32S3Compiler().compile_cached(src), name, Target("ESP32S3"),
                 (("buf", AddrSpace.GLOBAL, dtypes.uint8, (1,)), *((n, AddrSpace.ALU, dtypes.uint32, ()) for n in ("n", "passes"))))

MAC = r"ee.zero.accx\n loopgtz %1, 1f\n" + r" ee.vmulas.s8.accx q0, q1\n" * 4 + "1:"  # nothing but the multiply-add, 16 products each
READ = r"loopgtz %1, 1f\n ee.vld.128.ip q0, %0, 16\n1:"

def calibrate_board(iface:RPCIface, iters:int=5) -> dict[str, Any]:
  dev = ESP32S3Device("ESP32S3", iface)
  mac, read = dev.runtime(_probe("l0_mac", MAC)), dev.runtime(_probe("l0_read", READ))
  sram, psram = iface.alloc(32768), iface.alloc(524288, psram=True)
  if sram < 0x3F000000: raise RuntimeError("there are no 32 KB of internal memory left")
  def speed(prg, at:int, n:int, per_loop:int, passes:int=1) -> float:
    prg(at, 1, 1, wait=True)  # loads it
    ts = []
    for _ in range(iters):
      iface.telemetry()  # empties the caches
      ts.append(prg(at, n, passes, wait=True))
    return n * passes * per_loop / statistics.median(ts)
  # the flash partition is always mapped, what is in it does not matter
  mbs = {n: round(speed(read, at, size // 16, 16, passes) / 1e6, 1)
         for n, at, size, passes in (("sram", sram, 32768, 64), ("psram", psram, 524288, 1), ("flash", dev.flash.base, 524288, 1))}
  return {"cpu_mhz": iface.ping()[5], "pie_gmac_s": round(speed(mac, sram, 200_000, 64) / 1e9, 3), "mb_s": mbs}

def by_memory(kernels:list[dict[str, Any]], weights:str, copied:int=0) -> dict[str, int]:
  """The bytes that these kernels use, by the memory that they are in. weights: where these are. copied: the ones that go from flash to PSRAM first"""
  where = {k: sum(x["bytes"].get(k, 0) for x in kernels) for k in ("sram", "psram", "io", "copied", "weights")}
  ret = {"sram": where["sram"], "psram": where["psram"] + where["io"] + where["copied"], "flash": 0}
  ret[weights] += where["weights"]
  return ret if weights == "psram" else {**ret, "psram": ret["psram"] + copied, "flash": ret["flash"] + copied}

def roofline(kernels:list[dict[str, Any]], weights:str, copied:int, us:float, cores:int, cal:dict[str, Any]) -> tuple[str, float]:
  """What needs the largest part of the time at least, the products or a memory, and how many percent. A byte counts once for each kernel that uses it:
  one whose data does not fit in the cache can read it more often"""
  need = {"compute": sum(k["macs"] for k in kernels) / (cal["pie_gmac_s"] * 1e3 * cores),
          **{m: n / cal["mb_s"][m] for m, n in by_memory(kernels, weights, copied).items()}}
  return (most:=max(need, key=lambda k: need[k])), need[most] / max(us, 1e-9) * 100

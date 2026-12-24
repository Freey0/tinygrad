"""L0: what the board can do at most, one core. The kernels are compared with this"""
from __future__ import annotations
import statistics
from typing import Any
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import Target
from tinygrad.renderer import TinyELF
from tinygrad.runtime.ops_esp32s3 import CMD_PING, ESP32S3Compiler, ESP32S3Device, MOCKIface, RPCIface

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
  return {"cpu_mhz": iface.ping()[5], "firmware": firmware(iface), "pie_gmac_s": round(speed(mac, sram, 200_000, 64) / 1e9, 3), "mb_s": mbs}

def firmware(iface:RPCIface) -> str:
  """What the board runs: the sha256 of its ELF, espdl_bench compares that too"""
  return "qemu" if isinstance(iface, MOCKIface) else iface.call(CMD_PING, b"sha").hex()[:16]

def roofline(macs:int, used:dict[str, int], us:float, cores:int, cal:dict[str, Any]) -> dict[str, Any]:
  """How much of the time the products and each memory need at least, in percent. A byte counts once for each kernel that uses it: one whose data does
  not fit in the cache can read it more often"""
  us = max(us, 1e-9)
  pct = {"compute": macs / (cal["pie_gmac_s"] * 1e3 * cores) / us * 100, **{m: n / cal["mb_s"][m] / us * 100 for m, n in used.items()}}
  return {"gmac_s": round(macs / us / 1e3, 3), "mb_s": round(sum(used.values()) / us, 1), "percent": {k: round(v, 1) for k, v in pct.items()},
          "bound": max(pct, key=lambda k: pct[k])}

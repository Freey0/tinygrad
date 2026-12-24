"""ESP-DL as the other engine of L2, with the same manifest"""
from __future__ import annotations
from typing import Any
import numpy as np
from tinygrad.runtime.ops_esp32s3 import RPCIface
from extra.esp32s3.bench.profiles import BudgetProfile, accuracy, latency
from extra.esp32s3.espdl_bench.bench import measure_espdl, model_file
from extra.esp32s3.espdl_bench.espdl_to_tinygrad import NP_DTYPE, Model

def run_espdl(iface:RPCIface, name:str, cores:int, profile:BudgetProfile, iters:int, ref:list[np.ndarray], tol:float) -> dict[str, Any]:
  """ref: the outputs after so many runs, a streaming model keeps something for the next one"""
  m = Model(model_file(name))
  # it wants its intermediates in one piece, all of the budget even if it needs less. What the model itself takes of the internal memory comes before
  for sram_budget in range(profile.sram_budget, -1, -16384):
    iface.reset()
    iface.telemetry()
    try:
      us, _, raw = measure_espdl(iface, name, m, cores, iters, sram=sram_budget)
      break
    except RuntimeError as e:
      if not sram_budget or "the model does not fit" not in str(e): raise
  # ESP-DL also allocates while it runs. What is free without the model comes after it: the first one leaves something behind, like the list of layers
  stack, left, sram, psram = iface.telemetry()
  iface.reset()
  _, free_sram, free_psram, _, _, mhz = iface.ping()
  got = [np.frombuffer(o, NP_DTYPE[x.dt]).reshape(x.dims) for o, x in zip(raw, sorted(m.outputs, key=lambda x: x.name))]
  # the caches are not emptied after the load, there is no time between it and the first run
  return {"cache_mode": "first_then_warm", "sram_budget": sram_budget, "iters": len(us), "cpu_mhz": mhz, "total_us": sum(us),
          "latency_us": latency(us), "memory": {"sram": free_sram - sram + stack, "psram": free_psram - psram, "stack_used": stack,
          "stack_left": left}, "accuracy": accuracy(got, ref, tol)}

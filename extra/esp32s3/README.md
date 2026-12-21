# tinygrad ESP32-S3 Backend

Full tinygrad support for Espressif **ESP32-S3** (dual-core 32-bit Xtensa LX7, single-precision FPU, 128-bit PIE SIMD):

- **Dedicated `ESP32S3Renderer`** (`tinygrad/renderer/cstyle.py`):
  - Compatible with `xtensa-esp32s3-elf-gcc` (GCC `vector_size`, union bitcast, ILP32-safe literals, zero `libm` / freestanding `__esp32s3_truncf`).
  - Automatic tinygrad dtype/op decomposition for unsupported hardware types (`fp8`, `bf16`, `fp16`, `int64`/`uint64`, `exp2`, `log2`, `sin`, `sqrt`).
  - Native **PIE 128-bit SIMD** mapped directly onto tinygrad `TensorCore` / `WMMA`:
    - `1x1x16` `int8 x int8 -> int32` (`ee.vmulas.s8.accx`)
    - `1x1x8` `int16 x int16 -> int32` (`ee.vmulas.s16.accx`)
    - Automatic 16-byte coalesced vector loads for `int8`/`int16`.

## 1. Host Simulation & Kernel Inspection (No Hardware Needed)

```bash
# Run tensors & PIE SIMD matmuls with the exact generated ESP32-S3 C kernels on host
DEV=ESP32S3 python3 -c "from tinygrad import Tensor, dtypes; print((Tensor.ones(8, 32, dtype=dtypes.int8).matmul(Tensor.ones(32, 8, dtype=dtypes.int8), dtype=dtypes.int32)).numpy())"

# Inspect generated C + Xtensa PIE assembly without running
DEV=NULL:ESP32S3 DEBUG=4 python3 -c "from tinygrad import Tensor, dtypes; Tensor.empty(8, 32, dtype=dtypes.int8).matmul(Tensor.empty(32, 8, dtype=dtypes.int8), dtype=dtypes.int32).schedule_linear()"
```

## 2. AOT Firmware Export (ESP-IDF / Arduino / PlatformIO)

Exports standalone `.h` + `.c` + `CMakeLists.txt` with Flash-resident `const` weights (16-byte aligned) and a greedy interval-planned static SRAM activation arena (zero `malloc`, zero `libm`):

```bash
PYTHONPATH=. python3 extra/esp32s3/export_esp32s3.py --out build_esp32s3_mlp --name tiny_mlp
PYTHONPATH=. python3 extra/esp32s3/export_esp32s3.py --out build_esp32s3_int8 --name tiny_i8 --int8
```

Drop the generated folder into your ESP-IDF project's `components/` directory and call `tiny_mlp_forward(in_ptr, out_ptr)`. To move large activation arenas into PSRAM, compile with `-DTINY_MLP_ARENA_ATTR=EXT_RAM_BSS_ATTR`.

## 3. Online Hardware Execution via Serial / USB-CDC RPC

1. Build and flash the RPC firmware onto your ESP32-S3 board:

```bash
cd extra/esp32s3/rpc_firmware
idf.py set-target esp32s3
idf.py build flash
```

2. Ensure `xtensa-esp32s3-elf-gcc` is in `PATH` (via ESP-IDF `export.sh`) and run tinygrad directly against the board:

```bash
DEV=SERIAL+ESP32S3 ESP32S3_PORT=/dev/cu.usbmodem1101 python3 your_script.py
# Or over TCP (Wi-Fi bridge / socat / mock RPC server):
DEV=SERIAL+ESP32S3 ESP32S3_ADDR=127.0.0.1:8323 python3 your_script.py
```

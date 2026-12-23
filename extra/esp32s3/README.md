# tinygrad ESP32-S3 Backend

Full tinygrad support for Espressif **ESP32-S3** (dual-core 32-bit Xtensa LX7, single-precision FPU, 128-bit PIE SIMD):

- **Dedicated `ESP32S3Renderer`** (`tinygrad/renderer/esp32s3.py`):
  - Compatible with `xtensa-esp32s3-elf-gcc` (GCC `vector_size`, union bitcast, ILP32-safe literals, zero `libm`, on-demand Xtensa helpers).
  - Automatic tinygrad dtype/op decomposition for unsupported hardware types (`fp8`, `bf16`, `fp16`, `int64`/`uint64`, `exp2`, `log2`, `sin`, `sqrt`, `trunc`).
  - Native **PIE 128-bit SIMD** lowered directly before `expander` (`pre_expand_matcher` + `optimize()` in `ESP32S3Renderer`, zero GPU `TensorCore`/`WMMA` overhead):
    - 16-wide `int8 x int8 -> int32` (`ee.vmulas.s8.accx`) and 8-wide `int16 x int16 -> int32` (`ee.vmulas.s16.accx`).
    - Direct symbolic 16-byte slice lowering into `qld` / `qdot` / `qdotz` assembly chunks (holding up to 6 vectors in Q registers across up to 16 output rows in 64-bit ACCX slots), plus loop-invariant weight packing for short non-16B reductions (e.g. `3x3x3 = 27`) and zero-copy padded-tap handling.
    - Generalized FPU requantization (`round.s` + `clamps`) for `int8`/`int16` arbitrary `(lo, hi)` bounds.

## 1. Kernel Inspection & QEMU Execution (No Hardware Needed)

```bash
# Inspect generated C + Xtensa PIE assembly without running
DEV=NULL:ESP32S3 DEBUG=4 python3 -c "from tinygrad import Tensor, dtypes; Tensor.empty(8, 32, dtype=dtypes.int8).matmul(Tensor.empty(32, 8, dtype=dtypes.int8), dtype=dtypes.int32).schedule_linear()"
```

### Run the real Xtensa code in QEMU

`DEV=MOCK+ESP32S3` compiles kernels with `xtensa-esp32s3-elf-gcc` and runs the real Xtensa machine code, PIE assembly included, in
[Espressif's QEMU](https://github.com/espressif/qemu) behind the RPC firmware of section 3. CI runs tinygrad's op tests this way.

```bash
python3 $IDF_PATH/tools/idf_tools.py install xtensa-esp-elf qemu-xtensa
DEV=MOCK+ESP32S3 PYTHONPATH=. python3 -m pytest -n5 test/test_tiny.py test/runtime/test_ops.py test/runtime/test_esp32s3.py
```

QEMU counts instructions, not cycles: measure speed on a board.

## 2. AOT Firmware Export (ESP-IDF / Arduino / PlatformIO)

Exports standalone `.h` + `.c` + `CMakeLists.txt` with Flash-resident `const` weights (16-byte aligned), dual-tier SRAM/PSRAM activation arenas (`sram_budget=196608`, spilling large tensors to `EXT_RAM_BSS_ATTR`), and optional FreeRTOS dual-core dispatch (zero `malloc`, zero `libm`):

```bash
PYTHONPATH=. python3 extra/esp32s3/export_esp32s3.py --out build_esp32s3_mlp --name tiny_mlp
PYTHONPATH=. python3 extra/esp32s3/export_esp32s3.py --out build_esp32s3_int8 --name tiny_i8 --int8
```

Drop the generated folder into your ESP-IDF project's `components/` directory and call `tiny_mlp_forward(in_ptr, out_ptr)`. To move large activation arenas into PSRAM, compile with `-DTINY_MLP_ARENA_ATTR=EXT_RAM_BSS_ATTR`.

Weights that the cache would lose again and again are copied from Flash to the PSRAM arena before the kernel that reads them. With
`CONFIG_SPIRAM_RODATA` all constants are in PSRAM from the start, and the copies compile to nothing.

`int8`/`int16` inputs and outputs must be 16-byte aligned: declare them with `__attribute__((aligned(16)))` or allocate them with
`heap_caps_aligned_alloc(16, ...)`. The SIMD unit reads an unaligned vector from the 16-byte boundary below it without any fault, so the forward
function checks these pointers and traps instead of computing a wrong result. `float`/`int32` buffers only need their natural alignment.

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

To run a whole model as fast as its export, use `TinyJit(f, prune=True)`. With it, tinygrad knows that everything except the inputs stays as it is, and
prepares the kernels in the same way as for an export (`tinygrad/renderer/esp32s3_model.py`): weights get the memory layout that the vector instructions
read. The kernels are the same, only what needs all calls in one function is left to the export: where the buffers are in SRAM and PSRAM, and kernels that
take turns to do a row each. Do not change a weight after the second call, the kernels may read a copy of it.

**Sharing the board.** A program with `ESP32S3_PORT` has the board for itself until it ends, `espdl_bench/bench.py run` for one model at a time. Others
wait and say who uses it. The lock is `/tmp/esp32s3-board.lock`, it is free when its process ends, also after a crash. Other programs that use the
board have to be started with it:

```bash
lockf -k /tmp/esp32s3-board.lock idf.py flash   # macOS, on Linux: flock /tmp/esp32s3-board.lock ..
```

The lock does not remember which firmware is on the board: flash yours again if somebody else has used it in the meantime.

Do not put `lockf` around `bench.py run` or a program with `ESP32S3_PORT`: these take the lock themselves and would wait for it forever.

To keep every board buffer in PSRAM (instead of internal SRAM first), set `ESP32S3_PSRAM=1`. To keep only the buffers over N bytes there, set
`ESP32S3_SRAM_MAX=N`.

## 4. Benchmark: YOLOv8 int8 convolutions vs esp-nn (real hardware)

`bench_yolo_espnn.py` runs every conv layer of YOLOv8 (`examples/yolov8.py`) as a TFLite-style int8 conv (NHWC input, OHWI filter, int32 bias,
per-channel requantization) on the board, once as the tinygrad kernel and once as [esp-nn](https://github.com/espressif/esp-nn)'s
`esp_nn_conv_s8`. Both read the same input and filter buffers and write the same output buffer, both are timed on-chip with `esp_timer`
around the call only (the fastest of `--iters` calls after the first), and both outputs are checked against a numpy TFLite reference.

1. Flash the RPC firmware with esp-nn linked in (`espnn_bench` builds `rpc_firmware/main/tinygrad_rpc.c` plus the esp-nn commands; it
   still serves tinygrad normally):

```bash
cd extra/esp32s3/espnn_bench
idf.py set-target esp32s3
idf.py build flash
```

2. Run it:

```bash
PYTHONPATH=. DEV=SERIAL+ESP32S3 ESP32S3_PORT=/dev/cu.usbmodem101 python3 extra/esp32s3/bench_yolo_espnn.py --imgsz 320
#   --mem auto          tensors in internal SRAM when they fit (default: all in PSRAM, like a deployed YOLO)
#   --dual-core         split work over both cores for both tinygrad (ESP32S3_CORES=2) and esp-nn
#   --beam 2            BEAM-search the tinygrad kernels on the board
#   --only "k3 s2"      regex over the layer names, to run a subset
#   --json out.json     per-layer results
```

## 5. Benchmark: whole models vs ESP-DL (real hardware)

See [`espdl_bench`](espdl_bench/README.md).

# tinygrad ESP32-S3 Backend

tinygrad on the Espressif **ESP32-S3** (dual-core 32-bit Xtensa LX7, single-precision FPU, 128-bit PIE SIMD). A model runs directly on the board, or it is
exported as C. Both ways have the same compiler and the same kernels.

## How a kernel becomes C

There are five decisions, each in one place:

| decision | where | made from |
|---|---|---|
| 1. which values are stored, and as which type | tinygrad's scheduler, `.contiguous()` in the model | the graph |
| 2. which axis has the vectors | `lane_axes`, `split_lane` in `tinygrad/renderer/esp32s3.py` | the order of the output and of both factors in memory |
| 3. the layout of the weights, and how many products fit in a sum | `lay_out`, `state_bounds` in `tinygrad/renderer/esp32s3_model.py` | the axis of 2, the values of the weights |
| 4. the order of the loops, tiles, two cores | `_optimize_esp32s3` in the renderer | the axis of 2, the size of the cache |
| 5. the instructions | the rules `pm_vec`, `pm_put`, `pm_join` and `pm_mac` in the renderer | all of the above |

3 needs to know which data never changes. This is known for an export and for `TinyJit(f, prune=True)` (section 3). All else works without it.

- `Lanes` lowers an expression for 16 `int8` values at a time, or 8 with `int16`: the rules `pm_vec` select an instruction for every operation, and
  `pm_put` says where its result goes and turns it into calls (`_do`), that `_code` writes down in the order in which they need each other.
- A sum of products is a chain of steps in the graph: `pm_join` joins the steps that are next to each other, and `pm_mac` selects the helper for every
  run of them. A new helper for sums is one more rule there. These sums are in QACC, that has a sum for each of the 16 values, but of only 20 bits:
  for results that are shifted and stored as `int8`.
- An exact `int32` sum of products (`_dot`) is in ACCX, that has one sum of 40 bits. It needs no `Lanes`: a helper multiplies two rows that are
  consecutive in memory, and the loops around it are tinygrad's. For a matmul that is not exported this is the case if the weights are transposed.
- Every instruction sequence is a C helper (`Helper`), and a call takes its definition along.
- What only an export needs is in `extra/esp32s3`: `export_esp32s3.py` places the buffers in SRAM and PSRAM and writes the C, `row_schedule.py` lets kernels
  that follow each other take turns to do one row each.

## 1. Kernel Inspection & QEMU Execution (No Hardware Needed)

```bash
# Inspect generated C + Xtensa PIE assembly without running
DEV=NULL:ESP32S3 DEBUG=4 python3 -c "from tinygrad import Tensor, dtypes; Tensor.empty(8, 32, dtype=dtypes.int8).matmul(Tensor.empty(8, 32, dtype=dtypes.int8).T, dtype=dtypes.int32).realize()"
```

### Run the real Xtensa code in QEMU

`DEV=MOCK+ESP32S3` compiles kernels with `xtensa-esp32s3-elf-gcc` and runs the real Xtensa machine code, PIE assembly included, in
[Espressif's QEMU](https://github.com/espressif/qemu) behind the RPC firmware of section 3. CI runs tinygrad's op tests this way.

```bash
python3 $IDF_PATH/tools/idf_tools.py install xtensa-esp-elf qemu-xtensa
DEV=MOCK+ESP32S3 PYTHONPATH=. python3 -m pytest -n5 test/test_tiny.py test/runtime/test_ops.py test/device/esp32s3
```

QEMU counts instructions, not cycles: measure speed on a board.

## 2. AOT Firmware Export (ESP-IDF / Arduino / PlatformIO)

Exports standalone `.h` + `.c` + `CMakeLists.txt` with Flash-resident `const` weights (16-byte aligned), dual-tier SRAM/PSRAM activation arenas (`sram_budget=196608`, spilling large tensors to `EXT_RAM_BSS_ATTR`), and optional FreeRTOS dual-core dispatch (zero `malloc`, zero `libm`):

```bash
PYTHONPATH=. python3 extra/esp32s3/export_esp32s3.py --out build_esp32s3_mlp --name tiny_mlp
PYTHONPATH=. python3 extra/esp32s3/export_esp32s3.py --out build_esp32s3_int8 --name tiny_i8 --int8
```

Drop the generated folder into your ESP-IDF project's `components/` directory and call `tiny_mlp_forward(in_ptr, out_ptr)`. To move large activation arenas into PSRAM, compile with `-DTINY_MLP_ARENA_ATTR=EXT_RAM_BSS_ATTR`.
`TINY_MLP_WEIGHT_ATTR` does the same for the weights, for example to put them in a section of their own.

The export is what `TinyJit(model, prune=True)` captures, without running the model:

- What is the same in each call is calculated once, on the host, and is a weight.
- A Tensor that the model assigns to (a counter, a cache, the state of a stream) stays in the arena from call to call. It starts with the value that it
  has at the export, and a restart of the program sets it back.
- A bound `Variable` is an argument of the C function, after the inputs. Give it to `export_esp32s3` like an input.
- An error, as there is no C for it: a model that writes to its input, one that copies between devices, and a function whose `TinyJit` has captured before.
  Export the function itself then.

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
DEV=SERIAL+ESP32S3:::port=/dev/cu.usbmodem1101 python3 your_script.py
# Or over TCP (Wi-Fi bridge / socat / mock RPC server):
DEV=TCP+ESP32S3:::addr=127.0.0.1:8323 python3 your_script.py
# Kernels use both cores. On one core:
DEV=SERIAL+ESP32S3::xtensa-lx7-pie,1c:port=/dev/cu.usbmodem1101 python3 your_script.py
```

The options after the third colon have commas between them:

| option | |
|---|---|
| `port=/dev/..` | `SERIAL`: the port of the board |
| `addr=host:port` | `TCP`: its address |
| `sram_max=N` | buffers over N bytes are in PSRAM, with 0 all of them. Without it they are in internal SRAM as long as there is some |
| `flash=1` | every program runs from flash, see "Large programs" |

To run a whole model as fast as its export, use `TinyJit(f, prune=True)`. With it, tinygrad knows that everything except the inputs stays as it is, and
prepares the kernels in the same way as for an export (`tinygrad/renderer/esp32s3_model.py`): weights get the memory layout that the vector instructions
read. The kernels are the same, only what needs all calls in one function is left to the export: where the buffers are in SRAM and PSRAM, and kernels that
take turns to do a row each. Do not change a weight after the second call, the kernels may read a copy of it.

Biases have to be `int32`, also where the sum of an `int16` layer is `int64`: there are no vectors for a sum with an `int64` buffer.

**Sharing the board.** A program with `SERIAL+ESP32S3` has the board for itself until it ends. If somebody else uses the board it fails at once, as with a
GPU. `espdl_bench/bench.py run` waits for its turn instead, for one model at a time and for half an hour at most. Each port has its own lock, it is free
when its process ends, also after a crash.

```bash
python3 extra/hcq/hcq_smi.py esp32s3 pids                                     # who uses the board
python3 extra/esp32s3/espdl_bench/bench.py usage                              # how much it was in use, by hour
lockf -k "$TMPDIR/esp32s3_usbmodem101.lock" idf.py flash                      # other programs, macOS. Linux: flock /tmp/esp32s3_ttyACM0.lock ..
lockf -k "$TMPDIR/esp32s3_usbmodem101.lock" true && DEV=SERIAL+ESP32S3:::port=/dev/cu.usbmodem101 ..  # start when the board is free
```

Do not put `lockf` around a program that takes the lock itself: it fails, and `bench.py run` waits for half an hour before it does. In Python, use
`with board(port):` of `bench.py` from the flash to the last answer. The lock does not remember which firmware is on the board: flash yours again if
somebody else has used it in the meantime. `usage` knows what used `board()`, not what opened the port itself or was started with `lockf`.

**Large programs.** A program runs from the internal memory, tinygrad keeps 64 KB of it for that. A larger one is written to the flash partition `code` of
`rpc_firmware/partitions.csv` and runs from there, just as the code of a firmware does. Only what changes is written, and the weights come before the
code: a YOLO11n takes 19 s, but 4 s if only its code is new. Each program has blocks of 64 KB for itself. `flash=1` does that with every program.
The partition has 1 MB, so that the table fits a board with 2 MB of flash. For a model with its weights in flash make it larger (a multiple of 64 KB), or
use `partitions_8mb.csv` (`CONFIG_PARTITION_TABLE_CUSTOM_FILENAME`).
A whole model from section 1 runs that way too, without an ESP-IDF project of its own:

```python
from extra.esp32s3.export_esp32s3 import export_esp32s3, esp32s3_program
header, source, stats = export_esp32s3(model, *inputs)  # cores=1 for one core
run = Device["ESP32S3"].runtime(esp32s3_program(header, source, stats["signature"], weights="psram"))  # or "flash"
seconds = run(*[buf._buf for buf in buffers], wait=True)  # inputs, then outputs
```

## 4. Benchmark: YOLOv8 int8 convolutions vs esp-nn (real hardware)

`espnn_bench/bench_yolo_espnn.py` runs every conv layer of YOLOv8 (`examples/yolov8.py`) as a TFLite-style int8 conv (NHWC input, OHWI filter,
int32 bias, per-channel requantization) on the board, once as the tinygrad kernel and once as [esp-nn](https://github.com/espressif/esp-nn)'s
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
PYTHONPATH=. DEV=SERIAL+ESP32S3:::port=/dev/cu.usbmodem101 python3 extra/esp32s3/espnn_bench/bench_yolo_espnn.py --imgsz 320
#   --mem auto          tensors in internal SRAM when they fit (default: all in PSRAM, like a deployed YOLO)
#   --dual-core         split work over both cores for both tinygrad and esp-nn
#   --beam 2            BEAM-search the tinygrad kernels on the board
#   --only "k3 s2"      regex over the layer names, to run a subset
#   --json out.json     per-layer results
```

`--dual-core` and `--mem` decide the number of cores and the memory, `,1c` and `sram_max` in `DEV` have no effect here: both sides get the same.

## 5. Benchmark: whole models vs ESP-DL (real hardware)

See [`espdl_bench`](espdl_bench/README.md).

## 6. Benchmark: time, memory and machine code, with a gate against a baseline

`espdl_bench` says how fast whole models are. `bench` says why, if they fit a budget of memory, and if a change made something worse, for a part of
that also without a board. Its targets are four small `int8` kernels (`l1_..`, nothing is downloaded) and the models of `espdl_bench`.

```bash
run="python3 -m extra.esp32s3.bench.run"; export PYTHONPATH=.
# no board: memory, stack, kernels with the vector multiply-add, time to compile
$run check --out base                      # before a change
$run check --out new                       # after it
$run gate --baseline base --current new    # ends with 1 if something is worse
$run diff base new
# on the board
$run run --port /dev/cu.usbmodem101 --profile coexist --kernels l1 face_detect_mnp
$run run --port /dev/cu.usbmodem101 --engine espdl face_detect_mnp       # FLASHES ESP-DL's firmware
$run report
$run calibrate --port /dev/cu.usbmodem101  # only what the board can do at most, run measures that too
# all of it in QEMU, only the times mean nothing. Its flash has 1 MB: the YOLO11n, whose weights stay there, need a board
$run run --port qemu --out qemu
```

The board needs `rpc_firmware` of this checkout, and `run` says so if it has an older one or ESP-DL's. `espdl_bench/bench.py build` makes the images of
both, `--fw extra/esp32s3/espdl_bench/build/tinygrad.bin` flashes ours again. That needs the environment of ESP-IDF (`export.sh`). If it brings a `clang`
of its own, set `CC=/usr/bin/clang`: that one can not compile for this computer. A run waits until nobody else uses the board, for one target at a time.

| profile | intermediates in SRAM | SRAM | PSRAM | code |
|---|---|---|---|---|
| `psram_only` | none, as `espdl_bench` | 32 KB | 8.34 MB | 1 MB |
| `coexist`, for a firmware that also has Wi-Fi or a camera | 64 KB | 96 KB | 4 MB | 512 KB |
| `standalone` | 192 KB | 256 KB | 8.34 MB | 2 MB |

SRAM is `.data` of the program, that has the intermediates, and the stack. PSRAM has the other intermediates, the inputs and outputs, and the weights if
they are not read from flash. ESP-DL gets the same internal memory for its intermediates, or as much of it as is left in one piece, in steps of 16 KB:
its constants and lists are there too, with every profile. The times of all models: [results](espdl_bench/results.md).

**`gate` fails** if a target is over its budget, is wrong, does not compile, is missing or was not measured any more; if a kernel with a sum lost the
vector multiply-add; if other results in the folder are from newer code; and if times are from another clock, or only one of them from QEMU. **It warns**
if the code grew by 15%, the stack or the time to compile by 25%, the median by 5%, and if the firmware is another one. Results are only compared with the
same engine, profile and number of cores, and times to compile with the same `--jobs`.

What the numbers mean:

- **cold**: nothing of the model is in the caches, with ESP-DL it is the first run after the load. The other runs find the inputs in the cache as far as
  they fit.
- **SRAM, PSRAM** of a run: the most that was in use at once, with the stack of the first core. `check` adds up the stack frames instead, a `*` says that
  `alloca` takes some more, in the MobileNetV2 it is 4 KB.
- **GMAC/s**: the values that the kernels add up, nearly all are products. **bound** is what needs the largest part of the time, these products or a memory,
  at the most that the board can do. A small number means that the time goes somewhere else, more than 100% that the data was in the cache. The most is
  for `int8`, `int16` can reach half of it and `float` nearly nothing.
- **`--kernels`** runs a second program with the cycle counter around every kernel, the other times stay as they are. Kernels that take turns to do a row
  each have one line for all of their rows.
- **wrong by**: against the same model on the CPU of this computer. All of it has to be the same, only in DOANet a tensor may be off by 4% of its largest
  value, see [`espdl_bench`](espdl_bench/README.md).

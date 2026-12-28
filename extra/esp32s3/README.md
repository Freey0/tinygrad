# tinygrad ESP32-S3 Backend

tinygrad on the Espressif **ESP32-S3** (dual-core 32-bit Xtensa LX7, single-precision FPU, 128-bit PIE SIMD). A model runs directly on the board, or it is
exported as C. Both ways have the same compiler and the same kernels.

## How a kernel becomes C

There are four decisions, each in one place:

| decision | where | made from |
|---|---|---|
| 1. which values are stored, and as which type | tinygrad's scheduler (`rangeify.py`), `.contiguous()` in the model | the graph (widening casts stage their narrow source when `vector_bytes > 0`) |
| 2. the layout of factors in a sum of products | `layout_store` / `_layout_reduce` (`pm_layout`) in `tinygrad/codegen/rangeify.py` | the strides and sizes of both factors (`Renderer.vector_bytes`) |
| 3. which axes unroll into vectors, tiles, loop order, two cores | `optimize_esp32s3` in `tinygrad/runtime/support/esp32s3.py` | contiguous load/store strides, reduction sizes, data cache size (`DCACHE_BYTES`) |
| 4. sum accumulation, vector instruction selection, regalloc & fusion | `pm_pre_isel`, `pm_lanes` + `pm_isel`, `VectorLinearContext` + `pm_post_regalloc` in `tinygrad/renderer/esp32s3.py` | the unrolled UOp graph, value ranges (`_limits`), `q0..q7` register allocation |

2 creates separate layout-reorder kernels that only depend on weights: for an export and for `TinyJit(f, prune=True)` (section 3) they are pruned and run once. All else works without it.

- `pm_pre_isel` canonicalizes sums and stores before instruction selection. Its rules match one loop, one value or a group of stores, none a whole kernel:
  - It finds sums containing small-integer products (`_extract_widening_mul`) and groups contiguous dot products for `ACCX` (`_work_accx`) and lane-parallel sums for `QACC` (`_work_qacc`) into `("macs", ...)` pseudo-ops that `_emit_macs_step` takes apart into `("sum", ...)`, splitting sums that exceed the 20-bit (`int8`) or 40-bit (`int16`) accumulator bound (`_parts`), keeping an accumulator alive across its reduction loop (`_lower_acc_loop_store` makes a `("qloop", ...)`, `_run_qloop` the loop. Each sum has a number of its own, two sums in a kernel never share one), and fusing bias/rounding/shift/clamp readouts into `QREAD` (`_try_qread_fuse`).
  - It coalesces contiguous 8- or 16-byte stores (`_coalesce_param_stores`, `_lower_single_vst`) into `("vst", n)` pseudo-ops after lifting matching lane operations into shaped vector UOps (`_merged` via `pm_lanes`) and checking vectorizability (`_can_vec`). Bottom-up instruction selection (`pm_isel`) then lowers `("sum", ...)` / `("vst", n)` / `("gather",)` (`_isel_sum_call`) and shaped vector UOps into `PIEOps`: `ACCX`/`QACC` ops (`AZERO`/`AMAC`/`AREAD`, `QZERO`/`QINIT`/`QMAC`/`QSMAC`/`QREAD`/`QREAD_I32`), saturating add/sub (`_isel_sum`, `_isel_limited_sum`), min/max, bitwise ops, masks/`WHERE`, fixed-point shift/clamp (`_isel_fixed_point`), table lookups (`_isel_lookup` via `VLDX` + `VUNZIP16`), widening/narrowing halves (`_isel_halves` via `VZIP8`/`VUNZIP8`/`VUNZIP16`), and aligned/unaligned/guarded loads (`_isel_row`, `_isel_all_known`, `_isel_two_kinds`). A vector that is read lane by lane goes through a local buffer (`_spill_qread`). Where no rule applies, the store remains scalar C.
- Hardware vector arithmetic saturates while tinygrad wraps around: `_isel_sum` only emits `VADDS`/`VSUBS` when `_limits` proves no overflow (or emulates wrapping `int32` add via sign-bit flips), and `_try_qread_fuse` / `_isel_fixed_point` emit `ee.srcmb.{s8,s16}.qacc` (`QREAD`) only when `_stays_bound` proves value bounds fit without wrapping.
- `VectorLinearContext` allocates `q0..q7` (plus `QACC`, `ACCX`, `SAR`) using tinygrad's `ISARenderer` linear-scan register allocator (spilling to 16-byte aligned local buffers). Its `insert_linearized` pass deduplicates `ssai` updates (`_dedup_sar`), folds eligible `WITH_LOAD` instructions with a following `VLD` into `VLD_WITH` (`.ld.incp`/`.ld.ip`), and shares base pointers across loads/stores (`_move_pointers`). `pm_post_regalloc` (`_render_pie`) then emits atomic inline Xtensa PIE assembly (using a hardware `loopgtz` helper `__pie_copy` for partial/unaligned tails and compiling with `-fno-tree-loop-distribute-patterns` so GCC never emits `memcpy`/`memset` across live `q0..q7`).
- Loops whose working set exceeds `DCACHE_BYTES` (`_back_and_forth`) alternate traversal direction to reuse cached tails, using function-local toggles for nested loops and a caller-passed `__turn` flag for outermost loops (no global static state).
- What only an export needs is in `extra/esp32s3`: `export_esp32s3.py` places the buffers in SRAM and PSRAM and writes the C, `row_schedule.py` lets kernels that follow each other take turns to do one row each, and `test_compiler_gate.py` / `special_cases.py` enforce correctness and anti-special-case invariants in QEMU.

## 1. Kernel Inspection & QEMU Execution (No Hardware Needed)

```bash
# Inspect generated C + Xtensa PIE assembly without running
DEV=NULL:ESP32S3 DEBUG=4 python3 -c "from tinygrad import Tensor, dtypes; Tensor.empty(8, 32, dtype=dtypes.int8).matmul(Tensor.empty(8, 32, dtype=dtypes.int8).T, dtype=dtypes.int32).realize()"
```

With `DEBUG=7` the machine code comes after the C, and with `VIZ=1` it is there for each kernel, next to its rewrites. This needs
`xtensa-esp32s3-elf-gcc`. Both also work for an export. In a whole model gcc knows the arguments of every call and makes other code of most kernels
(`r_16_32$constprop$0`): what runs on the board is what `esp32s3_program` prints with `DEBUG=7`.

```bash
DEBUG=7 PYTHONPATH=. python3 extra/esp32s3/export_esp32s3.py --int8                                # each kernel of a model
VIZ=-1 PYTHONPATH=. python3 extra/esp32s3/export_esp32s3.py --int8 && python3 -m tinygrad.viz.cli -q "View Disassembly"
```

### Two renderers

`DEV` selects the renderer, as for the other devices. One more is a class in `ESP32S3Device.renderers` and in a module that `NullDevice.renderers`
searches. A renderer can also set `opt_heuristic` as a `(module, name)` tuple (or `None` to opt out) and `vector_bytes`, which subclasses of
`ESP32S3Renderer` inherit automatically. The name is that of the class without `Renderer`, and for the ESP32-S3 also without `ESP32S3`. For a class
`ESP32S3MinRenderer`:

```bash
DEV=NULL:ESP32S3MIN DEBUG=7 python3 your_script.py                                                 # the code of its kernels
DEV=MOCK+ESP32S3:MIN python3 your_script.py                                                        # in QEMU, or SERIAL+ESP32S3:MIN::port=..
DEV=ESP32S3:MIN PYTHONPATH=. python3 extra/esp32s3/espdl_bench/bench.py check                      # whole models, against the last run
```

A script that exports on the CPU keeps the name with `DEV="CPU;ESP32S3:MIN"`.

### Run the real Xtensa code in QEMU

`DEV=MOCK+ESP32S3` compiles kernels with `xtensa-esp32s3-elf-gcc` and runs the real Xtensa machine code, PIE assembly included, in
[Espressif's QEMU](https://github.com/espressif/qemu) behind the RPC firmware of section 3. CI runs tinygrad's op tests this way.

```bash
python3 $IDF_PATH/tools/idf_tools.py install xtensa-esp-elf qemu-xtensa
DEV=MOCK+ESP32S3 PYTHONPATH=. python3 -m pytest -n5 test/test_tiny.py test/runtime/test_ops.py test/device/esp32s3 \
  test/testextra/test_export_esp32s3.py test/testextra/test_esp32s3_bench.py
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

An ONNX model is exported the same way: `run = OnnxRunner("model.onnx")`, then export `lambda x: run({"input": x})["output"]`.

The export is what `TinyJit(model, prune=True)` captures, without running the model:

- What is the same in each call is calculated once, on the host, and is a weight.
- A Tensor that the model assigns to (a counter, a cache, the state of a stream) stays in the arena from call to call. It starts with the value that it
  has at the export, and a restart of the program sets it back. If the model makes it in its first call, it starts with the value from before that call
  changes it. An error if that is not known: make it in `__init__` then, or call the model once before the export.
- If the model reads a value (`tolist`, `item`), as ONNX models do with the shapes in them, its first call runs on the host, and its state is set back
  after it. What it reads only in this call is the same in the C from then on, so it must not depend on the input.
- A bound `Variable` is an argument of the C function, after the inputs. Give it to `export_esp32s3` like an input.
- An error, as there is no C for it: a model that writes to its input, one that copies between devices, `float16` inputs and outputs (cast them to
  `float`), and a function whose `TinyJit` has captured before.
  Export the function itself then.

Weights that the cache would lose again and again are copied from Flash to the PSRAM arena before the kernel that reads them. With
`CONFIG_SPIRAM_RODATA` all constants are in PSRAM from the start, and the copies compile to nothing.

`int8`/`int16` inputs and outputs must be 16-byte aligned: declare them with `__attribute__((aligned(16)))` or allocate them with
`heap_caps_aligned_alloc(16, ...)`. The SIMD unit reads an unaligned vector from the 16-byte boundary below it without any fault, so the forward
function checks these pointers and traps instead of computing a wrong result. `float`/`int32`/`bool` buffers only need their natural alignment.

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

To run a whole model nearly as its export does, use `TinyJit(f, prune=True)`. With it, tinygrad knows that everything except the inputs stays as it is, and
prepares the kernels in the same way as for an export (`tinygrad/runtime/support/esp32s3.py`): weights get the memory layout that the vector instructions
read. Two things are left to the export. One is what needs all calls in one function: where the buffers are in SRAM and PSRAM, and kernels that take turns
to do a row each. The other is the range of the values in the weights and biases (`_state_bounds`): a direct run makes kernels that are right for any
values, some of them are slower. Do not change a weight after the second call, the kernels may read a copy of it.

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

## 4. Benchmark: whole models vs ESP-DL, and what a change of the compiler does to them

See [`espdl_bench`](espdl_bench/README.md). `bench.py check` needs no board.

## 5. MLPerf Tiny

[`mlperf_tiny.py`](mlperf_tiny/mlperf_tiny.py) makes a firmware from each of five reference models of MLPerf Tiny (speech, images, sound) and lets the
official test program run against it, on a board or in QEMU. For the sixth, the streaming wakeword, it calculates only the accuracy: its official test
needs more hardware.

```bash
PYTHONPATH=. python3 extra/esp32s3/mlperf_tiny/mlperf_tiny.py --help
PYTHONPATH=. python3 extra/esp32s3/mlperf_tiny/submission.py --help    # what a submission wants, from the results of a board
```

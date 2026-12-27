# tinygrad ESP32-S3 Backend

tinygrad on the Espressif **ESP32-S3** (dual-core 32-bit Xtensa LX7, single-precision FPU, 128-bit PIE SIMD). A model runs directly on the board, or it is
exported as C. Both ways have the same compiler and the same kernels.

## How a kernel becomes C

There are five decisions, each in one place:

| decision | where | made from |
|---|---|---|
| 1. which values are stored, and as which type | tinygrad's scheduler, `.contiguous()` in the model | the graph |
| 2. which axis has the vectors | `lane_axes`, `split_lane` in `tinygrad/runtime/support/esp32s3.py` | the order of the output and of both factors in memory |
| 3. the layout of the weights, and how many products fit in a sum | `lay_out`, `state_bounds` in `tinygrad/runtime/support/esp32s3.py` | the axis of 2, the values of the weights |
| 4. the order of the loops, tiles, two cores | `optimize_esp32s3` in `tinygrad/runtime/support/esp32s3.py` | the axis of 2, the size of the cache |
| 5. the instructions | the rules `pm_store` and `pm_vector` in the renderer | all of the above |

3 needs to know which data never changes. This is known for an export and for `TinyJit(f, prune=True)` (section 3). All else works without it.

- `pm_store` lowers a store for 16 `int8` values at a time, or 8 with `int16`: `_vector` and its rules `pm_vector` select an instruction for every
  operation. An instruction (`PIEOps`) is a UOp whose value is a vector register. tinygrad's register allocator gives it a real one, as for x86
  (`ISARenderer`), and the function with the name of the instruction, like `_vlut` for `VLUT`, writes it as inline assembly. Where there is no
  instruction for something, the store stays as it is, and is scalar code.
- The instructions saturate, tinygrad's operations wrap around. So a vector stands for the values of an expression cut to the range of its type, and a rule
  that needs the exact ones asks `ctx.fits()` first.
- A sum of products that is shifted and stored as `int8` or `int16` is in QACC (`_emit_sum`). It has a sum for each of the 16 values, but of only 20
  bits, or 8 of 40 bits, and each step saturates. If the range of the values, or the weights (`_fitting_cuts` in decision 3), do not say that a sum fits,
  `_split_off` stores its high bits in pieces, and `QJOIN` adds these up. What decision 3 says is only true for the order in which the weights are in
  memory.
- An exact `int32` sum of products (`_exact_sum`) can be in ACCX, that has one sum of 40 bits: one instruction multiplies two rows that are consecutive
  in memory, and the loops around it are tinygrad's.
- There is one QACC and one ACCX, so a kernel with more than one store has no vector code.
- A condition that is the same for the whole vector, like the padding of an image, is a branch (`VectorContext.when`): a loop with one step or none. It
  is never left out: outside of it, the index can be outside of the buffer.
- What only an export needs is in `extra/esp32s3`: `export_esp32s3.py` places the buffers in SRAM and PSRAM and writes the C, `row_schedule.py` lets kernels
  that follow each other take turns to do one row each.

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
searches. A renderer can also set `opt_heuristic` and `model_preparer` as `(module, name)` tuples (or `None` to opt out), which subclasses of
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

To run a whole model as fast as its export, use `TinyJit(f, prune=True)`. With it, tinygrad knows that everything except the inputs stays as it is, and
prepares the kernels in the same way as for an export (`tinygrad/runtime/support/esp32s3.py`): weights get the memory layout that the vector instructions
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

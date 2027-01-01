# Benchmark: whole models, tinygrad vs ESP-DL

Runs the models that [ESP-DL](https://github.com/espressif/esp-dl) ships for the ESP32-S3 (YOLO11n, YOLO26n, ESPDet, MobileNetV2, face recognition,
DOANet, ..) on an ESP32-S3 N8R8, once with ESP-DL and once as the C that `export_esp32s3.py` writes. There are also four small `int8` kernels (`l1_..`),
only for tinygrad, nothing is downloaded for them.

- `bench.py` is the only command: it builds the firmwares, compiles the models, runs them on the board and prints the tables.
- `audit.py` reads from the machine code how much memory and stack a program needs and which kernels use the vector multiply-add. It has the budgets.
- `calibrate.py` measures what the board can do at most.
- `results.md` has what was measured so far, next to ESP-DL.
- `times.jsonl` has the times of tinygrad over the commits. `run` compares with them.
- [`memory_wall.py`](../memory_wall/memory_wall.py) uses `bench.py` for the four networks of a paper that has measured them on an ESP32-S3 too.
- `espdl_to_tinygrad.py` reads an `.espdl` file and says in plain tinygrad what its operators mean. The weights and the integer arithmetic are the same,
  so the outputs have to be the same, and the table says whether they are. It is not written to suit the backend: getting this fast is the compiler's
  work.
- `firmware_espdl` runs any model with ESP-DL, it gets the model over the serial port: `rpc_firmware/main/tinygrad_rpc.c` plus the commands to load,
  set, run and get. For tinygrad it is `rpc_firmware` as it is, and the runtime of tinygrad (`ops_esp32s3.py`) loads an exported model as one program,
  so there is one firmware for all models. Both have the board settings in `sdkconfig.board`.

Both sides run the whole model in one call that the chip times, with the same input. Their tensors are all in PSRAM (ESP-DL's default) unless `--profile`
says something else, the weights are where ESP-DL's own components have them: in flash for the YOLO11n models, copied to PSRAM for the others. With
tinygrad these others are not in flash at all: they go to PSRAM over USB, which takes 1.4 s/MB instead of 8.7. The code of a model always runs from
flash, also if it is small enough for the internal memory.

DOANet is the exception to "the same": a large part of it is float, and the last bit of a softmax already changes its output. In the emulator it is up to
71 away from ESP-DL, the values go up to about 9400, and so is the same translation on a PC: a tensor may be off by 4% of its largest value. It is also
the only streaming model: what it keeps for its next run goes in and out of `model_forward` as extra tensors, and `bench.py` swaps them after each run.

## After a change of the compiler, no board needed

```bash
export PYTHONPATH=.; bench=extra/esp32s3/espdl_bench/bench.py
python3 $bench check --jobs 5                  # all models, about two minutes. Or regexes over the names: check l1 yolo11n_320
python3 $bench check --profile coexist l1      # with another budget of memory
```

It exports the models, compiles them and compares with the last `run`: whether the C is the same, the size of the code, the memory and the stack that it
needs, and how many of the kernels with a sum use the vector multiply-add. What changed is `before -> now`. It ends with 1 if a model does not compile or
needs more than its budget. The last line has the arguments to measure the models that changed. The new C is in `build/<model>_1core/check`, the one of
the last run in `build/<model>_1core/model`. With `PARALLEL=0` it starts no other processes for this, and `--jobs` does nothing.

For the difference kernel by kernel, record with the old code and replay with the new one, with tinygrad's own tool:

```bash
export CACHEDB=/tmp/replay.db                                                                 # a new file each time
CAPTURE_PROCESS_REPLAY=1 python3 $bench check face_detect                                     # in the checkout with the old code
ASSERT_PROCESS_REPLAY=0 python3 test/external/process_replay/process_replay.py                # in the one with the new code
```

It starts with the graph of each kernel. A change of the scheduler, the layout of the weights (`prepare_model`), `row_schedule.py` or the C around the
kernels is before or after that: only `check` sees it.

## On the board

ESP-DL and the models are downloaded, both from the release that `bench.py` names (DOANet is newer, its model is from a later commit). `build` and
whatever flashes need the environment of ESP-IDF >= 5.4 (`export.sh`). If that brings a `clang` of its own, set `CC=/usr/bin/clang`: that one can not
compile for this computer.

```bash
python3 $bench build                                                          # both firmwares, again after a change of rpc_firmware
python3 $bench run --port /dev/cu.usbmodem101 yolo11n_320 face_detect         # without names: all models
python3 $bench report
python3 $bench calibrate --port /dev/cu.usbmodem101                           # only what the board can do at most, run measures that too: products
                                                                              # by type, and each memory
#   --only tinygrad     one side, after a change of the compiler: what was measured with ESP-DL stays
#   --cores 2           both cores for both sides (default: one, like the times that Espressif publishes)
#   --profile           how much memory a model may use, see below
#   --kernels           also the time of each kernel, from a second program with the cycle counter around every one
#   --save              the times of tinygrad are added to times.jsonl
python3 $bench run --port qemu face_detect_mnp                                # tinygrad's side in QEMU, only the times mean nothing. Its flash
                                                                              # has 1 MB: the YOLO11n, whose weights stay there, need a board
```

`run` overwrites what is on the board. It asks the board which firmware it has, and flashes only if it is another one: after a run with ESP-DL, after
somebody else used the board, or if the chip does not answer. It compiles the models first. Several `run` at the same time, also from different
checkouts, take turns: each waits before each model until the board is free (see "Sharing the board" in [../README.md](../README.md)). A chip that says
nothing for 30 s has crashed, the model counts as failed and the next one starts with a flash.

`run` ends with 1 if a model takes more than 1.1 times as long as its last line in `times.jsonl` says, so the hardware job of the CI fails too. Only one core
with `psram_only` has saved times. After a change that makes models faster, or slower for a good reason, measure them with `--save` from a clean checkout
and commit the new lines: a model that is never saved again could lose all it has gained before this says something. Nothing is taken out of the file.

| profile | intermediates in SRAM | SRAM | PSRAM | code |
|---|---|---|---|---|
| `psram_only` | none | 32 KB | 8.34 MB | 1 MB |
| `coexist`, for a firmware that also has Wi-Fi or a camera | 64 KB | 96 KB | 4 MB | 512 KB |
| `standalone` | 192 KB | 256 KB | 8.34 MB | 2 MB |

SRAM is `.data` of the program, that has the intermediates, and the stack. PSRAM has the other intermediates, the inputs and outputs, and the weights if
they are not read from flash. ESP-DL gets the same internal memory for its intermediates, or as much of it as is left in one piece, in steps of 16 KB:
its constants and lists are there too, with every profile. The results of each profile and number of cores are kept apart, and those of QEMU.

What the numbers mean:

- **cold**: nothing of the model is in the caches, with ESP-DL it is the first run after the load. The other runs find the inputs in the cache as far as
  they fit, the fastest of them is the time in the report.
- **SRAM, PSRAM** of a run: the most that was in use at once, with the stack of the first core. `check` adds up the stack frames instead, a `*` says that
  `alloca` takes some more, in the MobileNetV2 it is 4 KB.
- **/ saved**: the time as a part of the last one in `times.jsonl`. The same program differs by about 0.1%.
- **wrong by**: tinygrad against the same model on the CPU of this computer. The report compares the outputs of both engines.
- **GMAC/s**: the values that the kernels add up, nearly all are products. Kernels that take turns to do a row each have one line for all of their rows.
- **bound**: what needs the largest part of the time at least, these products or a memory, at the most that the board can do. A small number means that the
  time goes somewhere else, also to calculate what is no sum. `int8`, `int16` and `float` have their own speed. The traffic of PSRAM and flash is
  calculated from what the loops access, with a cache of 64 KB that forgets first what came first: what is there already is not loaded again, and what was
  written goes back later. That is no exact copy of the chip, so a few kernels are over 100%.

To keep the times over many commits set `BENCHMARK_LOG` and `INFLUXDB_HOST`, see `extra/bench_log.py`.

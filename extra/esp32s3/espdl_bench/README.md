# Benchmark: whole models, tinygrad vs ESP-DL

Runs the models that [ESP-DL](https://github.com/espressif/esp-dl) ships for the ESP32-S3 (YOLO11n, YOLO26n, ESPDet, MobileNetV2, face recognition,
DOANet, ..) on an ESP32-S3 N8R8, once with ESP-DL and once as the C that `export_esp32s3.py` writes.

- `bench.py` builds the firmwares and the programs, runs them on the board and prints the table.
- `results.md` has what was measured so far.
- `espdl_to_tinygrad.py` reads an `.espdl` file and says in plain tinygrad what its operators mean. The weights and the integer arithmetic are the same,
  so the outputs have to be the same, and the table says whether they are. It is not written to suit the backend: getting this fast is the compiler's
  work.
- `firmware_espdl` runs any model with ESP-DL, it gets the model over the serial port: `rpc_firmware/main/tinygrad_rpc.c` plus the commands to load,
  set, run and get. For tinygrad it is `rpc_firmware` as it is, and the runtime of tinygrad (`ops_esp32s3.py`) loads an exported model as one program,
  so there is one firmware for all models. Both have the board settings in `sdkconfig.board`.

Both sides run the whole model in one call that the chip times, with the same input. Their tensors are all in PSRAM (ESP-DL's default, `sram_budget=0`
here), the weights are where ESP-DL's own components have them: in flash for the YOLO11n models, copied to PSRAM for the others. With tinygrad these
others are not in flash at all: they go to PSRAM over USB, which takes 1.4 s/MB instead of 8.7. The code of a model always runs from flash, also if it is
small enough for the internal memory.

DOANet is the exception to "the same": a large part of it is float, and the last bit of a softmax already changes its output. In the emulator it is up to
71 away from ESP-DL, the values go up to about 9400, and so is the same translation on a PC. It is also the only streaming model: what it keeps for its
next run goes in and out of `model_forward` as extra tensors, and `bench.py` swaps them after each run.

ESP-DL and the models are downloaded, both from the release that `bench.py` names (DOANet is newer, its model is from a later commit).
In the environment of ESP-IDF >= 5.4 (`export.sh`), from the root of the repo:

```bash
PYTHONPATH=. python3 extra/esp32s3/espdl_bench/bench.py build yolo11n_320 face_detect   # regexes over the names, without one: all models
PYTHONPATH=. python3 extra/esp32s3/espdl_bench/bench.py run --port /dev/cu.usbmodem101 yolo11n_320 face_detect
PYTHONPATH=. python3 extra/esp32s3/espdl_bench/bench.py report
#   --cores 2           both cores for both sides (default: one, like the times that Espressif publishes)
#   --only tinygrad     build and run one side, after a change of the compiler: what was measured with ESP-DL stays
```

After a change of the compiler, `check` says without the board and in about a minute what it did to the models. It needs no ESP-IDF:

```bash
PYTHONPATH=. python3 extra/esp32s3/espdl_bench/bench.py check --jobs 5
```

It exports them again and compares the C with the last `build`: whether it is the same, how many of the kernels with a sum use the vector multiply-add,
how much PSRAM the model needs and whether that fits. The last line has the arguments to build the models that changed and fit, only these have to be
measured again. The new C is in `build/<model>_1core/check`, the one of the last build in `build/<model>_1core/model`.

`run` overwrites what is on the board. It asks the board which firmware it has, and flashes only if it is another one: after a run with ESP-DL, after
somebody else used the board, or if the chip does not answer. Several `run` at the same time, also from different checkouts, take turns: each waits before
each model until the board is free (see "Sharing the board" in [../README.md](../README.md)). A chip that says nothing for 30 s has crashed, the model
counts as failed and the next one starts with a flash.

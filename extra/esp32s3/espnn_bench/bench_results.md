# ESP32-S3 YOLOv8n int8 conv benchmark: tinygrad vs esp-nn

One row per optimization commit, measured on the board with `bench_yolo_espnn.py` (see section 4 of the [README](../README.md)).

Setup: YOLOv8n @ 320x320, all 63 conv layers (40 shapes, 1.093 GMAC), int8 TFLite-style conv with per-channel requantization,
ESP32-S3 at 240 MHz, one core for both, every tensor in PSRAM (`--mem psram`), tinygrad `BEAM=0` (default heuristics),
esp-nn 1.6.0 (`CONFIG_NN_OPTIMIZED`, bit-exact requant). Times are the sum over all layers of the fastest of 5 calls after the first.
`gap` = tinygrad time / esp-nn time. `diff` = max |tinygrad output - TFLite reference| (esp-nn is 0 on every row).

| step | change | tinygrad ms | esp-nn ms | gap | 1x1 convs ms (gap) | 3x3 convs ms (gap) | diff |
|---|---|---|---|---|---|---|---|
| 0 | baseline (benchmark added) | 11679 | 1435 | 8.14x | 1774 (6.71x) | 9906 (8.46x) | 1 |
| 1 | round() lowered to the FPU (`__esp32s3_rintf`) | 10278 | 1435 | 7.16x | 1222 (4.63x) | 9057 (7.74x) | 1 |
| 2 | constant pad value folded into the gated vector load (no per-lane select) | 9096 | 1435 | 6.34x | 1222 (4.63x) | 7874 (6.73x) | 1 |
| 3 | heuristic: 3x3 convs get K unrolled to 8 chunks and a 16-channel x 2x2-pixel output tile | 4854 | 1435 | 3.38x | 1222 (4.63x) | 3632 (3.10x) | 1 |
| 4 | gated int8 vectors feed ee.vld.128.ip through a pointer select (data or a pad-value block), no stack copy | 4706 | 1435 | 3.28x | 1222 (4.63x) | 3484 (2.98x) | 1 |
| 5 | an unrolled ACCX sum over contiguous int8 vectors is one asm chain: each MAC loads the next vector (ee.vmulas.s8.accx.ld.ip) | 4221 | 1435 | 2.94x | 1214 (4.60x) | 3006 (2.57x) | 1 |
| 6 | chains sharing an operand of <= 6 vectors load it into q2..q7 once; each MAC is one ee.vmulas.s8.accx.ld.ip | 4139 | 1435 | 2.88x | 1214 (4.60x) | 2924 (2.50x) | 1 |
| 7 | a held chain adds into its int32 accumulator in ACCX (ee.zero.accx + wur.accx_0 ... rur.accx_0), no C load/add/store | 4098 | 1435 | 2.86x | 1214 (4.60x) | 2884 (2.46x) | 1 |
| 8 | int8 requantization (round, + zero point, clip, cast) is one FPU add of 1.5*2^23, `rfr`, `max` and `clamps`: no float clip, no copysign through the stack | 3648 | 1435 | 2.54x | 1044 (3.95x) | 2604 (2.22x) | 1 |
| 9 | an unrolled K step of a register accumulator held in ACCX is one asm chain adding into ACCX (2 instructions per MAC, no load-use stalls), not a load-load-MAC per vector | 3538 | 1435 | 2.47x | 933 (3.53x) | 2604 (2.23x) | 1 |
| 10 | heuristic: when the weights (the operand only the innermost output loop indexes) exceed 32 KB, that loop is tiled (a LOOP split) and the tile loop hoisted outermost, so each weight tile is read from PSRAM once | 2581 | 1435 | 1.80x | 502 (1.90x) | 2079 (1.78x) | 1 |
| 11 | 3x3 convs: an output's whole window (K, then the kx and ky taps, up to 72 MACs) is unrolled into ACCX, one asm chain per tap; an edge tap whose pad select negates the load's gate (`x<1` vs `0<x`) is a gated pointer too, not a per-lane select. (Step 10's 20x20x128 -> 10x10x256 k3s2 went 143 -> 75 ms, not 42 as its commit says.) | 1980 | 1435 | 1.38x | 502 (1.90x) | 1478 (1.26x) | 1 |
| 12 | heuristic, 1x1 convs: at most 6 K vectors are unrolled with 16 output channels, so the input vectors are held in q registers for 16 one-instruction-per-MAC chains; more K is unrolled up to 16 vectors | 1849 | 1435 | 1.29x | 371 (1.40x) | 1478 (1.26x) | 1 |
| 13 | int8 requantization rounds with `round.s` (half to even, saturating) and `clamps`, not an FPU add, `rfr` and `max` | 1767 | 1435 | 1.23x | 336 (1.27x) | 1431 (1.22x) | 1 |
| 14 | sums over the same vectors of one operand are one group: at most 6 of the shared vectors are held in q2..q7 and multiplied with every row in one hardware loop, one instruction per MAC (it loads two vectors ahead, so no load-use stall), sums in 64-bit slots by `ee.ld/st.accx`. An output's loads go right before its requantization; int32/float loads and int8 stores are not merged into vectors | 1741 | 1435 | 1.21x | 317 (1.20x) | 1425 (1.22x) | 1 |
| 15 | heuristic: 1x1 and 3x3 convs alike unroll K, then the kx and ky taps, to at most 24 vectors, with 16 output channels, so all of them run as step 14's groups (an accumulator is loaded and stored once per 6 MACs, not every operand streamed). Faster than esp-nn from here on | 1323 | 1435 | 0.92x | 262 (0.99x) | 1061 (0.91x) | 1 |
| 16 | the first layer (3x3 over 3 channels, 27 values: no 16-byte vector in it, so it was scalar code) is unrolled and packed: the window's values into 2 zero-padded vectors per pixel, the filters into aligned rows once per call, then one group of 16 rows. 413 -> 50 ms (esp-nn 44) | 959 | 1435 | 0.67x | 262 (0.99x) | 697 (0.60x) | 1 |
| 17 | fix: only int8 operands that are consecutive along K get step 15's 16 outputs and 24 vectors. A plain `A@B` gathers its columns, its code had grown until the board had no memory for it (8x256 @ 256x32: oom). No change for YOLO; 9 int8/int16 matmuls and 3 OIHW convs are 1.05x to 12x faster than at step 11 | 959 | 1435 | 0.67x | 262 (0.99x) | 697 (0.60x) | 1 |
| 18 | the rows and vectors unrolled around a WMMA are merged into it before expansion, and the renderer lowers it as a whole, instead of finding the groups again in the linearized kernel. No change in speed; the largest kernel has 507 steps instead of 3587, all 40 shapes compile in 67 s instead of 114 s. esp-nn is faster in this row because of its scratch buffer, see below | 958 | 1035 | 0.93x | 262 (1.03x) | 696 (0.89x) | 1 |
| 19 | first-principles cleanup: generic `Ops.TRUNC` UOp decomp, on-demand helpers (zero prelude on simple kernels), drop host `.so` simulator and `hoist_loads`, slim RPC firmware, and enable native dual-core (`gidx0`) | 948 | 1035 | 0.92x | 255 (1.00x) | 693 (0.89x) | 1 |
| 19 (2 cores) | same code with `--dual-core` (2 cores for both tinygrad via `gidx0` and esp-nn) | 587 | 662 | 0.89x | 167 (0.92x) | 420 (0.87x) | 1 |
| 20 | PIE lowering, operand access and scheduling as pattern matchers (aed8d1693). No change in speed: its parent (5f07c6673), run before and after it, takes 947 ms too, no layer differs by more than 0.1% | 947 | 1035 | 0.92x | 255 (1.00x) | 693 (0.89x) | 1 |
| 20 (2 cores) | same code with `--dual-core`; the parent takes 584 and 586 ms | 584 | 656 | 0.89x | 167 (0.92x) | 417 (0.88x) | 1 |
| 21 | pad blocks and packed weights are filled by plain UOp loops instead of two C helpers. No change in speed: its parent (e9a6b45f5) takes 947 ms, single layers move by -0.5% to +0.9% | 948 | 1035 | 0.92x | 255 (1.00x) | 694 (0.89x) | 1 |
| 21 (2 cores) | same code with `--dual-core`; the parent takes 586 ms | 584 | 657 | 0.89x | 167 (0.92x) | 417 (0.88x) | 1 |
| 22 | the state of 3ff2fac72: one compile path for export and direct runs, one kind of dot product, loops that go back and forth, sums that saturate. Measured once after all of these, not for each | 926 | 1035 | 0.89x | 249 (0.98x) | 677 (0.87x) | 1 |

The esp-nn time depends on where its scratch buffer is: 1035 ms with the buffer in internal RAM for all 40 shapes (`mem/s` ends in `/I`, step 18),
1486 ms on the same board and firmware when the internal RAM is taken and it goes to PSRAM (`/P`). The 1435 ms of steps 0 to 17 is most likely the
second case, so compare with step 18: tinygrad is 7% faster than esp-nn over all layers, 11% faster on 3x3 convs and 3% slower on 1x1 convs.

BEAM=2 checkpoints (same setup with `--beam 2`, `IGNORE_BEAM_CACHE=1`; search time is the whole 40-shape run on the board):

| after step | tinygrad ms | esp-nn ms | gap | 1x1 convs ms (gap) | 3x3 convs ms (gap) | diff | BEAM search |
|---|---|---|---|---|---|---|---|
| 2, BEAM fixed (sampled timing, parallel Xtensa compile) | 3396 | 1435 | 2.37x | 706 (2.67x) | 2690 (2.30x) | 1 | 18 min |

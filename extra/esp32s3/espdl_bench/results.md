# Results on the board

ESP32-S3 N8R8 (revision v0.2) at 240 MHz, ESP-IDF 5.5.7. How it is measured: [README.md](README.md). A time is one whole run of the model, the fastest
of 5 after the first. `published` is what Espressif gives for the model.

## ESP-DL 3.3.17, one core (2026-12-23)

`outputs`: against `espdl_to_tinygrad.py` on a PC, with the same input.

| model | published ms | ESP-DL ms | / published | PSRAM MB | outputs |
|---|---|---|---|---|---|
| human_face_detect_msr_s8_v1 | 32.5 | 30.9 | 0.95x | 0.24 | same |
| human_face_detect_mnp_s8_v1 | 5.9 | 5.2 | 0.87x | 0.17 | same |
| person_reid_feat_osn_s8_v1 | 102.5 | 94.7 | 0.92x | 0.45 | same |
| pedestrian_detect_pico_s8_v1 | 113.3 | 107.6 | 0.95x | 0.93 | same |
| espdet_pico_224_224_face | 129.4 | 123.8 | 0.96x | 0.74 | same |
| espdet_pico_416_416_face | 422.1 | 415.5 | 0.98x | 1.62 | same |
| espdet_pico_224_224_cat | 120.3 | 115.0 | 0.96x | 0.76 | same |
| espdet_pico_416_416_cat | 418.4 | 411.7 | 0.98x | 1.62 | same |
| espdet_pico_224_224_dog | 121.0 | 115.7 | 0.96x | 0.76 | same |
| espdet_pico_416_416_dog | 422.7 | 415.9 | 0.98x | 1.62 | same |
| espdet_pico_224_224_hand | 120.1 | 114.7 | 0.95x | 0.76 | same |
| mobilenetv2_0_5_128_128_gesture | 69.2 | 65.2 | 0.94x | 1.02 | same |
| human_face_feat_mfn_s8_v1 | 252.1 | 246.1 | 0.98x | 2.10 | same |
| human_face_feat_mbf_s8_v1 | 464.7 | 457.8 | 0.99x | 4.31 | same |
| imagenet_cls_mobilenetv2_s8_v1 | 437.9 | 426.0 | 0.97x | 5.27 | same |
| coco_detect_yolo11n_320_s8_v1 | 961.5 | 951.2 | 0.99x | 1.10 | same |
| coco_detect_yolo11n_s8_v1 | 3906.3 | 3890.4 | 1.00x | 4.37 | same |
| coco_pose_yolo11n_pose_s8_v1 | 4422.9 | 4361.2 | 0.99x | 4.18 | same |
| coco_pose_yolo11n_pose_s8_v2 | 4371.2 | 4420.3 | 1.01x | 4.18 | same |
| coco_seg_yolo11n_seg_s8_v1 | 4993.4 | 4980.2 | 1.00x | 6.02 | same |
| yolo26n_512_s8_s3 | 2348.2 | 2336.6 | 1.00x | 5.58 | same |
| yolo26n_640_s8_s3 | 3792.9 | 3777.2 | 1.00x | 7.06 | same |
| doanet_int16_no_stft_streaming_mf1536 | 343.5 | 358.6 | 1.04x | 4.28 | 230 of 3240 differ, by at most 2 (float) |

The weights of YOLO26n have to be in PSRAM, as in Espressif's example. Read from flash, the two models take 2760.6 and 4432.2 ms.

## ESP-DL on two cores: not used for the comparison

With the same input, `human_face_feat_mfn` gave a different output in every run on two cores, and always the same one on one core. The large models are
slower on two cores. Three times a two-core test stopped, at least once because the chip had restarted. The cause is not known.
`outputs`: one run on two cores against one core.

| model | 1 core ms | 2 cores ms | outputs |
|---|---|---|---|
| human_face_detect_msr_s8_v1 | 30.9 | 23.3 | same |
| human_face_detect_mnp_s8_v1 | 5.2 | 4.7 | same |
| person_reid_feat_osn_s8_v1 | 94.7 | 76.7 | same |
| pedestrian_detect_pico_s8_v1 | 107.6 | 88.0 | same |
| espdet_pico_224_224_face | 123.8 | 106.1 | same |
| espdet_pico_416_416_face | 415.5 | 352.1 | same |
| espdet_pico_224_224_cat | 115.0 | 97.8 | same |
| espdet_pico_416_416_cat | 411.7 | 348.4 | same |
| espdet_pico_224_224_dog | 115.7 | 98.6 | same |
| espdet_pico_416_416_dog | 415.9 | 352.6 | same |
| espdet_pico_224_224_hand | 114.7 | 97.6 | same |
| mobilenetv2_0_5_128_128_gesture | 65.2 | 53.9 | same |
| human_face_feat_mfn_s8_v1 | 246.1 | 220.4 | 254 of 512 differ, by at most 2 |
| human_face_feat_mbf_s8_v1 | 457.8 | 371.6 | 412 of 512 differ, by at most 7 |
| imagenet_cls_mobilenetv2_s8_v1 | 426.0 | 375.0 | same |
| coco_detect_yolo11n_320_s8_v1 | 951.2 | 888.4 | same |
| coco_detect_yolo11n_s8_v1 | 3890.4 | 5300.0 | 38 of 1209600 differ, by at most 1 |
| coco_pose_yolo11n_pose_s8_v1 | 4361.2 | 5346.9 | 1 of 974400 differ, by at most 1 |
| coco_pose_yolo11n_pose_s8_v2 | 4420.3 | 5342.1 | 15 of 974400 differ, by at most 2 |
| coco_seg_yolo11n_seg_s8_v1 | 4980.2 | 6184.8 | 115 of 2297600 differ, by at most 2 |
| doanet_int16_no_stft_streaming_mf1536 | 358.6 | 382.9 | same |

YOLO26n is not in this table: on two cores it was only measured with the weights in flash (640: 5405.5 ms, 66908 of 705600 output values differ).

## tinygrad at 932de049a, one core, BEAM=0 (2026-12-23)

`outputs`: against ESP-DL on the board. PSRAM: ESP-DL / tinygrad, the board has 8.39 MB. `vector`: how many of the kernels with a sum use the vector
multiply-add. Six models were measured at e9a6b45f5, both commits give the same C for them: espdet_pico_*_face, espdet_pico_*_cat, pedestrian_detect
and person_reid.

| model | ESP-DL ms | tinygrad ms | tinygrad / ESP-DL | PSRAM MB | vector | outputs |
|---|---|---|---|---|---|---|
| human_face_detect_msr_s8_v1 | 30.9 | 243.2 | 7.9x | 0.24 / 0.71 | 1 of 31 | same |
| human_face_detect_mnp_s8_v1 | 5.2 | 61.5 | 11.9x | 0.17 / 0.33 | 1 of 15 | same |
| person_reid_feat_osn_s8_v1 | 94.7 | 1599.3 | 16.9x | 0.45 / 1.19 | 0 of 53 | same |
| pedestrian_detect_pico_s8_v1 | 107.6 | 2576.0 | 23.9x | 0.93 / 2.98 | 0 of 75 | same |
| espdet_pico_224_224_face | 123.8 | 2637.3 | 21.3x | 0.74 / 2.15 | 9 of 92 | same |
| espdet_pico_416_416_face | 415.5 | 8497.5 | 20.5x | 1.62 / 6.48 | 9 of 91 | same |
| espdet_pico_224_224_cat | 115.0 | 2467.6 | 21.5x | 0.76 / 2.17 | 9 of 92 | same |
| espdet_pico_416_416_cat | 411.7 | 8698.2 | 21.1x | 1.62 / 6.48 | 8 of 90 | same |
| espdet_pico_224_224_dog | 115.7 | 2579.7 | 22.3x | 0.76 / 2.17 | 8 of 91 | same |
| espdet_pico_416_416_dog | 415.9 | 8670.6 | 20.8x | 1.62 / 6.48 | 8 of 92 | same |
| espdet_pico_224_224_hand | 114.7 | 2525.9 | 22.0x | 0.76 / 2.17 | 8 of 90 | same |
| mobilenetv2_0_5_128_128_gesture | 65.2 | 1174.7 | 18.0x | 1.02 / 1.86 | 0 of 44 | same |
| human_face_feat_mfn_s8_v1 | 246.1 | 7917.1 | 32.2x | 2.10 / 4.51 | 0 of 34 | same |
| human_face_feat_mbf_s8_v1 | 457.8 | 15840.0 | 34.6x | 4.31 / 8.32 | 0 of 35 | same |
| imagenet_cls_mobilenetv2_s8_v1 | 426.0 | does not fit | - | 5.27 / 10.02 | 0 of 43 | - |
| coco_detect_yolo11n_320_s8_v1 | 951.2 | 28748.8 | 30.2x | 1.10 / 2.66 | 9 of 77 | same |
| coco_detect_yolo11n_s8_v1 | 3890.4 | does not fit | - | 4.37 / 10.63 | 9 of 73 | - |
| coco_pose_yolo11n_pose_s8_v1 | 4361.2 | does not fit | - | 4.18 / 10.40 | 8 of 85 | - |
| coco_pose_yolo11n_pose_s8_v2 | 4420.3 | does not fit | - | 4.18 / 10.40 | 9 of 88 | - |
| coco_seg_yolo11n_seg_s8_v1 | 4980.2 | does not fit | - | 6.02 / 23.72 | 8 of 87 | - |
| yolo26n_512_s8_s3 | 2336.6 | does not fit | - | 5.58 / 9.89 | 11 of 86 | - |
| yolo26n_640_s8_s3 | 3777.2 | does not fit | - | 7.06 / 13.86 | 11 of 86 | - |
| doanet_int16_no_stft_streaming_mf1536 | 358.6 | 3489.6 | 9.7x | 4.28 / 4.25 | 0 of 52 | 91 of 3240 differ, by at most 3 (float) |

Most convolutions do not use the vector instructions. The backend finds int8 products after a cast to int32, but not when the padding is between the cast
and the product, and not when the result of the layer before was stored as int32. That also takes 4 times the memory.

## Steps of the compiler since 932de049a, one core, BEAM=0

ms on the board, the outputs are the same as ESP-DL's. `-`: not measured at that step.

| step | mnp | person_reid | espdet_pico_224_224_cat | yolo11n_320 | faster than ESP-DL |
|---|---|---|---|---|---|
| ESP-DL | 5.2 | 94.7 | 115.0 | 951.2 | |
| 932de049a | 61.5 | 1599.3 | 2467.6 | 28748.8 | 0 of 23 |
| the source of a widening cast is stored, not its result: int8 between two layers, not int32 | 12.0 | - | 817.5 | - | 0 |
| the cast to int32 goes outside the pad: conv(x.int(), padding=1) uses the vector multiply-add | 12.0 | 770.0 | 664.0 | 19796.6 | 0 |
| the exporter stores the weights in the order in which their kernel reads them, if that lets it use the vector multiply-add | 12.0 | 770.4 | 521.2 | 2538.7 | 0 |
| the scheduler's own buffers: narrow also behind a pool or a concat, and in the axis order of what they read (NHWC stays NHWC) | 12.0 | 770.4 | 472.1 | 2054.4 | 0 |
| 16 output channels at a time in QACC, if the exporter can prove from the weights that 20 bits are enough: depthwise, 1x1 and 3x3 convs | 7.0 | 505.4 | 126.7 | 1272.2 | 0 |
| all int8 operations 16 values at a time (concat, sum, PReLU, table, max pool), 20-bit sums that are too small are done in pieces, and the output channels of a conv are stored where its input channels were | **3.9** | **84.6** | 117.7 | 1031.6 | 8 |
| convs that are fused with other work: one part of a concat, an input that is calculated in the same kernel, data times data; the exporter stores floats that a matmul would calculate again for every read (quantized softmax) | **3.9** | **84.6** | **95.0** | **881.0** | 12 |
| output channels that are no multiple of 16 (24, 51, 10): the last vector is written in part, the exporter pads weights and biases; a concat whose parts start inside a vector is done one part at a time | **3.9** | **84.7** | **94.6** | **883.0** | 14 |
| the table of an activation is done in the kernel of the conv before it, one buffer less; the arena is packed in the best of four orders | **3.9** | **84.6** | **95.3** | **792.2** | 14 |
| the input of a transposed conv is stored as it is, not with zeros between its values: yolo11n_seg fits, 5769.1 ms (ESP-DL 4980.2) | **3.9** | **84.6** | **95.3** | **792.2** | 14 |
| data times data (attention): a factor that is read again and again is stored for 16 lanes first, like weights; yolo11n 640 3179.2 (3890.4), pose 3680.0 and 3679.7 (4361.2, 4420.3), seg 4673.6 (4980.2) | **3.9** | **84.6** | **95.3** | **772.3** | 18 |
| a padded conv with one output channel does not copy its windows value by value: pedestrian_detect 104.6 (107.6) | **3.9** | **84.6** | **95.3** | **772.3** | 19 |
| int16: 8 output channels at a time in QACC (40 bits each); int64 biases that fit are stored as int32, int8 values that are calculated from int16 are stored, constants with the same content are stored once; yolo26n 512 and 640 25166.8 -> 2092.2 (2336.6) and 39555.4 -> 3482.5 (3777.2). mbf is 424.3 (457.8) since the attention step, it was not measured then | **3.9** | **85.6** | **94.8** | **775.5** | 22 |
| floor() is one instruction, not twenty bit operations: doanet 2604.8 (358.6) | **3.9** | **82.7** | **94.8** | **769.6** | 22 |
| int16 sums also in kernels that do other work with the result (tables, floats, an output that is not consecutive for its channels): doanet 299.9 (358.6), yolo26n 2055.8 (2336.6) and 3396.6 (3777.2) | **3.9** | **82.7** | **94.8** | **769.6** | 23 |
| fix: the step before made yolo11n 640 slower (5086.8), a table was taken for weights. It is 3140.0 (3890.4) now, the C of the other models is the same | **3.9** | **82.7** | **94.8** | **769.6** | 23 |
| a padded window that is completely inside is read without gates, one call per row | **3.9** | **77.0** | **90.9** | **747.4** | 23 |
| sums of int8 vectors use the vector lanes (global average pools): gesture 49.8 (65.2), imagenet 412.8 (426.0) | **3.9** | **73.6** | **90.9** | **747.4** | 23 |
| rows from any address are loaded 16 bytes at a time (3 input channels): imagenet 409.1 (426.0), mfn 229.5 (246.1), mbf 411.9 (457.8) | **3.7** | **69.3** | **89.3** | **742.9** | 23 |
| a table of 256 bytes is read 16 values at a time | **3.7** | **69.4** | **89.3** | **653.2** | 23 |
| short rows are not a loop, a bias is packed without loops | **3.7** | **68.8** | **88.8** | **648.0** | 23 |
| sums that leave the 20-bit lanes stay in vectors | **3.7** | **60.9** | **88.7** | **614.6** | 23 |
| the helpers of the inner loops are never calls, those of the start always | **3.7** | **60.5** | **88.6** | **602.7** | 23 |
| kernels that follow each other take turns, a row each | **3.7** | **58.0** | **68.8** | **592.0** | 23 |
| an attention does one head after the other | **3.7** | **58.0** | **68.8** | **592.0** | 23 |
| what every step of the outermost loop reads again stays in the cache | **3.7** | **58.0** | **68.8** | **592.0** | 23 |
| PReLU is one helper: the comparison, the product and the choice stay in registers; mbf 330.4 (457.8), mfn 169.3 (246.1) | **3.4** | **58.0** | **68.8** | **592.0** | 23 |
| arrays of 1 KB and more come from alloca, so the registers that GCC spills stay near the stack pointer | **3.4** | **57.7** | **68.8** | **588.0** | 23 |
| a loop starts where the one before it stopped, in the same kernel or the last one: that is still in the cache; doanet 262.6 (358.6), imagenet 281.8 (426.0) | **3.4** | **57.7** | **68.7** | **565.8** | 23 |
| a float value that two kernels need is stored, not calculated by both; doanet 242.6 (358.6) | **3.4** | **57.7** | **68.7** | **562.1** | 23 |
| loops with more than 4096 steps do not go backwards: seg 3278.7 (4980.2), yolo26n 1583.1 and 2610.8 (2336.6, 3777.2) | **3.4** | **57.7** | **68.7** | **562.1** | 23 |
| weights that the cache loses again and again are copied from flash to PSRAM first, only for models with weights in flash: 640 2165.2 (3890.4), pose 2556.2 (4361.2, 4420.3), seg 3021.5 (4980.2) | **3.4** | **57.7** | **68.7** | **546.2** | 23 |
| a sum that would leave its 20 bits is not split if it cannot come back from the limit into int8: the accumulator saturates at every step; mbf 307.6 (457.8), mfn 160.4 (246.1), imagenet 272.0 (426.0) | **3.4** | **55.9** | **68.6** | **538.4** | 23 |
| a value that one kernel reads is read right after it is written, so that more kernels take turns by rows, if that gains more: ESPDet 416 223.5 (415.5), person_reid 52.4 (94.7) | **3.4** | **52.4** | **66.1** | **534.4** | 23 |
| the known range of a buffer is in the kernel that reads it, and clamps that are not needed then are gone: person_reid 44.0 (94.7) | **3.4** | **44.0** | **66.1** | **534.5** | 23 |
| the pieces of a sum that leaves the lanes keep one int8 vector each instead of int16 sums, and are as long as the weights allow | **3.4** | **44.0** | **66.1** | **533.0** | 23 |
| a float that is looked up by a small integer is looked up again instead of stored (softmax) | **3.4** | **44.0** | **66.1** | **531.2** | 23 |
| a kernel without a sum writes its output in the order of memory, also if it has no vector code | **3.4** | **44.0** | **66.1** | **531.3** | 23 |
| tables of int8 values in int16 kernels, and int16 values that become int8, have vector code | **3.4** | **44.0** | **66.1** | **531.3** | 23 |
| the pointers that a helper only reads are inputs, so the compiler does not copy them before every call | **3.3** | **43.0** | **63.6** | **526.3** | 23 |
| the last step of 16 loads the next inputs, so that they are not used right after the load | **3.2** | **42.5** | **62.5** | **515.3** | 23 |
| a helper never moves the stack pointer: an interrupt at that time overwrote the stack | **3.2** | **42.5** | **62.6** | **515.3** | 23 |
| rows of any length from any address use 16 values of a vector, not one by one | **3.2** | **42.5** | **62.6** | **515.3** | 23 |
| tables of int16 values are looked up with vector code | **3.2** | **42.5** | **62.6** | **515.3** | 23 |
| two registers in turn have the values that are far apart in memory | **3.2** | **42.5** | **62.6** | **515.0** | 23 |
| arrays and buffers of an exported model start at a cache line | **3.2** | **42.4** | **62.5** | **514.8** | 23 |
| a sum goes from the accumulator into the table or the PReLU | **3.1** | **41.0** | **61.2** | **512.3** | 23 |
| large convolutions go over blocks of pixels | **3.1** | **41.0** | **61.2** | **507.0** | 23 |

## tinygrad after these steps, one core, BEAM=0 (2026-12-23)

The fastest of 5 runs after the first. `outputs`: against ESP-DL on the board. PSRAM: ESP-DL / tinygrad. All 23 were measured again when the weights
went over USB instead of through flash, with the inputs sent once: -0.25% on average, from -2.0% (msr) to +0.5% (person_reid). That is the state of the
cache, not the compiler: person_reid takes 44.06 to 44.40 ms if only its weights move by a few KB. The table of the steps has the times from before.

They were measured once more when the runtime of tinygrad loaded them as programs into one firmware for all models, instead of a firmware for each: the same
outputs, +0.05% on average, from -0.77% (person_reid) to +0.79% (msr, 0.08 ms). The constants of ESP-IDF are not in PSRAM any more, that is 0.04 MB less for
all but the YOLO11n models, where they never were.

| model | ESP-DL ms | tinygrad ms | tinygrad / ESP-DL | PSRAM MB | outputs |
|---|---|---|---|---|---|
| human_face_detect_msr_s8_v1 | 30.9 | 9.7 | 0.31x | 0.24 / 0.15 | same |
| human_face_detect_mnp_s8_v1 | 5.2 | 3.1 | 0.60x | 0.17 / 0.17 | same |
| person_reid_feat_osn_s8_v1 | 94.7 | 41.0 | 0.43x | 0.45 / 0.41 | same |
| pedestrian_detect_pico_s8_v1 | 107.6 | 67.1 | 0.62x | 0.93 / 0.63 | same |
| espdet_pico_224_224_face | 123.8 | 67.7 | 0.55x | 0.74 / 0.64 | same |
| espdet_pico_416_416_face | 415.5 | 205.9 | 0.50x | 1.62 / 1.46 | same |
| espdet_pico_224_224_cat | 115.0 | 61.2 | 0.53x | 0.76 / 0.66 | same |
| espdet_pico_416_416_cat | 411.7 | 206.1 | 0.50x | 1.62 / 1.46 | same |
| espdet_pico_224_224_dog | 115.7 | 61.3 | 0.53x | 0.76 / 0.66 | same |
| espdet_pico_416_416_dog | 415.9 | 206.4 | 0.50x | 1.62 / 1.46 | same |
| espdet_pico_224_224_hand | 114.7 | 60.8 | 0.53x | 0.76 / 0.66 | same |
| mobilenetv2_0_5_128_128_gesture | 65.2 | 32.3 | 0.50x | 1.02 / 0.83 | same |
| human_face_feat_mfn_s8_v1 | 246.1 | 150.4 | 0.61x | 2.10 / 1.53 | same |
| human_face_feat_mbf_s8_v1 | 457.8 | 291.4 | 0.64x | 4.31 / 4.29 | same |
| imagenet_cls_mobilenetv2_s8_v1 | 426.0 | 253.6 | 0.60x | 5.27 / 4.02 | same |
| coco_detect_yolo11n_320_s8_v1 | 951.2 | 507.0 | 0.53x | 1.10 / 1.24 | same |
| coco_detect_yolo11n_s8_v1 | 3890.4 | 1959.1 | 0.50x | 4.37 / 5.31 | same |
| coco_pose_yolo11n_pose_s8_v1 | 4361.2 | 2213.2 | 0.51x | 4.18 / 5.08 | same |
| coco_pose_yolo11n_pose_s8_v2 | 4420.3 | 2213.4 | 0.50x | 4.18 / 5.08 | same |
| coco_seg_yolo11n_seg_s8_v1 | 4980.2 | 2704.1 | 0.54x | 6.02 / 7.56 | same |
| yolo26n_512_s8_s3 | 2336.6 | 1367.3 | 0.59x | 5.58 / 6.32 | same |
| yolo26n_640_s8_s3 | 3777.2 | 2190.5 | 0.58x | 7.06 / 8.30 | same |
| doanet_int16_no_stft_streaming_mf1536 | 358.6 | 228.1 | 0.64x | 4.28 / 4.11 | 138 of 3240 differ, by at most 3 (float) |

## With internal memory for the intermediates, one core, BEAM=0 (2026-12-24)

Measured after 4023830b8, with what is now `bench.py run --profile`: the median of 9 runs after the first, of 4 with ESP-DL. The profiles give both engines nothing, 64 KB
or 192 KB of internal memory for the intermediates. `*`: it runs, but needs more than the profile allows in all. The outputs of all of them are the same as
on the CPU, only DOANet is off, by 1.9% of the largest value at most, with ESP-DL by 1.19%. SRAM: ESP-DL / tinygrad, the most that was in use, with
`standalone`.

tinygrad takes 0.31x to 0.67x of the time of ESP-DL. With 192 KB it is 3% to 18% faster than with nothing. ESP-DL has its constants and lists in the internal
memory too, with every profile, up to 211 KB. So it is over the first two budgets with most models, and 8 models do not get faster with a larger one:
nearly nothing is left for their intermediates.

| model | tinygrad ms: `psram_only` | `coexist` | `standalone` | ESP-DL ms: `psram_only` | `coexist` | `standalone` | tinygrad / ESP-DL, `standalone` | SRAM KB |
|---|---|---|---|---|---|---|---|---|
| human_face_detect_msr_s8_v1 | 9.8 | 9.2 | 9.2 | 30.9 | 29.7 | 26.4 | 0.35x | 191 / 56 |
| human_face_detect_mnp_s8_v1 | 3.1 | 2.7 | 2.7 | 5.2 | 4.5 | 4.5 | 0.59x | 192 / 43 |
| person_reid_feat_osn_s8_v1 | 40.7 | 35.6 | 33.8 | 94.7* | 87.6* | 87.6 | 0.39x | 194 / 167 |
| pedestrian_detect_pico_s8_v1 | 67.2 | 61.6 | 60.7 | 107.6* | 100.5* | 96.1 | 0.63x | 203 / 115 |
| espdet_pico_224_224_face | 67.7 | 62.1 | 58.5 | 123.8* | 107.5* | 106.0 | 0.55x | 195 / 179 |
| espdet_pico_416_416_face | 206.2 | 191.2 | 183.8 | 415.5* | 397.9* | 394.3 | 0.47x | 192 / 196 |
| espdet_pico_224_224_cat | 61.2 | 56.9 | 54.2 | 114.9* | 102.1* | 100.4 | 0.54x | 192 / 179 |
| espdet_pico_416_416_cat | 205.1 | 189.7 | 182.2 | 411.7* | 392.7* | 389.1 | 0.47x | 191 / 196 |
| espdet_pico_224_224_dog | 61.4 | 57.1 | 54.3 | 115.7* | 102.1* | 100.6 | 0.54x | 193 / 179 |
| espdet_pico_416_416_dog | 207.2 | 192.2 | 184.7 | 415.9* | 398.1* | 394.4 | 0.47x | 193 / 196 |
| espdet_pico_224_224_hand | 61.0 | 56.7 | 53.9 | 114.7* | 102.0* | 100.7 | 0.54x | 206 / 179 |
| mobilenetv2_0_5_128_128_gesture | 32.3 | 29.5 | 29.5 | 65.2* | 58.0* | 57.1 | 0.52x | 201 / 62 |
| human_face_feat_mfn_s8_v1 | 150.4 | 136.4 | 123.3 | 246.0* | 221.2* | 195.9 | 0.63x | 197 / 164 |
| human_face_feat_mbf_s8_v1 | 291.3 | 276.5* | 248.6 | 457.7* | 424.4* | 368.9 | 0.67x | 196 / 149 |
| imagenet_cls_mobilenetv2_s8_v1 | 253.5 | 233.3 | 207.4 | 425.9* | 409.8* | 391.5 | 0.53x | 188 / 190 |
| coco_detect_yolo11n_320_s8_v1 | 507.5 | 481.7 | 453.8 | 953.1* | 953.2* | 953.2 | 0.48x | 194 / 188 |
| coco_detect_yolo11n_s8_v1 | 1946.3 | 1908.7* | 1852.8 | 3882.0* | 3882.0* | 3882.0 | 0.48x | 204 / 182 |
| coco_pose_yolo11n_pose_s8_v1 | 2205.7 | 2164.7* | 2109.0 | 4408.9* | 4408.9* | 4408.9 | 0.48x | 208 / 159 |
| coco_pose_yolo11n_pose_s8_v2 | 2205.5 | 2164.6* | 2108.9 | 4413.7* | 4413.7* | 4413.7 | 0.48x | 208 / 159 |
| coco_seg_yolo11n_seg_s8_v1 | 2691.1 | 2657.1* | 2602.9 | 4993.7* | 4993.7* | 4993.7 | 0.52x | 211 / 182 |
| yolo26n_512_s8_s3 | 1327.8 | 1282.9* | 1211.2 | 2335.0* | 2335.0* | 2335.1 | 0.52x | 211 / 196 |
| yolo26n_640_s8_s3 | 2112.6 | 2070.6* | 2018.0 | 3776.7* | 3776.7* | 3776.7 | 0.53x | 211 / 154 |
| doanet_int16_no_stft_streaming_mf1536 | 212.3 | 190.5 | 183.1 | 356.3* | 355.8* | 357.0 | 0.51x | 211 / 108 |

The board can do at most 3.84 G int8 products per second, 1.92 G of int16 (both PIE) and 0.24 G of float (one core). It can read 3813 MB/s from SRAM,
89.7 from PSRAM and 32.4 from flash, and write 49.4 to PSRAM.

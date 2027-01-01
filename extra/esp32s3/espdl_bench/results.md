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

With the same input, `human_face_feat_mfn` gave a different output in every run on two cores, and always the same one on one core. The large models
are slower on two cores. Three times a two-core test stopped, at least once because the chip had restarted. The cause is not known. `outputs`: one run
on two cores against one core.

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

## tinygrad at 83dde17af, one core, BEAM=0 (2027-01-01)

The fastest of 4 runs after the first, the compiler is that of 71d2a7202. The times of each commit are in [times.jsonl](times.jsonl), this table is
for the comparison with the ESP-DL above, which was not measured again. 14 of 23 models are faster than ESP-DL, the geometric mean is 0.86x of its
time. `bound`: what limits the model, and how near it is to that, 25% on average (geometric); README.md says how it is calculated. PSRAM: ESP-DL /
tinygrad. `outputs`: against ESP-DL on the board.

| model | ESP-DL ms | tinygrad ms | tinygrad / ESP-DL | bound | PSRAM MB | outputs |
|---|---|---|---|---|---|---|
| human_face_detect_msr_s8_v1 | 30.9 | 9.1 | 0.29x | compute 23% | 0.24 / 0.14 | same |
| human_face_detect_mnp_s8_v1 | 5.2 | 3.5 | 0.68x | psram 62% | 0.17 / 0.16 | same |
| person_reid_feat_osn_s8_v1 | 94.7 | 64.8 | 0.68x | psram 27% | 0.45 / 0.41 | same |
| pedestrian_detect_pico_s8_v1 | 107.6 | 84.8 | 0.79x | psram 23% | 0.93 / 0.65 | same |
| espdet_pico_224_224_face | 123.8 | 91.6 | 0.74x | psram 27% | 0.74 / 0.63 | same |
| espdet_pico_416_416_face | 415.5 | 274.4 | 0.66x | compute 26% | 1.62 / 1.46 | same |
| espdet_pico_224_224_cat | 115.0 | 84.8 | 0.74x | psram 25% | 0.76 / 0.65 | same |
| espdet_pico_416_416_cat | 411.7 | 279.1 | 0.68x | compute 25% | 1.62 / 1.46 | same |
| espdet_pico_224_224_dog | 115.7 | 84.5 | 0.73x | psram 25% | 0.76 / 0.65 | same |
| espdet_pico_416_416_dog | 415.9 | 281.4 | 0.68x | compute 25% | 1.62 / 1.46 | same |
| espdet_pico_224_224_hand | 114.7 | 81.1 | 0.71x | psram 26% | 0.76 / 0.65 | same |
| mobilenetv2_0_5_128_128_gesture | 65.2 | 40.5 | 0.62x | psram 34% | 1.02 / 0.82 | same |
| human_face_feat_mfn_s8_v1 | 246.1 | 322.1 | 1.31x | psram 21% | 2.10 / 1.53 | same |
| human_face_feat_mbf_s8_v1 | 457.8 | 733.1 | 1.60x | psram 24% | 4.31 / 4.29 | same |
| imagenet_cls_mobilenetv2_s8_v1 | 426.0 | 418.7 | 0.98x | psram 26% | 5.27 / 4.01 | same |
| coco_detect_yolo11n_320_s8_v1 | 951.2 | 1063.4 | 1.12x | compute 20% | 1.10 / 1.24 | same |
| coco_detect_yolo11n_s8_v1 | 3890.4 | 4246.6 | 1.09x | compute 20% | 4.37 / 5.31 | same |
| coco_pose_yolo11n_pose_s8_v1 | 4361.2 | 5495.0 | 1.26x | compute 18% | 4.18 / 5.08 | same |
| coco_pose_yolo11n_pose_s8_v2 | 4420.3 | 5494.7 | 1.24x | compute 18% | 4.18 / 5.08 | same |
| coco_seg_yolo11n_seg_s8_v1 | 4980.2 | 6791.0 | 1.36x | compute 20% | 6.02 / 7.56 | same |
| yolo26n_512_s8_s3 | 2336.6 | 2508.4 | 1.07x | compute 21% | 5.58 / 6.30 | same |
| yolo26n_640_s8_s3 | 3777.2 | 4155.0 | 1.10x | compute 20% | 7.06 / 8.27 | same |
| doanet_int16_no_stft_streaming_mf1536 | 358.6 | 294.2 | 0.82x | psram 50% | 4.28 / 4.20 | 138 of 3240 differ, by at most 3 |

## ESP-DL with internal memory for the intermediates, one core (2026-12-24)

Measured with `bench.py run --profile`: the median of 4 runs after the first. The profiles give it nothing, 64 KB or 192 KB of internal memory for the
intermediates. `*`: it runs, but needs more than the profile allows in all. It has its constants and lists in the internal memory too, with every
profile, up to 211 KB. So it is over the first two budgets with most models, and 8 models do not get faster with a larger one: nearly nothing is left
for their intermediates. tinygrad was not measured with the present compiler.

| model | `psram_only` ms | `coexist` ms | `standalone` ms | SRAM KB, `standalone` |
|---|---|---|---|---|
| human_face_detect_msr_s8_v1 | 30.9 | 29.7 | 26.4 | 191 |
| human_face_detect_mnp_s8_v1 | 5.2 | 4.5 | 4.5 | 192 |
| person_reid_feat_osn_s8_v1 | 94.7* | 87.6* | 87.6 | 194 |
| pedestrian_detect_pico_s8_v1 | 107.6* | 100.5* | 96.1 | 203 |
| espdet_pico_224_224_face | 123.8* | 107.5* | 106.0 | 195 |
| espdet_pico_416_416_face | 415.5* | 397.9* | 394.3 | 192 |
| espdet_pico_224_224_cat | 114.9* | 102.1* | 100.4 | 192 |
| espdet_pico_416_416_cat | 411.7* | 392.7* | 389.1 | 191 |
| espdet_pico_224_224_dog | 115.7* | 102.1* | 100.6 | 193 |
| espdet_pico_416_416_dog | 415.9* | 398.1* | 394.4 | 193 |
| espdet_pico_224_224_hand | 114.7* | 102.0* | 100.7 | 206 |
| mobilenetv2_0_5_128_128_gesture | 65.2* | 58.0* | 57.1 | 201 |
| human_face_feat_mfn_s8_v1 | 246.0* | 221.2* | 195.9 | 197 |
| human_face_feat_mbf_s8_v1 | 457.7* | 424.4* | 368.9 | 196 |
| imagenet_cls_mobilenetv2_s8_v1 | 425.9* | 409.8* | 391.5 | 188 |
| coco_detect_yolo11n_320_s8_v1 | 953.1* | 953.2* | 953.2 | 194 |
| coco_detect_yolo11n_s8_v1 | 3882.0* | 3882.0* | 3882.0 | 204 |
| coco_pose_yolo11n_pose_s8_v1 | 4408.9* | 4408.9* | 4408.9 | 208 |
| coco_pose_yolo11n_pose_s8_v2 | 4413.7* | 4413.7* | 4413.7 | 208 |
| coco_seg_yolo11n_seg_s8_v1 | 4993.7* | 4993.7* | 4993.7 | 211 |
| yolo26n_512_s8_s3 | 2335.0* | 2335.0* | 2335.1 | 211 |
| yolo26n_640_s8_s3 | 3776.7* | 3776.7* | 3776.7 | 211 |
| doanet_int16_no_stft_streaming_mf1536 | 356.3* | 355.8* | 357.0 | 211 |

## What the board can do at most

3.84 G int8 products per second, 1.92 G of int16 (both PIE) and 0.24 G of float (one core). It can read 3813 MB/s from SRAM,
89.7 from PSRAM and 32.4 from flash, and write 49.4 to PSRAM.

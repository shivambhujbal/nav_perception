# Jetson edge report

- **Device:** NVIDIA Jetson Orin NX Engineering Reference Developer Kit (R36 (release)), power mode: MAXN
- **Software:** Python 3.10.12, torch 2.11.0 (CUDA 12.6), TensorRT 10.3.0, ultralytics 8.4.233
- **Protocol:** batch 1, input 384x640, 300 test images in RAM, 30 warm-up runs; latency = wall clock around predict() (pre + inference + post); power = mean board input (tegrastats VDD_IN) during the timed loop; mAP on the full test split.

## Model variants

| model | size_MB | input | latency_ms_p50 | latency_ms_p90 | pre_ms | infer_ms | post_ms | FPS | speedup | power_W | FPS_per_W | mAP50 | mAP50_95 | dmAP50_95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| y26n_pt_fp32 | 5.19 | rect<=384x640 | 27.73 | 29.19 | 2.33 | 24.87 | 1.73 | 33.8 | 1.00x | 13.32 | 2.54 | 0.6463 | 0.373 | +0.0000 |
| y26n_pt_fp16 | 5.19 | rect<=384x640 | 28.59 | 30.16 | 2.34 | 26.43 | 1.8 | 32.0 | 0.97x | 12.36 | 2.59 | 0.6436 | 0.3689 | -0.0041 |
| y26n_trt_fp16 | 7.79 | 384x640 | 6.69 | 7.94 | 2.1 | 2.54 | 1.65 | 146.7 | 4.14x | 14.26 | 10.29 | 0.623 | 0.3611 | -0.0119 |
| y26n_trt_int8 | 5.48 | 384x640 | 6.29 | 7.62 | 2.09 | 2.19 | 1.63 | 155.8 | 4.41x | 13.35 | 11.67 | 0.6215 | 0.35 | -0.0230 |

## Per-class mAP50-95

| model | cone | barrier | stop_sign | pedestrian |
|---|---|---|---|---|
| y26n_pt_fp32 | 0.4418 | 0.4424 | 0.3185 | 0.2895 |
| y26n_pt_fp16 | 0.4396 | 0.4416 | 0.3053 | 0.2893 |
| y26n_trt_fp16 | 0.4422 | 0.4393 | 0.2754 | 0.2875 |
| y26n_trt_int8 | 0.4299 | 0.42 | 0.2741 | 0.2762 |

## End-to-end pipeline on `actual_track.mp4` (decode -> detect -> distance -> draw)

| model | frames | resolution | input | decode_ms | detect_ms | distance_ms | draw_ms | total_ms | pipeline_FPS | detector_only_FPS | power_W |
|---|---|---|---|---|---|---|---|---|---|---|---|
| y26n_trt_fp16 | 980 | 832x464 | 384x640 | 0.52 | 7.22 | 0.03 | 0.05 | 7.82 | 127.9 | 138.5 | 14.2 |
| y26n_trt_int8 | 980 | 832x464 | 384x640 | 0.5 | 6.58 | 0.02 | 0.03 | 7.14 | 140.1 | 152.0 | 13.56 |

# Jetson edge report

- **Device:** NVIDIA Jetson Orin NX Engineering Reference Developer Kit (R36 (release)), power mode: MAXN
- **Software:** Python 3.10.12, torch 2.11.0 (CUDA 12.6), TensorRT 10.3.0, ultralytics 8.4.233
- **Protocol:** batch 1, input 384x640, 300 test images in RAM, 30 warm-up runs; latency = wall clock around predict() (pre + inference + post); power = mean board input (tegrastats VDD_IN) during the timed loop; mAP on the full test split.

## Model variants

| model | size_MB | input | latency_ms_p50 | latency_ms_p90 | pre_ms | infer_ms | post_ms | FPS | speedup | power_W | FPS_per_W | mAP50 | mAP50_95 | dmAP50_95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| y26n_ft_trt_fp16 | 7.79 | 384x640 | 17.37 | 20.98 | 5.77 | 7.07 | 3.57 | 56.9 |  | 6.88 | 8.27 | 0.6074 | 0.349 |  |
| y26n_ft_trt_int8 | 5.43 | 384x640 | 16.13 | 18.98 | 5.58 | 5.94 | 3.51 | 61.9 |  | 6.69 | 9.25 | 0.6081 | 0.34 |  |

## Per-class mAP50-95

| model | cone | barrier | stop_sign | pedestrian |
|---|---|---|---|---|
| y26n_ft_trt_fp16 | 0.4414 | 0.4359 | 0.2467 | 0.2722 |
| y26n_ft_trt_int8 | 0.4223 | 0.4188 | 0.2546 | 0.2642 |

## End-to-end pipeline on `actual_track.mp4` (decode -> detect -> distance -> draw)

| model | frames | resolution | input | decode_ms | detect_ms | distance_ms | draw_ms | total_ms | pipeline_FPS | detector_only_FPS | power_W |
|---|---|---|---|---|---|---|---|---|---|---|---|
| y26n_ft_trt_fp16 | 980 | 832x464 | 384x640 | 0.98 | 18.25 | 0.07 | 0.1 | 19.42 | 51.5 | 54.8 | 7.01 |

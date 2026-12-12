# Jetson edge report

- **Device:** NVIDIA Jetson Orin NX Engineering Reference Developer Kit (R36 (release)), power mode: MAXN
- **Software:** Python 3.10.12, torch 2.11.0 (CUDA 12.6), TensorRT 10.3.0, ultralytics 8.4.233
- **Protocol:** batch 1, input 384x640, 300 test images in RAM, 30 warm-up runs; latency = wall clock around predict() (pre + inference + post); power = mean board input (tegrastats VDD_IN) during the timed loop; mAP on the full test split.

## Model variants

| model | size_MB | input | latency_ms_p50 | latency_ms_p90 | pre_ms | infer_ms | post_ms | FPS | speedup | power_W | FPS_per_W | mAP50 | mAP50_95 | dmAP50_95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| y26s_ft_trt_fp16 | 21.83 | 384x640 | 22.66 | 25.89 | 6.03 | 11.85 | 3.86 | 43.6 |  | 7.64 | 5.71 | 0.6963 | 0.426 |  |

## Per-class mAP50-95

| model | cone | barrier | stop_sign | pedestrian |
|---|---|---|---|---|
| y26s_ft_trt_fp16 | 0.4945 | 0.4888 | 0.395 | 0.3256 |

## End-to-end pipeline on `Lane_recording.mp4` (decode -> detect -> distance -> draw)

| model | frames | resolution | input | decode_ms | detect_ms | distance_ms | draw_ms | total_ms | pipeline_FPS | detector_only_FPS | power_W |
|---|---|---|---|---|---|---|---|---|---|---|---|
| y26s_ft_trt_fp16 | 980 | 1920x1080 | 384x640 | 4.45 | 27.3 | 0.31 | 3.02 | 35.11 | 28.5 | 36.6 | 7.44 |

# CPU edge report

- **CPU:** AMD Ryzen 5 7535U with Radeon Graphics (12 logical cores, torch threads 6)
- **OS:** Windows 11, Python 3.12.6
- **Libraries:** torch 2.7.0+cpu, ultralytics 8.4.233, onnxruntime 1.22.1, openvino 2026.5.1-23908-ab249a03430-releases/2026/5.1
- **Protocol:** batch 1, network input 384x640 (exports are fixed at this shape; PyTorch letterboxes each image to its minimal rectangle with the same long side), 200 test images preloaded in RAM, 20 warm-up runs discarded; latency = wall clock around predict() (pre + inference + post). mAP on the test split.

## Model variants on CPU (before / after optimisation)

| model | description | input | size_MB | gzip_MB | sparsity | latency_ms_p50 | latency_ms_p90 | pre_ms | infer_ms | post_ms | FPS | speedup | mAP50 | mAP50_95 | dmAP50_95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| y26n_fp32 | YOLO26n PyTorch FP32 (baseline) | rect<=384x640 | 5.19 | 4.62 |  | 52.11 | 61.87 | 1.83 | 49.7 | 0.85 | 18.9 | 1.00x | 0.6463 | 0.373 | +0.0000 |
| y26n_ov_int8 | YOLO26n OpenVINO INT8 (post-training quant.) | 384x640 | 3.15 | 2.1 |  | 19.48 | 26.48 | 2.24 | 17.14 | 0.84 | 48.4 | 2.68x | 0.6159 | 0.3536 | -0.0194 |
| y26s_fp32 | YOLO26s PyTorch FP32 (baseline) | rect<=384x640 | 19.37 | 17.76 |  | 88.12 | 107.95 | 1.75 | 88.24 | 0.81 | 11.0 | 1.00x | 0.7233 | 0.4495 | +0.0000 |
| y26s_ov_int8 | YOLO26s OpenVINO INT8 (post-training quant.) | 384x640 | 9.95 | 7.91 |  | 51.38 | 68.79 | 2.62 | 48.92 | 1.09 | 18.8 | 1.72x | 0.7071 | 0.4278 | -0.0217 |
| y26n_ft_fp32 | YOLO26n track fine-tune, PyTorch FP32 | rect<=384x640 | 5.2 | 4.63 |  | 45.09 | 56.65 | 1.82 | 43.49 | 0.75 | 21.5 | 1.16x | 0.6225 | 0.3556 | -0.0174 |
| y26n_ft_ov_int8 | YOLO26n track fine-tune, OpenVINO INT8 | 384x640 | 3.15 | 2.1 |  | 18.31 | 21.62 | 1.8 | 15.53 | 0.73 | 54.2 | 2.85x | 0.6031 | 0.3438 | -0.0292 |
| y26s_ft_fp32 | YOLO26s track fine-tune, PyTorch FP32 | rect<=384x640 | 19.37 | 17.77 |  | 83.32 | 89.45 | 1.68 | 79.18 | 0.75 | 12.2 | 1.06x | 0.7071 | 0.4399 | -0.0096 |
| y26s_ft_ov_int8 | YOLO26s track fine-tune, OpenVINO INT8 | 384x640 | 9.95 | 7.91 |  | 45.18 | 58.34 | 1.9 | 43.81 | 0.82 | 21.3 | 1.95x | 0.695 | 0.4181 | -0.0314 |

## Per-class mAP50-95 (test)

| model | cone | barrier | stop_sign | pedestrian |
|---|---|---|---|---|
| y26n_fp32 | 0.4419 | 0.4424 | 0.3183 | 0.2895 |
| y26n_ov_int8 | 0.4365 | 0.4337 | 0.2591 | 0.2853 |
| y26s_fp32 | 0.5019 | 0.4965 | 0.4491 | 0.3505 |
| y26s_ov_int8 | 0.4906 | 0.4864 | 0.3879 | 0.3462 |
| y26n_ft_fp32 | 0.442 | 0.4402 | 0.2678 | 0.2726 |
| y26n_ft_ov_int8 | 0.4363 | 0.4322 | 0.236 | 0.2709 |
| y26s_ft_fp32 | 0.4951 | 0.4896 | 0.4441 | 0.3308 |
| y26s_ft_ov_int8 | 0.4855 | 0.4823 | 0.3804 | 0.3243 |

## End-to-end pipeline on `actual_track.mp4` (decode -> detect -> distance -> draw)

| model | frames | resolution | input | decode_ms | detect_ms | distance_ms | draw_ms | total_ms | pipeline_FPS | detector_only_FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| y26n_ov_int8 | 1860 | 832x464 | 384x640 | 1.1 | 19.19 | 0.02 | 0.19 | 20.51 | 48.8 | 52.1 |
| y26n_ft_ov_int8 | 1860 | 832x464 | 384x640 | 1.12 | 19.75 | 0.03 | 0.2 | 21.1 | 47.4 | 50.6 |
| y26s_ft_ov_int8 | 1860 | 832x464 | 384x640 | 1.12 | 45.43 | 0.03 | 0.21 | 46.8 | 21.4 | 22.0 |

- `y26n_ov_int8` detections: {'Barrier': 654, 'Pedestrian': 404}; median distance per class (m): {'Barrier': 8.1, 'Pedestrian': 30.7}

- `y26n_ft_ov_int8` detections: {'Barrier': 1082, 'Pedestrian': 908}; median distance per class (m): {'Barrier': 9.0, 'Pedestrian': 22.1}

- `y26s_ft_ov_int8` detections: {'Barrier': 1175, 'Pedestrian': 1185}; median distance per class (m): {'Barrier': 9.1, 'Pedestrian': 23.6}

Distances use `camera.yaml` (reference 1600x900, fx 1280 px). They are only metric if that file describes the camera that recorded the video.

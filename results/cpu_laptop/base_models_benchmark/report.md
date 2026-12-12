# CPU edge report

- **CPU:** AMD Ryzen 5 7535U with Radeon Graphics (12 logical cores, torch threads 6)
- **OS:** Windows 11, Python 3.12.6
- **Libraries:** torch 2.7.0+cpu, ultralytics 8.4.233, onnxruntime 1.22.1, openvino 2026.5.1-23908-ab249a03430-releases/2026/5.1
- **Protocol:** batch 1, network input 384x640 (exports are fixed at this shape; PyTorch letterboxes each image to its minimal rectangle with the same long side), 200 test images preloaded in RAM, 20 warm-up runs discarded; latency = wall clock around predict() (pre + inference + post). mAP on the test split (every 3th image).

## Model variants on CPU (before / after optimisation)

| model | description | input | size_MB | gzip_MB | sparsity | latency_ms_p50 | latency_ms_p90 | pre_ms | infer_ms | post_ms | FPS | speedup | mAP50 | mAP50_95 | dmAP50_95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| y26n_fp32 | YOLO26n PyTorch FP32 (baseline) | rect<=384x640 | 5.19 | 4.62 |  | 36.01 | 39.51 | 1.33 | 33.89 | 0.62 | 27.6 | 1.00x | 0.6522 | 0.3795 | +0.0000 |
| y26n_onnx | YOLO26n ONNX Runtime FP32 | 384x640 | 9.33 | 8.17 |  | 23.37 | 24.03 | 1.95 | 20.22 | 0.76 | 42.8 | 1.54x | 0.6282 | 0.3675 | -0.0120 |
| y26n_ov_fp32 | YOLO26n OpenVINO FP32 | 384x640 | 9.52 | 8.17 |  | 27.56 | 34.17 | 1.58 | 26.25 | 0.7 | 34.6 | 1.31x | 0.6282 | 0.3675 | -0.0120 |
| y26n_ov_int8 | YOLO26n OpenVINO INT8 (post-training quant.) | 384x640 | 3.15 | 2.1 |  | 18.95 | 22.94 | 1.56 | 16.89 | 0.66 | 51.4 | 1.90x | 0.6229 | 0.36 | -0.0195 |
| y26n_prune30 | YOLO26n 30% unstructured pruned + fine-tuned | rect<=384x640 | 5.18 | 3.92 | 30% | 40.14 | 46.75 | 1.47 | 38.28 | 0.69 | 24.5 | 0.90x | 0.6478 | 0.3726 | -0.0069 |
| y26n_2of4 | YOLO26n 2:4 sparse + fine-tuned | rect<=384x640 | 5.18 | 3.3 | 50% | 41.64 | 47.73 | 1.56 | 39.45 | 0.72 | 23.7 | 0.86x | 0.6378 | 0.3524 | -0.0271 |
| y26s_fp32 | YOLO26s PyTorch FP32 (baseline) | rect<=384x640 | 19.37 | 17.76 |  | 85.47 | 88.57 | 1.6 | 80.73 | 0.78 | 12.0 | 1.00x | 0.7281 | 0.4532 | +0.0000 |
| y26s_ov_int8 | YOLO26s OpenVINO INT8 (post-training quant.) | 384x640 | 9.95 | 7.91 |  | 44.64 | 52.54 | 1.71 | 42.84 | 0.83 | 21.8 | 1.91x | 0.714 | 0.4325 | -0.0207 |

## Per-class mAP50-95 (test)

| model | cone | barrier | stop_sign | pedestrian |
|---|---|---|---|---|
| y26n_fp32 | 0.4564 | 0.442 | 0.3215 | 0.298 |
| y26n_onnx | 0.4586 | 0.4339 | 0.2812 | 0.2965 |
| y26n_ov_fp32 | 0.4586 | 0.4339 | 0.2812 | 0.2965 |
| y26n_ov_int8 | 0.4508 | 0.4295 | 0.2645 | 0.2952 |
| y26n_prune30 | 0.4495 | 0.4315 | 0.3143 | 0.2949 |
| y26n_2of4 | 0.4247 | 0.4096 | 0.2965 | 0.2787 |
| y26s_fp32 | 0.515 | 0.4918 | 0.4468 | 0.3592 |
| y26s_ov_int8 | 0.5065 | 0.4841 | 0.3882 | 0.3513 |

## CPU vs GPU (batch 1, same test images protocol)

| model | GPU | GPU_latency_ms | GPU_FPS | CPU_variant | CPU_latency_ms | CPU_FPS | GPU_speedup |
|---|---|---|---|---|---|---|---|
| y26n_fp32 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 3.68 | 269.5 | y26n_fp32 | 36.01 | 27.6 | 9.8 |
|  |  |  |  | y26n_ov_int8 | 18.95 | 51.4 | 5.1 |
| y26s_fp32 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 3.78 | 263.2 | y26s_fp32 | 85.47 | 12.0 | 22.6 |
|  |  |  |  | y26s_ov_int8 | 44.64 | 21.8 | 11.8 |
| y26n_fp16 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 3.82 | 248.6 | y26n_fp32 | 36.01 | 27.6 | 9.4 |
| y26s_fp16 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 3.91 | 248.4 | y26s_fp32 | 85.47 | 12.0 | 21.9 |

## Pruning (val split, measured on Kaggle)

| run | sparsity | val_mAP50_95_baseline | after_pruning | after_fine_tune | delta |
|---|---|---|---|---|---|
| pruned_2of4 | 50.0% | 0.4406 | 0.0017 | 0.4139 | -0.0266 |
| pruned_unstructured_30 | 30.0% | 0.4406 | 0.4352 | 0.4351 | -0.0055 |

Unstructured sparsity does not speed up dense CPU/GPU kernels; its gain is the compressed size (gzip_MB). 2:4 sparsity is accelerated only by sparse tensor cores (Ampere+, e.g. Jetson Orin via `trtexec --sparsity=enable`).

## End-to-end pipeline on `traffic_run_20260730_091601.mp4` (decode -> detect -> distance -> draw)

| model | frames | resolution | input | decode_ms | detect_ms | distance_ms | draw_ms | total_ms | pipeline_FPS | detector_only_FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| y26n_fp32 | 590 | 640x480 | 480x640 | 0.55 | 47.44 | 0.06 | 0.25 | 48.31 | 20.7 | 21.1 |
| y26n_ov_int8 | 590 | 640x480 | 480x640 | 0.43 | 21.59 | 0.05 | 0.13 | 22.21 | 45.0 | 46.3 |

- `y26n_fp32` detections: {'Pedestrian': 526, 'Stop Sign': 753}; median distance per class (m): {'Pedestrian': 14.8, 'Stop Sign': 25.9}

- `y26n_ov_int8` detections: {'Pedestrian': 585, 'Stop Sign': 638, 'Barrier': 1}; median distance per class (m): {'Pedestrian': 14.8, 'Stop Sign': 25.0, 'Barrier': 11.4}

Distances use `camera.yaml` (reference 1600x900, fx 1280 px). They are only metric if that file describes the camera that recorded the video.

**Warning:** the video is 640x480 but the camera file is 1600x900 (different aspect ratio), so it cannot be the same sensor mode. Calibrate this camera and pass `--camera` for metric distances.

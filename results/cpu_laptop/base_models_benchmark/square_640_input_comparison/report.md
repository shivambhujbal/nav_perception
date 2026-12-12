# CPU edge report

- **CPU:** AMD Ryzen 5 7535U with Radeon Graphics (12 logical cores, torch threads 6)
- **OS:** Windows 11, Python 3.12.6
- **Libraries:** torch 2.7.0+cpu, ultralytics 8.4.233, onnxruntime 1.22.1, openvino 2026.5.1-23908-ab249a03430-releases/2026/5.1
- **Protocol:** batch 1, imgsz 640, 200 test images preloaded in RAM, 20 warm-up runs discarded; latency = wall clock around predict() (pre + inference + post). mAP on the test split (every 3th image).

## Model variants on CPU (before / after optimisation)

| model | description | size_MB | gzip_MB | sparsity | latency_ms_p50 | latency_ms_p90 | pre_ms | infer_ms | post_ms | FPS | speedup | mAP50 | mAP50_95 | dmAP50_95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| y26n_fp32 | YOLO26n PyTorch FP32 (baseline) | 5.19 | 4.62 |  | 36.91 | 43.32 | 1.12 | 36.1 | 0.62 | 26.2 | 1.00x | 0.6522 | 0.3795 | +0.0000 |
| y26n_onnx | YOLO26n ONNX Runtime FP32 | 9.4 | 8.17 |  | 39.7 | 41.42 | 2.73 | 35.84 | 0.8 | 25.1 | 0.93x | 0.6406 | 0.3727 | -0.0068 |
| y26n_ov_fp32 | YOLO26n OpenVINO FP32 | 9.56 | 8.17 |  | 42.8 | 53.91 | 2.38 | 40.8 | 0.87 | 22.5 | 0.86x | 0.6406 | 0.3727 | -0.0068 |
| y26n_ov_int8 | YOLO26n OpenVINO INT8 (post-training quant.) | 3.19 | 2.1 |  | 31.64 | 45.3 | 4.19 | 28.13 | 1.14 | 29.4 | 1.17x | 0.6352 | 0.365 | -0.0145 |
| y26n_prune30 | YOLO26n 30% unstructured pruned + fine-tuned | 5.18 | 3.92 | 30% | 44.16 | 49.19 | 1.34 | 42.51 | 0.76 | 22.2 | 0.84x | 0.6478 | 0.3726 | -0.0069 |
| y26n_2of4 | YOLO26n 2:4 sparse + fine-tuned | 5.18 | 3.3 | 50% | 43.34 | 48.04 | 1.33 | 41.85 | 0.75 | 22.5 | 0.85x | 0.6378 | 0.3524 | -0.0271 |
| y26s_fp32 | YOLO26s PyTorch FP32 (baseline) | 19.37 | 17.76 |  | 88.12 | 118.69 | 1.36 | 89.13 | 0.8 | 10.9 | 1.00x | 0.7281 | 0.4532 | +0.0000 |
| y26s_ov_int8 | YOLO26s OpenVINO INT8 (post-training quant.) | 9.99 | 7.91 |  | 69.64 | 80.0 | 2.44 | 67.22 | 0.92 | 14.1 | 1.27x | 0.7218 | 0.4431 | -0.0101 |

## Per-class mAP50-95 (test)

| model | cone | barrier | stop_sign | pedestrian |
|---|---|---|---|---|
| y26n_fp32 | 0.4564 | 0.442 | 0.3215 | 0.298 |
| y26n_onnx | 0.4577 | 0.4314 | 0.301 | 0.3008 |
| y26n_ov_fp32 | 0.4577 | 0.4314 | 0.301 | 0.3008 |
| y26n_ov_int8 | 0.4481 | 0.4247 | 0.2885 | 0.2986 |
| y26n_prune30 | 0.4495 | 0.4315 | 0.3143 | 0.2949 |
| y26n_2of4 | 0.4247 | 0.4096 | 0.2965 | 0.2787 |
| y26s_fp32 | 0.515 | 0.4918 | 0.4468 | 0.3592 |
| y26s_ov_int8 | 0.5009 | 0.4815 | 0.4347 | 0.3555 |

## CPU vs GPU (batch 1, same test images protocol)

| model | GPU | GPU_latency_ms | GPU_FPS | CPU_variant | CPU_latency_ms | CPU_FPS | GPU_speedup |
|---|---|---|---|---|---|---|---|
| y26n_fp32 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 3.68 | 269.5 | y26n_fp32 | 36.91 | 26.2 | 10.0 |
|  |  |  |  | y26n_ov_int8 | 31.64 | 29.4 | 8.6 |
| y26s_fp32 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 3.78 | 263.2 | y26s_fp32 | 88.12 | 10.9 | 23.3 |
|  |  |  |  | y26s_ov_int8 | 69.64 | 14.1 | 18.4 |
| y26n_fp16 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 3.82 | 248.6 | y26n_fp32 | 36.91 | 26.2 | 9.7 |
| y26s_fp16 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 3.91 | 248.4 | y26s_fp32 | 88.12 | 10.9 | 22.5 |

## Pruning (val split, measured on Kaggle)

| run | sparsity | val_mAP50_95_baseline | after_pruning | after_fine_tune | delta |
|---|---|---|---|---|---|
| pruned_2of4 | 50.0% | 0.4406 | 0.0017 | 0.4139 | -0.0266 |
| pruned_unstructured_30 | 30.0% | 0.4406 | 0.4352 | 0.4351 | -0.0055 |

Unstructured sparsity does not speed up dense CPU/GPU kernels; its gain is the compressed size (gzip_MB). 2:4 sparsity is accelerated only by sparse tensor cores (Ampere+, e.g. Jetson Orin via `trtexec --sparsity=enable`).

## End-to-end pipeline on `traffic_run_20260730_091601.mp4` (decode -> detect -> distance -> draw)

| model | frames | resolution | decode_ms | detect_ms | distance_ms | draw_ms | total_ms | pipeline_FPS | detector_only_FPS |
|---|---|---|---|---|---|---|---|---|---|
| y26n_fp32 | 590 | 640x480 | 0.55 | 47.86 | 0.06 | 0.24 | 48.72 | 20.5 | 20.9 |
| y26n_ov_int8 | 590 | 640x480 | 0.44 | 28.7 | 0.06 | 0.14 | 29.36 | 34.1 | 34.8 |

- `y26n_fp32` detections: {'Pedestrian': 526, 'Stop Sign': 753}; median distance per class (m): {'Pedestrian': 14.8, 'Stop Sign': 25.9}

- `y26n_ov_int8` detections: {'Barrier': 138, 'Pedestrian': 637, 'Stop Sign': 802}; median distance per class (m): {'Barrier': 11.4, 'Pedestrian': 14.8, 'Stop Sign': 21.1}

Distances use `camera.yaml` (reference 1600x900, fx 1280 px). They are only metric if that file describes the camera that recorded the video.

**Warning:** the video is 640x480 but the camera file is 1600x900 (different aspect ratio), so it cannot be the same sensor mode. Calibrate this camera and pass `--camera` for metric distances.

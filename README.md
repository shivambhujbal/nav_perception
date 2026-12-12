# Navigation Perception: Object Detection + Distance Estimation on the Edge

**Author:** Shivam Rupesh Bhujbal · Machine Learning assignment for ERIC Robotics · [Contact](#8-contact)

A camera-based perception module for a small ground robot. It:

- **detects cones, barriers (road barricades) and stop signs**, plus **pedestrians**;
- **estimates how far away each object is** from camera geometry alone (one camera, no depth sensor), and labels it on the image, e.g. `Cone, 6.2m`;
- **runs in real time on edge hardware**: OpenVINO INT8 on a laptop CPU, and TensorRT FP16/INT8 on an NVIDIA Jetson Orin NX. Speed (FPS), accuracy (mAP) and power were measured before and after each optimisation.

The detector is **YOLO26** (Ultralytics) in two sizes: **n** (nano, 2.5 M parameters) and **s** (small, 10 M). Both were trained on a merged dataset of ~31k images, then fine-tuned on data aimed at the failures we found on our own track.

**Headline numbers** (YOLO26n, same test images, batch 1):

| Device | Before optimisation | After optimisation | Speed-up | Accuracy cost (mAP50-95) |
|---|---|---|---|---|
| Laptop CPU (AMD Ryzen 5 7535U) | 27.6 FPS (PyTorch FP32) | **51.4 FPS** (OpenVINO INT8) | 1.9x | −0.020 |
| Jetson Orin NX GPU | 33.8 FPS (PyTorch FP32) | **155.8 FPS** (TensorRT INT8) | 4.6x | −0.023 |

| Fine-tuning for our track (held-out track video) | Before | After |
|---|---|---|
| YOLO26n mAP50-95 | 0.354 | **0.619** |
| YOLO26s mAP50-95 | 0.289 | **0.664** |

---

## Contents
1. [Project structure](#1-project-structure)
2. [Quick start](#2-quick-start)
3. [The journey](#3-the-journey)
   1. [Building the dataset](#31-building-the-dataset)
   2. [Training on Kaggle](#32-training-on-kaggle-gpu)
   3. [Checking and optimising on the CPU](#33-checking-and-optimising-on-the-laptop-cpu)
   4. [Problems we found on our own track](#34-problems-we-found-on-our-own-track)
   5. [Fixing them: the fine-tune](#35-fixing-them-the-fine-tune)
   6. [Before vs after the fine-tune](#36-before-vs-after-the-fine-tune)
   7. [TensorRT engines on the Jetson Orin NX](#37-tensorrt-engines-on-the-jetson-orin-nx)
   8. [Live camera test on the Jetson](#38-live-camera-test-on-the-jetson)
   9. [Testing on a new video](#39-testing-on-a-new-video-lane-recording)
4. [Distance estimation](#4-distance-estimation)
5. [Limitations and next steps](#5-limitations-and-next-steps)
6. [Acknowledgements](#6-acknowledgements)
7. [Use of AI and my role](#7-use-of-ai-and-my-role)
8. [Contact](#8-contact)

---

## 1. Project structure

```
nav-perception/
├── configs/                          settings, no code
│   ├── detection_classes.yaml        the 4 classes and their real-world sizes (used for distance)
│   ├── base_dataset_sources.yaml     which public datasets are merged, and how their classes map
│   ├── finetune_dataset_sources.yaml settings for the targeted fine-tune data
│   ├── training_hyperparameters.yaml training settings
│   ├── default_camera.yaml           default camera model (nuImages front camera)
│   └── cameras/                      camera files: IMX477 + 3.2 mm lens, IMX219, laptop webcam template
│
├── navdet/                           the library (imported by every script)
│   ├── detector.py                   one wrapper for .pt / ONNX / OpenVINO / TensorRT models
│   ├── camera.py                     camera model: focal length, resizing, lens distortion
│   ├── distance.py                   the two distance estimates and how they are combined
│   ├── pipeline.py                   frame -> detect -> distance -> draw
│   ├── annotate.py, bev.py           drawing "Cone, 6.2m" labels; bird's-eye view
│   ├── stream.py                     reads images, folders, videos, USB and CSI cameras (with rotation)
│   ├── edge.py                       export / timing / accuracy helpers for the benchmarks
│   ├── data/                         dataset adapters, the dataset builder, fine-tune data builder
│   └── optim/prune.py                pruning (unstructured and 2:4)
│
├── scripts/                          every command-line tool, grouped by project stage
│   ├── 1_dataset/                    build_base_dataset, download_coco_stop_signs,
│   │                                 build_finetune_dataset, package_finetune_data_for_kaggle,
│   │                                 prepare_kaggle_offline_packages
│   ├── 2_training/                   train_base_models, finetune_on_track_data, prune_model
│   ├── 3_evaluation/                 check_known_failures, compare_models_side_by_side
│   ├── 4_export_and_benchmark/       export_models, benchmark_models,
│   │                                 cpu_benchmark_report, jetson_benchmark_report
│   ├── 5_jetson_deployment/          setup_jetson_environment.sh, package_bundle_for_jetson
│   ├── 6_inference/                  run_detection_with_distance  (images, videos, cameras)
│   └── 7_camera_and_distance/        capture_camera_frames, calibrate_camera_chessboard,
│                                     check_distance_accuracy
│
├── model_weights/                    trained models: y26n, y26s, y26n_ft, y26s_ft (.pt),
│                                     pruned variants, and OpenVINO INT8 exports for CPU
│
├── results/                          everything measured, by device and experiment
│   ├── dataset_building/logs/
│   ├── kaggle_gpu_training/
│   │   ├── training_runs/            curves, confusion matrices, sample batches for every run
│   │   ├── base_models/              GPU benchmark + images/demo_detections
│   │   ├── pruning/                  pruning before/after numbers
│   │   └── finetune/                 fine-tune before/after numbers
│   ├── cpu_laptop/
│   │   ├── early_smoke_tests/images/
│   │   ├── base_models_benchmark/          report.md, csv, images/, logs/, square_640_input_comparison/
│   │   ├── finetune_failure_checks/        failure_check.md, images/ (before vs after)
│   │   ├── finetuned_models_benchmark/     report.md, images/, videos/
│   │   └── lane_video_test/                images/, videos/, logs/
│   └── jetson_orin_nx/
│       ├── tensorrt_benchmark_base_y26n/                 report.md, logs/
│       ├── tensorrt_benchmark_finetuned_y26n_low_clocks/ report.md, logs/
│       ├── tensorrt_benchmark_finetuned_y26s_low_clocks/ report.md
│       ├── camera_test/videos/
│       └── lane_video_test/videos/
│
├── notebooks/kaggle_train_base_models.ipynb   the Kaggle GPU notebook (train -> prune -> export -> benchmark)
├── tests/test_distance.py            checks the distance maths against synthetic scenes with known answers
└── requirements.txt
```

**Not in this repository:**
- the datasets: they are public (see [Acknowledgements](#6-acknowledgements)) and rebuilt with `scripts/1_dataset/build_base_dataset.py`;
- TensorRT engines and ONNX files: TensorRT engines only run on the device that built them;
- one recording from an earlier ABAJA event that has another system's blue detection boxes burnt into the picture, and the videos made from it.

Every video in `results/` was re-encoded to H.264 at up to 1280 px wide so it plays in the browser and fits on GitHub.

> The notebook was run before the scripts were renamed, so it calls the old names, e.g. `scripts/train.py` is now `scripts/2_training/train_base_models.py`, and `scripts/benchmark.py` is now `scripts/4_export_and_benchmark/benchmark_models.py`.

---

## 2. Quick start

```bash
pip install -r requirements.txt

# detect + distance on a video, an image folder, or a camera (0 = USB webcam)
python scripts/6_inference/run_detection_with_distance.py \
    --weights model_weights/y26n_ft_openvino_int8_384x640_openvino_model \
    --source path/to/video.mp4 --imgsz 384x640 --device cpu --save

# the same on a Jetson with a TensorRT engine, camera mounted upside down
python3 scripts/6_inference/run_detection_with_distance.py \
    --weights model_weights/y26n_ft_engine_fp16_384x640.engine \
    --source 0 --imgsz 384x640 --rotate 180 \
    --camera configs/cameras/imx477_3p2mm_4x3.yaml --save

pytest -q        # distance-model tests
```

`--imgsz 384x640` matches 16:9 video. Exported models (ONNX, OpenVINO, TensorRT) have a fixed input shape, so use the camera's aspect ratio. Section 3.3 explains why that matters.

---

## 3. The journey

### 3.1 Building the dataset

**The problem:** no single public dataset labels all of cones, barriers and stop signs. BDD100K, for example, has no cone or barrier class, and stop signs only appear inside a generic "traffic sign" class. So we merged several sources, each used for what it labels well:

| Source | Used for |
|---|---|
| nuImages (front cameras) | cones, barriers, and the pedestrians in those images |
| Argoverse-HD | stop signs (a real `stop_sign` class) |
| COCO 2017 | 1.7k extra stop-sign images (`download_coco_stop_signs.py`) |
| Roboflow barricade sets, NSUT, our ABAJA set | Indian-style barricades, cones, pedestrians |
| BDD100K | extra pedestrians, plus ~8 % background images with no objects, to reduce false alarms |

The builder (`navdet/data/`, settings in `configs/base_dataset_sources.yaml`):
- maps every source's class names onto our 4 classes;
- drops boxes under 8 px;
- keeps each video sequence inside one split, so test frames never have near-copies in training;
- writes per-split statistics.

The result is **nav4**:

| Split | Images | Pedestrian | Cone | Barrier | Stop sign |
|---|---|---|---|---|---|
| Train | 26,330 | 52,683 | 30,599 | 37,737 | 7,237 |
| Val | 2,433 | 5,370 | 4,477 | 3,622 | 670 |
| Test | 2,978 | 4,824 | 2,866 | 4,650 | 1,237 |

**Why pedestrians:** for a robot moving among people, a person is the most important obstacle to range. The class is added as id 3, so the three required classes keep ids 0–2.

Logs: `results/dataset_building/logs/`.

### 3.2 Training on Kaggle (GPU)

Both models start from COCO-pretrained YOLO26 weights (transfer learning) and train on nav4 for 80 epochs at 640 px, batch 64, on a Kaggle RTX PRO 6000 GPU (`scripts/2_training/train_base_models.py`, notebook `notebooks/kaggle_train_base_models.ipynb`).

| Model | Parameters | Size | mAP50 | mAP50-95 | GPU latency (batch 1) |
|---|---|---|---|---|---|
| YOLO26n | 2.5 M | 5.2 MB | 0.646 | 0.373 | 3.68 ms |
| YOLO26s | 10 M | 19.4 MB | **0.723** | **0.449** | 3.78 ms |

mAP50-95 is the standard COCO accuracy score: the average precision across box-overlap thresholds from 0.50 to 0.95.

- **Training curves, confusion matrices and sample batches:** `results/kaggle_gpu_training/training_runs/yolo26n_nav4/` and `.../yolo26s_nav4/`.
- **GPU benchmark:** `results/kaggle_gpu_training/base_models/benchmark_gpu.csv`.
- **Example detections:** `results/kaggle_gpu_training/base_models/images/demo_detections/`.

On the big GPU, n and s run at nearly the same speed. At batch 1 such small networks are limited by Python and kernel-launch overhead, not by arithmetic. **So the speed comparison that matters is on the CPU and the Jetson.**

We also tried **pruning** (`scripts/2_training/prune_model.py`, `results/kaggle_gpu_training/pruning/`), on YOLO26n, validation mAP50-95:

| | Weights removed | Right after pruning | After 15 epochs of retraining |
|---|---|---|---|
| Baseline | 0 % | 0.441 | – |
| Unstructured, 30 % smallest weights | 30 % | 0.435 | 0.435 |
| 2:4 structured | 50 % | 0.002 | 0.414 |

Pruning made the model smaller when compressed, but **not faster** on normal (dense) CPU and GPU kernels; see 3.3. 2:4 sparsity can only be sped up by special sparse tensor cores, and we did not get to test those on the Jetson.

### 3.3 Checking and optimising on the laptop CPU

`scripts/4_export_and_benchmark/cpu_benchmark_report.py` exports each model to ONNX and OpenVINO (FP32 and INT8), then times it. INT8 means 8-bit integers instead of 32-bit floats; it is calibrated on validation images with NNCF. The test uses the same test images at batch 1 and records accuracy. CPU: AMD Ryzen 5 7535U, 6 cores. Full report: `results/cpu_laptop/base_models_benchmark/report.md`.

| Variant | Size MB | mAP50-95 | Latency ms | FPS |
|---|---|---|---|---|
| YOLO26s PyTorch FP32 | 19.4 | 0.453 | 85.5 | 12.0 |
| YOLO26s OpenVINO INT8 | 9.9 | 0.433 | 44.6 | **21.8** |
| YOLO26n PyTorch FP32 | 5.2 | 0.380 | 36.0 | 27.6 |
| YOLO26n ONNX FP32 | 9.3 | 0.368 | 23.4 | 42.8 |
| YOLO26n OpenVINO FP32 | 9.5 | 0.368 | 27.6 | 34.6 |
| YOLO26n OpenVINO INT8 | **3.2** | 0.360 | **19.0** | **51.4** |
| YOLO26n 30 % pruned | 5.2 | 0.373 | 40.1 | 24.5 |
| YOLO26n 2:4 pruned | 5.2 | 0.352 | 41.6 | 23.7 |

**What we learned:**
- **INT8 OpenVINO is 1.9x faster for both n and s**, for about 0.02 mAP50-95. Quantisation itself costs only 0.008; the rest comes from the fixed export shape (next point).
- **The export shape matters more than expected.** Our first run exported at a square 640x640, and the "optimised" ONNX and OpenVINO models came out *slower* than PyTorch. PyTorch only processes the image's own rectangle (384x640 for 16:9), while a 640x640 export processes 1.7x more pixels, mostly grey padding. After re-exporting at 384x640, INT8 went from 29 to 51 FPS. The first run is kept for comparison: `results/cpu_laptop/base_models_benchmark/square_640_input_comparison/report.md`.
- **Pruning did not speed up the CPU,** as expected for dense kernels.
- **End to end on a 640x480 track recording** (decode, detect, distance, draw; the recording itself is not published), INT8 OpenVINO ran at **45 FPS** against 20.7 for PyTorch. The detector takes 97 % of the frame time; distance takes 0.05 ms.

Example detections: `results/cpu_laptop/base_models_benchmark/images/demo_detections/`. Early smoke tests: `results/cpu_laptop/early_smoke_tests/images/`.

### 3.4 Problems we found on our own track

On our own track recording (`actual_track.mp4`), the models looked good on the test set but failed in three ways. Each one was measured before anything was changed:

| What went wrong | What we measured | Why |
|---|---|---|
| People standing next to barricades disappeared | At 3 % confidence YOLO26n gave them nothing, while the barricades scored 0.8 | The barricade datasets never label people. A COCO person detector found **unlabelled people in 21–22 % of their images**, so the model learned "person beside a barricade = background" |
| Close-up cones were missed | Cones zoomed to 70 % of frame height: **0 of 15** found | In training, cones are tiny: median 4.7 % of image height |
| Round speed-limit signs called "stop sign"; Indian barricades missed | 17 of 200 test scenes had a false stop sign | Our track's look was barely in the training data |

### 3.5 Fixing them: the fine-tune

`scripts/1_dataset/build_finetune_dataset.py` (settings in `configs/finetune_dataset_sources.yaml`) builds an add-on dataset with **one fix per cause**:

1. **Relabel:** add the missing people to the barricade images, using a COCO-pretrained detector, without duplicating existing boxes.
2. **Zoomed cones:** 3,000 crops of real cones that fill 20–60 % of the frame.
3. **Track frames from our own videos,** labelled by an ensemble:
   - a COCO model for people and stop signs;
   - our YOLO26s for cones and barriers;
   - older ABAJA models for track cones and barricades.

   Frames where the models disagreed were flagged for review. One barricade that every model missed was boxed once by hand, then followed through the video by template matching. **The held-out test video (`actual_track.mp4`) is never used for training.**
4. **Pasted barricades:** cut-outs of real barricades (made with SAM, Segment Anything) blended onto road backgrounds.
5. **Hard negatives:** speed-limit signs pasted with **no** label, so "red ring" stops meaning "stop sign".

That is 11.4k extra images. `scripts/1_dataset/package_finetune_data_for_kaggle.py` packs them into one zip. `scripts/2_training/finetune_on_track_data.py` then fine-tunes both models on Kaggle for up to 30 epochs (early stopping; SGD, learning rate 0.002), starting from the nav4 weights. Training curves: `results/kaggle_gpu_training/training_runs/y26n_ft/` and `.../y26s_ft/`.

### 3.6 Before vs after the fine-tune

**Accuracy** (`results/kaggle_gpu_training/finetune/`):

| Test set | Model | mAP50-95 before | mAP50-95 after |
|---|---|---|---|
| Held-out track video | YOLO26n | 0.354 | **0.619** |
| Held-out track video | YOLO26s | 0.289 | **0.664** |
| General test (missing people added) | YOLO26n | 0.372 | 0.361 |
| General test (missing people added) | YOLO26s | 0.447 | 0.446 |

**Targeted checks on held-out data** (`scripts/3_evaluation/check_known_failures.py`; full table in `results/cpu_laptop/finetune_failure_checks/failure_check.md`):

| Check | YOLO26n before → after | YOLO26s before → after |
|---|---|---|
| Close-up cone found at 50 % of frame height (of 40) | 10 → **39** | 7 → **38** |
| Close-up cone found at 70 % of frame height (of 40) | 1 → **36** | 0 → **37** |
| Speed-limit signs called "stop sign" (of 200 scenes) | 17 → **0** | 17 → **1** |
| Track frames with a person *and* a barricade found (of 187) | 2 → **22** | 7 → **22** |

**Cost:** on the general test set the scores stay within about 0.01, except YOLO26n's stop-sign AP, which drops from 0.32 to 0.27. The sign negatives cost the small model some recall on tiny real stop signs.

**Speed is unchanged**, since the network is the same: on the CPU, the fine-tuned YOLO26n INT8 runs at 54 FPS and YOLO26s INT8 at 21 FPS (`results/cpu_laptop/finetuned_models_benchmark/report.md`). Across the 1,860 track-video frames, INT8 YOLO26n made 1,082 barrier detections (was 654) and 908 pedestrian detections (was 404).

**See it:**
- `results/cpu_laptop/finetuned_models_benchmark/videos/before_vs_after_finetune_y26n.mp4`: side-by-side video;
- `results/cpu_laptop/finetuned_models_benchmark/images/before_vs_after_finetune/`: still frames from it;
- `results/cpu_laptop/finetune_failure_checks/images/`: close-up cones before vs after (`sheet.jpg`).

*Caveat:* the track test labels were made by models, not by hand, so the track score measures agreement with those labelling models.

### 3.7 TensorRT engines on the Jetson Orin NX

TensorRT engines only run on the GPU and TensorRT version that built them, so they are **built on the Jetson itself**. Setup:
- `scripts/5_jetson_deployment/setup_jetson_environment.sh` installs Ultralytics without replacing NVIDIA's PyTorch or OpenCV;
- `scripts/4_export_and_benchmark/jetson_benchmark_report.py` builds FP16 and INT8 engines, then times them, scores mAP, and logs board power from `tegrastats`.

Hardware and software: Jetson Orin NX developer kit, JetPack 6 (L4T R36), TensorRT 10.3, MAXN power mode.

**Base YOLO26n** (`results/jetson_orin_nx/tensorrt_benchmark_base_y26n/report.md`):

| Variant | Latency ms | FPS | Power W | FPS per watt | mAP50-95 |
|---|---|---|---|---|---|
| PyTorch FP32 | 27.7 | 33.8 | 13.3 | 2.5 | 0.373 |
| PyTorch FP16 | 28.6 | 32.0 | 12.4 | 2.6 | 0.369 |
| TensorRT FP16 | 6.7 | 146.7 | 14.3 | 10.3 | 0.361 |
| TensorRT INT8 | **6.3** | **155.8** | 13.4 | **11.7** | 0.350 |

- **TensorRT is the optimisation that matters on the Jetson: 4.4x faster than PyTorch on the same GPU.** PyTorch FP16 alone gives nothing; TensorRT gains by fusing layers.
- **The board draws about the same power either way, so efficiency (FPS per watt) rises 4.6x.**
- **INT8 adds little over FP16 for such a small network.** Python pre- and post-processing (3.7 ms) already takes longer than the network itself.
- **Full pipeline on the track video: 140 FPS (INT8), 128 FPS (FP16).** The laptop CPU runs the same video at 48.8 FPS.
- **INT8 calibration should match the scene.** INT8 calibrated on dataset images found 269 barrier boxes on the track video, against 408 for FP16. **So we use FP16 for the track.**

**Fine-tuned models** (`.../tensorrt_benchmark_finetuned_y26n_low_clocks/` and `.../tensorrt_benchmark_finetuned_y26s_low_clocks/`):

| Engine | mAP50-95 (general test) | Track video, FP16 |
|---|---|---|
| y26n_ft TensorRT FP16 | 0.349 | 489 barrier boxes (base: 408) |
| y26n_ft TensorRT INT8 | 0.340 | – |
| y26s_ft TensorRT FP16 | 0.426 | – |

**Speed in these runs is not comparable.** They ran about 2.7x slower than the base run, at half the board power (~7 W against ~14 W). Every stage slowed down equally, CPU steps included, which points to lower clock speeds rather than slower models. Most likely `jetson_clocks` was not re-applied after a reboot (it does not persist). The networks are the same size as the base ones, so the same speed is expected at full clocks. We did not get to re-run them. In that low-clock state, YOLO26s_ft ran the 1080p lane video at 28.5 FPS end to end.

Logs of every run: `logs/` inside each folder.

### 3.8 Live camera test on the Jetson

We connected a USB camera with a 3.2 mm, 120° wide-angle lens to the Jetson (`results/jetson_orin_nx/camera_test/videos/`):

1. **`1_usb_camera_upside_down_no_rotation.mp4`:** the first recording found almost no one. The camera was mounted **upside down**, and the model had never seen upside-down people.
2. **`2_same_recording_rotated_180_processed_on_cpu.mp4`:** the same recording with the image turned 180°, giving 635 pedestrian detections over 803 frames. We added `--rotate 0/90/180/270` to the inference script; on a CSI camera the Jetson's video converter does the turn in hardware.
3. **`3_...run1.mp4` and `4_...run2.mp4`:** live runs on the Jetson with `--rotate 180`.

The camera first sent no frames to OpenCV (`select() timeout`). The camera only streams fast in MJPG format, so the stream reader now asks USB cameras for MJPG at 640x480.

**Honest result:** indoors, without real cones or barricades, the detector performs poorly. Confidence is low, people very close to the camera are missed, and a table was once called a barrier. That is expected: it was trained on outdoor road scenes. The outdoor test on a full track with this camera is still to be done.

### 3.9 Testing on a new video (lane recording)

A new 1080p recording of a lane course with people, barricades, sponsor boards and a row of cones (`results/cpu_laptop/lane_video_test/`). It was not used in training.

| | y26n_ft | y26s_ft |
|---|---|---|
| Speed, laptop CPU, OpenVINO INT8, full pipeline | **40.7 FPS** | 18.0 FPS |
| Frames with a pedestrian | 1,355 | 1,339 |
| Frames with a barrier | 463 | 389 |
| Frames with a cone | 99 | 103 |
| Frames with a false stop sign | 20 | 2 |

- **Both found all five cones** in the final stretch. Only n caught the one cut off at the image edge.
- **Both found the red barricades;** sponsor boards were not mistaken for barriers. A very small barricade far down the road was missed.
- **The one real mistake:** y26n_ft called a white direction-arrow sign a stop sign for about 2 seconds. That sign type was not among the hard negatives.

**See it:**
- `images/lane_cmp_*.jpg`: n vs s on the same frames;
- `videos/`: full annotated videos;
- `logs/`: every detection with its distance;
- the same video on the Jetson (TensorRT FP16): `results/jetson_orin_nx/lane_video_test/videos/`.

The camera that recorded this video is unknown, so its distances use the default camera model and are only rough.

---

## 4. Distance estimation

`navdet/distance.py` uses **two independent estimates** from the pinhole camera model, then combines them.

**1. Known object size (similar triangles).** An object of real height `H` at distance `Z` appears `h = f·H/Z` pixels tall, so

```
Z = f · H / h_px
```

`f` is the focal length in pixels. Real sizes are in `configs/detection_classes.yaml`: cone 0.70 m tall, barrier 1.0 m, pedestrian 1.70 m, stop sign 0.75 m **wide**. Width is used for stop signs because the pole can make the box taller.

**2. Ground-plane contact.** For objects standing on the road, the bottom of the box is where they touch the ground. The camera is at height `h`, tilted down by `θ`. The ray to the box's bottom row `v` points `α = θ + atan((v − cy)/f)` below the horizon, so

```
Z = h / tan(α)
```

**Combining them.** Each estimate gets an uncertainty: box-edge error, size spread per class, and tilt error. The estimates are then averaged with weights of 1/variance. If the box is cut by the image edge, the size estimate is skipped; if the bottom is out of view, the ground estimate is skipped. The sideways offset `X = (u − cx)·Z/f` gives the final range `√(X² + Z²)`.

**Lens distortion.** Our camera has a 120° wide-angle lens. A distortion-free 3.2 mm lens on that sensor would see only 89°, so the extra width comes from strong barrel (fish-eye) distortion. Without correction, objects near the image edges look smaller, and their distances come out too long. In a simulation, a cone 50° off-axis read 32 % too far. The code can undistort each box before the formulas (`Camera.undistort_box`), using a fish-eye model. Because no chessboard calibration was available yet, the lens model in `configs/cameras/imx477_3p2mm_*.yaml` is **estimated from the datasheet**: the 3.2 mm focal length plus the 120° field of view. Mounting: height 1.46 m, camera level (0° tilt).

`tests/test_distance.py` projects objects with known 3D positions through the camera model and checks every estimate (19 tests). The tests cover tilted cameras, objects cut by the image edge, resizing, and fish-eye lenses.

### What it lacks

- **No real camera calibration yet.** The proper way to measure a camera is a **chessboard calibration**: photograph a printed chessboard 15–30 times from different angles. OpenCV then fits the focal length, the image centre and the lens distortion. The scripts for this are ready (`scripts/7_camera_and_distance/capture_camera_frames.py` and `calibrate_camera_chessboard.py --model auto`). I have not done this calibration yet: I am still learning the procedure and ran out of time. So all distances on the live camera rest on datasheet values and an estimated lens model.
- **Not checked with a tape measure.** `scripts/7_camera_and_distance/check_distance_accuracy.py` compares against known distances (a cone at 2, 4, 6, 8, 10 m) and says which parameter is off. It has not been run with the real camera.
- **The camera's real sensor area is unclear.** The USB camera reports a top resolution of 3840x3024, not the sensor's full 4056x3040. Its modes may crop the sensor, which would change the effective focal length.
- **Close objects get no distance.** With the camera level at 1.46 m, the ground only comes into view about 1.5–2.5 m ahead. A cone closer than that has its base cut off, so neither method applies.
- **Size priors are class averages.** A 0.45 m cone read with the 0.70 m prior comes out about 1.5x too far. Children are read as too far away as well.
- **Flat road and known tilt assumed.** At 10 m, a 1° error in tilt changes the ground estimate by about 10 %.
- **Video from other cameras is not metric.** The dataset images and the lane video come from unknown cameras, so their distances are only approximate.

---

## 5. Limitations and next steps

- **Calibrate the camera with a chessboard and verify with a tape measure.** This is the biggest open item for distance accuracy (section 4).
- **Re-time the fine-tuned engines with `sudo jetson_clocks`** for comparable Jetson speeds.
- **Add direction-arrow signs as hard negatives,** and oversample small real stop signs to win back YOLO26n's stop-sign accuracy.
- **Calibrate INT8 on track frames** so the INT8 engine stops dropping barriers.
- **Label the held-out track frames by hand,** so the track score becomes a true measurement.
- **Test 2:4 sparsity on the Orin's sparse tensor cores,** and move pre-processing to the GPU (e.g. DeepStream), now the largest cost after TensorRT.
- **Smooth distances over time per tracked object.** ByteTrack is already available with `--track`.

---

## 6. Acknowledgements

This work builds on the following open datasets and tools. We thank their authors and maintainers:

- **nuImages** (part of the nuScenes project), Motional;
- **Argoverse-HD**, built on the Argoverse dataset by Argo AI;
- **BDD100K**, Berkeley DeepDrive, University of California, Berkeley;
- **Microsoft COCO: Common Objects in Context**;
- the barricade, cone and traffic-sign datasets shared by their creators on **Roboflow Universe**, and the **NSUT** dataset;
- **Ultralytics YOLO** (YOLO26);
- **Segment Anything (SAM)**, Meta AI;
- **OpenCV**, **PyTorch**, **OpenVINO** and **NNCF** (Intel), **ONNX Runtime**;
- **NVIDIA TensorRT and JetPack**;
- **Kaggle**, for the GPU time used for training.

Thanks also to **ERIC Robotics** for setting this assignment and for the opportunity.


## 7. Use of AI and my role

**AI assistance.** I used an AI assistant (Anthropic's Claude) throughout this project as a coding and documentation partner. It helped to:
- write and refactor code: the dataset builders, training and benchmark scripts, the distance model and the Jetson tooling;
- debug problems, e.g. the slow square exports, the upside-down camera, and the USB camera timeout;
- analyse results and design the targeted checks;
- write the documentation, including this README.

**My role.** I defined the problem and directed the work:
- chose the datasets and approach;
- collected our own track and lane recordings;
- ran all training and fine-tuning on Kaggle;
- set up the Jetson Orin NX, built the TensorRT engines and ran every on-device benchmark;
- mounted and tested the camera;
- checked the results at each step and decided what to fix next.

All numbers in this README come from real runs on Kaggle, my laptop and the Jetson; their logs and reports are in `results/`.

---

## 8. Contact

- **Name:** Shivam Rupesh Bhujbal
- **Phone:** +91 9421398207
- **Email:** shivamopentoall10@gmail.com
- **GitHub:** [shivambhujbal](https://github.com/shivambhujbal)

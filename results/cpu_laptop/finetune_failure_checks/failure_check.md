# Failure checks (held-out data, conf 0.25)

## 1. Close-up cones: found out of 40, by cone height in a 640x480 frame

| model | 5% | 20% | 35% | 50% | 70% |
|---|---|---|---|---|---|
| y26n | 37 | 34 | 25 | 10 | 1 |
| y26n_ft | 37 | 39 | 38 | 39 | 36 |
| y26s | 38 | 37 | 21 | 7 | 0 |
| y26s_ft | 38 | 38 | 38 | 38 | 37 |

## 2. Round speed-limit signs (dataset_sign_3/val) on empty roads: 200 scenes

| model | scenes with a false stop sign | rate |
|---|---|---|
| y26n | 17 | 0.085 |
| y26n_ft | 0 | 0.0 |
| y26s | 17 | 0.085 |
| y26s_ft | 1 | 0.005 |

## 3. Held-out track video (actual_track.mp4), every 10th frame

| model | frames sampled | with person | with barricade | with both | person score @frame 1714 | person score @frame 1869 |
|---|---|---|---|---|---|---|
| y26n | 187 | 55 | 59 | 2 | 0.05 | 0.0 |
| y26n_ft | 187 | 62 | 71 | 22 | 0.65 | 0.82 |
| y26s | 187 | 70 | 25 | 7 | 0.62 | 0.0 |
| y26s_ft | 187 | 66 | 71 | 22 | 0.79 | 0.82 |

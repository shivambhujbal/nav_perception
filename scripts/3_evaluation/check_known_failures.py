"""Targeted before/after checks for the three failures the fine-tune was built to fix,
using data no model saw in training.

  1. close-up cones   - nav4 TEST cones zoomed so they fill 5-70 % of a 640x480 frame
  2. round speed signs - dataset_sign_3/VAL crops pasted on empty test road scenes;
                         any "stop_sign" prediction is a false alarm
  3. people at barricades - the held-out track video: frames where a person is found,
                         and the person score at two frames where they were lost before

    python scripts/3_evaluation/check_known_failures.py --models y26n=model_weights/y26n.pt y26n_ft=model_weights/y26n_ft.pt
Writes results/cpu_laptop/finetune_failure_checks/failure_check.md and .json.
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from navdet.config import REPO_ROOT, WEIGHTS_DIR
from navdet.data.finetune import iou, load_rgba, read_labels, to_xyxy
from navdet.edge import markdown_table

CONE, BARRIER, STOP, PED = 0, 1, 2, 3
W, H = 640, 480
FRACS = (0.05, 0.20, 0.35, 0.50, 0.70)


def cone_cases(base: Path, n: int, rng: random.Random):
    """Cone boxes from the test split that are big enough to zoom without heavy blur."""
    cases = []
    for lp in sorted((base / "labels" / "test").glob("*.txt")):
        if not lp.stem.startswith(("nuimages", "abaja_iter1")):
            continue
        lab = read_labels(lp)
        if not len(lab):
            continue
        img_p = base / "images" / "test" / f"{lp.stem}.jpg"
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        for b in to_xyxy(lab[lab[:, 0] == CONE], im.shape[1], im.shape[0]):
            if b[3] - b[1] >= 50:
                cases.append((img_p, b))
    rng.shuffle(cases)
    return cases[:n]


def zoom(img: np.ndarray, box: np.ndarray, frac: float, rng: random.Random):
    """Scale so the cone is frac*H tall, cut a WxH window around it (gray padding)."""
    s = frac * H / (box[3] - box[1])
    big = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA)
    b = box * s
    cx = (b[0] + b[2]) / 2 + rng.uniform(-0.25, 0.25) * W
    cy = (b[1] + b[3]) / 2 + rng.uniform(-0.1, 0.2) * H
    x0, y0 = int(cx - W / 2), int(cy - H / 2)
    canvas = np.full((H, W, 3), 114, np.uint8)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + W, big.shape[1]), min(y0 + H, big.shape[0])
    canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = big[sy0:sy1, sx0:sx1]
    return canvas, b - [x0, y0, x0, y0]


def found(res, cls_id, box, thr=0.3) -> bool:
    bx = res.boxes
    m = bx.cls.cpu().numpy().astype(int) == cls_id
    return bool(m.any() and iou(box[None], bx.xyxy.cpu().numpy()[m]).max() >= thr)


def check_cones(models, base, n, conf, rng):
    cases = cone_cases(base, n, rng)
    imgs = {f: [zoom(cv2.imread(str(p)), b, f, rng) for p, b in cases] for f in FRACS}
    out = {}
    for name, m in models.items():
        out[name] = {f"{int(f * 100)}%": sum(found(m(im, conf=conf, verbose=False)[0], CONE, b) for im, b in imgs[f])
                     for f in FRACS}
    return out, len(cases)


def check_signs(models, base, signs_dir, n, conf, rng):
    bgs = sorted((base / "images" / "test").glob("bdd100k_neg_*.jpg"))
    crops = load_rgba(signs_dir)
    scenes = []
    for i in range(n):
        im = cv2.resize(cv2.imread(str(rng.choice(bgs))), (W, H))
        for _ in range(rng.randint(1, 2)):
            c = rng.choice(crops)
            h = max(12, int(rng.uniform(0.04, 0.15) * H))
            c = cv2.resize(c, (max(8, int(c.shape[1] * h / c.shape[0])), h))
            x, y = rng.randint(0, W - c.shape[1]), rng.randint(int(0.1 * H), int(0.6 * H))
            a = c[..., 3:4] / 255.0
            roi = im[y:y + h, x:x + c.shape[1]]
            roi[:] = (a * c[..., :3] + (1 - a) * roi).astype(np.uint8)
        scenes.append(im)
    out = {}
    for name, m in models.items():
        fa = sum(bool((m(im, conf=conf, verbose=False)[0].boxes.cls == STOP).any()) for im in scenes)
        out[name] = {"scenes with a false stop sign": fa, "rate": round(fa / n, 3)}
    return out


def check_video(models, video, every, conf, probe_frames):
    cap = cv2.VideoCapture(str(video))
    frames, i = {}, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % every == 0 or i in probe_frames:
            frames[i] = fr
        i += 1
    out = {}
    for name, m in models.items():
        n_ped = n_bar = n_both = 0
        probe = {}
        for idx, fr in frames.items():
            r = m(fr, conf=0.01, verbose=False)[0]
            cls, cf = r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()
            p = cf[cls == PED].max() if (cls == PED).any() else 0.0
            bar = (cf[cls == BARRIER] >= conf).any()
            if idx in probe_frames:
                probe[f"person score @frame {idx}"] = round(float(p), 2)
            if idx % every == 0:
                n_ped += p >= conf
                n_bar += bar
                n_both += (p >= conf) and bar
        sampled = sum(1 for k in frames if k % every == 0)
        out[name] = {"frames sampled": sampled, "with person": int(n_ped), "with barricade": int(n_bar),
                     "with both": int(n_both), **probe}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    w = WEIGHTS_DIR
    ap.add_argument("--models", nargs="+", default=[f"y26n={w / 'y26n.pt'}", f"y26n_ft={w / 'y26n_ft.pt'}",
                                                     f"y26s={w / 'y26s.pt'}", f"y26s_ft={w / 'y26s_ft.pt'}"])
    ap.add_argument("--base", default=REPO_ROOT / "datasets/nav4")
    ap.add_argument("--signs", default=REPO_ROOT.parent / "dataset_sign_3/val")
    ap.add_argument("--video", default=REPO_ROOT.parent / "OD videos/actual_track.mp4")
    ap.add_argument("--probe", type=int, nargs="*", default=[1714, 1869])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()

    from ultralytics import YOLO
    models = {k: YOLO(v) for k, v in (s.split("=", 1) for s in a.models)}
    base = Path(a.base)

    cones, n_cones = check_cones(models, base, a.n, a.conf, random.Random(0))
    signs = check_signs(models, base, Path(a.signs), a.n * 5, a.conf, random.Random(1))
    video = check_video(models, Path(a.video), 10, a.conf, set(a.probe))

    md = [f"# Failure checks (held-out data, conf {a.conf})\n",
          f"## 1. Close-up cones: found out of {n_cones}, by cone height in a 640x480 frame\n",
          markdown_table([{"model": k, **v} for k, v in cones.items()]),
          f"\n## 2. Round speed-limit signs (dataset_sign_3/val) on empty roads: {a.n * 5} scenes\n",
          markdown_table([{"model": k, **v} for k, v in signs.items()]),
          f"\n## 3. Held-out track video ({Path(a.video).name}), every 10th frame\n",
          markdown_table([{"model": k, **v} for k, v in video.items()])]
    text = "\n".join(md) + "\n"
    print(text)
    out = REPO_ROOT / "results" / "cpu_laptop" / "finetune_failure_checks" / "failure_check"
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps({"cones": cones, "signs": signs, "video": video}, indent=2))
    print(f"[saved] {out}.md")


if __name__ == "__main__":
    main()

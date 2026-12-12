"""Run several models on the same images and save side-by-side panels (one per image)
plus a contact sheet, to eyeball differences on images without labels.

    python scripts/3_evaluation/compare_models_side_by_side.py --models old=model_weights/y26n_openvino_int8_384x640_openvino_model \
        new=model_weights/y26n_ft_openvino_int8_384x640_openvino_model \
        --source path/to/images --only-class cone --n 2000 --keep 16

--only-class keeps images where at least one model finds that class (to search a big
unlabelled folder for cones); omit it to compare on every image.
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from navdet.config import REPO_ROOT
from navdet.edge import parse_imgsz

COLORS = {"cone": (0, 140, 255), "barrier": (0, 220, 220), "stop_sign": (0, 0, 255), "pedestrian": (0, 200, 0)}
IMG = {".jpg", ".jpeg", ".png", ".bmp"}


def draw(img, res, title, width):
    s = width / img.shape[1]
    out = cv2.resize(img, (width, int(img.shape[0] * s)))
    for b, c, cf in zip(res.boxes.xyxy.cpu().numpy() * s, res.boxes.cls.cpu().numpy().astype(int),
                        res.boxes.conf.cpu().numpy()):
        name = res.names[c]
        col = COLORS.get(name, (255, 255, 255))
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        cv2.putText(out, f"{name} {cf:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(out, title, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="label=weights (pt or export folder)")
    ap.add_argument("--source", required=True, help="image folder (searched recursively) or one image")
    ap.add_argument("--imgsz", type=parse_imgsz, default=(384, 640))
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--n", type=int, default=0, help="random sample of this many images (0 = all)")
    ap.add_argument("--only-class", help="keep images where some model finds this class")
    ap.add_argument("--keep", type=int, default=0, help="stop after this many kept images (0 = no limit)")
    ap.add_argument("--width", type=int, default=640, help="panel width")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=REPO_ROOT / "results" / "comparisons")
    a = ap.parse_args()

    from ultralytics import YOLO
    models = {k: YOLO(v, task="detect") for k, v in (m.split("=", 1) for m in a.models)}
    src = Path(a.source)
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG)
    if a.n and len(files) > a.n:
        files = random.Random(a.seed).sample(files, a.n)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    kept, counts = [], {k: 0 for k in models}
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        if img is None:
            continue
        res = {k: m(img, imgsz=a.imgsz, conf=a.conf, verbose=False)[0] for k, m in models.items()}
        hits = {k: sum(r.names[int(c)] == a.only_class for c in r.boxes.cls) if a.only_class else len(r.boxes)
                for k, r in res.items()}
        for k, h in hits.items():
            counts[k] += h > 0
        if a.only_class and not any(hits.values()):
            continue
        panel = cv2.hconcat([draw(img, r, f"{k}: {hits[k]} {a.only_class or 'objects'}", a.width)
                             for k, r in res.items()])
        dst = out / f"{len(kept):03d}_{f.stem}.jpg"
        cv2.imwrite(str(dst), panel)
        kept.append(panel)
        if a.keep and len(kept) >= a.keep:
            print(f"  stopped after {i + 1} images")
            break

    what = f"with a {a.only_class}" if a.only_class else "with any detection"
    print(f"images {what}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    if kept:
        h = max(p.shape[0] for p in kept)
        rows = [cv2.copyMakeBorder(p, 0, h - p.shape[0] + 4, 0, 0, cv2.BORDER_CONSTANT) for p in kept[:12]]
        cv2.imwrite(str(out / "sheet.jpg"), cv2.vconcat(rows) if len(rows) > 1 else rows[0])
    print(f"[saved] {len(kept)} panels in {out}")


if __name__ == "__main__":
    main()

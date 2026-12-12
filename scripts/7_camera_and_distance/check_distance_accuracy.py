"""Check the distance estimate against tape-measured ground truth.

Put one object at known distances and photograph it with the calibrated camera.
The true distance and class go in the file name:

    distance_test/cone_2.0m_000.jpg   cone_4.5m_000.jpg   pedestrian_6m_001.jpg ...

    python scripts/7_camera_and_distance/check_distance_accuracy.py --weights best.pt --images distance_test --camera configs/default_camera.yaml

For every image the largest detection of the named class is compared with the
truth (distance measured along the floor from the point under the lens to the
object's base). Prints a table, error statistics per class and method, and a
hint about which camera parameter is wrong if the error is systematic.
"""
import argparse
import re
import statistics
from pathlib import Path

import cv2

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from navdet.edge import parse_imgsz
from navdet.camera import Camera
from navdet.config import CONFIG_DIR, REPO_ROOT, load_classes
from navdet.detector import Detector
from navdet.distance import DistanceEstimator
from navdet.edge import markdown_table
from navdet.pipeline import NavPerception

NAME = re.compile(r"(?P<cls>[a-z_]+?)_(?P<d>\d+(?:\.\d+)?)m", re.I)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--camera", default=CONFIG_DIR / "default_camera.yaml")
    ap.add_argument("--classes", default=CONFIG_DIR / "detection_classes.yaml")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=parse_imgsz, default=640, help="640 or HxW, e.g. 384x640 (16:9) / 480x640 (4:3)")
    ap.add_argument("--out", default=REPO_ROOT / "results" / "distance_check")
    a = ap.parse_args()

    classes = load_classes(a.classes)
    cam = Camera.from_yaml(a.camera)
    pipe = NavPerception(Detector(a.weights, classes, a.imgsz, a.conf, device="cpu"), DistanceEstimator(cam))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for f in sorted(Path(a.images).iterdir()):
        m = NAME.search(f.stem)
        if not m or f.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        spec = classes.resolve(m["cls"])
        if spec is None:
            print(f"  skip {f.name}: unknown class '{m['cls']}'")
            continue
        truth = float(m["d"])
        img = cv2.imread(str(f))
        res = pipe(img)
        cv2.imwrite(str(out / f.name), pipe.annotate(img, res, verbose=True))
        cands = [(det, d) for det, d in res.items if det.cls.name == spec.name and d is not None]
        if not cands:
            rows.append({"image": f.name, "class": spec.name, "true_m": truth, "est_m": "miss"})
            continue
        det, d = max(cands, key=lambda it: (it[0].box[2] - it[0].box[0]) * (it[0].box[3] - it[0].box[1]))
        err = d.distance_m - truth
        rows.append({"image": f.name, "class": spec.name, "true_m": truth, "est_m": round(d.distance_m, 2),
                     "err_m": round(err, 2), "err_pct": round(100 * err / truth, 1),
                     "sigma_m": round(d.sigma_m, 2), "within_2sigma": abs(err) <= 2 * d.sigma_m,
                     "method": d.method, "box_h_px": round(det.box[3] - det.box[1], 1),
                     "conf": round(det.conf, 2)})

    if not rows:
        raise SystemExit("no images named like cone_3.0m_000.jpg found")
    print(markdown_table(rows))
    hits = [r for r in rows if r["est_m"] != "miss"]
    print(f"\ndetected {len(hits)}/{len(rows)}")
    if hits:
        groups = {}
        for r in hits:
            groups.setdefault(("all", "all"), []).append(r)
            groups.setdefault((r["class"], r["method"]), []).append(r)
        summary = [{"class": c, "method": me, "n": len(g),
                    "MAE_m": round(statistics.mean(abs(r["err_m"]) for r in g), 2),
                    "mean_err_pct": round(statistics.mean(r["err_pct"] for r in g), 1),
                    "MAPE_pct": round(statistics.mean(abs(r["err_pct"]) for r in g), 1),
                    "within_2sigma": f"{sum(r['within_2sigma'] for r in g)}/{len(g)}"}
                   for (c, me), g in groups.items()]
        print("\n" + markdown_table(summary))
        ratio = statistics.median(r["true_m"] / r["est_m"] for r in hits)
        bias = statistics.mean(r["err_pct"] for r in hits)
        if abs(bias) > 8:
            print(f"\nSystematic bias {bias:+.1f}%: the estimate is consistently "
                  f"{'too far' if bias > 0 else 'too close'}. For the size method this means fx/fy "
                  f"(or the real object size in detection_classes.yaml) is off by about x{ratio:.3f}; for the "
                  f"ground method check height_m and pitch_deg in the camera file.")
    print(f"\n[saved] annotated images in {out}")


if __name__ == "__main__":
    main()

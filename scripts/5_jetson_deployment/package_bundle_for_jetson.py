"""Pack everything the Jetson run needs into ONE tar (copy it to the Jetson, untar, run):

    code: navdet/ scripts/ configs/ tests/ requirements.txt README.md
    model_weights/   y26n, y26s, y26n_ft, y26s_ft, y26n_2of4 (.pt; engines are built ON the Jetson)
    data/      nav4 test split (all of it, for mAP) + val images for INT8 calibration
    videos/    actual_track.mp4 for the end-to-end pipeline

    python scripts/5_jetson_deployment/package_bundle_for_jetson.py          -> jetson_bundle/nav-jetson.tar
"""
import argparse
import random
import tarfile
from pathlib import Path

import yaml

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from navdet.config import REPO_ROOT, WEIGHTS_DIR

CODE = ["navdet", "scripts", "configs", "tests", "requirements.txt", "README.md"]
WEIGHTS = ["y26n", "y26s", "y26n_ft", "y26s_ft", "y26n_2of4"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=REPO_ROOT / "datasets/nav4")
    ap.add_argument("--weights-dir", default=WEIGHTS_DIR)
    ap.add_argument("--video", default=REPO_ROOT.parent / "OD videos/actual_track.mp4")
    ap.add_argument("--calib", type=int, default=500, help="val images for INT8 calibration")
    ap.add_argument("--out", default=REPO_ROOT / "jetson_bundle" / "nav-jetson.tar")
    a = ap.parse_args()

    data, out, root = Path(a.data), Path(a.out), "nav-jetson"
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = lambda t: None if "__pycache__" in t.name or t.name.endswith(".cache") or t.name.endswith("/runs") else t  # noqa: E731
    with tarfile.open(out, "w") as tar:
        for c in CODE:
            tar.add(REPO_ROOT / c, f"{root}/{c}", filter=skip)
        for w in WEIGHTS:
            tar.add(Path(a.weights_dir) / f"{w}.pt", f"{root}/model_weights/{w}.pt")
        for split, files in (("test", sorted((data / "images/test").iterdir())),
                             ("val", random.Random(0).sample(sorted((data / "images/val").iterdir()), a.calib))):
            for f in files:
                tar.add(f, f"{root}/data/images/{split}/{f.name}")
                lab = data / "labels" / split / f"{f.stem}.txt"
                if lab.exists():
                    tar.add(lab, f"{root}/data/labels/{split}/{lab.name}")
            print(f"  {split}: {len(files)} images")
        cfg = yaml.safe_load(open(data / "data.yaml", encoding="utf-8"))
        cfg.update(path="set-at-runtime", train="images/val", val="images/val", test="images/test")
        y = out.parent / "data.yaml"
        y.write_text(yaml.safe_dump(cfg, sort_keys=False))
        tar.add(y, f"{root}/data/data.yaml")
        if Path(a.video).exists():
            tar.add(a.video, f"{root}/videos/{Path(a.video).name}")
    print(f"[saved] {out}  ({out.stat().st_size / 2**20:.0f} MB)")


if __name__ == "__main__":
    main()

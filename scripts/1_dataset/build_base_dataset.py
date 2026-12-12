"""Build the merged 4-class (cone, barrier, stop_sign, pedestrian) YOLO dataset.

    python scripts/1_dataset/build_base_dataset.py                       # uses configs/base_dataset_sources.yaml
    python scripts/1_dataset/build_base_dataset.py --dry-run             # only print the split/class statistics
    python scripts/1_dataset/build_base_dataset.py --root /kaggle/input/raw --out /kaggle/working/nav4
"""
import argparse
from pathlib import Path

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from navdet.config import CONFIG_DIR, load_classes, load_yaml
from navdet.data.build import build


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG_DIR / "base_dataset_sources.yaml")
    ap.add_argument("--classes", default=CONFIG_DIR / "detection_classes.yaml")
    ap.add_argument("--root", help="folder that holds the raw datasets (overrides config)")
    ap.add_argument("--out", help="output folder (overrides config)")
    ap.add_argument("--max-side", type=int, help="resize longest image side (0 = keep)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    cfg = load_yaml(a.config)
    if a.out:
        cfg["output"] = a.out
    if a.max_side is not None:
        cfg["max_side"] = a.max_side
    root = Path(a.root or cfg["root"])
    build(cfg, load_classes(a.classes), root, workers=a.workers, dry_run=a.dry_run)


if __name__ == "__main__":
    main()

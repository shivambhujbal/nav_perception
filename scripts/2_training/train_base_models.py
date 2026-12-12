"""Fine-tune a COCO-pretrained YOLO on the nav4 dataset (transfer learning).

    python scripts/2_training/train_base_models.py --data datasets/nav4/data.yaml
    python scripts/2_training/train_base_models.py --data /kaggle/input/nav4/data.yaml --model yolo26s.pt --name yolo26s_nav4
    python scripts/2_training/train_base_models.py --data ... epochs=5 batch=8      # any Ultralytics override as key=value
"""
import argparse

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from navdet.config import CONFIG_DIR, load_yaml
from navdet.utils import parse_overrides, portable_data_yaml


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", default=CONFIG_DIR / "training_hyperparameters.yaml")
    ap.add_argument("--model", help="pretrained weights, e.g. yolo26n.pt / yolo26s.pt")
    ap.add_argument("--name")
    ap.add_argument("--device", help="0, 0,1, cpu ...")
    ap.add_argument("overrides", nargs="*", help="key=value Ultralytics overrides")
    a = ap.parse_args()

    from ultralytics import YOLO

    cfg = load_yaml(a.config)
    model_name = a.model or cfg.pop("model")
    cfg.pop("model", None)
    if a.name:
        cfg["name"] = a.name
    if a.device:
        cfg["device"] = a.device
    cfg.update(parse_overrides(a.overrides))

    model = YOLO(model_name)
    model.train(data=portable_data_yaml(a.data), **cfg)
    metrics = model.val(data=portable_data_yaml(a.data), split="test", imgsz=cfg.get("imgsz", 640))
    print("test mAP50-95:", metrics.box.map, " mAP50:", metrics.box.map50)
    for i, n in metrics.names.items():
        if i < len(metrics.box.maps):
            print(f"  {n:10s} mAP50-95 {metrics.box.maps[i]:.3f}")


if __name__ == "__main__":
    main()

"""Fine-tune a trained model on nav4 + the add-on set (datasets/nav4ft), with a
before/after evaluation on the general test split and on the held-out track video.

    python scripts/2_training/finetune_on_track_data.py --base /kaggle/input/.../nav4/data.yaml \
        --extra /kaggle/input/.../nav4ft --weights y26n.pt --name y26n_ft

The add-on replaces the labels of some base images (replaces.txt: barricade
sources with the missing people added), so the merged split lists skip those
base copies. Everything else in nav4 is kept, so the model does not forget it.
Results: runs/.../<name>/weights/best.pt and results/finetune_<name>.json.
"""
import argparse
import json
from pathlib import Path

import yaml

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from navdet.config import REPO_ROOT
from navdet.edge import markdown_table
from navdet.utils import parse_overrides

IMG = {".jpg", ".jpeg", ".png"}


def images(root: Path, split: str):
    d = root / "images" / split
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG) if d.exists() else []


def build_lists(base_yaml: Path, extra: Path, work: Path) -> dict:
    """Write split lists (absolute image paths) and one data.yaml per evaluation set."""
    cfg = yaml.safe_load(open(base_yaml, encoding="utf-8"))
    base = base_yaml.parent if not Path(str(cfg.get("path", ""))).exists() else Path(cfg["path"])
    replaced = set((extra / "replaces.txt").read_text().split()) if (extra / "replaces.txt").exists() else set()
    work.mkdir(parents=True, exist_ok=True)
    lists = {}
    for split in ("train", "val", "test"):
        b = [p for p in images(base, split) if f"{split}/{p.stem}" not in replaced]
        e = images(extra, split)
        lists[split] = b + e
        print(f"  {split}: {len(b)} base + {len(e)} add-on")
    lists["track_test"] = [p for p in images(extra, "test") if p.stem.startswith("ft_track_")]
    lists["general_test"] = [p for p in lists["test"] if not p.stem.startswith("ft_track_")]
    yamls = {}
    for k, files in lists.items():
        (work / f"{k}.txt").write_text("\n".join(p.as_posix() for p in files) + "\n")
    names = cfg["names"]
    def data_yaml(tag, test_list):
        y = work / f"data_{tag}.yaml"
        y.write_text(yaml.safe_dump({"path": work.as_posix(), "train": "train.txt", "val": "val.txt",
                                     "test": test_list, "nc": len(names), "names": names}, sort_keys=False))
        return str(y)
    yamls["train"] = data_yaml("merged", "test.txt")
    yamls["general test (nav4, missing people added)"] = data_yaml("general", "general_test.txt")
    if lists["track_test"]:
        yamls["track test (held-out video)"] = data_yaml("track", "track_test.txt")
    return yamls


def evaluate(weights: str, yamls: dict, imgsz: int, device) -> dict:
    from ultralytics import YOLO
    out = {}
    for tag, y in yamls.items():
        if tag == "train":
            continue
        met = YOLO(weights).val(data=y, split="test", imgsz=imgsz, batch=32, device=device, plots=False, verbose=False)
        out[tag] = {"mAP50": round(float(met.box.map50), 4), "mAP50_95": round(float(met.box.map), 4),
                    **{met.names[c]: round(float(met.box.maps[c]), 4) for c in met.box.ap_class_index}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="nav4 data.yaml")
    ap.add_argument("--extra", required=True, help="nav4ft folder (with images/, labels/, replaces.txt)")
    ap.add_argument("--weights", required=True, help="model to start from (trained nav4 best.pt)")
    ap.add_argument("--name", default="ft")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default=None)
    ap.add_argument("--work", default=REPO_ROOT / "runs" / "ft_lists")
    ap.add_argument("overrides", nargs="*", help="extra Ultralytics train args, key=value")
    a = ap.parse_args()

    from ultralytics import YOLO

    print("[1] merged split lists")
    yamls = build_lists(Path(a.base), Path(a.extra), Path(a.work) / a.name)

    print("\n[2] before fine-tuning")
    before = evaluate(a.weights, yamls, a.imgsz, a.device)

    print("\n[3] fine-tune")
    args = dict(data=yamls["train"], epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, name=a.name, project="runs",
                exist_ok=True, optimizer="SGD", lr0=0.002, lrf=0.1, momentum=0.9, warmup_epochs=1,
                cos_lr=True, scale=0.9, mosaic=1.0, close_mosaic=5, patience=10, cache="ram", workers=8)
    if a.device is not None:
        args["device"] = a.device
    args.update(parse_overrides(a.overrides))
    model = YOLO(a.weights)
    model.train(**args)
    best = str(Path(model.trainer.save_dir) / "weights" / "best.pt")

    print("\n[4] after fine-tuning")
    after = evaluate(best, yamls, a.imgsz, a.device)

    rows = []
    for tag in before:
        for when, res in (("before", before[tag]), ("after", after[tag])):
            rows.append({"test set": tag, "model": when, **res})
    print("\n" + markdown_table(rows))
    out = REPO_ROOT / "results" / f"finetune_{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"start": a.weights, "best": best, "before": before, "after": after}, indent=2))
    print(f"\n[saved] {out}\n[best] {best}")


if __name__ == "__main__":
    main()

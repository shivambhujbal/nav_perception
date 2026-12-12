"""Prune a trained model, evaluate, fine-tune with the mask kept fixed, evaluate again.

    python scripts/2_training/prune_model.py --weights runs/yolo26n_nav4/weights/best.pt --data datasets/nav4/data.yaml --amount 0.3
    python scripts/2_training/prune_model.py --weights best.pt --data ... --pattern 2:4 --epochs 10
"""
import argparse
import json
from pathlib import Path

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from navdet.optim.prune import apply_masks, sparsity, two_four_masks, unstructured_masks
from navdet.utils import portable_data_yaml


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pattern", choices=["unstructured", "2:4"], default="unstructured")
    ap.add_argument("--amount", type=float, default=0.3, help="sparsity for unstructured pruning")
    ap.add_argument("--epochs", type=int, default=15, help="fine-tune epochs after pruning (0 = none)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device")
    a = ap.parse_args()

    from ultralytics import YOLO

    data = portable_data_yaml(a.data)
    dev = {"device": a.device} if a.device else {}
    tag = f"pruned_{a.pattern.replace(':', 'of')}" + (f"_{int(a.amount * 100)}" if a.pattern == "unstructured" else "")
    report = {}

    model = YOLO(a.weights)
    report["baseline"] = model.val(data=data, imgsz=a.imgsz, **dev).box.map

    masks = unstructured_masks(model.model, a.amount) if a.pattern == "unstructured" else two_four_masks(model.model)
    apply_masks(model.model, masks)
    report["sparsity"] = sparsity(model.model)
    report["pruned_no_finetune"] = model.val(data=data, imgsz=a.imgsz, **dev).box.map
    out = Path(a.weights).with_name(f"{Path(a.weights).stem}_{tag}.pt")
    model.save(out)

    if a.epochs:
        def keep_mask(trainer):
            apply_masks(trainer.model, masks)
            if getattr(trainer, "ema", None) is not None:
                apply_masks(trainer.ema.ema, masks)

        ft = YOLO(out)
        ft.add_callback("on_train_batch_end", keep_mask)
        ft.add_callback("on_train_epoch_end", keep_mask)
        ft.train(data=data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, lr0=0.002, warmup_epochs=0,
                 mosaic=0.5, close_mosaic=2, project="runs", name=f"finetune_{tag}", **dev)
        best = Path(ft.trainer.best)
        tuned = YOLO(best)
        report["sparsity_after_finetune"] = sparsity(tuned.model)
        report["pruned_finetuned"] = tuned.val(data=data, imgsz=a.imgsz, **dev).box.map
        report["weights"] = str(best)

    print(json.dumps(report, indent=2))
    Path("results").mkdir(exist_ok=True)
    Path(f"results/prune_{tag}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

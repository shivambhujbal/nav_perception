"""Build the add-on fine-tune dataset (datasets/nav4ft) from configs/finetune_dataset_sources.yaml.

    python scripts/1_dataset/build_finetune_dataset.py
    python scripts/1_dataset/build_finetune_dataset.py --steps relabel track     # only some steps

Steps: relabel, zoom, track, templates, paste, negatives (default: all, in that order).
Writes images/labels per split, replaces.txt (base images whose labels this set
overrides), review.txt (track frames the labelling models disagreed on),
stats.json and contact sheets in <output>/review/ for a visual check.
Train on it together with nav4 via scripts/2_training/finetune_on_track_data.py.
"""
import argparse
import json
import random
import shutil
import time
from pathlib import Path

import yaml

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from navdet.config import CONFIG_DIR, load_classes, load_yaml
from navdet.data import finetune as ft

STEPS = ["relabel", "zoom", "track", "templates", "paste", "negatives"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG_DIR / "finetune_dataset_sources.yaml")
    ap.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    ap.add_argument("--clean", action="store_true", help="delete the output folder first")
    a = ap.parse_args()

    cfg = load_yaml(a.config)
    root = Path(cfg["root"])
    base, out = root / cfg["base"], root / cfg["output"]
    if a.clean and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    reg = load_classes()
    names = reg.names
    rng = random.Random(cfg.get("seed", 0))
    stats_path = out / "stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}

    prefixes = {"zoom": "ft_zoomcone_", "track": "ft_track_", "paste": "ft_pastebarricade_", "negatives": "ft_negsign_"}

    def step(name, fn):
        for split in ("train", "val", "test"):  # a re-run replaces this step's old output
            for kind, ext in (("images", "jpg"), ("labels", "txt")):
                for f in (out / kind / split).glob(f"{prefixes.get(name, '#')}*.{ext}"):
                    f.unlink()
        t0 = time.perf_counter()
        print(f"\n=== {name} ===")
        stats[name] = fn()
        print(f"  -> {stats[name]}  ({time.perf_counter() - t0:.0f}s)")
        stats_path.write_text(json.dumps(stats, indent=2))

    if "relabel" in a.steps:
        c = cfg["relabel"]
        lb = ft.Labeler.load(root / c["model"], c["classes"], reg)
        step("relabel", lambda: ft.relabel_sources(base, out, c["sources"], lb, c["dedupe_iou"]))

    if "zoom" in a.steps:
        c = cfg["zoom_cones"]
        step("zoom", lambda: ft.zoom_cones(base, out, c["sources"], reg.resolve("cone").id, c["count"],
                                           c["height_frac"], c["max_upscale"], c["out_sizes"], c["min_visible"], rng))

    if "track" in a.steps:
        c = cfg["track"]
        lbs = [ft.Labeler.load(root / l["model"], l["classes"], reg) for l in c["labelers"]]
        step("track", lambda: ft.track_frames(out, c["videos"], lbs, c["every_s"], c["min_change"],
                                              c["merge_iou"], c["uncertain_conf"], cfg.get("max_side", 1280)))

    if "track" in a.steps or "templates" in a.steps:
        for t in cfg.get("templates", []):
            added, dropped = ft.template_labels(
                out, t["pattern"], out / "images" / "train" / t["ref_image"], t["box"],
                reg.resolve(t["class"]).id, t["scales"], t["threshold"],
                drop_unmatched=t.get("drop_unmatched", False))
            stats.setdefault("templates", {})[t["pattern"]] = {"added": added, "dropped": dropped}
            print(f"  template {t['pattern']}: +{added} boxes, {dropped} frames dropped")

    def backgrounds(kinds):
        bg = []
        for k in kinds:
            if k == "track":
                imgs = sorted((out / "images" / "train").glob("ft_track_*.jpg"))
                bg += [(p, out / "labels" / "train" / f"{p.stem}.txt") for p in imgs]
            else:
                imgs = sorted((base / "images" / "train").glob(f"{k}_*.jpg"))
                bg += [(p, base / "labels" / "train" / f"{p.stem}.txt") for p in imgs]
        if not bg:
            raise SystemExit(f"no background images for {kinds}")
        return bg

    if "paste" in a.steps:
        c = cfg["paste_barricades"]
        crops = ft.load_rgba(root / c["crops"], c["aspect"])
        print(f"  {len(crops)} barricade cut-outs")
        step("paste", lambda: ft.paste_objects(out, backgrounds(c["backgrounds"]), crops, reg.resolve("barrier").id,
                                               c["count"], c["per_image"], c["height_frac"], "ft_pastebarricade", rng,
                                               c["occlude_drop"]))

    if "negatives" in a.steps:
        c = cfg["paste_negatives"]
        crops = ft.load_rgba(root / c["crops"])
        print(f"  {len(crops)} sign cut-outs")
        step("negatives", lambda: ft.paste_objects(out, backgrounds(c["backgrounds"]), crops, None, c["count"],
                                                   c["per_image"], c["height_frac"], "ft_negsign", rng))

    # data.yaml for the add-on alone (scripts/2_training/finetune_on_track_data.py merges it with the base)
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": out.as_posix(), "train": "images/train", "val": "images/val", "test": "images/test",
        "nc": len(names), "names": names}, sort_keys=False))
    counts = {s: len(list((out / "images" / s).glob("*.jpg"))) for s in ("train", "val", "test") if (out / "images" / s).exists()}
    stats["images_per_split"] = counts
    stats_path.write_text(json.dumps(stats, indent=2))

    # contact sheets for a visual check
    rv = out / "review"
    pick = lambda pattern, split="train", k=16: [f"{split}/{p.stem}" for p in
                                               rng.sample(sorted((out / "images" / split).glob(pattern)),
                                                          min(k, len(list((out / "images" / split).glob(pattern)))))]
    for tag, stems in {
        "relabel": [s for s in pick("*.jpg") if not s.split("/")[1].startswith("ft_")][:16],
        "zoomcone": pick("ft_zoomcone_*.jpg"),
        "track_train": pick("ft_track_*.jpg"),
        "track_test": pick("ft_track_*.jpg", "test", 24),
        "pastebarricade": pick("ft_pastebarricade_*.jpg"),
        "negsign": pick("ft_negsign_*.jpg"),
    }.items():
        ft.contact_sheet(out, stems, names, rv / f"{tag}.jpg")
    flagged = [l for l in (out / "review.txt").read_text().split() if l] if (out / "review.txt").exists() else []
    ft.contact_sheet(out, flagged[:40], names, rv / "flagged.jpg")
    print(f"\nimages per split: {counts}\n[saved] {out}  (contact sheets in {rv})")


if __name__ == "__main__":
    main()

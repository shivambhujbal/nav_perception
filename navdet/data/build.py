"""Merge all sources into one YOLO dataset (images/, labels/, data.yaml, stats.json)."""
from __future__ import annotations

import json
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import cv2
from tqdm import tqdm

from navdet.config import REPO_ROOT, ClassRegistry
from navdet.data import sources as S


def assign_split(s: S.Sample, val_frac: float, test_frac: float, seed: int) -> str:
    """Respect the source split, but carve a test set out of `val` by group."""
    r = S.stable_fraction(f"{s.source}/{s.group}", seed)
    if s.split == "train":
        return "train"
    if s.split in ("val", "test"):
        # sources with a val split but no test split: half of val becomes test
        return "test" if (s.split == "test" or r < 0.5) else "val"
    return "test" if r < test_frac else "val" if r < test_frac + val_frac else "train"


def _write_one(s: S.Sample, split: str, out: Path, idx: int, max_side: int, link: str) -> None:
    stem = f"{s.source}_{idx:07d}"
    dst_img = out / "images" / split / f"{stem}.jpg"
    dst_lbl = out / "labels" / split / f"{stem}.txt"
    if not dst_img.exists():
        if link == "hardlink" and s.image.suffix.lower() in (".jpg", ".jpeg"):
            try:
                os.link(s.image, dst_img)
            except OSError:
                shutil.copy2(s.image, dst_img)
        else:
            im = cv2.imread(str(s.image))
            if im is None:
                return
            h, w = im.shape[:2]
            if max_side and max(h, w) > max_side:
                k = max_side / max(h, w)
                im = cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dst_img), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    W, H = s.width, s.height
    lines = []
    for c, x1, y1, x2, y2 in s.boxes:
        x1, x2 = max(0.0, x1), min(W, x2)
        y1, y2 = max(0.0, y1), min(H, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""))


def build(cfg: dict, registry: ClassRegistry, root: Path, workers: int = 8, dry_run: bool = False) -> dict:
    out = Path(cfg["output"])
    out = out if out.is_absolute() else REPO_ROOT / out
    seed, min_px = int(cfg.get("seed", 0)), int(cfg.get("min_box_px", 8))

    samples: List[S.Sample] = []
    neg_specs = []
    for spec in cfg["sources"]:
        if spec["type"] == "bdd_negatives":
            neg_specs.append(spec)
            continue
        print(f"[source] {spec['name']} ({spec['type']})")
        got = S.ADAPTERS[spec["type"]](spec, root, registry, min_px, seed)
        print(f"  -> {len(got)} images")
        samples += got

    for spec in neg_specs:
        frac = float(spec.get("fraction_of_total", 0.08))
        n = int(len(samples) * frac / (1 - frac))
        print(f"[source] {spec['name']} (background) wanting ~{n}")
        got = S.bdd_negatives(spec, root, n, seed)
        print(f"  -> {len(got)} images")
        samples += got

    stats: Dict[str, Dict] = defaultdict(lambda: {"images": 0, "background": 0, "instances": Counter(), "sources": Counter()})
    plan = []
    for i, s in enumerate(samples):
        split = assign_split(s, cfg.get("val_fraction", 0.1), cfg.get("test_fraction", 0.1), seed)
        plan.append((s, split, i))
        st = stats[split]
        st["images"] += 1
        st["background"] += int(not s.boxes)
        st["sources"][s.source] += 1
        for b in s.boxes:
            st["instances"][registry.classes[b[0]].name] += 1

    report = {k: {**v, "instances": dict(v["instances"]), "sources": dict(v["sources"])} for k, v in stats.items()}
    print(json.dumps(report, indent=2))
    if dry_run:
        return report

    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as ex:
        list(tqdm(ex.map(lambda p: _write_one(p[0], p[1], out, p[2], int(cfg.get("max_side", 0)),
                                              cfg.get("link", "copy")), plan),
                  total=len(plan), desc="writing"))

    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"nc: {len(registry.classes)}\nnames: {registry.names}\n"
    )
    (out / "stats.json").write_text(json.dumps(report, indent=2))
    print(f"[done] dataset written to {out}")
    return report

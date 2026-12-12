"""Adapters that turn each raw dataset into a stream of `Sample`s.

Every adapter yields samples whose boxes are already mapped to *target*
class ids (see configs/detection_classes.yaml). Boxes are absolute pixel xyxy in the
original image; conversion to normalised YOLO happens in build.py.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from navdet.config import ClassRegistry

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Sample:
    source: str
    image: Path
    width: int
    height: int
    boxes: List[Tuple[int, float, float, float, float]] = field(default_factory=list)  # cls, x1, y1, x2, y2
    split: Optional[str] = None   # train/val/test if the source defines it
    group: str = ""               # images in one group always land in the same split (e.g. a video sequence)


def stable_fraction(key: str, seed: int = 0) -> float:
    """Deterministic pseudo-random number in [0, 1) from a string."""
    h = hashlib.md5(f"{seed}:{key}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def _map_classes(spec: dict, registry: ClassRegistry) -> Dict[str, int]:
    out = {}
    for src_name, tgt_name in spec["classes"].items():
        tgt = registry.resolve(tgt_name)
        if tgt is None:
            raise ValueError(f"Unknown target class '{tgt_name}' in source {spec['name']}")
        out[src_name] = tgt.id
    return out


def _keep_box(x1, y1, x2, y2, min_px) -> bool:
    return min(x2 - x1, y2 - y1) >= min_px


def _require(samples: List[Sample], spec: dict, reg: ClassRegistry) -> List[Sample]:
    """Keep only images containing at least one of `require_any` classes.

    Lets a source contribute e.g. pedestrian labels only on images that were
    selected for cones/barriers, so a pedestrian-heavy dataset can't swamp the rest."""
    req = spec.get("require_any")
    if not req:
        return samples
    ids = {reg.resolve(n).id for n in req}
    return [s for s in samples if any(b[0] in ids for b in s.boxes)]


def _cap(samples: List[Sample], cap: Optional[int], seed: int) -> List[Sample]:
    """Cap a source, keeping images with the rarest classes first."""
    if not cap or len(samples) <= cap:
        return samples
    freq = defaultdict(int)
    for s in samples:
        for b in s.boxes:
            freq[b[0]] += 1
    rng = random.Random(seed)
    rng.shuffle(samples)
    samples.sort(key=lambda s: min((freq[b[0]] for b in s.boxes), default=1 << 30))
    return samples[:cap]


# --------------------------------------------------------------------------- nuImages
def nuimages(spec: dict, root: Path, reg: ClassRegistry, min_px: int, seed: int) -> List[Sample]:
    base = root / spec["path"]
    cams = set(spec.get("cameras", []))
    out: List[Sample] = []
    for version, split in spec["versions"].items():
        vdir = base / version
        if not vdir.exists():
            print(f"  [nuimages] missing {vdir}, skipped")
            continue
        cats = {c["token"]: c["name"] for c in json.load(open(vdir / "category.json"))}
        cmap = _map_classes(spec, reg)
        tok2cls = {t: cmap[n] for t, n in cats.items() if n in cmap}

        per_sd: Dict[str, list] = defaultdict(list)
        for a in json.load(open(vdir / "object_ann.json")):
            c = tok2cls.get(a["category_token"])
            if c is None:
                continue
            x1, y1, x2, y2 = a["bbox"]
            if _keep_box(x1, y1, x2, y2, min_px):
                per_sd[a["sample_data_token"]].append((c, x1, y1, x2, y2))

        samples_by_token = {s["token"]: s["log_token"] for s in json.load(open(vdir / "sample.json"))}
        for sd in json.load(open(vdir / "sample_data.json")):
            boxes = per_sd.get(sd["token"])
            if not boxes:
                continue
            cam = sd["filename"].split("/")[1]
            if cams and cam not in cams:
                continue
            img = base / sd["filename"]
            if not img.exists():
                continue
            out.append(Sample(spec["name"], img, sd["width"], sd["height"], boxes, split,
                              group=samples_by_token.get(sd["sample_token"], sd["token"])))
    return _cap(_require(out, spec, reg), spec.get("max_images"), seed)


# --------------------------------------------------------------------------- COCO-style (Argoverse-HD, COCO)
def coco(spec: dict, root: Path, reg: ClassRegistry, min_px: int, seed: int) -> List[Sample]:
    ann_dir = root / spec["path"]
    img_root = root / spec["image_root"]
    stride = int(spec.get("frame_stride", 1))
    out: List[Sample] = []
    for fname, split in spec["files"].items():
        fpath = ann_dir / fname
        if not fpath.exists():
            print(f"  [coco] missing {fpath}, skipped")
            continue
        d = json.load(open(fpath))
        cmap = _map_classes(spec, reg)
        cat2cls = {c["id"]: cmap[c["name"]] for c in d["categories"] if c["name"] in cmap}
        per_img: Dict[int, list] = defaultdict(list)
        for a in d["annotations"]:
            c = cat2cls.get(a["category_id"])
            if c is None or a.get("iscrowd") or a.get("ignore"):
                continue
            x, y, w, h = a["bbox"]
            if _keep_box(x, y, x + w, y + h, min_px):
                per_img[a["image_id"]].append((c, x, y, x + w, y + h))

        seq_dirs = d.get("seq_dirs")  # Argoverse-HD
        subdir = spec.get("image_subdir", {}).get(fname, "")
        for im in d["images"]:
            boxes = per_img.get(im["id"])
            if not boxes:
                continue
            if seq_dirs is not None:
                if im["fid"] % stride:
                    continue
                img = img_root / seq_dirs[im["sid"]] / im["name"]
                group = seq_dirs[im["sid"]]
            else:
                img = img_root / subdir / im["file_name"]
                group = im["file_name"]
            if not img.exists():
                continue
            out.append(Sample(spec["name"], img, im["width"], im["height"], boxes, split, group))
    return _cap(_require(out, spec, reg), spec.get("max_images"), seed)


# --------------------------------------------------------------------------- YOLO folders
def _yolo_names(data_yaml: Path) -> List[str]:
    import yaml
    text = data_yaml.read_text(encoding="utf-8").replace("\t", "  ")  # some of our yamls use tabs
    names = yaml.safe_load(text).get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return [str(n) for n in names]


def yolo(spec: dict, root: Path, reg: ClassRegistry, min_px: int, seed: int) -> List[Sample]:
    from PIL import Image

    base = root / spec["path"]
    names = _yolo_names(base / "data.yaml")
    cmap = _map_classes(spec, reg)
    idmap = {i: cmap[n] for i, n in enumerate(names) if n in cmap}
    out: List[Sample] = []
    for sub, split in spec["splits"].items():
        idir, ldir = base / sub / "images", base / sub / "labels"
        if not idir.exists():
            print(f"  [yolo] missing {idir}, skipped")
            continue
        for img in sorted(idir.iterdir()):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            lbl = ldir / (img.stem + ".txt")
            if not lbl.exists():
                continue
            rows = [r.split() for r in lbl.read_text().splitlines() if r.strip()]
            rows = [r for r in rows if int(float(r[0])) in idmap]
            if not rows:
                continue
            try:
                with Image.open(img) as im:  # reads only the header
                    W, H = im.size
            except OSError:
                continue
            boxes = []
            for r in rows:
                cx, cy, w, h = (float(v) for v in r[1:5])  # polygons (len>5) are ignored beyond the bbox part
                x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
                if _keep_box(x1, y1, x2, y2, min_px):
                    boxes.append((idmap[int(float(r[0]))], x1, y1, x2, y2))
            if boxes:
                out.append(Sample(spec["name"], img, W, H, boxes, split, group=img.stem.split(".rf.")[0]))
    return _cap(_require(out, spec, reg), spec.get("max_images"), seed)


# --------------------------------------------------------------------------- BDD100K positives
def bdd(spec: dict, root: Path, reg: ClassRegistry, min_px: int, seed: int) -> List[Sample]:
    """BDD100K labels converted to YOLO txt by our cocoToYOLO.py (ids sorted by name).

    Only classes in `class_ids` are kept. Images containing any `exclude_ids`
    are skipped: BDD folds stop signs into "traffic sign", so such an image may
    hold an unlabelled stop sign."""
    base = root / spec["path"]
    W, H = 1280, 720  # every BDD frame
    keep = {int(k): reg.resolve(v).id for k, v in spec["class_ids"].items()}
    excl = {int(x) for x in spec.get("exclude_ids", [])}
    out: List[Sample] = []
    for split in ("train", "val"):
        idir, ldir = base / split / "images", base / split / "labels"
        if not ldir.exists():
            continue
        for lbl in sorted(ldir.iterdir()):
            rows = [r.split() for r in lbl.read_text().splitlines() if r.strip()]
            ids = {int(r[0]) for r in rows}
            if ids & excl or not ids & keep.keys():
                continue
            boxes = []
            for r in rows:
                c = int(r[0])
                if c not in keep:
                    continue
                cx, cy, w, h = (float(v) for v in r[1:5])
                x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
                if _keep_box(x1, y1, x2, y2, min_px):
                    boxes.append((keep[c], x1, y1, x2, y2))
            img = idir / (lbl.stem + ".jpg")
            if boxes and img.exists():
                out.append(Sample(spec["name"], img, W, H, boxes, split, group=lbl.stem))
    return _cap(_require(out, spec, reg), spec.get("max_images"), seed)


# --------------------------------------------------------------------------- BDD100K negatives
def bdd_negatives(spec: dict, root: Path, n_wanted: int, seed: int) -> List[Sample]:
    base = root / spec["path"]
    excl = {str(x) for x in spec.get("exclude_class_ids", [9])}
    out: List[Sample] = []
    for split in ("train", "val"):
        idir, ldir = base / split / "images", base / split / "labels"
        if not idir.exists():
            continue
        files = sorted(idir.iterdir())
        random.Random(seed).shuffle(files)
        want = n_wanted if split == "train" else max(1, n_wanted // 8)
        taken = 0
        for img in files:
            if taken >= want:
                break
            lbl = ldir / (img.stem + ".txt")
            if lbl.exists() and any(r.split()[:1] and r.split()[0] in excl for r in lbl.read_text().splitlines()):
                continue
            out.append(Sample(spec["name"], img, 1280, 720, [], split, group=img.stem))  # all BDD frames are 1280x720
            taken += 1
    return out


ADAPTERS = {"nuimages": nuimages, "coco": coco, "yolo": yolo, "bdd": bdd}

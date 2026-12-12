"""Targeted add-on data for fine-tuning on the track (configs/finetune_dataset_sources.yaml).

Every step writes YOLO images + labels into the add-on dataset and returns how
many images it produced. Steps:

  relabel_sources   add missing person / stop-sign labels to sources that never annotated them
  zoom_cones        crops in which a cone fills 20-60 % of the frame
  track_frames      frames from our own videos, labelled by a model ensemble
  paste_objects     RGBA cut-outs pasted onto backgrounds (barricades as positives,
                    speed-limit signs as unlabelled hard negatives)
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from navdet.config import ClassRegistry

Box = Tuple[int, float, np.ndarray]  # class id, confidence, xyxy in pixels
IMG_EXT = {".jpg", ".jpeg", ".png"}


# ----------------------------------------------------------------------------- label I/O
def read_labels(path: Path) -> np.ndarray:
    """N x 5 array (cls, xc, yc, w, h), normalised."""
    if not path.exists():
        return np.zeros((0, 5))
    rows = [list(map(float, l.split()[:5])) for l in path.read_text().splitlines() if l.strip()]
    return np.array(rows).reshape(-1, 5)


def write_labels(path: Path, lab: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in lab))


def to_xyxy(lab: np.ndarray, w: int, h: int) -> np.ndarray:
    xc, yc, bw, bh = lab[:, 1] * w, lab[:, 2] * h, lab[:, 3] * w, lab[:, 4] * h
    return np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1)


def to_yolo(cls: Sequence[int], xyxy: np.ndarray, w: int, h: int) -> np.ndarray:
    if len(cls) == 0:
        return np.zeros((0, 5))
    b = np.asarray(xyxy, float)
    return np.stack([np.asarray(cls, float), (b[:, 0] + b[:, 2]) / 2 / w, (b[:, 1] + b[:, 3]) / 2 / h,
                     (b[:, 2] - b[:, 0]) / w, (b[:, 3] - b[:, 1]) / h], 1)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU, a: N x 4, b: M x 4."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def merge(boxes: List[Box], iou_thr: float) -> List[Box]:
    """Class-wise NMS over boxes from several models (keeps the most confident)."""
    out = []
    for c in {b[0] for b in boxes}:
        cb = sorted((b for b in boxes if b[0] == c), key=lambda b: -b[1])
        keep: List[Box] = []
        for b in cb:
            if not keep or iou(b[2][None], np.stack([k[2] for k in keep])).max() < iou_thr:
                keep.append(b)
        out += keep
    return out


def resize_max(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


# ----------------------------------------------------------------------------- labellers
@dataclass
class Labeler:
    """One detector plus a mapping {its class name: (our class id, min confidence)}."""
    model: object
    cmap: Dict[int, Tuple[int, float]]

    @classmethod
    def load(cls, weights: Path, classes: Dict[str, Sequence], reg: ClassRegistry) -> "Labeler":
        from ultralytics import YOLO
        m = YOLO(str(weights))
        by_name = {n.lower(): i for i, n in m.names.items()}
        cmap = {}
        for name, (ours, conf) in classes.items():
            if name.lower() not in by_name:
                raise KeyError(f"{weights.name} has no class '{name}' (has {list(m.names.values())})")
            cmap[by_name[name.lower()]] = (reg.resolve(ours).id, float(conf))
        return cls(m, cmap)

    def __call__(self, img: np.ndarray, low: Optional[float] = None) -> Tuple[List[Box], List[Box]]:
        """(confident boxes, uncertain boxes between `low` and the class threshold)."""
        low = min(t for _, t in self.cmap.values()) if low is None else low
        r = self.model.predict(img, conf=low, classes=list(self.cmap), verbose=False)[0]
        sure, unsure = [], []
        for c, p, b in zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.cpu().numpy()):
            ours, thr = self.cmap[c]
            (sure if p >= thr else unsure).append((ours, p, b))
        return sure, unsure


def ensemble(labelers: List[Labeler], img: np.ndarray, merge_iou: float, low: float) -> Tuple[List[Box], bool]:
    sure, unsure = [], []
    for lb in labelers:
        s, u = lb(img, low)
        sure += s; unsure += u
    boxes = merge(sure, merge_iou)
    # an unsure box that no confident box explains = something the models disagree on
    flag = any(not boxes or iou(u[2][None], np.stack([b[2] for b in boxes])).max() < 0.3 for u in unsure)
    return boxes, flag


# ----------------------------------------------------------------------------- steps
def relabel_sources(base: Path, out: Path, sources: List[str], labeler: Labeler, dedupe_iou: float) -> Dict:
    """Copy images of `sources` and add the labeller's confident boxes the source never had."""
    stats = {"images": 0, "added": 0, "images_changed": 0}
    replaced = []
    for split in ("train", "val", "test"):
        for img_path in sorted((base / "images" / split).iterdir()):
            if img_path.stem.rsplit("_", 1)[0] not in sources:
                continue
            img = cv2.imread(str(img_path)); h, w = img.shape[:2]
            lab = read_labels(base / "labels" / split / f"{img_path.stem}.txt")
            new, _ = labeler(img)
            old_xyxy = to_xyxy(lab, w, h)
            add = [(c, b) for c, _, b in new
                   if not ((lab[:, 0] == c).any() and iou(b[None], old_xyxy[lab[:, 0] == c]).max() >= dedupe_iou)]
            if add:
                lab = np.vstack([lab, to_yolo([c for c, _ in add], np.stack([b for _, b in add]), w, h)])
                stats["images_changed"] += 1; stats["added"] += len(add)
            _link(img_path, out / "images" / split / img_path.name)
            write_labels(out / "labels" / split / f"{img_path.stem}.txt", lab)
            replaced.append(f"{split}/{img_path.stem}")
            stats["images"] += 1
    (out / "replaces.txt").write_text("\n".join(replaced) + "\n")
    return stats


def zoom_cones(base: Path, out: Path, sources: List[str], cone_id: int, count: int, height_frac, max_upscale: float,
               out_sizes, min_visible: float, rng: random.Random) -> int:
    """Crops around existing cones so the cone fills `height_frac` of the frame."""
    cands = []
    for lp in sorted((base / "labels" / "train").glob("*.txt")):
        if lp.stem.rsplit("_", 1)[0] in sources:
            lab = read_labels(lp)
            for i in np.flatnonzero(lab[:, 0] == cone_id):
                cands.append((lp, i))
    rng.shuffle(cands)
    n = 0
    for lp, i in cands:
        if n >= count:
            break
        img = cv2.imread(str(base / "images" / "train" / f"{lp.stem}.jpg"))
        if img is None:
            continue
        H, W = img.shape[:2]
        lab = read_labels(lp); xyxy = to_xyxy(lab, W, H)
        oh, ow = rng.choice(out_sizes)
        cone_h = xyxy[i, 3] - xyxy[i, 1]
        hi = min(height_frac[1], max_upscale * cone_h / oh)
        if hi < height_frac[0]:
            continue  # cone too small: zooming it this much would only make a blur
        s = rng.uniform(height_frac[0], hi) * oh / cone_h  # output px per input px
        cw, ch = ow / s, oh / s
        cx = (xyxy[i, 0] + xyxy[i, 2]) / 2 + rng.uniform(-0.3, 0.3) * cw
        cy = (xyxy[i, 1] + xyxy[i, 3]) / 2 + rng.uniform(-0.2, 0.2) * ch
        cx = float(np.clip(cx, cw / 2, max(cw / 2, W - cw / 2))); cy = float(np.clip(cy, ch / 2, max(ch / 2, H - ch / 2)))
        x0, y0 = cx - cw / 2, cy - ch / 2
        M = np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]])
        crop = cv2.warpAffine(img, M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        b = (xyxy - [x0, y0, x0, y0]) * s
        clipped = np.clip(b, 0, [ow, oh, ow, oh])
        area = lambda r: np.clip(r[:, 2] - r[:, 0], 0, None) * np.clip(r[:, 3] - r[:, 1], 0, None)
        vis = area(clipped) / np.maximum(area(b), 1e-9)
        keep = vis >= min_visible
        if not keep[i]:
            continue
        name = f"ft_zoomcone_{n:05d}"
        cv2.imwrite(str(_mk(out / "images" / "train" / f"{name}.jpg")), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        write_labels(out / "labels" / "train" / f"{name}.txt", to_yolo(lab[keep, 0], clipped[keep], ow, oh))
        n += 1
    return n


def erase_overlays(frame: np.ndarray) -> np.ndarray:
    """Remove boxes/text burned into a recording by inpainting: pure blue and pure green
    boxes/labels anywhere, yellow HUD text only in the strip at the top."""
    b, g, r = [frame[..., k].astype(int) for k in range(3)]
    blue = (b > 150) & (g < 90) & (r < 90)
    green = (g > 180) & (r < 100) & (b < 120)   # overlay green; hi-vis vests have r > 150
    yellow = (r > 180) & (g > 180) & (b < 100)
    yellow[90:] = False
    mask = blue | green | yellow
    m = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((3, 3), np.uint8), iterations=2)
    return cv2.inpaint(frame, m, 3, cv2.INPAINT_TELEA)


def track_frames(out: Path, videos: List[Dict], labelers: List[Labeler], every_s: float, min_change: float,
                 merge_iou: float, low: float, max_side: int) -> Dict:
    stats, review = {}, []
    for v in videos:
        p = Path(v["path"])
        if not p.exists():
            print(f"  [skip] {p} not found")
            continue
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = max(1, round(fps * float(v.get("every_s", every_s))))
        tag = "".join(ch if ch.isalnum() else "_" for ch in p.stem)[:40]
        last, n, i = None, 0, -1
        while True:
            ok = cap.grab(); i += 1
            if not ok:
                break
            if i % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            if v.get("erase_overlays"):
                frame = erase_overlays(frame)
            frame = resize_max(frame, max_side)
            thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36)).astype(float)
            if last is not None and np.abs(thumb - last).mean() < min_change:
                continue
            last = thumb
            boxes, flag = ensemble(labelers, frame, merge_iou, low)
            h, w = frame.shape[:2]
            name = f"ft_track_{tag}_{i:06d}"
            cv2.imwrite(str(_mk(out / "images" / v["split"] / f"{name}.jpg")), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            write_labels(out / "labels" / v["split"] / f"{name}.txt",
                         to_yolo([b[0] for b in boxes], np.stack([b[2] for b in boxes]) if boxes else [], w, h))
            if flag:
                review.append(f"{v['split']}/{name}")
            n += 1
        cap.release()
        stats[f"{p.name} -> {v['split']}"] = n
        print(f"  {p.name}: {n} frames -> {v['split']}")
    (out / "review.txt").write_text("\n".join(review) + "\n")
    stats["flagged_for_review"] = len(review)
    return stats


def template_labels(out: Path, pattern: str, ref_image: Path, box: Sequence[float], cls_id: int,
                    scales: Sequence[float], threshold: float, split: str = "train",
                    drop_unmatched: bool = False) -> tuple[int, int]:
    """Propagate ONE hand-drawn box to other frames of a near-static recording by
    multi-scale template matching (for an object every labelling model misses).
    With drop_unmatched, frames where it is not found are removed: the object may
    have been moved there, and an unlabelled one would teach 'background'."""
    ref = cv2.imread(str(ref_image), cv2.IMREAD_GRAYSCALE)
    x1, y1, x2, y2 = map(int, box)
    tpl0 = ref[y1:y2, x1:x2]
    added = dropped = 0
    for img_p in sorted((out / "images" / split).glob(pattern)):
        g = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        H, W = g.shape
        best = (threshold, None)
        for s in scales:
            tpl = cv2.resize(tpl0, None, fx=s, fy=s)
            if tpl.shape[0] >= H or tpl.shape[1] >= W:
                continue
            res = cv2.matchTemplate(g, tpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx > best[0]:
                best = (mx, (loc[0], loc[1], loc[0] + tpl.shape[1], loc[1] + tpl.shape[0]))
        lp = out / "labels" / split / f"{img_p.stem}.txt"
        if best[1] is None:
            if drop_unmatched:
                img_p.unlink()
                lp.unlink(missing_ok=True)
                dropped += 1
            continue
        lab = read_labels(lp)
        b = np.array(best[1], float)
        same = lab[:, 0] == cls_id
        if same.any() and iou(b[None], to_xyxy(lab[same], W, H)).max() > 0.3:
            continue
        write_labels(lp, np.vstack([lab, to_yolo([cls_id], b[None], W, H)]))
        added += 1
    return added, dropped


def load_rgba(folder: Path, aspect: Optional[Sequence[float]] = None) -> List[np.ndarray]:
    crops = []
    for f in sorted(folder.rglob("*.png")):
        im = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim != 3:
            continue
        if im.shape[2] == 3:  # no alpha: feathered ellipse so no rectangle edge is pasted
            a = np.zeros(im.shape[:2], np.uint8)
            cv2.ellipse(a, (im.shape[1] // 2, im.shape[0] // 2), (im.shape[1] // 2 - 1, im.shape[0] // 2 - 1), 0, 0, 360, 255, -1)
            im = np.dstack([im, cv2.GaussianBlur(a, (5, 5), 0)])
        ys, xs = np.nonzero(im[..., 3] > 128)
        if len(xs) < 50:
            continue
        im = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        if aspect and not aspect[0] <= im.shape[1] / im.shape[0] <= aspect[1]:
            continue
        crops.append(im)
    return crops


def paste_objects(out: Path, backgrounds: List[Tuple[Path, Path]], crops: List[np.ndarray], cls_id: Optional[int],
                  count: int, per_image, height_frac, prefix: str, rng: random.Random,
                  occlude_drop: float = 0.6, y_range=(0.55, 0.98)) -> int:
    """Paste cut-outs onto backgrounds. cls_id None = hard negative (pasted, not labelled)."""
    n = 0
    while n < count:
        img_p, lab_p = rng.choice(backgrounds)
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        H, W = img.shape[:2]
        lab = read_labels(lab_p); xyxy = to_xyxy(lab, W, H)
        keep = np.ones(len(lab), bool)
        new_boxes = []
        for _ in range(rng.randint(*per_image)):
            c = crops[rng.randrange(len(crops))]
            ph = int(rng.uniform(*height_frac) * H)
            pw = int(ph * c.shape[1] / c.shape[0])
            if ph < 8 or pw < 8 or pw >= W:
                continue
            c = cv2.resize(c, (pw, ph), interpolation=cv2.INTER_AREA if ph < c.shape[0] else cv2.INTER_LINEAR)
            if cls_id is not None and rng.random() < 0.5:  # never mirror signs: digits would read backwards
                c = c[:, ::-1]
            rgb = np.clip(c[..., :3].astype(float) * rng.uniform(0.7, 1.2) + rng.uniform(-15, 15), 0, 255)
            if rng.random() < 0.5:
                rgb = cv2.GaussianBlur(rgb, (3, 3), rng.uniform(0.3, 1.0))
            a = cv2.GaussianBlur(c[..., 3].astype(float) / 255, (3, 3), 0)[..., None]
            yb = int(rng.uniform(*y_range) * H) if cls_id is not None else int(rng.uniform(0.2, 0.6) * H)
            y0, x0 = max(0, yb - ph), rng.randint(0, W - pw)
            y1, x1 = min(H, y0 + ph), x0 + pw
            a, rgb = a[: y1 - y0], rgb[: y1 - y0]
            roi = img[y0:y1, x0:x1].astype(float)
            img[y0:y1, x0:x1] = (a * rgb + (1 - a) * roi).astype(np.uint8)
            box = np.array([x0, y0, x1, y1], float)
            if len(xyxy):  # background objects now mostly hidden behind the paste lose their label
                ix = np.clip(np.minimum(xyxy[:, 2], x1) - np.maximum(xyxy[:, 0], x0), 0, None) * \
                     np.clip(np.minimum(xyxy[:, 3], y1) - np.maximum(xyxy[:, 1], y0), 0, None)
                ar = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
                keep &= ix / np.maximum(ar, 1e-9) < occlude_drop
            if cls_id is not None:
                new_boxes.append(box)
        name = f"{prefix}_{n:05d}"
        cv2.imwrite(str(_mk(out / "images" / "train" / f"{name}.jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        lab = lab[keep]
        if new_boxes:
            lab = np.vstack([lab, to_yolo([cls_id] * len(new_boxes), np.stack(new_boxes), W, H)])
        write_labels(out / "labels" / "train" / f"{name}.txt", lab)
        n += 1
    return n


def contact_sheet(out: Path, stems: List[str], names: List[str], dst: Path, cols: int = 4, w: int = 400) -> None:
    """Grid of images with their labels drawn, for a quick visual check."""
    colors = [(0, 140, 255), (0, 220, 220), (0, 0, 255), (0, 255, 0)]
    tiles = []
    for s in stems:
        split, stem = s.split("/")
        img = cv2.imread(str(out / "images" / split / f"{stem}.jpg"))
        if img is None:
            continue
        H, W = img.shape[:2]
        lab = read_labels(out / "labels" / split / f"{stem}.txt")
        for (c, *_), b in zip(lab, to_xyxy(lab, W, H)):
            cv2.rectangle(img, tuple(map(int, b[:2])), tuple(map(int, b[2:])), colors[int(c) % 4], max(2, W // 400))
            cv2.putText(img, names[int(c)], (int(b[0]), int(b[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, W / 1200,
                        colors[int(c) % 4], max(1, W // 600))
        t = cv2.resize(img, (w, int(w * H / W)))
        t = cv2.copyMakeBorder(t, 0, max(0, w * 9 // 16 - t.shape[0]), 0, 0, cv2.BORDER_CONSTANT)[: w * 9 // 16]
        cv2.putText(t, stem[-28:], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        tiles.append(t)
    if not tiles:
        return
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [cv2.hconcat(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), cv2.vconcat(rows))


def _mk(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        dst.hardlink_to(src)
    except OSError:
        import shutil
        shutil.copy2(src, dst)

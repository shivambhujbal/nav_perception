"""Edge-deployment helpers: export to edge formats, time a model, score it.

Shared by scripts/4_export_and_benchmark/export_models.py, scripts/4_export_and_benchmark/benchmark_models.py and scripts/4_export_and_benchmark/cpu_benchmark_report.py so
every number in the README comes from the same measurement code.
"""
from __future__ import annotations

import csv
import gzip
import math
import platform
import shutil
import statistics
import tempfile
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import cv2
import numpy as np
import yaml

from navdet.utils import portable_data_yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ImgSz = Union[int, Tuple[int, int]]


def parse_imgsz(s: str | int) -> ImgSz:
    """'640' -> 640 (square), '384x640' -> (384, 640) as (height, width)."""
    s = str(s).lower()
    if "x" in s:
        h, w = (int(v) for v in s.split("x"))
        return (h, w)
    return int(s)


def imgsz_for_aspect(width: int, height: int, long_side: int = 640, stride: int = 32) -> Tuple[int, int]:
    """Network input with the frame's aspect ratio, e.g. 1280x720 -> (384, 640), 640x480 -> (480, 640)."""
    def up(v: float) -> int:  # pad up to the stride, like Ultralytics' minimal-rectangle letterbox
        return max(stride, math.ceil(v / stride) * stride)
    if width >= height:
        return (up(long_side * height / width), long_side)
    return (long_side, up(long_side * width / height))


def imgsz_tag(imgsz: ImgSz) -> str:
    return f"{imgsz[0]}x{imgsz[1]}" if isinstance(imgsz, tuple) else str(imgsz)

# Ultralytics >= 8.4.233: `quantize` (16 / 8) replaces the deprecated half / int8 flags.
VARIANTS = {
    "onnx": dict(format="onnx", simplify=True),            # portable; feed to trtexec on the Jetson
    "openvino": dict(format="openvino"),                    # FP32 IR for x86 CPUs
    "openvino-int8": dict(format="openvino", quantize=8),   # post-training INT8 (NNCF)
    "engine-fp16": dict(format="engine", quantize=16),      # TensorRT, build on the target GPU
    "engine-int8": dict(format="engine", quantize=8),
}


def precision_kw(half: bool, weights: str | Path) -> dict:
    """FP16 compute for PyTorch weights on GPU; exported formats carry their own precision."""
    return {"quantize": 16} if half and Path(weights).suffix == ".pt" else {}


# ------------------------------------------------------------------ export
def export_path(weights: Path, variant: str, imgsz: ImgSz = 640) -> Path:
    """Where `export_variant` puts a variant (unique name per variant and input shape).

    Exported ONNX / OpenVINO / TensorRT models have a FIXED input shape. A square
    640x640 export wastes ~40 % of its pixels on letterbox padding for a 16:9
    camera, while PyTorch picks the minimal rectangle per frame. Export at the
    camera's shape, e.g. (384, 640) for 16:9 or (480, 640) for 4:3."""
    tag = variant.replace("-", "_")
    if isinstance(imgsz, tuple) and imgsz[0] != imgsz[1]:
        tag += f"_{imgsz_tag(imgsz)}"
    if VARIANTS[variant]["format"] == "openvino":  # OpenVINO dir must end in _openvino_model
        return weights.with_name(f"{weights.stem}_{tag}_openvino_model")
    suffix = {"onnx": ".onnx", "engine": ".engine"}[VARIANTS[variant]["format"]]
    return weights.with_name(f"{weights.stem}_{tag}{suffix}")


def export_variant(weights: str | Path, variant: str, imgsz: ImgSz = 640, data: Optional[str] = None,
                   fraction: float = 0.25, device: Optional[str] = None) -> Path:
    from ultralytics import YOLO

    w = Path(weights)
    kw = dict(VARIANTS[variant], imgsz=list(imgsz) if isinstance(imgsz, tuple) else imgsz)
    if kw.get("quantize") == 8:
        if not data:
            raise ValueError(f"{variant} needs a data.yaml for calibration")
        kw.update(data=portable_data_yaml(data), fraction=fraction)
    if device:
        kw["device"] = device
    out = Path(YOLO(str(w)).export(**kw))
    dst = export_path(w, variant, imgsz)
    if dst.exists():
        shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
    shutil.move(str(out), dst)
    return dst


# ------------------------------------------------------------------ system info
def size_mb(p: str | Path) -> float:
    p = Path(p)
    files = [f for f in p.rglob("*") if f.is_file()] if p.is_dir() else [p]
    return sum(f.stat().st_size for f in files) / 2**20


def gzip_mb(p: str | Path) -> float:
    """Compressed size: what pruning saves on disk / over the air (zeros compress)."""
    p = Path(p)
    files = [f for f in p.rglob("*") if f.is_file()] if p.is_dir() else [p]
    return sum(len(gzip.compress(f.read_bytes(), 6)) for f in files) / 2**20


def cpu_name() -> str:
    try:
        if platform.system() == "Windows":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if platform.system() == "Linux":
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if platform.system() == "Darwin":
            import subprocess
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def device_name(device: str) -> str:
    if str(device) != "cpu":
        try:
            import torch
            return torch.cuda.get_device_name(int(str(device).split(",")[0]))
        except Exception:
            return f"cuda:{device}"
    return cpu_name()


def model_sparsity(weights: str | Path) -> Optional[float]:
    """Share of exactly-zero conv weights in a .pt checkpoint (None for exported formats)."""
    if Path(weights).suffix != ".pt":
        return None
    from ultralytics import YOLO
    from navdet.optim.prune import sparsity
    return sparsity(YOLO(str(weights)).model)


# ------------------------------------------------------------------ timing
def load_images(folder: str | Path, n: int) -> List[np.ndarray]:
    files = sorted(f for f in Path(folder).iterdir() if f.suffix.lower() in IMG_EXT)
    if not files:
        raise FileNotFoundError(f"no images in {folder}")
    step = max(1, len(files) // n)  # spread over the whole split, not the first source only
    return [cv2.imread(str(f)) for f in files[::step][:n]]


def time_model(weights: str | Path, imgs: List[np.ndarray], device: str = "cpu", imgsz: ImgSz = 640,
               warmup: int = 20, half: bool = False) -> Dict:
    """Batch-1 latency, images already in RAM, warm-up discarded.

    Latency is wall-clock around predict(); pre/infer/post come from
    Ultralytics' own timers so the split is comparable across formats."""
    from ultralytics import YOLO

    m = YOLO(str(weights), task="detect")
    kw = dict(imgsz=imgsz, device=device, verbose=False, **precision_kw(half, weights))
    for i in range(warmup):
        m.predict(imgs[i % len(imgs)], **kw)
    lat, pre, inf, post = [], [], [], []
    for im in imgs:
        t0 = time.perf_counter()
        r = m.predict(im, **kw)[0]
        lat.append((time.perf_counter() - t0) * 1e3)
        pre.append(r.speed["preprocess"]); inf.append(r.speed["inference"]); post.append(r.speed["postprocess"])
    lat.sort()
    return {
        "latency_ms_p50": round(statistics.median(lat), 2),
        "latency_ms_p90": round(lat[max(0, int(0.9 * len(lat)) - 1)], 2),
        "pre_ms": round(statistics.mean(pre), 2),
        "infer_ms": round(statistics.mean(inf), 2),
        "post_ms": round(statistics.mean(post), 2),
        "FPS": round(1000 / statistics.mean(lat), 1),
        "input": _input_shape(m, weights, imgsz),
    }


def _input_shape(model, weights, imgsz: ImgSz) -> str:
    """Network input shape actually used (h x w); PyTorch picks a minimal rectangle per frame."""
    if Path(weights).suffix == ".pt":
        return f"rect<={imgsz_tag(imgsz)}"
    shape = getattr(model.predictor.model, "imgsz", None) if model.predictor else None
    return imgsz_tag(tuple(shape)) if shape else imgsz_tag(imgsz)


# ------------------------------------------------------------------ accuracy
def subset_data_yaml(data: str | Path, split: str = "test", every: int = 1) -> str:
    """data.yaml whose `split` is every k-th image (quicker mAP on a slow CPU)."""
    data = portable_data_yaml(data)
    if every <= 1:
        return data
    cfg = yaml.safe_load(open(data, encoding="utf-8"))
    img_dir = Path(cfg["path"]) / cfg[split]
    files = sorted(f for f in img_dir.iterdir() if f.suffix.lower() in IMG_EXT)[::every]
    tmp = Path(tempfile.gettempdir())
    lst = tmp / f"navdet_{split}_every{every}.txt"
    lst.write_text("\n".join(f.as_posix() for f in files))
    cfg[split] = lst.as_posix()
    out = tmp / f"navdet_{split}_every{every}.yaml"
    out.write_text(yaml.safe_dump(cfg))
    return str(out)


def eval_map(weights: str | Path, data: str | Path, split: str = "test", imgsz: ImgSz = 640,
             device: str = "cpu", every: int = 1, half: bool = False) -> Dict:
    """mAP50 / mAP50-95 overall and per class (batch 1 so exported static models work).

    PyTorch is scored at long side max(imgsz) with a minimal rectangle per image;
    exported models use the fixed shape stored in their metadata."""
    from ultralytics import YOLO

    m = YOLO(str(weights), task="detect")
    long_side = max(imgsz) if isinstance(imgsz, tuple) else imgsz
    met = m.val(data=subset_data_yaml(data, split, every), split=split, imgsz=long_side, device=device,
                batch=1, verbose=False, plots=False, **precision_kw(half, weights))
    names = met.names
    per_class = {names[c]: round(float(met.box.maps[c]), 4) for c in met.box.ap_class_index}
    return {"mAP50": round(float(met.box.map50), 4), "mAP50_95": round(float(met.box.map), 4),
            "per_class_mAP50_95": per_class}


# ------------------------------------------------------------------ output
def markdown_table(rows: List[Dict], keys: Optional[Iterable[str]] = None) -> str:
    keys = list(keys or dict.fromkeys(k for r in rows for k in r))
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join("" if r.get(k) is None else str(r.get(k)) for k in keys) + " |" for r in rows]
    return "\n".join(lines)


def append_csv(rows: List[Dict], out: str | Path) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        if new:
            wr.writeheader()
        wr.writerows(rows)

"""Thin wrapper over Ultralytics so every exported format (.pt, .onnx, .engine,
OpenVINO dir) is used the same way, and model class names are mapped onto our
target classes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from navdet.config import ClassRegistry, ClassSpec


@dataclass
class Detection:
    cls: ClassSpec
    conf: float
    box: tuple  # x1, y1, x2, y2 in frame pixels
    track_id: Optional[int] = None


class Detector:
    def __init__(self, weights: str, registry: ClassRegistry, imgsz: int = 640, conf: float = 0.35,
                 iou: float = 0.5, device: Optional[str] = None, half: bool = False):
        from ultralytics import YOLO

        self.model = YOLO(weights, task="detect")
        self.registry = registry
        self.kw = dict(imgsz=imgsz, conf=conf, iou=iou, verbose=False)
        if half and str(weights).endswith(".pt"):
            self.kw["quantize"] = 16  # FP16 compute (Ultralytics >= 8.4.233; replaces half=True)
        if device is not None:
            self.kw["device"] = device
        self._map: Dict[int, ClassSpec] = {}
        self.last_speed: Dict[str, float] = {}

    def _class_map(self, names: Dict[int, str]) -> Dict[int, ClassSpec]:
        if not self._map:
            self._map = {i: c for i, n in names.items() if (c := self.registry.resolve(n))}
            if not self._map:
                raise RuntimeError(f"None of the model classes {list(names.values())} match configs/detection_classes.yaml")
        return self._map

    def __call__(self, frame: np.ndarray, track: bool = False) -> List[Detection]:
        fn = self.model.track if track else self.model.predict
        extra = dict(persist=True, tracker="bytetrack.yaml") if track else {}
        r = fn(frame, **self.kw, **extra)[0]
        self.last_speed = dict(r.speed)  # preprocess / inference / postprocess, ms
        cmap = self._class_map(r.names)
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else [None] * len(cls)
        return [Detection(cmap[c], float(p), tuple(map(float, b)), t)
                for b, c, p, t in zip(xyxy, cls, conf, ids) if c in cmap]

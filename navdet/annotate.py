"""Drawing helpers: boxes labelled like `Cone, 1.5m`."""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np

from navdet.detector import Detection
from navdet.distance import DistanceEstimate

COLORS: Dict[str, Tuple[int, int, int]] = {  # BGR
    "cone": (0, 140, 255),
    "barrier": (0, 220, 220),
    "stop_sign": (40, 40, 230),
}


def label_text(det: Detection, dist: Optional[DistanceEstimate], verbose: bool = False) -> str:
    txt = det.cls.display if dist is None else f"{det.cls.display}, {dist.distance_m:.1f}m"
    if verbose:
        txt += f" ({det.conf:.2f}"
        if dist is not None:
            txt += f", +/-{dist.sigma_m:.1f}m {dist.method}"
        txt += ")"
    return txt


def draw(frame: np.ndarray, items: Iterable[Tuple[Detection, Optional[DistanceEstimate]]],
         verbose: bool = False) -> np.ndarray:
    scale = max(0.5, frame.shape[1] / 1600)
    th = max(1, round(2 * scale))
    for det, dist in items:
        color = COLORS.get(det.cls.name, (0, 255, 0))
        x1, y1, x2, y2 = map(int, det.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, th)
        txt = label_text(det, dist, verbose)
        (tw, tht), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, th)
        ty = y1 - 4 if y1 - tht - 8 > 0 else y2 + tht + 4
        cv2.rectangle(frame, (x1, ty - tht - 4), (x1 + tw + 4, ty + base - 2), color, -1)
        cv2.putText(frame, txt, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (0, 0, 0), th, cv2.LINE_AA)
    return frame


def draw_hud(frame: np.ndarray, lines: Iterable[str]) -> np.ndarray:
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return frame

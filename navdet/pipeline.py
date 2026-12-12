"""Detection -> distance -> annotation, one call per frame."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from navdet.annotate import draw
from navdet.detector import Detection, Detector
from navdet.distance import DistanceEstimate, DistanceEstimator


@dataclass
class FrameResult:
    items: List[Tuple[Detection, Optional[DistanceEstimate]]]
    timings_ms: dict = field(default_factory=dict)


class NavPerception:
    def __init__(self, detector: Detector, estimator: DistanceEstimator, track: bool = False):
        self.detector, self.estimator, self.track = detector, estimator, track

    def __call__(self, frame: np.ndarray) -> FrameResult:
        t0 = time.perf_counter()
        dets = self.detector(frame, track=self.track)
        t1 = time.perf_counter()
        h, w = frame.shape[:2]
        items = [(d, self.estimator.estimate(d.cls, d.box, w, h)) for d in dets]
        t2 = time.perf_counter()
        return FrameResult(items, {**self.detector.last_speed,
                                   "detector_total": (t1 - t0) * 1e3, "distance": (t2 - t1) * 1e3})

    @staticmethod
    def annotate(frame: np.ndarray, res: FrameResult, verbose: bool = False) -> np.ndarray:
        return draw(frame, res.items, verbose)

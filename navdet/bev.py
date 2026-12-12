"""Bird's-eye view (extra credit): inverse perspective mapping of the road plane
with the homography from the same camera model used for distance estimation."""
from __future__ import annotations

from typing import Iterable, Optional, Tuple

import cv2
import numpy as np

from navdet.annotate import COLORS
from navdet.camera import Camera
from navdet.detector import Detection
from navdet.distance import DistanceEstimate


class BirdsEye:
    def __init__(self, camera: Camera, x_range_m: float = 10.0, z_max_m: float = 30.0, px_per_m: float = 20.0):
        self.camera, self.xr, self.zmax, self.ppm = camera, x_range_m, z_max_m, px_per_m
        self.size = (int(2 * x_range_m * px_per_m), int(z_max_m * px_per_m))  # (w, h)

    def _bev_to_ground(self) -> np.ndarray:
        r = 1.0 / self.ppm
        return np.array([[r, 0, -self.xr], [0, -r, self.zmax], [0, 0, 1.0]])

    def to_px(self, x_m: float, z_m: float) -> Tuple[int, int]:
        return int((x_m + self.xr) * self.ppm), int((self.zmax - z_m) * self.ppm)

    def warp(self, frame: np.ndarray) -> np.ndarray:
        cam = self.camera.for_frame(frame.shape[1], frame.shape[0])
        M = cam.ground_to_image_homography() @ self._bev_to_ground()  # BEV pixel -> image pixel
        return cv2.warpPerspective(frame, M, self.size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def render(self, frame: np.ndarray,
               items: Iterable[Tuple[Detection, Optional[DistanceEstimate]]]) -> np.ndarray:
        bev = self.warp(frame)
        for z in range(5, int(self.zmax), 5):  # range rings every 5 m
            y = self.to_px(0, z)[1]
            cv2.line(bev, (0, y), (bev.shape[1], y), (90, 90, 90), 1)
            cv2.putText(bev, f"{z}m", (4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        for det, d in items:
            if d is None:
                continue
            p = self.to_px(d.lateral_m, d.depth_m)
            cv2.circle(bev, p, 6, COLORS.get(det.cls.name, (0, 255, 0)), -1)
        cv2.drawMarker(bev, self.to_px(0, 0), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 14, 2)
        return bev

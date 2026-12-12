"""Pinhole camera model (intrinsics + mounting) with resolution rescaling."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from navdet.config import CONFIG_DIR, load_yaml


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int            # resolution the intrinsics refer to
    height: int
    height_m: float = 1.5  # mounting height above the ground
    pitch_rad: float = 0.0  # positive = looking down
    dist: tuple = ()       # lens distortion (OpenCV order); dimensionless, so unchanged by resizing
    dist_model: str = "standard"  # "standard"/"rational" (cv2.undistortPoints) or "fisheye" (k1..k4)

    @classmethod
    def from_yaml(cls, path: str | Path = CONFIG_DIR / "default_camera.yaml") -> "Camera":
        c = load_yaml(path)
        w, h = int(c["reference_width"]), int(c["reference_height"])
        if "fx" in c:  # calibrated (scripts/7_camera_and_distance/calibrate_camera_chessboard.py) - preferred
            fx, fy = float(c["fx"]), float(c.get("fy", c["fx"]))
        elif "focal_length_mm" in c:  # datasheet: f [px] = f [mm] / pixel pitch [mm]
            fx = fy = float(c["focal_length_mm"]) / (float(c["pixel_size_um"]) * 1e-3)
        elif "hfov_deg" in c:  # datasheet field of view: f [px] = (W/2) / tan(HFOV/2)
            fx = fy = (w / 2) / math.tan(math.radians(float(c["hfov_deg"])) / 2)
        else:
            raise ValueError(f"{path}: give fx/fy, focal_length_mm + pixel_size_um, or hfov_deg")
        dist = tuple(float(d) for d in c.get("dist_coeffs") or ())
        model = str(c.get("dist_model", "standard"))
        if model not in ("standard", "rational", "fisheye"):
            raise ValueError(f"{path}: dist_model must be standard, rational or fisheye")
        if model == "fisheye" and dist and len(dist) != 4:
            raise ValueError(f"{path}: the fisheye model needs 4 dist_coeffs (k1..k4)")
        return cls(fx, fy, float(c.get("cx", w / 2)), float(c.get("cy", h / 2)), w, h,
                   float(c.get("height_m", 1.5)), math.radians(float(c.get("pitch_deg", 0.0))),
                   dist, model)

    def for_frame(self, width: int, height: int) -> "Camera":
        """Rescale intrinsics to another resolution of the same sensor (resize, no crop)."""
        if (width, height) == (self.width, self.height):
            return self
        sx, sy = width / self.width, height / self.height
        return replace(self, fx=self.fx * sx, fy=self.fy * sy, cx=self.cx * sx, cy=self.cy * sy,
                       width=width, height=height)

    def aspect_mismatch(self, width: int, height: int, tol: float = 0.02) -> bool:
        """True if a frame has a different aspect ratio than the calibration: then it is a
        crop or another camera, and rescaling the intrinsics gives wrong distances."""
        return abs((width / height) / (self.width / self.height) - 1) > tol

    @property
    def distorted(self) -> bool:
        # a fisheye model is a different projection even with all-zero k (equidistant)
        return bool(self.dist) and (self.dist_model == "fisheye" or any(abs(d) > 0 for d in self.dist))

    def undistort_points(self, pts) -> np.ndarray:
        """Map pixel coordinates in the captured (distorted) image to where an ideal pinhole
        camera with the same K would see them. Without distortion this is the identity."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        if not self.distorted:
            return pts.reshape(-1, 2)
        D = np.asarray(self.dist, dtype=np.float64)
        if self.dist_model == "fisheye":
            out = cv2.fisheye.undistortPoints(pts, self.K, D.reshape(4, 1), P=self.K)
        else:
            out = cv2.undistortPoints(pts, self.K, D, P=self.K)
        return out.reshape(-1, 2)

    def undistort_box(self, box) -> tuple:
        """Undistort a box through its edge midpoints: top/bottom centre give the height and
        the ground contact row, left/right middle give the width."""
        x1, y1, x2, y2 = (float(v) for v in box)
        if not self.distorted:
            return x1, y1, x2, y2
        u, v = (x1 + x2) / 2, (y1 + y2) / 2
        (_, ty), (_, by), (lx, _), (rx, _) = self.undistort_points([(u, y1), (u, y2), (x1, v), (x2, v)])
        return lx, ty, rx, by

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    @property
    def R_level_to_cam(self) -> np.ndarray:
        """Rotation from a level frame (x right, y down, z forward) to the pitched camera frame."""
        c, s = math.cos(self.pitch_rad), math.sin(self.pitch_rad)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def ground_to_image_homography(self) -> np.ndarray:
        """H such that [u, v, 1] ~ H @ [X, Z, 1] for points on the road plane (y = +height_m)."""
        basis = np.stack([[1, 0, 0], [0, 0, 1], [0, self.height_m, 0]], axis=1).astype(float)
        return self.K @ self.R_level_to_cam @ basis

"""Geometric (monocular) distance estimation.

Two independent estimates, both from the pinhole model:

1. Known-size (similar triangles)
       Z = f * S / s
   S = real object size [m], s = its size in the image [px], f = focal length [px]
   (fy for heights, fx for widths).

2. Ground-plane contact (flat road, camera at height h, pitched down by theta)
   The bottom edge of the box, row v, is where the object touches the road.
   The ray through v leaves the camera at  alpha = theta + atan((v - cy) / fy)
   below the horizon, so the horizontal distance is
       Z = h / tan(alpha)

They fail in different ways: (1) needs the true size (cones come in several
heights) and breaks when the box is cut by the image border; (2) needs a flat
road and good pitch, and its error grows ~Z^2. Both are converted to a standard
deviation from first-order error propagation and fused by inverse variance.

Wide-angle lenses: if the camera file has dist_coeffs (scripts/7_camera_and_distance/calibrate_camera_chessboard.py),
the box is undistorted first (Camera.undistort_box), so both formulas see pinhole
geometry. The border checks still use the raw box, which is what the frame cut.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

from navdet.camera import Camera
from navdet.config import ClassSpec


@dataclass
class DistanceEstimate:
    distance_m: float    # range on the ground plane: sqrt(X^2 + Z^2)
    depth_m: float       # forward distance Z
    lateral_m: float     # X, positive = right of the optical axis
    sigma_m: float       # 1-sigma uncertainty of depth
    method: str          # "size", "ground" or "fused"


@dataclass
class DistanceParams:
    box_sigma_px: float = 2.0       # detector box-edge localisation error
    size_rel_sigma: float = 0.10    # spread of real-world object sizes
    pitch_sigma_deg: float = 0.5    # unmodelled pitch (road slope, suspension)
    border_margin_px: float = 2.0   # box this close to the image edge = truncated
    min_ray_angle_deg: float = 0.3  # ground ray too close to the horizon -> unusable
    max_range_m: float = 150.0


class DistanceEstimator:
    def __init__(self, camera: Camera, params: DistanceParams | None = None):
        self.base_camera = camera
        self.p = params or DistanceParams()

    # ---------------------------------------------------------------- estimates
    def size_estimate(self, cam: Camera, cls: ClassSpec, box: Sequence[float],
                      raw: Sequence[float] | None = None) -> Optional[tuple]:
        """box: undistorted box; raw: the detector's box in the frame (for border checks)."""
        x1, y1, x2, y2 = box
        r = raw if raw is not None else box
        if cls.dim == "width":
            pix, f = x2 - x1, cam.fx
            cut = r[0] <= self.p.border_margin_px or r[2] >= cam.width - self.p.border_margin_px
        else:
            pix, f = y2 - y1, cam.fy
            cut = r[1] <= self.p.border_margin_px or r[3] >= cam.height - self.p.border_margin_px
        if pix <= 1 or cut:
            return None
        z = f * cls.real_size_m / pix
        rel = cls.size_rel_sigma if cls.size_rel_sigma is not None else self.p.size_rel_sigma
        sigma = z * math.hypot(self.p.box_sigma_px / pix, rel)
        return z, sigma

    def ground_estimate(self, cam: Camera, cls: ClassSpec, box: Sequence[float],
                        raw: Sequence[float] | None = None) -> Optional[tuple]:
        if not cls.on_ground:
            return None
        v = box[3]
        r = raw if raw is not None else box
        if r[3] >= cam.height - self.p.border_margin_px:  # contact point may be outside the frame
            return None
        alpha = cam.pitch_rad + math.atan2(v - cam.cy, cam.fy)
        if alpha <= math.radians(self.p.min_ray_angle_deg):
            return None
        h = cam.height_m
        z = h / math.tan(alpha)
        # dZ/dalpha = -(Z^2 + h^2) / h ; dalpha/dv ~= 1 / fy
        dz_dalpha = (z * z + h * h) / h
        sigma = dz_dalpha * math.hypot(self.p.box_sigma_px / cam.fy, math.radians(self.p.pitch_sigma_deg))
        return z, sigma

    # ---------------------------------------------------------------- public
    def estimate(self, cls: ClassSpec, box: Sequence[float], frame_w: int, frame_h: int) -> Optional[DistanceEstimate]:
        cam = self.base_camera.for_frame(frame_w, frame_h)
        ub = cam.undistort_box(box)
        cands = [(m, e) for m, e in (("size", self.size_estimate(cam, cls, ub, box)),
                                     ("ground", self.ground_estimate(cam, cls, ub, box))) if e]
        if not cands:
            return None
        if len(cands) == 1:
            method, (z, sigma) = cands[0]
        else:
            w = [1 / e[1] ** 2 for _, e in cands]
            z = sum(wi * e[0] for wi, (_, e) in zip(w, cands)) / sum(w)
            sigma = (1 / sum(w)) ** 0.5
            method = "fused"
        z = min(z, self.p.max_range_m)
        u = (ub[0] + ub[2]) / 2
        x = (u - cam.cx) / cam.fx * z
        return DistanceEstimate(math.hypot(x, z), z, x, sigma, method)

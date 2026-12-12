"""Calibrate the robot camera from chessboard photos and write a camera yaml.

    python scripts/7_camera_and_distance/calibrate_camera_chessboard.py --images "calib/*.jpg" --pattern 9 6 --square 0.025 --height 0.45 --pitch 5

Take 15-30 photos of a printed chessboard at different angles/distances, at the
SAME resolution the robot will run at. For a wide-angle lens, put the board in the
corners and at the left/right edges too: the distortion is strongest there and is
only measured where the board has been.

Lens models (--model):
  standard  k1 k2 p1 p2 k3       normal lenses (up to ~80 deg)
  rational  + k4 k5 k6           wide lenses with strong barrel distortion
  fisheye   k1..k4 (equidistant) fish-eye / ~100-180 deg lenses
  auto      fits all three, keeps the lowest RMS error

The result's dist_coeffs and dist_model are used by the distance estimator:
boxes are undistorted before the pinhole formulas.
"""
import argparse
import glob
from pathlib import Path

import cv2
import numpy as np
import yaml

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from navdet.config import CONFIG_DIR


def calibrate(model: str, obj_pts, img_pts, size):
    """Returns (rms, K, dist) for one lens model, or None if the fit fails."""
    try:
        if model == "fisheye":
            obj = [o.reshape(-1, 1, 3).astype(np.float64) for o in obj_pts]
            img = [i.reshape(-1, 1, 2).astype(np.float64) for i in img_pts]
            K, D = np.zeros((3, 3)), np.zeros((4, 1))
            flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
            rms, K, D, *_ = cv2.fisheye.calibrate(obj, img, size, K, D, flags=flags, criteria=crit)
            return rms, K, D.ravel()
        flags = cv2.CALIB_RATIONAL_MODEL if model == "rational" else 0
        rms, K, D, *_ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None, flags=flags)
        return rms, K, D.ravel()
    except cv2.error as e:
        print(f"  {model}: fit failed ({str(e).strip().splitlines()[-1]})")
        return None


def undistort_image(img, K, D, model):
    if model == "fisheye":
        return cv2.fisheye.undistortImage(img, K, D.reshape(4, 1), Knew=K)
    return cv2.undistort(img, K, D)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="glob, e.g. calib/*.jpg")
    ap.add_argument("--pattern", type=int, nargs=2, default=[9, 6], help="inner corners (cols rows)")
    ap.add_argument("--square", type=float, default=0.025, help="square size in metres")
    ap.add_argument("--height", type=float, required=True, help="camera height above ground [m]")
    ap.add_argument("--pitch", type=float, default=0.0, help="downward tilt [deg]")
    ap.add_argument("--model", choices=["standard", "rational", "fisheye", "auto"], default="standard")
    ap.add_argument("--out", default=CONFIG_DIR / "default_camera.yaml")
    a = ap.parse_args()

    cols, rows = a.pattern
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * a.square
    obj_pts, img_pts, size, files = [], [], None, []
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    for f in sorted(glob.glob(a.images)):
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        if size is not None and g.shape[::-1] != size:
            print(f"  skipped, different resolution {g.shape[::-1]}: {f}")
            continue
        ok, c = cv2.findChessboardCorners(g, (cols, rows), flags=flags)
        if not ok:
            print(f"  no board: {f}")
            continue
        obj_pts.append(objp)
        img_pts.append(cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit))
        size = g.shape[::-1]
        files.append(f)
    if len(obj_pts) < 5:
        raise SystemExit("need at least 5 images with a detected board")
    print(f"{len(obj_pts)} images with a board, {size[0]}x{size[1]}")

    models = ["standard", "rational", "fisheye"] if a.model == "auto" else [a.model]
    fits = {}
    for m in models:
        r = calibrate(m, obj_pts, img_pts, size)
        if r:
            fits[m] = r
            print(f"  {m:9s} RMS {r[0]:.3f} px  fx {r[1][0, 0]:.1f}  fy {r[1][1, 1]:.1f}")
    if not fits:
        raise SystemExit("calibration failed for every model")
    model = min(fits, key=lambda m: fits[m][0])
    rms, K, dist = fits[model]
    print(f"model: {model}\nRMS reprojection error: {rms:.3f} px (good < 0.5)\nK=\n{K}\ndist={dist}")

    cfg = dict(reference_width=size[0], reference_height=size[1],
               fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
               dist_model=model, dist_coeffs=[float(x) for x in dist],
               height_m=a.height, pitch_deg=a.pitch, rms_px=float(rms))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"[saved] {out}")

    # Visual check: straight edges in the scene should look straight on the right.
    img = cv2.imread(files[0])
    prev = out.with_name(out.stem + "_undistorted_check.jpg")
    cv2.imwrite(str(prev), np.hstack([img, undistort_image(img, K, dist, model)]))
    print(f"[saved] {prev}  (left: captured, right: undistorted)")


if __name__ == "__main__":
    main()

"""Distance estimator checks against synthetic projections with known ground truth."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from navdet.camera import Camera  # noqa: E402
from navdet.config import load_classes  # noqa: E402
from navdet.distance import DistanceEstimator  # noqa: E402

REG = load_classes()
CONE, STOP = REG.resolve("cone"), REG.resolve("stop_sign")
CAM = Camera(fx=1000, fy=1000, cx=640, cy=360, width=1280, height=720, height_m=1.5, pitch_rad=0.0)


def project(cam, X, Y, Z):
    """Level camera (pitch 0): 3D point (x right, y down, z fwd) -> pixel."""
    return cam.cx + cam.fx * X / Z, cam.cy + cam.fy * Y / Z


def cone_box(cam, X, Z, h=0.70, w=0.40):
    u1, v_top = project(cam, X - w / 2, cam.height_m - h, Z)
    u2, v_bot = project(cam, X + w / 2, cam.height_m, Z)
    return (u1, v_top, u2, v_bot)


@pytest.mark.parametrize("Z", [5.0, 10.0, 20.0, 40.0])
def test_cone_fused_matches_ground_truth(Z):
    est = DistanceEstimator(CAM).estimate(CONE, cone_box(CAM, 0.5, Z), CAM.width, CAM.height)
    assert est.method == "fused"
    assert est.depth_m == pytest.approx(Z, rel=0.01)
    assert est.distance_m == pytest.approx(math.hypot(0.5, Z), rel=0.01)


def test_stop_sign_uses_width_only():
    Z = 8.0
    u1, v1 = project(CAM, -0.375, -1.0, Z)
    u2, v2 = project(CAM, 0.375, -0.2, Z)
    est = DistanceEstimator(CAM).estimate(STOP, (u1, v1, u2, v2), CAM.width, CAM.height)
    assert est.method == "size"  # signs are not on the ground plane
    assert est.depth_m == pytest.approx(Z, rel=0.01)


def test_truncated_box_falls_back_to_ground():
    box = list(cone_box(CAM, 0.0, 6.0))
    box[1] = 0.0  # top cut by the image border -> size estimate is invalid
    est = DistanceEstimator(CAM).estimate(CONE, box, CAM.width, CAM.height)
    assert est.method == "ground"
    assert est.depth_m == pytest.approx(6.0, rel=0.01)


def test_intrinsics_rescale_with_resolution():
    Z = 5.0
    box = cone_box(CAM, 0.0, Z)
    half = [c / 2 for c in box]
    est = DistanceEstimator(CAM).estimate(CONE, half, CAM.width // 2, CAM.height // 2)
    assert est.depth_m == pytest.approx(Z, rel=0.02)


def test_pitched_camera_ground_plane():
    pitch = math.radians(5)
    cam = Camera(1000, 1000, 640, 360, 1280, 720, height_m=1.2, pitch_rad=pitch)
    Z = 7.0
    # contact point in the pitched camera frame
    y, z = cam.height_m, Z
    yc, zc = y * math.cos(pitch) - z * math.sin(pitch), y * math.sin(pitch) + z * math.cos(pitch)
    v = cam.cy + cam.fy * yc / zc
    g = DistanceEstimator(cam).ground_estimate(cam, CONE, (600, v - 50, 680, v))
    assert g[0] == pytest.approx(Z, rel=0.01)


def test_homography_agrees_with_ground_estimate():
    import numpy as np
    cam = Camera(1000, 1000, 640, 360, 1280, 720, height_m=1.2, pitch_rad=math.radians(4))
    u, v, w = cam.ground_to_image_homography() @ np.array([0.0, 9.0, 1.0])
    g = DistanceEstimator(cam).ground_estimate(cam, CONE, (u - 10, v / w - 40, u + 10, v / w))
    assert g[0] == pytest.approx(9.0, rel=0.01)


def test_uncertainty_grows_with_distance():
    e = DistanceEstimator(CAM)
    near = e.estimate(CONE, cone_box(CAM, 0, 5), 1280, 720).sigma_m
    far = e.estimate(CONE, cone_box(CAM, 0, 25), 1280, 720).sigma_m
    assert far > near


def test_datasheet_camera_files_agree(tmp_path):
    """focal length + pixel pitch and HFOV give the same focal length (IMX219 datasheet)."""
    a = tmp_path / "a.yaml"
    a.write_text("reference_width: 3280\nreference_height: 2464\nfocal_length_mm: 3.04\npixel_size_um: 1.12\n")
    b = tmp_path / "b.yaml"
    b.write_text("reference_width: 3280\nreference_height: 2464\nhfov_deg: 62.2\n")
    ca, cb = Camera.from_yaml(a), Camera.from_yaml(b)
    assert ca.fx == pytest.approx(2714.3, abs=0.5)
    assert ca.fx == pytest.approx(cb.fx, rel=0.01)
    assert (ca.cx, ca.cy) == (1640, 1232)
    assert ca.for_frame(1640, 1232).fx == pytest.approx(ca.fx / 2)  # 2x2 binned mode


def test_shipped_camera_files_load():
    root = Path(__file__).resolve().parents[1] / "configs"
    for f in [root / "default_camera.yaml", *sorted((root / "cameras").glob("*.yaml"))]:
        assert Camera.from_yaml(f).fx > 0, f


def test_network_input_matches_camera_aspect():
    from navdet.edge import imgsz_for_aspect, parse_imgsz
    assert imgsz_for_aspect(1280, 720) == (384, 640)   # 16:9, same as Ultralytics' minimal rect
    assert imgsz_for_aspect(640, 480) == (480, 640)    # 4:3 Jetson/webcam
    assert imgsz_for_aspect(1280, 800) == (416, 640)   # 16:10 Argoverse
    assert parse_imgsz("384x640") == (384, 640) and parse_imgsz("640") == 640


# ---------------------------------------------------------------- wide-angle lens
# A 120 deg-class lens (IMX477 + 3.2 mm at 1280x960): pinhole fx 652 px, fisheye distortion.
FISH = Camera(fx=652, fy=652, cx=640, cy=480, width=1280, height=960, height_m=0.45, pitch_rad=0.0,
              dist=(0.05, -0.02, 0.004, -0.001), dist_model="fisheye")


def fisheye_box(cam, X, Z, h=0.70, w=0.40, n=9):
    """Box around a cone's projected outline, as a detector would draw it in the distorted frame."""
    import cv2
    import numpy as np
    ys = np.linspace(cam.height_m - h, cam.height_m, n)
    xs = np.linspace(X - w / 2, X + w / 2, n)
    pts = np.array([[x, y, Z] for x in xs for y in ys], np.float64).reshape(-1, 1, 3)
    img, _ = cv2.fisheye.projectPoints(pts, np.zeros(3), np.zeros(3), cam.K, np.array(cam.dist).reshape(4, 1))
    img = img.reshape(-1, 2)
    return (img[:, 0].min(), img[:, 1].min(), img[:, 0].max(), img[:, 1].max())


@pytest.mark.parametrize("X", [0.0, 2.0, 4.0, 6.0])  # 0, 22, 39, 50 deg off-axis at Z = 5 m
def test_fisheye_undistorted_distance(X):
    Z = 5.0
    box = fisheye_box(FISH, X, Z)
    est = DistanceEstimator(FISH).estimate(CONE, box, FISH.width, FISH.height)
    assert est.depth_m == pytest.approx(Z, rel=0.04)
    assert est.lateral_m == pytest.approx(X, abs=0.1 + 0.04 * X)


def test_fisheye_ignored_is_wrong_at_the_edge():
    """Same box with the distortion dropped: the far-off-axis cone comes out much too far."""
    from dataclasses import replace
    box = fisheye_box(FISH, 6.0, 5.0)
    est = DistanceEstimator(replace(FISH, dist=())).estimate(CONE, box, FISH.width, FISH.height)
    assert est.depth_m > 5.0 * 1.15


def test_distortion_survives_resize():
    small = FISH.for_frame(640, 480)
    assert small.dist == FISH.dist and small.fx == pytest.approx(326)
    box = [v / 2 for v in fisheye_box(FISH, 4.0, 5.0)]
    est = DistanceEstimator(FISH).estimate(CONE, box, 640, 480)
    assert est.depth_m == pytest.approx(5.0, rel=0.05)

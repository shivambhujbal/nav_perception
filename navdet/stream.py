"""Frame sources: one image, a folder of images, a video file, a camera index, or a
Jetson CSI camera ("csi:0", "csi:0:1280x720@30" = sensor 0 at 1280x720, 30 fps)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator, Tuple

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_stream(source: str) -> bool:
    """True for a video file or a live camera, False for images."""
    p = Path(source)
    return source.isdigit() or (not p.is_dir() and p.suffix.lower() not in IMG_EXT)


ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
NVVIDCONV_FLIP = {0: 0, 90: 3, 180: 2, 270: 1}  # nvvidconv flip-method: 1 = 90 CCW, 2 = 180, 3 = 90 CW


def csi_pipeline(spec: str, rotate: int = 0) -> str:
    """GStreamer pipeline for a Jetson CSI camera (needs OpenCV built with GStreamer,
    e.g. JetPack's system OpenCV; the pip opencv-python wheel has no GStreamer)."""
    parts = spec.split(":")
    sid = int(parts[1]) if len(parts) > 1 and parts[1] else 0
    w, h, fps = 1280, 720, 30
    if len(parts) > 2 and parts[2]:
        size, _, f = parts[2].partition("@")
        w, h = map(int, size.lower().split("x"))
        fps = int(f) if f else fps
    return (f"nvarguscamerasrc sensor-id={sid} ! video/x-raw(memory:NVMM), width={w}, height={h}, "
            f"framerate={fps}/1 ! nvvidconv flip-method={NVVIDCONV_FLIP[rotate]} ! video/x-raw, format=BGRx ! videoconvert ! "
            f"video/x-raw, format=BGR ! appsink drop=1 max-buffers=1")


def frames(source: str, width: int = 0, height: int = 0, rotate: int = 0) -> Iterator[Tuple[str, np.ndarray]]:
    """Yield (name, BGR frame). `width`/`height` request a capture size from a live camera.
    `rotate` (0/90/180/270, clockwise) fixes a camera mounted sideways or upside down:
    done by the Jetson's video converter for a CSI camera, by cv2.rotate otherwise."""
    if rotate not in ROTATIONS:
        raise ValueError(f"rotate must be one of {sorted(ROTATIONS)}")
    turn = ROTATIONS[rotate] if not source.startswith("csi") else None
    if not is_stream(source):
        p = Path(source)
        files = sorted(f for f in (p.iterdir() if p.is_dir() else [p]) if f.suffix.lower() in IMG_EXT)
        for f in files:
            im = cv2.imread(str(f))
            yield f.name, (im if turn is None else cv2.rotate(im, turn))
        return
    if source.startswith("csi"):
        cap = cv2.VideoCapture(csi_pipeline(source, rotate), cv2.CAP_GSTREAMER)
    else:
        if source.isdigit():  # USB camera: MJPG (30 FPS at every size on our camera), default 640x480
            # V4L2 on Linux/Jetson; the default backend elsewhere (Windows has no V4L2)
            backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
            cap = cv2.VideoCapture(int(source), backend)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            width, height = width or 640, height or 480
        else:
            cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        hint = " (OpenCV needs GStreamer: use JetPack's system OpenCV)" if source.startswith("csi") else ""
        raise IOError(f"cannot open {source}{hint}")
    if source.isdigit() and width and height:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield f"frame_{i:06d}.jpg", (frame if turn is None else cv2.rotate(frame, turn))
            i += 1
    finally:
        cap.release()


def stream_fps(source: str, default: float = 30.0) -> float:
    """Nominal frame rate of a video file (for writing the annotated copy)."""
    if not is_stream(source) or source.isdigit() or source.startswith("csi"):
        return default
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if fps and fps > 1 else default

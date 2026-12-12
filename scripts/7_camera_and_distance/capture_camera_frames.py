"""Save frames from a camera: chessboard shots for calibration, or distance-test shots.

    python scripts/7_camera_and_distance/capture_camera_frames.py --camera 0 --out calib                 # SPACE = save, Q = quit
    python scripts/7_camera_and_distance/capture_camera_frames.py --camera 0 --out distance_test --name cone_3.0m
    python3 scripts/7_camera_and_distance/capture_camera_frames.py --camera csi:0:1280x720@30 --rotate 180 --out calib       # Jetson CSI
    python3 scripts/7_camera_and_distance/capture_camera_frames.py --camera csi:0:1280x720@30 --rotate 180 --out calib --auto 2 --count 30   # no display (SSH)

Frames are saved at the camera's capture size (request one with --width/--height for a
USB camera, or in the csi:<id>:<W>x<H>@<fps> source). Use the SAME source, size and
--rotate later for inference, or the calibration does not apply.
"""
import argparse
import time
from pathlib import Path

import cv2

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from navdet.stream import frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="0", help="USB index (0), csi:0[:WxH@fps], or a stream URL")
    ap.add_argument("--width", type=int, default=1280, help="USB cameras only")
    ap.add_argument("--height", type=int, default=720, help="USB cameras only")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270], help="clockwise, as in infer.py")
    ap.add_argument("--out", default="calib")
    ap.add_argument("--name", default="img", help="file prefix, e.g. cone_3.0m for the distance check")
    ap.add_argument("--auto", type=float, default=0, help="save a frame every N seconds, no window (headless)")
    ap.add_argument("--count", type=int, default=30, help="with --auto: stop after this many frames")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = len(list(out.glob(f"{a.name}_*.jpg")))
    saved, last = 0, time.time()

    def save(frame):
        nonlocal n, saved
        f = out / f"{a.name}_{n:03d}.jpg"
        cv2.imwrite(str(f), frame)
        print(f"[saved] {f}  ({frame.shape[1]}x{frame.shape[0]})", flush=True)
        n += 1
        saved += 1

    if a.auto:
        print(f"saving a frame every {a.auto:g} s, {a.count} in total: move the board between shots")
    for _, frame in frames(a.camera, a.width, a.height, rotate=a.rotate):
        if a.auto:
            if time.time() - last >= a.auto:
                save(frame)
                last = time.time()
                if saved >= a.count:
                    break
            continue
        vis = frame.copy()
        cv2.putText(vis, f"{frame.shape[1]}x{frame.shape[0]}  saved {n}  SPACE=save Q=quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("capture", vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            save(frame)
        elif k in (ord("q"), 27):
            break
    if not a.auto:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

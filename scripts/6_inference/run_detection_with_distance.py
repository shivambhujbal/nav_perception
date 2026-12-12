"""Run detection + distance on an image, a folder, a video or a webcam.

    python scripts/6_inference/run_detection_with_distance.py --weights runs/yolo26n_nav4/weights/best.pt --source path/to/video.mp4 --save
    python scripts/6_inference/run_detection_with_distance.py --weights best.onnx --source 0 --show          # webcam
    python scripts/6_inference/run_detection_with_distance.py --weights yolov8n.pt --source img.jpg --save    # COCO model: stop signs only
"""
import argparse
import time
from pathlib import Path

import cv2

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from navdet.edge import parse_imgsz
from navdet.annotate import draw_hud
from navdet.bev import BirdsEye
from navdet.camera import Camera
from navdet.config import CONFIG_DIR, REPO_ROOT, load_classes
from navdet.detector import Detector
from navdet.distance import DistanceEstimator
from navdet.pipeline import NavPerception
from navdet.stream import frames, is_stream, stream_fps

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--camera", default=CONFIG_DIR / "default_camera.yaml")
    ap.add_argument("--classes", default=CONFIG_DIR / "detection_classes.yaml")
    ap.add_argument("--imgsz", type=parse_imgsz, default=640, help="640 or HxW, e.g. 384x640 (16:9) / 480x640 (4:3)")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--device")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--track", action="store_true", help="ByteTrack IDs (costs CPU time)")
    ap.add_argument("--bev", action="store_true", help="also render a bird's-eye view")
    ap.add_argument("--verbose", action="store_true", help="show confidence, +/- and method in labels")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                    help="rotate frames clockwise before detection (camera mounted upside down: 180)")
    ap.add_argument("--out", default=REPO_ROOT / "results" / "inference")
    a = ap.parse_args()

    cam = Camera.from_yaml(a.camera)
    pipe = NavPerception(Detector(a.weights, load_classes(a.classes), a.imgsz, a.conf, device=a.device, half=a.half),
                         DistanceEstimator(cam), track=a.track)
    bev = BirdsEye(cam) if a.bev else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    streaming = is_stream(a.source)
    writer, n, t_sum = None, 0, 0.0

    warned = False
    for name, frame in frames(a.source, rotate=a.rotate):
        if not warned and cam.aspect_mismatch(frame.shape[1], frame.shape[0]):
            print(f"WARNING: frames are {frame.shape[1]}x{frame.shape[0]} but {Path(a.camera).name} is "
                  f"{cam.width}x{cam.height}: different aspect ratio -> distances are not metric. "
                  f"Calibrate this camera (scripts/7_camera_and_distance/calibrate_camera_chessboard.py) and pass --camera.")
        warned = True
        t0 = time.perf_counter()
        res = pipe(frame)
        dt = time.perf_counter() - t0
        if n >= 5:  # skip warm-up frames in the FPS figure
            t_sum += dt
        n += 1
        vis = pipe.annotate(frame, res, a.verbose)
        tm = res.timings_ms
        draw_hud(vis, [f"FPS {1 / dt:.1f}",
                       f"pre {tm.get('preprocess', 0):.1f} inf {tm.get('inference', 0):.1f} "
                       f"post {tm.get('postprocess', 0):.1f} dist {tm['distance']:.2f} ms"])
        if bev is not None:
            b = bev.render(frame, res.items)
            b = cv2.resize(b, (int(b.shape[1] * vis.shape[0] / b.shape[0]), vis.shape[0]))
            vis = cv2.hconcat([vis, b])
        for det, d in res.items:
            print(f"{name}: {det.cls.display}, " + (f"{d.distance_m:.1f}m ({d.method}, +/-{d.sigma_m:.1f})" if d else "n/a"))
        if a.save:
            if streaming:
                if writer is None:
                    # one file per run: a camera run never overwrites an earlier recording
                    tag = Path(a.source).stem if Path(a.source).is_file() else "cam" + a.source.replace(":", "")
                    vid = out / f"annotated_{tag}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
                    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), stream_fps(a.source),
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            else:
                cv2.imwrite(str(out / name), vis)
        if a.show:
            cv2.imshow("navdet", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    if writer:
        writer.release()
    if n > 5:
        print(f"[fps] mean pipeline FPS over {n - 5} frames (excl. drawing/IO): {(n - 5) / t_sum:.1f}")
    if a.save:
        print(f"[saved] {out}")


if __name__ == "__main__":
    main()

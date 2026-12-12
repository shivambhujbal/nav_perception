"""CPU edge report: every model variant before/after optimisation on THIS machine,
the full perception pipeline on a video, and a CPU-vs-GPU comparison.

    python scripts/4_export_and_benchmark/cpu_benchmark_report.py --artifacts C:/Users/me/Downloads/artifacts ^
        --data datasets/nav4/data.yaml --video C:/path/to/drive.mp4 --save-video

Input shape (--imgsz, default 384x640). Exported models have a fixed input shape,
while PyTorch letterboxes each frame to its minimal rectangle (384x640 for 16:9).
A square 640x640 export therefore processes ~1.7x more pixels than the .pt on the
same image and looks unfairly slow. Every export here uses --imgsz, which matches
the 16:9 / 16:10 test images; the --video pipeline gets its own export at the
video's aspect ratio (e.g. 480x640 for a 640x480 camera).

Steps
 1. find the trained checkpoints in the unzipped Kaggle artifacts
    (YOLO26n, YOLO26s, 30 % unstructured-pruned n, 2:4-pruned n)
 2. export YOLO26n -> ONNX, OpenVINO FP32, OpenVINO INT8 (NNCF, calibrated on val);
    YOLO26s -> OpenVINO INT8.  Existing exports are reused (--force to redo).
 3. time each variant: batch 1, --n test images preloaded in RAM, warm-up discarded
 4. score each variant on the test split: mAP50, mAP50-95, per class
 5. run decode -> detect -> distance -> draw on --video, timing every stage
 6. write results/cpu_laptop/benchmark/report.md (+ .json, benchmark_cpu.csv, demo images, annotated video)

Run it on mains power with other apps closed: laptops throttle on battery.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import shutil
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from navdet.annotate import draw_hud
from navdet.camera import Camera
from navdet.config import CONFIG_DIR, REPO_ROOT, load_classes, WEIGHTS_DIR
from navdet.detector import Detector
from navdet.distance import DistanceEstimator
from navdet.edge import (append_csv, cpu_name, eval_map, export_path, export_variant, gzip_mb, imgsz_for_aspect,
                         imgsz_tag, load_images, markdown_table, model_sparsity, parse_imgsz, size_mb, time_model)
from navdet.pipeline import NavPerception
from navdet.stream import frames, stream_fps

# label -> glob inside the artifacts folder (Ultralytics 8.4 nests runs/detect/runs/<name>)
CHECKPOINTS = {
    "y26n": "**/yolo26n_nav4/weights/best.pt",
    "y26s": "**/yolo26s_nav4/weights/best.pt",
    "y26n_prune30": "**/finetune_pruned_unstructured_*/weights/best.pt",
    "y26n_2of4": "**/finetune_pruned_2of4/weights/best.pt",
    "y26n_ft": "**/y26n_ft/weights/best.pt",      # track fine-tune (scripts/2_training/finetune_on_track_data.py)
    "y26s_ft": "**/y26s_ft/weights/best.pt",
}

# label, checkpoint, export variant (None = the .pt itself), description
PLAN = [
    ("y26n_fp32", "y26n", None, "YOLO26n PyTorch FP32 (baseline)"),
    ("y26n_onnx", "y26n", "onnx", "YOLO26n ONNX Runtime FP32"),
    ("y26n_ov_fp32", "y26n", "openvino", "YOLO26n OpenVINO FP32"),
    ("y26n_ov_int8", "y26n", "openvino-int8", "YOLO26n OpenVINO INT8 (post-training quant.)"),
    ("y26n_prune30", "y26n_prune30", None, "YOLO26n 30% unstructured pruned + fine-tuned"),
    ("y26n_2of4", "y26n_2of4", None, "YOLO26n 2:4 sparse + fine-tuned"),
    ("y26s_fp32", "y26s", None, "YOLO26s PyTorch FP32 (baseline)"),
    ("y26s_ov_int8", "y26s", "openvino-int8", "YOLO26s OpenVINO INT8 (post-training quant.)"),
    ("y26n_ft_fp32", "y26n_ft", None, "YOLO26n track fine-tune, PyTorch FP32"),
    ("y26n_ft_ov_int8", "y26n_ft", "openvino-int8", "YOLO26n track fine-tune, OpenVINO INT8"),
    ("y26s_ft_fp32", "y26s_ft", None, "YOLO26s track fine-tune, PyTorch FP32"),
    ("y26s_ft_ov_int8", "y26s_ft", "openvino-int8", "YOLO26s track fine-tune, OpenVINO INT8"),
]


def baseline_of(label: str) -> str:
    return "y26s_fp32" if label.startswith("y26s") else "y26n_fp32"


# ----------------------------------------------------------------------------- steps
def collect_checkpoints(artifacts: Path, dst: Path) -> dict:
    dst.mkdir(parents=True, exist_ok=True)
    found = {}
    for key, pattern in CHECKPOINTS.items():
        hits = sorted(glob.glob(str(artifacts / pattern), recursive=True))
        if not hits and (WEIGHTS_DIR / f"{key}.pt").exists():
            hits = [str(WEIGHTS_DIR / f"{key}.pt")]  # collected by an earlier run
        if not hits:
            print(f"  [missing] {key}: nothing matches {pattern}")
            continue
        out = dst / f"{key}.pt"
        if not out.exists() or out.stat().st_mtime < Path(hits[0]).stat().st_mtime:
            shutil.copy2(hits[0], out)
        found[key] = out
        print(f"  [found] {key}: {hits[0]}")
    return found


def ensure_export(ckpt: Path, variant: str, imgsz, data: str, force: bool) -> Path:
    path = export_path(ckpt, variant, imgsz)
    if force or not path.exists():
        print(f"\n=== export {ckpt.stem} {variant} @ {imgsz_tag(imgsz)} ===")
        t0 = time.perf_counter()
        path = export_variant(ckpt, variant, imgsz, data, device="cpu")
        print(f"  done in {time.perf_counter() - t0:.0f}s -> {path}")
    return path


def build_variants(ckpts: dict, data: str, imgsz, force: bool, only: set) -> list:
    variants = []
    for label, key, variant, desc in PLAN:
        if only and label not in only:
            continue
        if key not in ckpts:
            continue
        path = ensure_export(ckpts[key], variant, imgsz, data, force) if variant else ckpts[key]
        variants.append((label, path, desc))
    return variants


def video_imgsz(source: str, long_side: int):
    """Network input shape with the video's aspect ratio (read from its first frame)."""
    _, frame = next(frames(source))
    return imgsz_for_aspect(frame.shape[1], frame.shape[0], long_side)


def run_pipeline(weights: Path, source: str, cam: Camera, classes, imgsz, conf: float,
                 max_frames: int, warmup: int, save: Path | None, device: str = "cpu") -> dict:
    """Whole perception loop on a stream, every stage timed separately."""
    pipe = NavPerception(Detector(str(weights), classes, imgsz, conf, device=device), DistanceEstimator(cam))
    st = defaultdict(list)
    counts, dists = Counter(), defaultdict(list)
    writer, size, n = None, None, 0
    it = frames(source)
    while n < max_frames:
        t0 = time.perf_counter()
        try:
            _, frame = next(it)
        except StopIteration:
            break
        t1 = time.perf_counter()
        res = pipe(frame)
        t2 = time.perf_counter()
        vis = pipe.annotate(frame, res)
        t3 = time.perf_counter()
        size = frame.shape[1], frame.shape[0]
        if n >= warmup:
            st["decode"].append((t1 - t0) * 1e3)
            st["detect"].append(res.timings_ms["detector_total"])
            st["distance"].append(res.timings_ms["distance"])
            st["draw"].append((t3 - t2) * 1e3)
            st["total"].append((t3 - t0) * 1e3)
        for det, d in res.items:
            counts[det.cls.display] += 1
            if d:
                dists[det.cls.display].append(d.distance_m)
        if save is not None:
            fps_now = 1000 / max((t3 - t0) * 1e3, 1e-6)
            draw_hud(vis, [f"{weights.name}  {'CPU' if device == 'cpu' else 'GPU'}", f"FPS {fps_now:.1f}  detect {res.timings_ms['detector_total']:.0f} ms"])
            if writer is None:
                save.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(save), cv2.VideoWriter_fourcc(*"mp4v"), stream_fps(source), size)
            writer.write(vis)
        n += 1
    if writer:
        writer.release()
    if not st["total"]:
        raise RuntimeError(f"{source}: fewer than {warmup + 1} frames")
    m = {k: round(statistics.mean(v), 2) for k, v in st.items()}
    return {
        "frames": len(st["total"]), "resolution": f"{size[0]}x{size[1]}", "input": imgsz_tag(imgsz),
        "decode_ms": m["decode"], "detect_ms": m["detect"], "distance_ms": m["distance"], "draw_ms": m["draw"],
        "total_ms": m["total"], "pipeline_FPS": round(1000 / m["total"], 1),
        "detector_only_FPS": round(1000 / m["detect"], 1),
        "detections": dict(counts),
        "median_distance_m": {k: round(statistics.median(v), 1) for k, v in dists.items()},
    }


def save_demo(weights: Path, img_dir: Path, cam: Camera, classes, imgsz, conf: float, n: int, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    pipe = NavPerception(Detector(str(weights), classes, imgsz, conf, device="cpu"), DistanceEstimator(cam))
    files = sorted(f for f in img_dir.iterdir() if f.suffix.lower() in {".jpg", ".png", ".jpeg"})
    step = max(1, len(files) // n)
    for f in files[::step][:n]:
        img = cv2.imread(str(f))
        res = pipe(img)
        cv2.imwrite(str(out / f.name), pipe.annotate(img, res, verbose=True))


def gpu_comparison(gpu_csv: Path, cpu_rows: list) -> list:
    import csv
    gpu = list(csv.DictReader(open(gpu_csv, encoding="utf-8")))
    cpu = {r["model"]: r for r in cpu_rows}
    rows = []
    for g in gpu:
        base = g["model"].replace("_fp16", "_fp32")
        c = cpu.get(base)
        if not c:
            continue
        rows.append({
            "model": g["model"], "GPU": g["device"], "GPU_latency_ms": g["latency_ms_p50"], "GPU_FPS": g["FPS"],
            "CPU_variant": base, "CPU_latency_ms": c["latency_ms_p50"], "CPU_FPS": c["FPS"],
            "GPU_speedup": round(float(c["latency_ms_p50"]) / float(g["latency_ms_p50"]), 1),
        })
        best = min((r for r in cpu_rows if baseline_of(r["model"]) == base), key=lambda r: r["latency_ms_p50"])
        if best["model"] != base and g["model"] == base:
            rows.append({"model": "", "GPU": "", "GPU_latency_ms": "", "GPU_FPS": "",
                         "CPU_variant": best["model"], "CPU_latency_ms": best["latency_ms_p50"],
                         "CPU_FPS": best["FPS"],
                         "GPU_speedup": round(best["latency_ms_p50"] / float(g["latency_ms_p50"]), 1)})
    return rows


def pruning_table(artifacts: Path) -> list:
    rows = []
    for f in sorted(glob.glob(str(artifacts / "**/prune_*.json"), recursive=True)):
        d = json.load(open(f))
        rows.append({"run": Path(f).stem.replace("prune_", ""), "sparsity": f"{d['sparsity']:.1%}",
                     "val_mAP50_95_baseline": round(d["baseline"], 4),
                     "after_pruning": round(d["pruned_no_finetune"], 4),
                     "after_fine_tune": round(d["pruned_finetuned"], 4),
                     "delta": round(d["pruned_finetuned"] - d["baseline"], 4)})
    return rows


def system_info() -> dict:
    import torch
    info = {"cpu": cpu_name(), "logical_cores": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "os": f"{platform.system()} {platform.release()}", "python": platform.python_version(),
            "torch": torch.__version__}
    for mod in ("ultralytics", "onnxruntime", "openvino"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = "n/a"
    return info


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifacts", required=True, help="unzipped Kaggle artifacts folder (contains runs/ and results/)")
    ap.add_argument("--data", default=REPO_ROOT / "datasets" / "nav4" / "data.yaml")
    ap.add_argument("--video", help="video file (or camera index) for the end-to-end pipeline test")
    ap.add_argument("--camera", default=CONFIG_DIR / "default_camera.yaml")
    ap.add_argument("--classes", default=CONFIG_DIR / "detection_classes.yaml")
    ap.add_argument("--imgsz", type=parse_imgsz, default=(384, 640),
                    help="network input: 640 (square) or HxW; default 384x640 matches the 16:9 test images")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--n", type=int, default=200, help="images for latency timing")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--map-every", type=int, default=1, help="score every k-th test image (3 = ~3x quicker)")
    ap.add_argument("--no-map", action="store_true", help="speed only")
    ap.add_argument("--video-frames", type=int, default=600)
    ap.add_argument("--pipeline-models", nargs="+", default=["y26n_fp32", "y26n_ov_int8"])
    ap.add_argument("--save-video", action="store_true", help="write the annotated video per pipeline model")
    ap.add_argument("--demo", type=int, default=20, help="annotated test images to save (0 = none)")
    ap.add_argument("--only", nargs="+", default=[], help="restrict to these variant labels")
    ap.add_argument("--force", action="store_true", help="redo exports")
    ap.add_argument("--out", default=REPO_ROOT / "results" / "cpu_laptop" / "benchmark")
    a = ap.parse_args()

    out, artifacts = Path(a.out), Path(a.artifacts)
    data = str(a.data)
    test_dir = Path(data).parent / "images" / "test"
    classes = load_classes(a.classes)
    cam = Camera.from_yaml(a.camera)
    info = system_info()
    print("system:", info)

    print("\n[1] checkpoints")
    ckpts = collect_checkpoints(artifacts, WEIGHTS_DIR)
    if "y26n" not in ckpts:
        raise SystemExit("YOLO26n best.pt not found - point --artifacts at the unzipped artifacts folder")

    print("\n[2] exports")
    variants = build_variants(ckpts, data, a.imgsz, a.force, set(a.only))

    print(f"\n[3+4] timing on {a.n} test images" + ("" if a.no_map else " + test-split mAP"))
    imgs = load_images(test_dir, a.n)
    rows, per_class = [], {}
    for label, path, desc in variants:
        print(f"\n--- {label}: {path.name}")
        row = {"model": label, "description": desc, "format": path.suffix or "openvino",
               "size_MB": round(size_mb(path), 2), "gzip_MB": round(gzip_mb(path), 2)}
        sp = model_sparsity(path)
        row["sparsity"] = f"{sp:.0%}" if sp is not None and sp > 0.01 else ""
        row.update(time_model(path, imgs, "cpu", a.imgsz, a.warmup))
        if not a.no_map:
            met = eval_map(path, data, "test", a.imgsz, "cpu", a.map_every)
            per_class[label] = met.pop("per_class_mAP50_95")
            row.update(met)
        print("   ", {k: v for k, v in row.items() if k != "description"})
        rows.append(row)

    by = {r["model"]: r for r in rows}
    for r in rows:  # before/after relative to the matching FP32 baseline
        b = by.get(baseline_of(r["model"]))
        if b:
            r["speedup"] = f"{b['latency_ms_p50'] / r['latency_ms_p50']:.2f}x"
            if "mAP50_95" in r:
                r["dmAP50_95"] = f"{r['mAP50_95'] - b['mAP50_95']:+.4f}"

    pipeline = {}
    if a.video:
        print(f"\n[5] pipeline on {a.video}")
        long_side = max(a.imgsz) if isinstance(a.imgsz, tuple) else a.imgsz
        vsz = video_imgsz(a.video, long_side)
        print(f"    video input shape {imgsz_tag(vsz)} (matches its aspect ratio)")
        plan = {lbl: (key, variant) for lbl, key, variant, _ in PLAN}
        for label in a.pipeline_models:
            if label not in plan or plan[label][0] not in ckpts:
                continue
            key, variant = plan[label]
            path = ensure_export(ckpts[key], variant, vsz, data, a.force) if variant else ckpts[key]
            save = out / f"pipeline_{label}.mp4" if a.save_video else None
            pipeline[label] = run_pipeline(path, a.video, cam, classes, vsz, a.conf,
                                           a.video_frames, 10, save)
            print("   ", label, pipeline[label])

    if a.demo:
        best = by.get("y26n_ft_ov_int8") or by.get("y26n_ov_int8") or by["y26n_fp32"]
        path = next(p for lbl, p, _ in variants if lbl == best["model"])
        save_demo(path, test_dir, cam, classes, a.imgsz, a.conf, a.demo, out / "demo")

    # ------------------------------------------------------------------ report
    gpu_csv = next(iter(glob.glob(str(artifacts / "**/benchmark.csv"), recursive=True)), None)
    gpu_rows = gpu_comparison(Path(gpu_csv), rows) if gpu_csv else []
    prune_rows = pruning_table(artifacts)

    md = [f"# CPU edge report\n",
          f"- **CPU:** {info['cpu']} ({info['logical_cores']} logical cores, torch threads {info['torch_threads']})",
          f"- **OS:** {info['os']}, Python {info['python']}",
          f"- **Libraries:** torch {info['torch']}, ultralytics {info['ultralytics']}, "
          f"onnxruntime {info['onnxruntime']}, openvino {info['openvino']}",
          f"- **Protocol:** batch 1, network input {imgsz_tag(a.imgsz)} (exports are fixed at this shape; "
          f"PyTorch letterboxes each image to its minimal rectangle with the same long side), "
          f"{len(imgs)} test images preloaded in RAM, "
          f"{a.warmup} warm-up runs discarded; latency = wall clock around predict() "
          f"(pre + inference + post). mAP on the test split"
          + (f" (every {a.map_every}th image)" if a.map_every > 1 else "") + ".\n",
          "## Model variants on CPU (before / after optimisation)\n",
          markdown_table(rows, ["model", "description", "input", "size_MB", "gzip_MB", "sparsity", "latency_ms_p50",
                                "latency_ms_p90", "pre_ms", "infer_ms", "post_ms", "FPS", "speedup",
                                "mAP50", "mAP50_95", "dmAP50_95"])]
    if per_class:
        names = list(dict.fromkeys(c for v in per_class.values() for c in v))
        md += ["\n## Per-class mAP50-95 (test)\n",
               markdown_table([{"model": k, **v} for k, v in per_class.items()], ["model"] + names)]
    if gpu_rows:
        md += ["\n## CPU vs GPU (batch 1, same test images protocol)\n", markdown_table(gpu_rows)]
    if prune_rows:
        md += ["\n## Pruning (val split, measured on Kaggle)\n", markdown_table(prune_rows),
               "\nUnstructured sparsity does not speed up dense CPU/GPU kernels; its gain is the "
               "compressed size (gzip_MB). 2:4 sparsity is accelerated only by sparse tensor cores "
               "(Ampere+, e.g. Jetson Orin via `trtexec --sparsity=enable`)."]
    if pipeline:
        prow = [{"model": k, **{kk: vv for kk, vv in v.items() if kk not in ("detections", "median_distance_m")}}
                for k, v in pipeline.items()]
        md += [f"\n## End-to-end pipeline on `{Path(str(a.video)).name}` (decode -> detect -> distance -> draw)\n",
               markdown_table(prow)]
        for k, v in pipeline.items():
            md.append(f"\n- `{k}` detections: {v['detections']}; median distance per class (m): "
                      f"{v['median_distance_m']}")
        md.append(f"\nDistances use `{Path(str(a.camera)).name}` (reference {cam.width}x{cam.height}, "
                  f"fx {cam.fx:.0f} px). They are only metric if that file describes the camera that "
                  f"recorded the video.")
        vw, vh = map(int, next(iter(pipeline.values()))["resolution"].split("x"))
        if cam.aspect_mismatch(vw, vh):
            md.append(f"\n**Warning:** the video is {vw}x{vh} but the camera file is {cam.width}x{cam.height} "
                      f"(different aspect ratio), so it cannot be the same sensor mode. Calibrate this "
                      f"camera and pass `--camera` for metric distances.")
            print("WARNING: video aspect ratio differs from the camera file - distances are not metric")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    json.dump({"system": info, "variants": rows, "per_class": per_class, "gpu_vs_cpu": gpu_rows,
               "pruning": prune_rows, "pipeline": pipeline}, open(out / "report.json", "w"), indent=2, default=str)
    append_csv([{**{k: v for k, v in r.items() if k != "description"}, "device": info["cpu"]} for r in rows],
               out / "benchmark_cpu.csv")
    print("\n" + "\n".join(md))
    print(f"\n[saved] {out / 'report.md'}")


if __name__ == "__main__":
    main()

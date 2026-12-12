"""Edge report on an NVIDIA Jetson: TensorRT FP16 / INT8 engines vs PyTorch on the GPU,
on the same test images and protocol as the CPU report, plus power (tegrastats),
the 2:4 sparse-tensor-core test (trtexec) and the full pipeline on a video or camera.

Run from the unpacked Jetson bundle (scripts/5_jetson_deployment/package_bundle_for_jetson.py), in max-performance mode:

    sudo nvpmodel -m 0 && sudo jetson_clocks
    python3 scripts/4_export_and_benchmark/jetson_benchmark_report.py                       # everything, ~30-60 min (engine builds)
    python3 scripts/4_export_and_benchmark/jetson_benchmark_report.py --models y26n_ft --variants trt_fp16 trt_int8   # quicker
    python3 scripts/4_export_and_benchmark/jetson_benchmark_report.py --pipeline-source csi:0 --pipeline-frames 600   # live CSI camera

Engines are built once at --imgsz and reused (TensorRT engines only run on the GPU /
TensorRT version they were built on, so they cannot be built on the laptop).
Writes results/jetson_orin_nx/tensorrt_benchmark/report.md, report.json and benchmark_jetson.csv.
"""
import argparse
import json
import platform
import re
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from cpu_benchmark_report import run_pipeline, video_imgsz
from navdet.camera import Camera
from navdet.config import CONFIG_DIR, REPO_ROOT, load_classes, WEIGHTS_DIR
from navdet.utils import portable_data_yaml
from navdet.edge import (append_csv, eval_map, export_path, export_variant, imgsz_tag, load_images,
                         markdown_table, parse_imgsz, size_mb)

# label suffix -> (export variant or None for the .pt, FP16 flag for the .pt)
VARIANTS = {
    "pt_fp32": (None, False),
    "pt_fp16": (None, True),
    "trt_fp16": ("engine-fp16", False),
    "trt_int8": ("engine-int8", False),
}
TRTEXEC = ["/usr/src/tensorrt/bin/trtexec", "trtexec"]


# ----------------------------------------------------------------------------- device info
def _read(path: str) -> str:
    try:
        return Path(path).read_text(errors="ignore").strip("\x00\n ")
    except OSError:
        return ""


def _run(cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def system_info() -> dict:
    import torch
    import ultralytics
    try:
        import tensorrt
        trt = tensorrt.__version__
    except ImportError:
        trt = "not importable"
    mode = _run(["nvpmodel", "-q"]).splitlines()
    return {
        "device": _read("/proc/device-tree/model") or platform.node(),
        "l4t": _read("/etc/nv_tegra_release").split(",")[0].replace("# ", ""),
        "power_mode": next((l.split(":", 1)[1].strip() for l in mode if "Power Mode" in l), "unknown (run nvpmodel -q)"),
        "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(), "tensorrt": trt, "ultralytics": ultralytics.__version__,
    }


class Power:
    """Average board input power from tegrastats while the block runs (None if unavailable)."""
    PAT = re.compile(r"(?:VDD_IN|POM_5V_IN)\s+(\d+)mW")

    def __enter__(self):
        self.samples, self.proc = [], None
        if shutil.which("tegrastats"):
            self.proc = subprocess.Popen(["tegrastats", "--interval", "200"], stdout=subprocess.PIPE, text=True)
            self.t = threading.Thread(target=self._read, daemon=True)
            self.t.start()
        return self

    def _read(self):
        for line in self.proc.stdout:
            m = self.PAT.search(line)
            if m:
                self.samples.append(int(m.group(1)))

    def __exit__(self, *exc):
        if self.proc:
            self.proc.terminate()
            self.proc.wait(timeout=5)

    @property
    def watts(self):
        return round(statistics.mean(self.samples) / 1000, 2) if self.samples else None


# ----------------------------------------------------------------------------- timing
def time_gpu(path: Path, imgs, imgsz, warmup: int, half: bool, device: str) -> dict:
    """Batch-1 latency with images in RAM (same as the CPU report), plus board power."""
    from navdet.edge import time_model
    time_model(path, imgs[:warmup], device, imgsz, warmup=0, half=half)  # engine load / CUDA init outside power window
    with Power() as pw:
        row = time_model(path, imgs, device, imgsz, warmup, half=half)
    row["power_W"] = pw.watts
    if pw.watts:
        row["FPS_per_W"] = round(row["FPS"] / pw.watts, 2)
    return row


def trtexec_sparsity(onnx: Path) -> list:
    """Same 2:4-pruned network, FP16, dense kernels vs sparse tensor cores (trtexec's GPU time)."""
    exe = next((e for e in TRTEXEC if shutil.which(e) or Path(e).exists()), None)
    if not exe:
        print("  [skip] trtexec not found")
        return []
    rows = []
    for label, extra in (("2:4 model, dense FP16", []), ("2:4 model, sparse FP16", ["--sparsity=enable"])):
        out = _run([exe, f"--onnx={onnx}", "--fp16", *extra, "--warmUp=500", "--iterations=500", "--avgRuns=100"])
        m = re.search(r"GPU Compute Time: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, median = ([\d.]+) ms", out)
        if not m:
            print(f"  [warn] could not parse trtexec output for {label}")
            continue
        rows.append({"engine": label, "gpu_ms_median": float(m.group(4)), "gpu_ms_mean": float(m.group(3)),
                     "FPS_gpu_only": round(1000 / float(m.group(4)), 1)})
        print("   ", rows[-1])
    return rows


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", default=None, help="default: model_weights/")
    ap.add_argument("--models", nargs="+", default=["y26n", "y26n_ft", "y26s", "y26s_ft"],
                    help="names of .pt files in --weights-dir")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--data", default=None, help="default: bundle data/data.yaml, else datasets/nav4/data.yaml")
    ap.add_argument("--imgsz", type=parse_imgsz, default=(384, 640), help="engine input for the test images (16:9)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--calib-fraction", type=float, default=None,
                    help="share of val images for INT8 calibration (default: ~500 images)")
    ap.add_argument("--n", type=int, default=300, help="images for latency timing")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--no-map", action="store_true")
    ap.add_argument("--sparse-model", default="y26n_2of4", help="2:4-pruned .pt for the trtexec test ('' = skip)")
    ap.add_argument("--pipeline-source", default=None,
                    help="video file, camera index or csi:0 ('' = skip)")
    ap.add_argument("--pipeline-models", nargs="+", default=["y26n_ft_trt_fp16", "y26n_ft_trt_int8", "y26s_ft_trt_int8"])
    ap.add_argument("--pipeline-frames", type=int, default=1000)
    ap.add_argument("--camera", default=CONFIG_DIR / "default_camera.yaml")
    ap.add_argument("--classes", default=CONFIG_DIR / "detection_classes.yaml")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--out", default=REPO_ROOT / "results" / "jetson_orin_nx" / "tensorrt_benchmark")
    a = ap.parse_args()

    # Works from the packed bundle (model_weights/, data/, videos/) or straight from the repo
    # on the drive (model_weights, datasets/nav4, ../OD videos).
    bundle = (REPO_ROOT / "data" / "data.yaml").exists()
    a.weights_dir = a.weights_dir or WEIGHTS_DIR
    a.data = a.data or (REPO_ROOT / "data/data.yaml" if bundle else REPO_ROOT / "datasets/nav4/data.yaml")
    if a.pipeline_source is None:
        a.pipeline_source = str(REPO_ROOT / "videos/actual_track.mp4" if bundle
                                else REPO_ROOT.parent / "OD videos/actual_track.mp4")
    out, wdir = Path(a.out), Path(a.weights_dir)
    out.mkdir(parents=True, exist_ok=True)
    info = system_info()
    print("[device]", json.dumps(info, indent=1))
    if not info["cuda_available"] and a.device != "cpu":
        raise SystemExit("torch cannot see the GPU: install NVIDIA's Jetson PyTorch wheel (see README, Jetson section)")

    data = portable_data_yaml(a.data)  # bundle's data.yaml -> its own folder
    import yaml
    cfg = yaml.safe_load(open(data))
    test_dir = Path(cfg["path"]) / cfg["test"]
    imgs = load_images(test_dir, a.n)
    print(f"[images] {len(imgs)} from {test_dir}")
    if a.calib_fraction is None:
        n_val = sum(1 for _ in (Path(cfg["path"]) / cfg["val"]).iterdir())
        a.calib_fraction = min(1.0, round(500 / max(n_val, 1), 3))
    print(f"[int8] calibration on {a.calib_fraction:.0%} of the val images")

    def built(model: str, variant: str, imgsz) -> Path:
        pt = wdir / f"{model}.pt"
        exp, _ = VARIANTS[variant]
        if exp is None:
            return pt
        path = export_path(pt, exp, imgsz)
        if not path.exists():
            print(f"\n=== build {model} {exp} @ {imgsz_tag(imgsz)} (minutes for INT8: calibration) ===")
            t0 = time.perf_counter()
            path = export_variant(pt, exp, imgsz, data, fraction=a.calib_fraction, device=a.device)
            print(f"  built in {time.perf_counter() - t0:.0f}s -> {path}")
        return path

    rows = []
    for model in a.models:
        if not (wdir / f"{model}.pt").exists():
            print(f"  [missing] {wdir / f'{model}.pt'}")
            continue
        for v in a.variants:
            label = f"{model}_{v}"
            print(f"\n=== {label} ===")
            try:
                path = built(model, v, a.imgsz)
                half = VARIANTS[v][1]
                row = {"model": label, "size_MB": round(size_mb(path), 2), **time_gpu(path, imgs, a.imgsz, a.warmup, half, a.device)}
                if not a.no_map:
                    met = eval_map(path, data, "test", a.imgsz, a.device, 1, half=half)
                    row.update({k: met[k] for k in ("mAP50", "mAP50_95")})
                    row["per_class"] = met.get("per_class_mAP50_95", {})
            except Exception as e:  # one failing variant must not lose the others
                print(f"  [error] {label}: {e}")
                continue
            rows.append(row)
            print("   ", {k: v for k, v in row.items() if k != "per_class"})
            (out / "report.json").write_text(json.dumps({"device": info, "rows": rows}, indent=2))

    by = {r["model"]: r for r in rows}
    for r in rows:  # speed-up vs the same model's PyTorch FP32 on this GPU
        base = by.get(re.sub(r"_(pt|trt)_(fp32|fp16|int8)$", "_pt_fp32", r["model"]))
        if base:
            r["speedup"] = f"{base['latency_ms_p50'] / r['latency_ms_p50']:.2f}x"
            if "mAP50_95" in r and "mAP50_95" in base:
                r["dmAP50_95"] = f"{r['mAP50_95'] - base['mAP50_95']:+.4f}"

    sparse = []
    if a.sparse_model and (wdir / f"{a.sparse_model}.pt").exists():
        print("\n[sparsity] 2:4 model through trtexec, dense vs sparse kernels")
        onnx = export_path(wdir / f"{a.sparse_model}.pt", "onnx", a.imgsz)
        if not onnx.exists():
            onnx = export_variant(wdir / f"{a.sparse_model}.pt", "onnx", a.imgsz, device=a.device)
        sparse = trtexec_sparsity(onnx)

    pipeline = {}
    if a.pipeline_source:
        src = a.pipeline_source
        print(f"\n[pipeline] {src}")
        vsz = video_imgsz(src, max(a.imgsz) if isinstance(a.imgsz, tuple) else a.imgsz)
        cam, classes = Camera.from_yaml(a.camera), load_classes(a.classes)
        for label in a.pipeline_models:
            model, v = re.match(r"(.+)_((?:pt|trt)_(?:fp32|fp16|int8))$", label).groups()
            if not (wdir / f"{model}.pt").exists():
                continue
            try:
                path = built(model, v, vsz)
                save = out / f"pipeline_{label}.mp4" if a.save_video else None
                with Power() as pw:
                    res = run_pipeline(path, src, cam, classes, vsz, a.conf, a.pipeline_frames, 20, save, device=a.device)
                res["power_W"] = pw.watts
                pipeline[label] = res
                print("   ", label, res)
            except Exception as e:
                print(f"  [error] pipeline {label}: {e}")

    # ------------------------------------------------------------------ report
    keys = ["model", "size_MB", "input", "latency_ms_p50", "latency_ms_p90", "pre_ms", "infer_ms", "post_ms",
            "FPS", "speedup", "power_W", "FPS_per_W", "mAP50", "mAP50_95", "dmAP50_95"]
    md = ["# Jetson edge report\n",
          f"- **Device:** {info['device']} ({info['l4t']}), power mode: {info['power_mode']}",
          f"- **Software:** Python {info['python']}, torch {info['torch']} (CUDA {info['cuda']}), "
          f"TensorRT {info['tensorrt']}, ultralytics {info['ultralytics']}",
          f"- **Protocol:** batch 1, input {imgsz_tag(a.imgsz)}, {len(imgs)} test images in RAM, {a.warmup} warm-up runs; "
          "latency = wall clock around predict() (pre + inference + post); power = mean board input (tegrastats VDD_IN) "
          "during the timed loop; mAP on the full test split.\n",
          "## Model variants\n", markdown_table(rows, keys)]
    pc = [{"model": r["model"], **r["per_class"]} for r in rows if r.get("per_class")]
    if pc:
        md += ["\n## Per-class mAP50-95\n", markdown_table(pc)]
    if sparse:
        md += ["\n## 2:4 sparsity on the tensor cores (trtexec, GPU compute time only)\n", markdown_table(sparse)]
    if pipeline:
        md += [f"\n## End-to-end pipeline on `{Path(a.pipeline_source).name}` (decode -> detect -> distance -> draw)\n",
               markdown_table([{"model": k, **{x: y for x, y in v.items() if x not in ('detections', 'median_distance_m')}}
                               for k, v in pipeline.items()])]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps({"device": info, "rows": rows, "sparsity": sparse,
                                                 "pipeline": pipeline}, indent=2))
    append_csv([{**{k: v for k, v in r.items() if k != "per_class"}, "device": info["device"]} for r in rows],
               out / "benchmark_jetson.csv")
    print("\n" + "\n".join(md))
    print(f"\n[saved] {out / 'report.md'}")


if __name__ == "__main__":
    main()

"""Speed (and optionally accuracy) of several model variants on one device.

    python scripts/4_export_and_benchmark/benchmark_models.py --device cpu --images datasets/nav4/images/test \
        --models pt=best.pt onnx=best_onnx.onnx ov_int8=best_openvino_int8_openvino_model
    python scripts/4_export_and_benchmark/benchmark_models.py --device 0 --data datasets/nav4/data.yaml --models pt=best.pt trt_fp16=best_engine_fp16.engine

Methodology: images pre-loaded into RAM, warm-up runs discarded, batch size 1
(what a robot sees), latency measured end-to-end around predict() and split
into pre/inference/post from Ultralytics' own timers. Results are appended to
results/benchmark.csv and printed as a Markdown table.
For the full CPU before/after report use scripts/4_export_and_benchmark/cpu_benchmark_report.py.
"""
import argparse
from pathlib import Path

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from navdet.edge import parse_imgsz
from navdet.config import REPO_ROOT
from navdet.edge import append_csv, device_name, eval_map, load_images, markdown_table, size_mb, time_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="label=path pairs")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--images", help="folder of images for timing (default: test split of --data)")
    ap.add_argument("--data", help="data.yaml -> also report mAP on the test split")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--imgsz", type=parse_imgsz, default=640, help="640 or HxW, e.g. 384x640 (16:9) / 480x640 (4:3)")
    ap.add_argument("--half", action="store_true", help="FP16 for .pt on GPU")
    ap.add_argument("--out", default=REPO_ROOT / "results" / "benchmark.csv")
    a = ap.parse_args()

    img_dir = Path(a.images) if a.images else Path(a.data).parent / "images" / "test"
    imgs = load_images(img_dir, a.n)
    dev = device_name(a.device)
    rows = []
    for pair in a.models:
        label, path = pair.split("=", 1)
        row = {"model": label, "file": Path(path).name, "device": dev, "imgsz": a.imgsz,
               "size_MB": round(size_mb(path), 2)}
        row.update(time_model(path, imgs, a.device, a.imgsz, a.warmup, a.half))
        if a.data:
            met = eval_map(path, a.data, "test", a.imgsz, a.device, half=a.half)
            row.update(mAP50=met["mAP50"], mAP50_95=met["mAP50_95"])
        print(row)
        rows.append(row)

    append_csv(rows, a.out)
    print("\n" + markdown_table(rows))
    print(f"\n[saved] {a.out}")


if __name__ == "__main__":
    main()

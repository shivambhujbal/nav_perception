"""Export a trained model to edge formats. Each variant gets its own file name.

    python scripts/4_export_and_benchmark/export_models.py --weights best.pt --variants onnx openvino openvino-int8 --data datasets/nav4/data.yaml
    # on the GPU machine that will run it (TensorRT engines are device-specific!):
    python scripts/4_export_and_benchmark/export_models.py --weights best.pt --variants engine-fp16 engine-int8 --data ...

Variants
  onnx            FP32 ONNX (portable; feed to trtexec on the Jetson)
  openvino        FP32 OpenVINO IR (x86 CPU)
  openvino-int8   INT8 post-training quantisation with NNCF (x86 CPU)
  engine-fp16     TensorRT FP16 (NVIDIA GPU / Jetson)
  engine-int8     TensorRT INT8 with calibration on `--data` images
"""
import argparse

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from navdet.edge import parse_imgsz
from navdet.edge import VARIANTS, export_variant


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--variants", nargs="+", default=["onnx", "openvino", "openvino-int8"], choices=VARIANTS)
    ap.add_argument("--data", help="data.yaml, needed for INT8 calibration")
    ap.add_argument("--imgsz", type=parse_imgsz, default=640, help="640 or HxW, e.g. 384x640 (16:9) / 480x640 (4:3)")
    ap.add_argument("--fraction", type=float, default=0.25, help="share of val images used for INT8 calibration")
    ap.add_argument("--device")
    a = ap.parse_args()

    for v in a.variants:
        if VARIANTS[v].get("quantize") == 8 and not a.data:
            raise SystemExit(f"{v} needs --data for calibration")
        print(f"\n=== exporting {v} ===")
        dst = export_variant(a.weights, v, a.imgsz, a.data, a.fraction, a.device)
        print(f"[ok] {v}: {dst}")


if __name__ == "__main__":
    main()

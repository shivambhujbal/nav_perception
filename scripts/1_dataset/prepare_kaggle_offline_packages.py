"""Bundle everything an internet-OFF Kaggle notebook needs into one folder to upload as a dataset.

    python scripts/1_dataset/prepare_kaggle_offline_packages.py --out D:/Object_detection/kaggle_upload

Produces
    <out>/wheels/   ultralytics (YOLO26) + the deps Kaggle's image usually lacks (Linux wheels)
    <out>/weights/  yolo26n.pt, yolo26s.pt (COCO-pretrained, for transfer learning), Arial.ttf (plot font)
    <out>/code/     this repo without venv / datasets / results / runs

On Kaggle:  pip install --no-index --find-links /kaggle/input/<slug>/wheels ultralytics
pip takes packages Kaggle already has (torch, numpy, opencv...) from the image and the rest from wheels/.
"""
import argparse
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ULTRALYTICS = "ultralytics==8.4.233"
# Dependency closure of ultralytics 8.4.x minus what the Kaggle image already ships.
EXTRA = [
    "ultralytics-thop", "ultralytics-platform", "httpx2", "httpcore2", "h11", "anyio", "idna",
    "truststore", "typing-extensions", "nvidia-ml-py", "polars", "polars-runtime-32",
]
ASSETS = {
    "yolo26n.pt": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt",
    "yolo26s.pt": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt",
    "Arial.ttf": "https://github.com/ultralytics/assets/releases/download/v0.0.0/Arial.ttf",
}
REPO = Path(__file__).resolve().parents[1]
CODE_EXCLUDE = {".venv", "datasets", "results", "runs", "__pycache__", ".pytest_cache", ".git"}


def wheels(dst: Path, pyver: str) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:",
           "--platform", "manylinux2014_x86_64", "--platform", "manylinux_2_17_x86_64",
           "--python-version", pyver, "-d", str(dst), ULTRALYTICS, *EXTRA]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def assets(dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name, url in ASSETS.items():
        f = dst / name
        if f.exists() and f.stat().st_size > 0:
            continue
        print(f"downloading {name}")
        urllib.request.urlretrieve(url, f)


def code(dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(REPO, dst, ignore=lambda d, names: [n for n in names if n in CODE_EXCLUDE])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--python-version", default="3.11", help="Kaggle's Python (check with !python -V)")
    ap.add_argument("--code-only", action="store_true", help="refresh only the code folder")
    a = ap.parse_args()
    out = Path(a.out)
    if not a.code_only:
        wheels(out / "wheels", a.python_version)
        assets(out / "weights")
    code(out / "code")
    for p in sorted(out.rglob("*")):
        if p.is_file() and "code" not in p.relative_to(out).parts[:1]:
            print(f"  {p.relative_to(out)}  {p.stat().st_size / 1e6:.1f} MB")
    print(f"[done] upload {out} as ONE Kaggle dataset (e.g. slug 'nav-offline')")


if __name__ == "__main__":
    main()

"""Pack everything the Kaggle fine-tune needs into ONE zip (upload it as a new Kaggle dataset):

    nav4ft/          the add-on set from build_finetune.py (images, labels, replaces.txt)
    start_weights/   the trained nav4 models to start from
    code/            current repo code (scripts/2_training/finetune_on_track_data.py etc.)

    python scripts/1_dataset/package_finetune_data_for_kaggle.py            -> kaggle_upload_ft/nav4ft-addon.zip
"""
import argparse
import zipfile
from pathlib import Path

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import navdet` works
from navdet.config import REPO_ROOT

CODE_DIRS = ["navdet", "scripts", "configs", "tests"]
CODE_FILES = ["requirements.txt", "README.md"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=REPO_ROOT / "datasets" / "nav4ft")
    ap.add_argument("--weights", nargs="+", default=[REPO_ROOT / "model_weights/y26n.pt",
                                                     REPO_ROOT / "model_weights/y26s.pt"])
    ap.add_argument("--out", default=REPO_ROOT / "kaggle_upload_ft" / "nav4ft-addon.zip")
    a = ap.parse_args()

    data, out = Path(a.data), Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    # JPEGs do not compress further: store them, deflate only the text files.
    with zipfile.ZipFile(out, "w") as z:
        for f in sorted(data.rglob("*")):
            if f.is_file() and f.suffix != ".cache" and f.name != "data.yaml" and "review" not in f.relative_to(data).parts:
                comp = zipfile.ZIP_STORED if f.suffix.lower() in {".jpg", ".png"} else zipfile.ZIP_DEFLATED
                z.write(f, f"nav4ft/{f.relative_to(data).as_posix()}", compress_type=comp)
                n += 1
        for w in map(Path, a.weights):
            z.write(w, f"start_weights/{w.name}")
        for d in CODE_DIRS:
            for f in sorted((REPO_ROOT / d).rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts:
                    z.write(f, f"code/{f.relative_to(REPO_ROOT).as_posix()}", compress_type=zipfile.ZIP_DEFLATED)
        for f in CODE_FILES:
            z.write(REPO_ROOT / f, f"code/{f}", compress_type=zipfile.ZIP_DEFLATED)
    print(f"[saved] {out}  ({out.stat().st_size / 2**30:.2f} GB, {n} dataset files)")


if __name__ == "__main__":
    main()

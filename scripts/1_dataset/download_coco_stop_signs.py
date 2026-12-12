"""Download only the COCO 2017 images that contain a stop sign, plus compact annotations.

    python scripts/1_dataset/download_coco_stop_signs.py --out D:/Object_detection/COCO_stop

Result:
    <out>/annotations/stop_train2017.json, stop_val2017.json  (COCO format, only stop-sign images,
                                                               all their annotations)
    <out>/train2017/*.jpg, <out>/val2017/*.jpg
The full annotation zip (~250 MB) is downloaded once and deleted afterwards unless --keep-zip.
"""
import argparse
import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/{split}/{name}"
SPLITS = ("train2017", "val2017")


def download(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        with tqdm(total=total, unit="B", unit_scale=True, desc=dst.name, disable=total < 5e6) as bar:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--category", default="stop sign")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--keep-zip", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    zpath = out / "annotations_trainval2017.zip"
    print("[1/3] annotations")
    download(ANN_URL, zpath)

    jobs = []
    with zipfile.ZipFile(zpath) as z:
        for split in SPLITS:
            d = json.loads(z.read(f"annotations/instances_{split}.json"))
            cat = next(c["id"] for c in d["categories"] if c["name"] == a.category)
            keep = {x["image_id"] for x in d["annotations"] if x["category_id"] == cat and not x["iscrowd"]}
            small = {
                "info": d.get("info", {}), "licenses": d.get("licenses", []), "categories": d["categories"],
                "images": [im for im in d["images"] if im["id"] in keep],
                "annotations": [x for x in d["annotations"] if x["image_id"] in keep],
            }
            (out / "annotations" / f"stop_{split}.json").write_text(json.dumps(small))
            n_box = sum(x["category_id"] == cat for x in small["annotations"])
            print(f"  {split}: {len(small['images'])} images, {n_box} '{a.category}' boxes")
            (out / split).mkdir(exist_ok=True)
            jobs += [(IMG_URL.format(split=split, name=im["file_name"]), out / split / im["file_name"])
                     for im in small["images"]]

    print(f"[2/3] images ({len(jobs)})")
    failed = []

    def get(job):
        try:
            download(*job)
        except Exception as e:  # keep going; report at the end
            failed.append((job[0], str(e)))

    with ThreadPoolExecutor(a.workers) as ex:
        list(tqdm(ex.map(get, jobs), total=len(jobs)))
    if failed:
        print(f"  {len(failed)} downloads failed (re-run to retry), e.g. {failed[0]}")

    print("[3/3] cleanup")
    if not a.keep_zip:
        zpath.unlink()
    print(f"[done] {out}")


if __name__ == "__main__":
    main()

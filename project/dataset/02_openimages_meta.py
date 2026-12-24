"""Stream Open Images V7 metadata and keep only rows for our 20 breeds (+ Cat/Dog boxes).

    .venv\\Scripts\\python project\\dataset\\02_openimages_meta.py

Output: data/raw/openimages/meta/{labels,boxes,info}.csv
"""

import csv
import io
import urllib.request
from pathlib import Path

from common import BREED_MIDS, CAT, DOG, OI_DIR

OUT = OI_DIR / "meta"
BASE = "https://storage.googleapis.com/openimages/"

LABEL_FILES = {"train": "v7/oidv7-train-annotations-human-imagelabels.csv",
               "validation": "v7/oidv7-val-annotations-human-imagelabels.csv",
               "test": "v7/oidv7-test-annotations-human-imagelabels.csv"}
BOX_FILES = {"train": "v6/oidv6-train-annotations-bbox.csv",
             "validation": "v5/validation-annotations-bbox.csv",
             "test": "v5/test-annotations-bbox.csv"}
INFO_FILES = {"train": "v6/oidv6-train-images-with-labels-with-rotation.csv",
              "validation": "2018_04/validation/validation-images-with-rotation.csv",
              "test": "2018_04/test/test-images-with-rotation.csv"}


FULL = OI_DIR / "full"


def stream(url_path):
    """Yield dict rows from a local full copy if present (remote streams can end early), else the URL."""
    local = FULL / Path(url_path).name
    if local.exists():
        f = open(local, encoding="utf-8", newline="")
    else:
        f = io.TextIOWrapper(urllib.request.urlopen(BASE + url_path, timeout=120), encoding="utf-8", newline="")
    n = 0
    with f:
        for n, row in enumerate(csv.DictReader(f), 1):
            yield row
    print(f"  read {n} rows from {'local' if local.exists() else 'url'}", flush=True)


def filter_to(out_name, files, keep, fields=None):
    """Write rows (plus an OISplit column) that pass keep(row) to OUT/out_name."""
    n = 0
    with open(OUT / out_name, "w", newline="", encoding="utf-8") as f:
        w = None
        for split, path in files.items():
            print(f"{out_name}: streaming {path}", flush=True)
            for row in stream(path):
                if keep(row):
                    row = {k: row[k] for k in (fields or row)}
                    row["OISplit"] = split
                    if w is None:
                        w = csv.DictWriter(f, fieldnames=list(row), extrasaction="ignore")
                        w.writeheader()
                    w.writerow(row)
                    n += 1
    print(f"{out_name}: {n} rows", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mids = set(BREED_MIDS) | {CAT, DOG}
    # 1) image-level labels for breeds + cat/dog (positives and negatives)
    filter_to("labels.csv", LABEL_FILES, lambda r: r["LabelName"] in mids)

    # images with a positive breed label
    ids = set()
    with open(OUT / "labels.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["LabelName"] in BREED_MIDS and r["Confidence"] in ("1", "1.0"):
                ids.add(r["ImageID"])
    print(f"images with a positive breed label: {len(ids)}", flush=True)

    # 2) all boxes on those images (to count cat/dog and other animals)
    filter_to("boxes.csv", BOX_FILES, lambda r: r["ImageID"] in ids)
    # 3) URL / author / licence for attribution
    info_fields = ["ImageID", "OriginalURL", "OriginalLandingURL", "License", "AuthorProfileURL",
                   "Author", "Title", "Rotation", "OriginalSize", "OriginalMD5"]
    filter_to("info.csv", INFO_FILES, lambda r: r["ImageID"] in ids, info_fields)


if __name__ == "__main__":
    main()

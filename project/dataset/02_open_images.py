"""Download the Open Images V7 photos of our 20 breeds: first the lists (labels, boxes, authors), then the photos.

    .venv\\Scripts\\python project\\dataset\\02_open_images.py

Output: data/raw/openimages/ with meta/ and images/. Safe to stop and run again.
"""

import csv
import io
import random
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import BREED_MIDS, CAT, DOG, OI_DIR, OI_LOG
import sources

OUT = OI_DIR / "meta"
CAP = 800  # photos per breed
DOWNLOADS_AT_ONCE = 6  # use 1 on the university network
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


def read(name):
    with open(OUT / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def candidates():
    """class_id -> list of (ImageID, OISplit, box_status); also returns skip reasons."""
    pos = defaultdict(set)  # ImageID -> positive MIDs
    split = {}
    for r in read("labels.csv"):
        if float(r["Confidence"]) == 1:
            pos[r["ImageID"]].add(r["LabelName"])
            split[r["ImageID"]] = r["OISplit"]
    boxes = defaultdict(list)
    for r in read("boxes.csv"):
        if r["LabelName"] in (CAT, DOG):
            boxes[r["ImageID"]].append(r)
    rot = {r["ImageID"]: r["Rotation"] for r in read("info.csv")}

    by_class, skipped = defaultdict(list), []
    for img, mids in pos.items():
        breeds = {BREED_MIDS[m] for m in mids if m in BREED_MIDS}
        if not breeds:
            continue
        if len(breeds) > 1:
            skipped.append((img, "", "multiple_breed_labels"))
            continue
        cid = breeds.pop()
        species = CAT if cid < 10 else DOG
        if species not in mids:
            skipped.append((img, cid, "no_species_label"))
            continue
        if rot.get(img, "") not in ("", "0", "0.0"):
            skipped.append((img, cid, "rotated"))
            continue
        bx = boxes[img]
        if len(bx) > 1:
            skipped.append((img, cid, "multiple_cat_dog_boxes"))
            continue
        if len(bx) == 1:
            b = bx[0]
            if b["LabelName"] != species:
                skipped.append((img, cid, "box_wrong_species"))
                continue
            if b["IsGroupOf"] == "1" or b["IsDepiction"] == "1":
                skipped.append((img, cid, "box_group_or_depiction"))
                continue
            by_class[cid].append((img, split[img], "oi_box"))
        else:
            by_class[cid].append((img, split[img], "needs_rebox"))
    return by_class, skipped


def download(photo):
    """Save one photo; returns "ok" or why it isn't there."""
    image_id, split, _ = photo
    target = OI_DIR / "images" / f"{image_id}.jpg"
    if target.exists():
        return "ok"
    try:
        _, content = next(sources.from_open_images([f"{split}/{image_id}.jpg"]))
    except urllib.error.HTTPError as error:
        return f"http_{error.code}"  # 404: only on Flickr, which is slow and blocks many downloads; we have enough
    target.write_bytes(content)
    return "ok"


def main():
    if not (OUT / "info.csv").exists():
        download_meta()
    by_class, _ = candidates()
    rng = random.Random(0)
    photos = []
    for class_id in sorted(by_class):
        items = sorted(by_class[class_id])
        rng.shuffle(items)
        items.sort(key=lambda x: x[2] != "oi_box")  # photos with a box first
        photos += [(image_id, split, class_id) for image_id, split, _ in items[:CAP]]

    (OI_DIR / "images").mkdir(exist_ok=True)
    with ThreadPoolExecutor(DOWNLOADS_AT_ONCE) as pool:
        statuses = list(pool.map(download, photos))
    with open(OI_LOG, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ImageID", "OISplit", "class_id", "status"])
        writer.writerows([*photo, status] for photo, status in zip(photos, statuses))
    print("photos:", dict(Counter(statuses)))


def download_meta():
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

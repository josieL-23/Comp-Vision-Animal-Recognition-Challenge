"""Download the Open Images V7 photos of our 20 breeds: first the lists (labels, boxes, authors), then the photos.

    .venv\\Scripts\\python project\\dataset_scripts\\02_open_images.py

Output: data/raw/openimages/ with meta/ and images/. Safe to stop and run again.
"""

import csv
import http.client
import io
import random
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from common import BREED_MIDS, CAT, DOG, OI_DIR, OI_LOG, read_csv
import sources

OUT = OI_DIR / "meta"
CAP = 800  # at most this many photos per breed
DOWNLOADS_AT_ONCE = 6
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


def read_online_list(url_path):
    """Read a list from the Open Images website row by row."""
    response = urllib.request.urlopen(BASE + url_path, timeout=120)
    with io.TextIOWrapper(response, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def save_needed_rows(out_name, files, keep, fields=None):
    """Save only the rows of a list that we need."""
    count = 0
    writer = None
    unfinished = OUT / f"{out_name}.part"  # gets its real name when it is complete
    with open(unfinished, "w", newline="", encoding="utf-8") as f:
        for split, path in files.items():
            print(f"{out_name}: reading {path}", flush=True)
            for row in read_online_list(path):
                if not keep(row):
                    continue
                row = {field: row[field] for field in (fields or row)}
                row["OISplit"] = split
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), extrasaction="ignore")
                    writer.writeheader()
                writer.writerow(row)
                count += 1
    unfinished.replace(OUT / out_name)
    print(f"{out_name}: {count} rows", flush=True)


def usable_breed(labels, boxes, rotation):
    """Return the breed number of a photo, or None if we can't use the photo."""
    breeds = {BREED_MIDS[label] for label in labels if label in BREED_MIDS}
    if len(breeds) != 1:
        return None
    class_id = breeds.pop()
    species = CAT if class_id < 10 else DOG

    if species not in labels:  # e.g. labelled as a Beagle but not as a dog
        return None
    if rotation not in ("", "0", "0.0"):
        return None
    if len(boxes) > 1:  # several animals: we don't know which one has the label
        return None
    if len(boxes) == 1:
        box = boxes[0]
        wrong_species = box["LabelName"] != species
        group_or_drawing = box["IsGroupOf"] == "1" or box["IsDepiction"] == "1"
        if wrong_species or group_or_drawing:
            return None
    return class_id


def usable_photos():
    """Collect all photos we can use, sorted by breed."""
    labels = defaultdict(set)
    split = {}
    for row in read_csv(OUT / "labels.csv"):
        if float(row["Confidence"]) == 1:  # 1 = a person confirmed the label
            labels[row["ImageID"]].add(row["LabelName"])
            split[row["ImageID"]] = row["OISplit"]

    boxes = defaultdict(list)
    for row in read_csv(OUT / "boxes.csv"):
        if row["LabelName"] in (CAT, DOG):
            boxes[row["ImageID"]].append(row)

    rotation = {row["ImageID"]: row["Rotation"] for row in read_csv(OUT / "info.csv")}

    photos = defaultdict(list)
    for image_id in labels:
        class_id = usable_breed(labels[image_id], boxes[image_id], rotation.get(image_id, ""))
        if class_id is not None:
            photos[class_id].append((image_id, split[image_id], len(boxes[image_id]) == 1))
    return photos


def download(photo):
    """Download one photo and return "ok" or the error."""
    image_id, split, _ = photo
    target = OI_DIR / "images" / f"{image_id}.jpg"
    if target.exists():
        return "ok"
    for _ in range(5):
        try:
            _, content = next(sources.from_open_images([f"{split}/{image_id}.jpg"]))
            target.write_bytes(content)
            return "ok"
        except urllib.error.HTTPError as error:
            return f"http_{error.code}"
        except (OSError, http.client.HTTPException):  # connection lost: wait and try again
            time.sleep(10)
    return "connection lost"


def choose_photos():
    """Choose at most 800 photos per breed."""
    by_class = usable_photos()
    rng = random.Random(0)
    chosen = []
    for class_id in sorted(by_class):
        photos = sorted(by_class[class_id])
        rng.shuffle(photos)
        photos.sort(key=lambda photo: not photo[2])
        chosen += [(image_id, split, class_id) for image_id, split, _ in photos[:CAP]]
    return chosen


def main():
    """Download the lists, choose the photos and download them."""
    if not (OUT / "info.csv").exists():
        download_lists()
    photos = choose_photos()

    (OI_DIR / "images").mkdir(exist_ok=True)
    with ThreadPoolExecutor(DOWNLOADS_AT_ONCE) as pool:
        statuses = list(pool.map(download, photos))
    with open(OI_LOG, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ImageID", "OISplit", "class_id", "status"])
        writer.writerows([*photo, status] for photo, status in zip(photos, statuses))
    print("photos:", dict(Counter(statuses)))


def download_lists():
    """Download the lists with the labels, boxes and authors of the photos."""
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. labels of our breeds, cats and dogs
    wanted = set(BREED_MIDS) | {CAT, DOG}
    save_needed_rows("labels.csv", LABEL_FILES, lambda row: row["LabelName"] in wanted)

    # photos that really show one of our breeds
    ids = {row["ImageID"] for row in read_csv(OUT / "labels.csv")
           if row["LabelName"] in BREED_MIDS and row["Confidence"] in ("1", "1.0")}
    print(f"photos of our breeds: {len(ids)}", flush=True)

    # 2. boxes around the animals in these photos
    save_needed_rows("boxes.csv", BOX_FILES, lambda row: row["ImageID"] in ids)

    # 3. author and license, because we have to name them
    info_fields = ["ImageID", "OriginalURL", "OriginalLandingURL", "License", "AuthorProfileURL",
                   "Author", "Title", "Rotation", "OriginalSize", "OriginalMD5"]
    save_needed_rows("info.csv", INFO_FILES, lambda row: row["ImageID"] in ids, info_fields)


if __name__ == "__main__":
    main()

"""Cut the animal out of every image in data/pets and save it as a square crop.

YOLO only finds the animal, the CNN decides the breed. So the largest cat or dog box is used, and if there
is none, the largest box of any other animal (YOLO calls some Samoyeds "bear").

    .venv\\Scripts\\python project\\dataset\\06_crop_animals.py [--source project\\data\\pets] [--out project\\data\\pets_crops]

Cropping a class stops at the WANTED number of crops, so every breed gets the same; the rest is spare.

Output: train/dev/test with labels.csv like data/pets (same filenames and labels), plus
crops_log.csv (box of every image, or why it was dropped) and contact_sheets/ to check by eye.
inference.py must use the same detector settings and the same rule.
"""

import argparse
import csv
import random
import time
from collections import Counter, namedtuple
from pathlib import Path

from PIL import Image, ImageDraw

from common import DATA_DIR
from classes import CLASSES, REJECT

from preprocessing import square_crop  # noqa: E402

SPLITS = ("train", "dev", "test")
COCO_ANIMALS = {14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow", 20: "elephant",
                21: "bear", 22: "zebra", 23: "giraffe"}
CONFIDENCE = 0.1
WANTED = {"train": 500, "dev": 50, "test": 50}  # crops per breed
REJECT_FACTOR = 5  # as many rejects as 5 breeds = 20% of all crops
MIN_TRAIN_SIDE = 64  # px; smaller training animals would be enlarged more than 2x
NAMES = {REJECT: "reject", **dict(enumerate(CLASSES))}
LOG_COLUMNS = ["split", "filename", "label", "species", "confidence", "x1", "y1", "x2", "y2", "status"]

Detection = namedtuple("Detection", "box confidence species")  # box = (x1, y1, x2, y2)


def yolo_detector():
    """Function: PIL image -> list of animal Detections."""
    from ultralytics import YOLO
    model = YOLO("yolo26m.pt")

    def detect(image):
        boxes = model(image, conf=CONFIDENCE, classes=list(COCO_ANIMALS), verbose=False)[0].boxes
        return [Detection(tuple(box), confidence, COCO_ANIMALS[int(species)]) for box, confidence, species
                in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())]
    return detect


def clip(detection, image):
    """Round the box to whole pixels and cut off anything outside the image."""
    x1, y1, x2, y2 = (round(v) for v in detection.box)
    box = (max(x1, 0), max(y1, 0), min(x2, image.width), min(y2, image.height))
    return detection._replace(box=box)


def largest(detections):
    """The largest cat or dog; without one, the largest other animal; or None.
    Boxes under 1 px wide or high don't count."""
    def size(d):
        return d.box[2] - d.box[0], d.box[3] - d.box[1]
    usable = [d for d in detections if min(size(d)) >= 1]
    pets = [d for d in usable if d.species in ("cat", "dog")]
    return max(pets or usable, key=lambda d: size(d)[0] * size(d)[1], default=None)


def drop_reason(detection, split):
    """Why this image gets no crop, or None to keep it."""
    if detection is None:
        return "no animal found"  # inference.py returns -1 here, the CNN never sees it
    x1, y1, x2, y2 = detection.box
    if split == "train" and max(x2 - x1, y2 - y1) < MIN_TRAIN_SIDE:
        return "too small"  # dev/test keep these, so the scores stay honest
    return None


def wanted(label, split):
    """How many crops of this class we want in this split."""
    return WANTED[split] * (REJECT_FACTOR if label == REJECT else 1)


def write_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def crop_split(source, out, split, detector):
    """Crop one split; returns one log row per image."""
    with open(source / split / "labels.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    (out / split).mkdir(parents=True)
    done = Counter()
    for i, row in enumerate(rows):
        if done[row["label"]] == wanted(int(row["label"]), split):
            row.update(split=split, status="spare")
            continue
        with Image.open(source / split / row["filename"]) as im:
            image = im.convert("RGB")
        found = largest([clip(d, image) for d in detector(image)])
        reason = drop_reason(found, split)
        row.update(split=split, status=reason or "kept")
        if found:
            row.update(species=found.species, confidence=f"{found.confidence:.3f}",
                       **dict(zip(("x1", "y1", "x2", "y2"), found.box)))
        if reason is None:
            square_crop(image.crop(found.box)).save(out / split / row["filename"], quality=95)
            done[row["label"]] += 1
        if i % 500 == 0:
            print(f"{split}: {i}/{len(rows)}")
    write_csv(out / split / "labels.csv", [r for r in rows if r["status"] == "kept"], ["filename", "label"])
    return rows


def contact_sheet(source, out, name, rows, rng):
    """Up to 10 random pairs of one class: photo with its box, and the crop next to it."""
    sheet = Image.new("RGB", (4 * 210, 5 * 230 + 30), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((5, 5), f"{name}  (up to 10 random of {len(rows)} crops)", fill="black")
    for i, r in enumerate(rng.sample(rows, min(10, len(rows)))):
        x, y = (i % 2) * 420, 30 + (i // 2) * 230
        with Image.open(source / r["split"] / r["filename"]) as im:
            photo = im.convert("RGB")
        width = max(2, max(photo.size) // 100)
        ImageDraw.Draw(photo).rectangle((r["x1"], r["y1"], r["x2"], r["y2"]), outline="red", width=width)
        with Image.open(out / r["split"] / r["filename"]) as im:
            crop = im.convert("RGB")
        for picture, left in ((photo, x), (crop, x + 210)):
            picture.thumbnail((204, 204))
            sheet.paste(picture, (left + 3, y))
        draw.text((x + 3, y + 208), f"{r['split']}/{r['filename']}  {r['species']} {r['confidence']}", fill="black")
    sheet.save(out / "contact_sheets" / f"{name}.jpg", quality=85)


def print_counts(log):
    kept = Counter((int(r["label"]), r["split"]) for r in log if r["status"] == "kept")
    dropped = Counter(int(r["label"]) for r in log if r["status"] not in ("kept", "spare"))
    print(f"{'class':<20}{'train':>6}{'dev':>5}{'test':>5}{'dropped':>9}")
    for label, name in NAMES.items():
        print(f"{name:<20}{kept[label, 'train']:>6}{kept[label, 'dev']:>5}{kept[label, 'test']:>5}{dropped[label]:>9}")
    print("not kept:", dict(Counter(r["status"] for r in log if r["status"] != "kept")) or "none")


def rename_retry(src, dst, tries=10):
    """Windows can briefly block a new folder (virus scanner), so try a few times."""
    for attempt in range(tries):
        try:
            return src.rename(dst)
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(1)


def crop_dataset(source, out, detector):
    """Crop all splits of source into out. out only appears once everything is finished."""
    tmp = out.with_name(out.name + "_tmp")
    if out.exists():
        raise SystemExit(f"{out} already exists; rename it first (nothing gets overwritten)")
    if tmp.exists():
        raise SystemExit(f"{tmp} is left over from an interrupted run; delete it and start again")
    log = []
    for split in SPLITS:
        log += crop_split(source, tmp, split, detector)
    write_csv(tmp / "crops_log.csv", log, LOG_COLUMNS)

    (tmp / "contact_sheets").mkdir()
    rng = random.Random(0)
    for label, name in NAMES.items():
        kept = [r for r in log if int(r["label"]) == label and r["status"] == "kept"]
        contact_sheet(source, tmp, name, kept, rng)
    rename_retry(tmp, out)
    print_counts(log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=DATA_DIR / "pets")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "pets_crops")
    args = parser.parse_args()
    crop_dataset(args.source, args.out, yolo_detector())

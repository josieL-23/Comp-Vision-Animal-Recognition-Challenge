"""Shortcut that skips steps 01 to 07: download our finished dataset, ready for training, to
project/data/pets_crops with train/, dev/ and test/.

    .venv\\Scripts\\python project\\dataset\\get_dataset.py

photos.csv lists every photo we chose: where it comes from, its label and split, and the box around the animal.
This script downloads those photos, cuts out the animal and saves only the crop.
If it stops, run it again: it continues where it stopped.
"""

import argparse
import csv
import io
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

import sources

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_DIR))
from preprocessing import square_crop  # noqa: E402

PHOTO_LIST = Path(__file__).resolve().parent / "photos.csv"
SPLITS = ("train", "dev", "test")
TRIES = 4  # give up after this many errors in a row without a single new photo
PAUSE = 10  # seconds before trying again; three times as long after each error in a row


def read_list(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def make_crop(content, box):
    """File content -> square crop of the animal."""
    with Image.open(io.BytesIO(content)) as im:
        photo = ImageOps.exif_transpose(im).convert("RGB")
    # Our photos were saved as JPEG once before cropping; doing the same here gives exactly the same crops
    copy = io.BytesIO()
    photo.save(copy, "JPEG", quality=95)
    return square_crop(Image.open(copy).convert("RGB").crop(box))


def save_crop(row, content, out):
    target = out / row["split"] / row["filename"]
    unfinished = target.with_suffix(".part")
    make_crop(content, [int(row[c]) for c in ("x1", "y1", "x2", "y2")]).save(unfinished, "JPEG", quality=95)
    unfinished.replace(target)


def download(source, rows, out):
    """Download and crop some photos of one source; tries again after network errors."""
    fetch, _ = sources.SOURCES[source]
    missing = {r["path"]: r for r in rows}
    failures = 0
    while missing and failures < TRIES:
        before = len(missing)
        try:
            for path, content in fetch(list(missing)):
                save_crop(missing[path], content, out)
                del missing[path]
        except Exception as error:
            print(f"{source}: {type(error).__name__}: {str(error)[:100]}, trying again", flush=True)
        failures = 0 if len(missing) < before else failures + 1
        if missing:
            time.sleep(PAUSE * 3 ** failures)
    print(f"{source}: {len(rows) - len(missing)} of {len(rows)} photos done", flush=True)


def write_labels(rows, out):
    for split in SPLITS:
        with open(out / split / "labels.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "label"])
            writer.writerows([r["filename"], r["label"]] for r in rows if r["split"] == split)


def check_same_version(rows, out):
    """labels.csv is written last, so if it exists it must fit our list."""
    for split in SPLITS:
        labels = out / split / "labels.csv"
        if labels.exists():
            ours = {(r["filename"], r["label"]) for r in rows if r["split"] == split}
            if {(r["filename"], r["label"]) for r in read_list(labels)} != ours:
                raise SystemExit(f"{out} is another version of the dataset; rename it first")


def get_dataset(photo_list, out, one_at_a_time=False):
    """Returns how many photos are still missing."""
    rows = read_list(photo_list)
    check_same_version(rows, out)
    for split in SPLITS:
        (out / split).mkdir(parents=True, exist_ok=True)

    todo = defaultdict(list)
    for r in rows:
        if not (out / r["split"] / r["filename"]).exists():
            todo[r["source"]].append(r)
    print(f"{len(rows)} photos in the list, {sum(map(len, todo.values()))} to download", flush=True)

    with ThreadPoolExecutor(1 if one_at_a_time else 40) as pool:
        for source, group in todo.items():
            group.sort(key=lambda r: r["path"])
            parts = 1 if one_at_a_time else sources.SOURCES[source][1]
            size = -(-len(group) // parts)
            for i in range(0, len(group), size):
                pool.submit(download, source, group[i:i + size], out)

    missing = sum(not (out / r["split"] / r["filename"]).exists() for r in rows)
    if missing:
        print(f"{missing} photos are missing: run this script again")
    else:
        write_labels(rows, out)
        print(f"Finished: {len(rows)} crops in {out}")
    return missing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=PROJECT_DIR / "data" / "pets_crops")
    parser.add_argument("--one-at-a-time", action="store_true",
                        help="slower; use it on the university network, which blocks many downloads at once")
    args = parser.parse_args()
    sys.exit(1 if get_dataset(PHOTO_LIST, args.out, args.one_at_a_time) else 0)

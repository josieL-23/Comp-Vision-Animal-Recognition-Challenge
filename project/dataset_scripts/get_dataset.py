"""Shortcut that skips steps 01 to 07: download our finished dataset, ready for training, to
project/data/pets_crops with train/, dev/ and test/.

    .venv\\Scripts\\python project\\dataset_scripts\\get_dataset.py

images.csv lists every photo we chose: where it comes from, its label and split, and the box around the animal.
This script downloads those photos, cuts out the animal and saves only the crop.
If it stops, run it again: it continues where it stopped.
"""

import argparse
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from common import PROJECT_DIR, read_csv, write_csv
import sources

from preprocessing import square_crop

IMAGE_LIST = Path(__file__).resolve().parent / "images.csv"
CROPS = PROJECT_DIR / "data" / "pets_crops"
SPLITS = ("train", "dev", "test")
TRIES = 4  # give up after this many errors in a row without a single new photo
PAUSE = 10  # seconds before trying again; three times as long after each error in a row


def make_crop(content, box):
    """Cut the animal out of a photo."""
    with Image.open(io.BytesIO(content)) as im:
        photo = ImageOps.exif_transpose(im).convert("RGB")
    # Our photos were saved as JPEG once before cropping; doing the same here gives exactly the same crops
    copy = io.BytesIO()
    photo.save(copy, "JPEG", quality=95)
    return square_crop(Image.open(copy).convert("RGB").crop(box))


def save_crop(row, content):
    """Cut the animal out of a photo and save it."""
    target = CROPS / row["split"] / row["filename"]
    unfinished = target.with_suffix(".part")  # renamed when complete, so a stopped download leaves no broken photo
    make_crop(content, [int(row[c]) for c in ("x1", "y1", "x2", "y2")]).save(unfinished, "JPEG", quality=95)
    unfinished.replace(target)


def download(source, rows):
    """Download and crop the photos of one source."""
    fetch, _ = sources.SOURCES[source]
    missing = {r["path"]: r for r in rows}
    failures = 0
    while missing and failures < TRIES:
        before = len(missing)
        try:
            for path, content in fetch(list(missing)):
                save_crop(missing[path], content)
                del missing[path]
        except Exception as error:
            print(f"{source}: {type(error).__name__}: {str(error)[:100]}, trying again", flush=True)
        failures = 0 if len(missing) < before else failures + 1
        if missing:
            time.sleep(PAUSE * 3 ** failures)
    print(f"{source}: {len(rows) - len(missing)} of {len(rows)} photos done", flush=True)


def write_labels(rows):
    """Write labels.csv for train, dev and test."""
    for split in SPLITS:
        write_csv(CROPS / split / "labels.csv", [r for r in rows if r["split"] == split], ["filename", "label"])


def check_same_version(rows):
    """Stop if the folder has an older version of the dataset."""
    for split in SPLITS:
        labels = CROPS / split / "labels.csv"
        if labels.exists():
            ours = {(r["filename"], r["label"]) for r in rows if r["split"] == split}
            if {(r["filename"], r["label"]) for r in read_csv(labels)} != ours:
                raise SystemExit(f"{CROPS} is another version of the dataset; rename it first")


def missing_photos(rows):
    """List the photos that are not downloaded yet."""
    return [r for r in rows if not (CROPS / r["split"] / r["filename"]).exists()]


def get_dataset(fast):
    """Download all missing photos and write the labels."""
    rows = read_csv(IMAGE_LIST)
    check_same_version(rows)
    for split in SPLITS:
        (CROPS / split).mkdir(parents=True, exist_ok=True)

    missing = missing_photos(rows)
    print(f"{len(rows)} photos in the list, {len(missing)} to download", flush=True)
    with ThreadPoolExecutor(40 if fast else 1) as pool:
        for source, (_, downloads_at_once) in sources.SOURCES.items():
            photos = sorted([r for r in missing if r["source"] == source], key=lambda r: r["path"])
            for part in np.array_split(photos, downloads_at_once if fast else 1):
                pool.submit(download, source, part)

    missing = missing_photos(rows)
    if missing:
        raise SystemExit(f"{len(missing)} photos are missing: run this script again")
    write_labels(rows)
    print(f"Finished: {len(rows)} crops in {CROPS}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="many downloads at once; some networks block this")
    get_dataset(parser.parse_args().fast)

"""Write project/dataset/photos.csv: every crop in data/pets_crops, with the place its photo can be downloaded from.
get_dataset.py uses this list to skip steps 1-6.

    .venv\\Scripts\\python project\\dataset\\07_write_photo_list.py
"""

import csv
import re
from pathlib import PurePosixPath

from PIL import Image

from common import DALMATIAN, DATA_DIR, DATASET_DIR, IMAGENET_BREEDS, IMAGENET_OTHER, RAW_DIR, ZIPS
import sources

COLUMNS = ["split", "filename", "label", "source", "path", "x1", "y1", "x2", "y2", "credit"]


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def zip_paths(source):
    """(our folder, file) -> path inside the zip"""
    url, our_folder = ZIPS[source]
    with sources.open_zip(url) as z:
        paths = [PurePosixPath(name) for name in z.namelist() if not name.endswith("/")]
    return {(our_folder(p.parent.name), p.name): str(p) for p in paths}


def imagenet_path(dataset, file):
    """beagle_train_0012.jpg -> <dataset>/train/0012; other animals (zebra_0003.jpg) are always from train"""
    split = "validation" if "_validation_" in file.name else "train"
    return f"{dataset}/{split}/{file.stem[-4:]}"


def commons_photo_width(path):
    """01 downloads previews, so the width of our file is the preview size"""
    with Image.open(RAW_DIR / "commons" / path) as im:
        return im.width


def locations():
    """source -> function: path below data/raw/<source>/ -> path that sources.py understands"""
    zips = {source: zip_paths(source) for source in ZIPS}
    open_images = {r["ImageID"]: r["OISplit"] for r in read_csv(RAW_DIR / "openimages" / "meta" / "info.csv")}
    commons = {r["filename"]: r["title"].removeprefix("File:")
               for r in read_csv(RAW_DIR / "commons" / "images" / "Birman" / "sources.csv")}
    return {
        "oxford": str,
        "stanford": str,
        **{source: lambda p, names=names: names[p.parent.name, p.name] for source, names in zips.items()},
        "imagenet_breeds": lambda p: imagenet_path(IMAGENET_BREEDS[p.parent.name], p),
        "imagenet_dalmatian": lambda p: imagenet_path(DALMATIAN, p),
        "imagenet_other": lambda p: imagenet_path(IMAGENET_OTHER[p.parent.name], p),
        "openimages": lambda p: f"{open_images[p.stem]}/{p.name}",
        "commons": lambda p: f"{commons_photo_width(p)}/{commons[str(p.relative_to('images'))]}",
    }


def plain(text):
    """Commons gives some author names as HTML links; keep only the text."""
    return " ".join(re.sub(r"<[^>]*>", "", text).split())


def credits():
    """Photo -> author, license and page, for the sources whose license asks for it."""
    info = {("openimages", r["ImageID"]): (r["Author"], r["License"], r["OriginalLandingURL"])
            for r in read_csv(RAW_DIR / "openimages" / "meta" / "info.csv")}
    info |= {("commons", PurePosixPath(r["filename"]).stem): (r["author"], r["license"], r["source_url"])
             for r in read_csv(RAW_DIR / "commons" / "images" / "Birman" / "sources.csv")}
    return {photo: " | ".join(plain(part) for part in parts) for photo, parts in info.items()}


def main():
    location, credit = locations(), credits()
    photos = {(r["split"], r["filename"]): r for r in read_csv(DATA_DIR / "pets" / "manifest.csv")}
    rows = []
    for crop in read_csv(DATA_DIR / "pets_crops" / "crops_log.csv"):
        if crop["status"] != "kept":
            continue
        photo = photos[crop["split"], crop["filename"]]
        source = photo["source"]
        path = PurePosixPath(photo["original_path"]).relative_to(f"raw/{source}")
        rows.append({**crop, "source": source, "path": location[source](path),
                     "credit": credit.get((source, path.stem), "")})
    with open(DATASET_DIR / "photos.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} photos written to {DATASET_DIR / 'photos.csv'}")


if __name__ == "__main__":
    main()

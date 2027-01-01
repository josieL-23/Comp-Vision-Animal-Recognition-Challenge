"""Write project/dataset_scripts/images.csv: every crop in data/pets_crops, with the place its photo can be downloaded from.
Step 07 cleans this list, and get_dataset.py uses it to download the finished dataset.

    .venv\\Scripts\\python project\\dataset_scripts\\06_write_image_list.py
"""

import re
from pathlib import PurePosixPath

from PIL import Image

from common import DALMATIAN, DATA_DIR, DATASET_DIR, IMAGENET_BREEDS, IMAGENET_OTHER, RAW_DIR, ZIPS, read_csv, write_csv
import sources

COLUMNS = ["filename", "label", "source", "path", "x1", "y1", "x2", "y2", "credit"]


def zip_paths(source):
    """Find out where every photo is inside a .zip file."""
    url, our_folder = ZIPS[source]
    with sources.open_zip(url) as z:
        paths = [PurePosixPath(name) for name in z.namelist() if not name.endswith("/")]
    return {(our_folder(p.parent.name), p.name): str(p) for p in paths}


def imagenet_path(dataset, file):
    """Change our file name into the ImageNet path: "beagle_train_0012.jpg" -> "<dataset>/train/0012"."""
    split = "validation" if "_validation_" in file.name else "train"
    return f"{dataset}/{split}/{file.stem[-4:]}"


def commons_photo_width(path):
    """Return the width of a Wikimedia photo."""
    with Image.open(RAW_DIR / "commons" / path) as im:
        return im.width


def download_paths():
    """For every source, return a function that finds the download path of a photo."""
    open_images = {r["ImageID"]: r["OISplit"] for r in read_csv(RAW_DIR / "openimages" / "meta" / "info.csv")}
    commons = {r["filename"]: r["title"].removeprefix("File:")
               for r in read_csv(RAW_DIR / "commons" / "images" / "Birman" / "sources.csv")}
    result = {
        "oxford": str,  # the same path as on the website
        "stanford": str,
        "imagenet_breeds": lambda p: imagenet_path(IMAGENET_BREEDS[p.parent.name], p),
        "imagenet_dalmatian": lambda p: imagenet_path(DALMATIAN, p),
        "imagenet_other": lambda p: imagenet_path(IMAGENET_OTHER[p.parent.name], p),
        "openimages": lambda p: f"{open_images[p.stem]}/{p.name}",
        "commons": lambda p: f"{commons_photo_width(p)}/{commons[str(p.relative_to('images'))]}",
    }
    for source in ZIPS:
        names = zip_paths(source)
        result[source] = lambda p, names=names: names[p.parent.name, p.name]
    return result


def remove_html(text):
    """Remove HTML code from a name: "<a href=...>Anna</a>" -> "Anna"."""
    return " ".join(re.sub(r"<[^>]*>", "", text).split())


def credits():
    """Collect the author and license of the photos."""
    info = {("openimages", r["ImageID"]): (r["Author"], r["License"], r["OriginalLandingURL"])
            for r in read_csv(RAW_DIR / "openimages" / "meta" / "info.csv")}
    info |= {("commons", PurePosixPath(r["filename"]).stem): (r["author"], r["license"], r["source_url"])
             for r in read_csv(RAW_DIR / "commons" / "images" / "Birman" / "sources.csv")}
    return {photo: " | ".join(remove_html(part) for part in parts) for photo, parts in info.items()}


def main():
    """Write images.csv, the list of all our photos."""
    image_list = DATASET_DIR / "images.csv"
    if image_list.exists():
        raise SystemExit(f"{image_list} already exists; rename it first (nothing gets overwritten)")
    path_of, credit = download_paths(), credits()
    photos = read_csv(DATA_DIR / "pets_crops" / "crops.csv")
    for photo in photos:
        source = photo["source"]
        path = PurePosixPath(photo["original_path"]).relative_to(f"raw/{source}")
        photo["path"] = path_of[source](path)
        photo["credit"] = credit.get((source, path.stem), "")
    write_csv(image_list, photos, COLUMNS)
    print(f"{len(photos)} photos written to {image_list}")


if __name__ == "__main__":
    main()

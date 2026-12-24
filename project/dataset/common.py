"""Paths and helpers shared by the numbered dataset scripts (those can't be imported)."""

from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent  # project/
REPO_ROOT = PROJECT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
OI_DIR = RAW_DIR / "openimages"

# Open Images MID -> class id (same order as classes.CLASSES)
BREED_MIDS = {
    "/m/09747c": 0, "/m/0gzxy": 1, "/m/012ltm": 2, "/m/02zfy2": 3, "/m/0cb37": 4,
    "/m/0j60j": 5, "/m/02w7c7": 6, "/m/0h5fb": 7, "/m/0j46v": 8, "/m/0g_3r": 9,
    "/m/01dj7": 10, "/m/016wkx": 11, "/m/01llgk": 12, "/m/077hh": 13, "/m/017lg8": 14,
    "/m/01t032": 15, "/m/0km5c": 16, "/m/071jj": 17, "/m/02rjc05": 18, "/m/01nw62": 19,
}
CAT, DOG = "/m/01yrx", "/m/0bt9lr"

# Open Images download log (S3 only; photos missing on S3 are not fetched from Flickr)
OI_LOGS = ["download_log_run1_s3only.csv"]

# Extra cat breed sources (data/raw/<name>/images/<Breed>/<file>); 04 writes <name>/clip.csv
CAT_SOURCES = ["kaggle_cats_ext", "hf_catbreeds", "commons"]
TRUSTED_SOURCES = {"commons"}  # clean labels: 05 only drops images CLIP sees as no target breed of that species


def cat_source_images(name):
    """(path, breed folder) of every image of one CAT_SOURCES dataset (mixed extensions)."""
    return [(p, p.parent.name) for p in sorted((RAW_DIR / name / "images").glob("*/*"))
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]

_DCT = None


def phash(img):
    """imagehash.phash equivalent: 32x32 gray, 2D DCT, 8x8 low freq > median."""
    global _DCT
    if _DCT is None:
        n = 32
        k = np.arange(n)
        _DCT = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    a = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    d = _DCT @ a @ _DCT.T
    low = d[:8, :8]
    bits = (low > np.median(low)).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)

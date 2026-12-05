"""Download all raw datasets into data/raw/ (skips any dataset that is already there).

Run from anywhere:
    .venv\\Scripts\\python dataset\\download_data.py
"""

import csv
import tarfile
import urllib.request
from pathlib import Path

from datasets import Image, load_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"

# name: (download URL, folder to extract into, folder that exists after extracting)
ARCHIVES = {
    "Oxford-IIIT Pet": (
        "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz",
        RAW_DIR / "oxford",
        RAW_DIR / "oxford" / "images",
    ),
    "Stanford Dogs": (
        "http://vision.stanford.edu/aditya86/ImageNetDogs/images.tar",
        RAW_DIR / "stanford",
        RAW_DIR / "stanford" / "Images",
    ),
}

# Dalmatian is in neither Oxford nor Stanford, so it comes from ImageNet-1k (class 251).
DALMATIAN_HF_DATASET = "mlnomad/imnet1k_dalmatian_coach_dog_carriage_dog"
DALMATIAN_LABEL = 251
DALMATIAN_DIR = RAW_DIR / "imagenet_dalmatian"


def download_and_extract(name, url, target_dir, done_dir):
    """Download one .tar/.tar.gz archive, unpack it, then delete the archive."""
    if done_dir.exists() and any(done_dir.iterdir()):
        print(f"{name}: already in {done_dir}, skipping")
        return

    target_dir.mkdir(parents=True, exist_ok=True)
    archive = target_dir / url.rsplit("/", 1)[1]

    print(f"{name}: downloading {url} (~800 MB, this takes a while) ...")
    urllib.request.urlretrieve(url, archive)

    print(f"{name}: extracting ...")
    with tarfile.open(archive) as tar:
        # filter="data" refuses unsafe entries (e.g. paths like ../../file)
        tar.extractall(target_dir, filter="data")

    archive.unlink()  # the archive is no longer needed after extracting
    print(f"{name}: done")


def download_dalmatian():
    """Save the ImageNet Dalmatians from Hugging Face as .jpg files plus a sources.csv."""
    if (DALMATIAN_DIR / "sources.csv").exists():
        print(f"ImageNet Dalmatian: already in {DALMATIAN_DIR}, skipping")
        return

    print("ImageNet Dalmatian: downloading from Hugging Face (~183 MB) ...")
    dataset = load_dataset(DALMATIAN_HF_DATASET)
    sources = []

    for split_name, split in dataset.items():
        # decode=False gives the original JPEG bytes, so we save them without re-compressing
        split = split.cast_column("image", Image(decode=False))
        split_dir = DALMATIAN_DIR / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        for row_index, row in enumerate(split):
            if row["label"] != DALMATIAN_LABEL:
                raise ValueError(f"{split_name} row {row_index} has label {row['label']}, expected 251")

            filename = f"dalmatian_{split_name}_{row_index:04d}.jpg"
            (split_dir / filename).write_bytes(row["image"]["bytes"])
            sources.append({
                "filename": f"{split_name}/{filename}",
                "hf_dataset": DALMATIAN_HF_DATASET,
                "split": split_name,
                "row_index": row_index,
                "original_path": row["image"].get("path") or "",
            })

    with open(DALMATIAN_DIR / "sources.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sources[0].keys()))
        writer.writeheader()
        writer.writerows(sources)
    print("ImageNet Dalmatian: done")


def count_jpgs(folder):
    """Count .jpg files in a folder and its subfolders."""
    return sum(1 for _ in folder.rglob("*.jpg"))


def main():
    """Download every dataset, then print image counts to compare with the expected ones."""
    for name, (url, target_dir, done_dir) in ARCHIVES.items():
        download_and_extract(name, url, target_dir, done_dir)
    download_dalmatian()

    print("\nimage counts (expected: 7390 / 20580 / 1350):")
    print("  oxford:            ", count_jpgs(RAW_DIR / "oxford" / "images"))
    print("  stanford:          ", count_jpgs(RAW_DIR / "stanford" / "Images"))
    print("  imagenet_dalmatian:", count_jpgs(DALMATIAN_DIR))


if __name__ == "__main__":
    main()

"""Download all raw datasets into data/raw/ (skips any dataset that is already there).

Run from anywhere:
    .venv\\Scripts\\python project\\dataset\\download_data.py
"""

import csv
import tarfile
import time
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

# Extra images for every target breed that ImageNet-1k has (~1300 each). Stanford Dogs is built
# from ImageNet, so images Stanford already has are skipped (same ImageNet ID = same photo).
# The folder name must match the breed name in CLASSES (case is ignored).
EXTRA_BREEDS_DIR = RAW_DIR / "imagenet_breeds"
EXTRA_BREEDS = {
    "golden_retriever": "mlnomad/imnet1k_golden_retriever",
    "german_shepherd": "mlnomad/imnet1k_German_shepherd_German_shepherd_dog_German_police_dog_alsatian",
    "rottweiler": "mlnomad/imnet1k_Rottweiler",
    "siberian_husky": "mlnomad/imnet1k_Siberian_husky",
    "beagle": "mlnomad/imnet1k_beagle",
    "pug": "mlnomad/imnet1k_pug_pug-dog",
    "boxer": "mlnomad/imnet1k_boxer",
    "samoyed": "mlnomad/imnet1k_Samoyed_Samoyede",
    "persian": "mlnomad/imnet1k_Persian_cat",
    "siamese": "mlnomad/imnet1k_Siamese_cat_Siamese",
}

# Label 20 ("other"): non-cat/dog animals a detector could mistake for a cat/dog,
# plus random non-animal things. One ImageNet-1k class per Hugging Face dataset.
OTHER_DIR = RAW_DIR / "imagenet_other"
IMAGES_PER_OTHER_CLASS = 8
OTHER_CLASSES = {
    "red_panda": "mlnomad/imnet1k_lesser_panda_red_panda_panda_bear_cat_cat_bear_Ailurus_fulgens",
    "red_fox": "mlnomad/imnet1k_red_fox_Vulpes_vulpes",
    "arctic_fox": "mlnomad/imnet1k_Arctic_fox_white_fox_Alopex_lagopus",
    "coyote": "mlnomad/imnet1k_coyote_prairie_wolf_brush_wolf_Canis_latrans",
    "timber_wolf": "mlnomad/imnet1k_timber_wolf_grey_wolf_gray_wolf_Canis_lupus",
    "dingo": "mlnomad/imnet1k_dingo_warrigal_warragal_Canis_dingo",
    "lynx": "mlnomad/imnet1k_lynx_catamount",
    "cougar": "mlnomad/imnet1k_cougar_puma_catamount_mountain_lion_painter_panther_Felis_concolor",
    "koala": "mlnomad/imnet1k_koala_koala_bear_kangaroo_bear_native_bear_Phascolarctos_cinereus",
    "meerkat": "mlnomad/imnet1k_meerkat_mierkat",
    "llama": "mlnomad/imnet1k_llama",
    "ibex": "mlnomad/imnet1k_ibex_Capra_ibex",
    "ram": "mlnomad/imnet1k_ram_tup",
    "hare": "mlnomad/imnet1k_hare",
    "african_elephant": "mlnomad/imnet1k_African_elephant_Loxodonta_africana",
    "indian_elephant": "mlnomad/imnet1k_Indian_elephant_Elephas_maximus",
    "teddy_bear": "mlnomad/imnet1k_teddy_teddy_bear",
    "hen": "mlnomad/imnet1k_hen",
    "goldfinch": "mlnomad/imnet1k_goldfinch_Carduelis_carduelis",
    "great_white_shark": "mlnomad/imnet1k_great_white_shark_white_shark_man-eater_man-eating_shark_Carcharodon_carcharias",
    "tree_frog": "mlnomad/imnet1k_tree_frog_tree-frog",
    "pizza": "mlnomad/imnet1k_pizza_pizza_pie",
    "laptop": "mlnomad/imnet1k_laptop_laptop_computer",
    "studio_couch": "mlnomad/imnet1k_studio_couch_day_bed",
    "mountain_bike": "mlnomad/imnet1k_mountain_bike_all-terrain_bike_off-roader",
    "seashore": "mlnomad/imnet1k_seashore_coast_seacoast_sea-coast",
    "alp": "mlnomad/imnet1k_alp",
}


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
                "source_url": f"https://huggingface.co/datasets/{DALMATIAN_HF_DATASET}",
                "split": split_name,
                "row_index": row_index,
                "original_path": row["image"].get("path") or "",
            })

    with open(DALMATIAN_DIR / "sources.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sources[0].keys()))
        writer.writeheader()
        writer.writerows(sources)
    print("ImageNet Dalmatian: done")


def imagenet_id(filename):
    """ImageNet image ID from a file name: n02099601_10.jpg or n02099601_10_n02099601.JPEG -> n02099601_10."""
    return "_".join(Path(filename).stem.split("_")[:2])


def download_extra_breeds():
    """Save ImageNet images of EXTRA_BREEDS that are NOT already in Stanford Dogs, plus a sources.csv.
    Breeds already listed in sources.csv are skipped, so new breeds can be added later."""
    sources_csv = EXTRA_BREEDS_DIR / "sources.csv"
    sources = []
    if sources_csv.exists():
        with open(sources_csv, encoding="utf-8") as f:
            sources = list(csv.DictReader(f))
    done = {row["breed"] for row in sources}
    todo = [breed for breed in EXTRA_BREEDS if breed not in done]
    if not todo:
        print(f"ImageNet extra breeds: already in {EXTRA_BREEDS_DIR}, skipping")
        return

    # IDs of every Stanford image, to recognise duplicates
    stanford_ids = {imagenet_id(p.name) for p in (RAW_DIR / "stanford" / "Images").glob("*/*.jpg")}

    for breed in todo:
        hf_dataset = EXTRA_BREEDS[breed]
        print(f"ImageNet extra breeds: {breed} (~150 MB) ...")
        dataset = load_dataset(hf_dataset)
        breed_dir = EXTRA_BREEDS_DIR / breed
        breed_dir.mkdir(parents=True, exist_ok=True)
        saved = skipped = 0

        for split_name, split in dataset.items():
            split = split.cast_column("image", Image(decode=False))
            for row_index, row in enumerate(split):
                original_path = row["image"].get("path") or ""
                if imagenet_id(original_path) in stanford_ids:
                    skipped += 1  # same photo is already in Stanford Dogs
                    continue
                filename = f"{breed}_{split_name}_{row_index:04d}.jpg"
                (breed_dir / filename).write_bytes(row["image"]["bytes"])
                saved += 1
                sources.append({
                    "filename": f"{breed}/{filename}",
                    "breed": breed,
                    "hf_dataset": hf_dataset,
                    "source_url": f"https://huggingface.co/datasets/{hf_dataset}",
                    "split": split_name,
                    "row_index": row_index,
                    "original_path": original_path,
                })
        print(f"ImageNet extra breeds: {breed}: saved {saved}, skipped {skipped} already in Stanford")

        # written after every breed, so a finished breed is not downloaded again if a later one fails
        with open(sources_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(sources[0].keys()))
            writer.writeheader()
            writer.writerows(sources)


def download_other_class(class_name, hf_dataset):
    """Save the first IMAGES_PER_OTHER_CLASS images of one class plus its own sources.csv."""
    class_dir = OTHER_DIR / class_name
    if (class_dir / "sources.csv").exists():
        return  # this class finished in an earlier run

    # streaming=True reads only the rows we take, instead of downloading the whole class
    split = load_dataset(hf_dataset, split="train", streaming=True)
    split = split.cast_column("image", Image(decode=False))
    class_dir.mkdir(parents=True, exist_ok=True)

    sources = []
    for row_index, row in enumerate(split.take(IMAGES_PER_OTHER_CLASS)):
        filename = f"{class_name}_{row_index:04d}.jpg"
        (class_dir / filename).write_bytes(row["image"]["bytes"])
        sources.append({
            "filename": f"{class_name}/{filename}",
            "class_name": class_name,
            "hf_dataset": hf_dataset,
            "source_url": f"https://huggingface.co/datasets/{hf_dataset}",
            "row_index": row_index,
            "original_path": row["image"].get("path") or "",
        })

    # written last, so it only exists if the whole class succeeded
    with open(class_dir / "sources.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sources[0].keys()))
        writer.writeheader()
        writer.writerows(sources)


def download_other():
    """Download all OTHER_CLASSES (label 20), retrying on network errors, then merge the sources."""
    for class_name, hf_dataset in OTHER_CLASSES.items():
        for attempt in range(1, 4):
            try:
                download_other_class(class_name, hf_dataset)
                break
            except Exception as error:  # e.g. connection closed by the server
                print(f"ImageNet other: {class_name} attempt {attempt} failed ({type(error).__name__})")
                if attempt == 3:
                    raise
                time.sleep(10)
        print(f"ImageNet other: {class_name} ok")

    # one combined sources.csv for all classes
    rows = []
    for class_name in OTHER_CLASSES:
        with open(OTHER_DIR / class_name / "sources.csv", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    with open(OTHER_DIR / "sources.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def count_jpgs(folder):
    """Count .jpg files in a folder and its subfolders."""
    return sum(1 for _ in folder.rglob("*.jpg"))


def main():
    """Download every dataset, then print image counts to compare with the expected ones."""
    for name, (url, target_dir, done_dir) in ARCHIVES.items():
        download_and_extract(name, url, target_dir, done_dir)
    download_dalmatian()
    download_extra_breeds()
    download_other()

    print("\nimage counts (expected: 7390 / 20580 / 1350 / 12090 / 216):")
    print("  oxford:            ", count_jpgs(RAW_DIR / "oxford" / "images"))
    print("  stanford:          ", count_jpgs(RAW_DIR / "stanford" / "Images"))
    print("  imagenet_dalmatian:", count_jpgs(DALMATIAN_DIR))
    print("  imagenet_breeds:   ", count_jpgs(EXTRA_BREEDS_DIR))
    print("  imagenet_other:    ", count_jpgs(OTHER_DIR))


if __name__ == "__main__":
    main()

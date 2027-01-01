"""Remove wrong labels and duplicates, then choose the photos for our dataset and save them in data/pets.

Every breed gets up to PER_CLASS photos, spread evenly over its sources. That is more than the 600 we want,
because step 05 drops photos where YOLO finds no animal.

    .venv\\Scripts\\python project\\dataset_scripts\\04_build_dataset.py
"""

import random
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageOps

from common import (CAT_SOURCES, DATA_DIR as DATA, RAW_DIR as RAW, TRUSTED_SOURCES, cat_source_images, image_hash,
                    openimages_rows, read_csv, write_csv)
from classes import CLASSES, LOOK_ALIKES, REJECT, label_of
OUT = DATA / "pets"

SEED = 0
PER_CLASS = 680
REJECT_OTHER = 1000        # other animals and objects (YOLO finds no animal in many of the objects)
REJECT_LOOK_ALIKES = 1300  # breeds that look like a target breed
REJECT_BREEDS = 1300       # all other cat and dog breeds
MAX_HASH_DISTANCE = 5  # pHash bits; at most this many different bits = duplicate
SOURCES = ["oxford", "commons", "kaggle_cats_ext", "openimages", "stanford", "tsinghua", "imagenet_dalmatian",
           "imagenet_breeds", "imagenet_other", "hf_catbreeds"]  # best first: of two duplicates the better one stays
CLASS_NAMES = [c.replace("_", " ") for c in CLASSES]  # the names CLIP uses in step 03


def read_clip(path):
    """Read what CLIP saw in every photo."""
    return {row["path"]: row["clip_guess"] for row in read_csv(path)}


def clip_agrees(photo, wrong_siamese, clip_guesses):
    """Return False if CLIP thinks that the label is wrong."""
    source, label = photo["source"], photo["label"]
    if source == "imagenet_breeds" and photo["breed"] == "siamese" and photo["path"].name in wrong_siamese:
        return False
    if source not in CAT_SOURCES:
        return True

    guess = clip_guesses[source][f"{photo['path'].parent.name}/{photo['path'].name}"]
    if label == REJECT:
        return guess not in CLASS_NAMES  # a reject must not look like one of our breeds
    if source in TRUSTED_SOURCES:
        same_species = CLASS_NAMES[:10] if label < 10 else CLASS_NAMES[10:]  # 0-9 cats, 10-19 dogs
        return guess in same_species
    return guess == CLASS_NAMES[label]


def find_photos(clip_guesses):
    """Find all downloaded photos and their breeds."""
    found = []
    for p in (RAW / "oxford" / "images").glob("*.jpg"):
        found.append((p, "oxford", p.stem.rsplit("_", 1)[0]))  # Bengal_12.jpg -> Bengal
    for row in openimages_rows():
        if row["keep"] == "True":  # only photos where CLIP agrees with the label
            path = RAW / "openimages" / "images" / f"{row['ImageID']}.jpg"
            found.append((path, "openimages", CLASSES[int(row["class_id"])]))
    for p in (RAW / "stanford" / "Images").glob("*/*.jpg"):
        found.append((p, "stanford", p.parent.name.split("-", 1)[1]))  # n02110958-pug -> pug
    for p in (RAW / "tsinghua" / "images").glob("*/*"):
        found.append((p, "tsinghua", p.parent.name))
    for p in (RAW / "imagenet_dalmatian").glob("*/*.jpg"):
        found.append((p, "imagenet_dalmatian", "dalmatian"))
    for p in (RAW / "imagenet_breeds").glob("*/*.jpg"):
        found.append((p, "imagenet_breeds", p.parent.name))
    for p in (RAW / "imagenet_other").glob("*/*.jpg"):
        found.append((p, "imagenet_other", p.parent.name))
    for source in clip_guesses:
        for p, breed in cat_source_images(source):
            if f"{p.parent.name}/{p.name}" in clip_guesses[source]:  # only photos that CLIP has checked
                found.append((p, source, breed))
    return found


def collect_photos():
    """Collect all photos with their labels, without the ones CLIP rejects."""
    siamese_guesses = read_clip(RAW / "imagenet_breeds" / "clip_siamese.csv")
    wrong_siamese = {name for name, guess in siamese_guesses.items() if guess in ("Birman", "Ragdoll")}
    clip_guesses = {s: read_clip(RAW / s / "clip.csv") for s in CAT_SOURCES if (RAW / s / "clip.csv").exists()}

    kept = []
    for path, source, breed in find_photos(clip_guesses):
        label = REJECT if source == "imagenet_other" else label_of(breed)
        if label is None:  # breeds we never use, see EXCLUDED in classes.py
            continue
        photo = {"path": path, "source": source, "breed": breed.lower(), "label": label}
        if clip_agrees(photo, wrong_siamese, clip_guesses):
            kept.append(photo)
    return kept


def remove_duplicates(photos):
    """Remove photos that look the same, using pHash."""
    course_paths = sorted((DATA / "final_validation").glob("*.jpg"))
    with Pool() as pool:
        course_hashes = pool.map(image_hash, course_paths)
        hashes = pool.map(image_hash, [photo["path"] for photo in photos], chunksize=64)

    # the hashes of the course photos come first, then the hash of every photo we keep
    known = np.zeros(len(course_hashes) + len(photos), dtype=np.uint64)
    known[:len(course_hashes)] = course_hashes
    count = len(course_hashes)
    kept = []
    for photo, photo_hash in zip(photos, hashes):
        if photo_hash is None:  # broken file
            continue

        different_bits = np.bitwise_count(known[:count] ^ np.uint64(photo_hash))
        if different_bits.min() <= MAX_HASH_DISTANCE:  # looks like a photo we already have
            continue

        known[count] = photo_hash
        count += 1
        kept.append(photo)
    return kept


def mix_sources(photos, key, rng):
    """Mix the photos so that every source is used equally."""
    groups = defaultdict(list)
    for photo in photos:
        groups[photo[key]].append(photo)
    groups = [groups[name] for name in sorted(groups)]
    for group in groups:
        rng.shuffle(group)

    mixed = []
    longest = max([len(group) for group in groups], default=0)
    for i in range(longest):
        for group in groups:
            if i < len(group):
                mixed.append(group[i])
    return mixed


def choose_photos(photos, rng):
    """Choose the photos for every breed and for the reject class."""
    rejects = [p for p in photos if p["label"] == REJECT]
    other_animals = [p for p in rejects if p["source"] == "imagenet_other"]
    other_breeds = [p for p in rejects if p["source"] != "imagenet_other"]

    # (photos, what they are spread evenly over, how many we want)
    parts = [([p for p in photos if p["label"] == label], "source", PER_CLASS) for label in range(len(CLASSES))]
    parts.append((other_animals, "breed", REJECT_OTHER))
    parts.append(([p for p in other_breeds if p["breed"] in LOOK_ALIKES], "breed", REJECT_LOOK_ALIKES))
    parts.append(([p for p in other_breeds if p["breed"] not in LOOK_ALIKES], "breed", REJECT_BREEDS))

    chosen = []
    for group, key, number in parts:
        group = mix_sources(group, key, rng)
        chosen += group[:number]
    return chosen


def save_photos(chosen, rng):
    """Save the chosen photos, and a list with their labels and where they come from."""
    rng.shuffle(chosen)
    OUT.mkdir()
    for i, photo in enumerate(chosen):
        photo["filename"] = f"{i:05d}.jpg"
        photo["original_path"] = photo["path"].relative_to(DATA).as_posix()
        with Image.open(photo["path"]) as im:
            upright = ImageOps.exif_transpose(im)  # phones save photos sideways with a note how to turn them
            upright.convert("RGB").save(OUT / photo["filename"], quality=95)
    write_csv(OUT / "images.csv", chosen, ["filename", "label", "source", "original_path"])


def main():
    """Build the dataset from the downloaded photos."""
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists; rename it first (nothing gets overwritten)")
    rng = random.Random(SEED)

    photos = collect_photos()
    # best sources first, because of two duplicates the first one stays
    photos.sort(key=lambda p: (SOURCES.index(p["source"]), str(p["path"])))
    print(f"{len(photos)} candidate images, hashing ...")
    photos = remove_duplicates(photos)
    chosen = choose_photos(photos, rng)
    save_photos(chosen, rng)
    print(f"{len(chosen)} photos saved in {OUT}")


if __name__ == "__main__":
    main()

"""Remove near-copies with DINOv2 (only used for cleaning), then split the photos into train, dev and test.

    .venv\\Scripts\\python project\\dataset_scripts\\07_clean_and_split.py
"""

import random
import shutil
from collections import Counter

import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms as T

from common import DATA_DIR, DATASET_DIR, read_csv, write_csv
from get_dataset import write_labels

SIMILAR = 0.90
MIN_TRAIN_SIDE = 64  # animals smaller than 64 pixels are too blurry for training

CROPS = DATA_DIR / "pets_crops"
OLD_CROPS = DATA_DIR / "pets_crops_before_cleaning"
IMAGE_LIST = DATASET_DIR / "images.csv"
OLD_LIST = DATASET_DIR / "images_before_cleaning.csv"


def load_photos():
    """Load the list of our photos and the instructors' photos."""
    course = read_csv(DATA_DIR / "final_validation" / "labels.csv")
    for photo in course:
        photo.update(source="course", path=photo["filename"], file=DATA_DIR / "final_validation" / photo["filename"])
    ours = read_csv(IMAGE_LIST)
    for photo in ours:
        photo["file"] = CROPS / photo["filename"]
    return course + ours


@torch.no_grad()
def photos_to_numbers(photos):
    """Turn every photo into numbers with DINOv2. Similar photos get similar numbers."""
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
    model = model.eval().to(device)
    prepare = T.Compose([
        T.Resize((224, 224), T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    normal, mirrored = [], []
    for start in range(0, len(photos), 64):
        batch = [prepare(Image.open(photo["file"]).convert("RGB")) for photo in photos[start:start + 64]]
        batch = torch.stack(batch).to(device)
        normal.append(model(batch).cpu())
        mirrored.append(model(batch.flip(3)).cpu())

    normal = torch.nn.functional.normalize(torch.cat(normal), dim=1)
    mirrored = torch.nn.functional.normalize(torch.cat(mirrored), dim=1)
    return normal.numpy(), mirrored.numpy()


def find_pairs(normal, mirrored):
    """Find all pairs of photos that look almost the same."""
    pairs = []
    for i in range(len(normal)):
        similarity = np.maximum.reduce([normal @ normal[i], mirrored @ normal[i], normal @ mirrored[i]])
        for j in np.flatnonzero(similarity >= SIMILAR):
            if j > i:
                pairs.append((similarity[j], i, j))
    return sorted(pairs, reverse=True)


def remove_copies(photos, pairs):
    """Keep only one photo of each pair, or none if their labels differ."""
    removed = set()
    for _, i, j in pairs:
        first, second = photos[i], photos[j]
        if first["path"] in removed or second["path"] in removed:
            continue
        if second["source"] != "course":  # we never remove the instructors' photos
            removed.add(second["path"])
        if first["source"] != "course" and first["label"] != second["label"]:
            removed.add(first["path"])
    return [photo for photo in photos if photo["path"] not in removed and photo["source"] != "course"]


def split_photos(photos):
    """Split the photos into train, dev and test."""
    random.seed(0)
    random.shuffle(photos)
    count = Counter()
    for photo in photos:
        label = photo["label"]
        wanted = 250 if label == "-1" else 50  # photos per breed in dev and in test
        if count["dev", label] < wanted:
            photo["split"] = "dev"
        elif count["test", label] < wanted:
            photo["split"] = "test"
        else:
            photo["split"] = "train"
        count[photo["split"], label] += 1

    return [photo for photo in photos if photo["split"] != "train" or animal_size(photo) >= MIN_TRAIN_SIDE]


def animal_size(photo):
    """Return how big the animal is, in pixels."""
    return max(int(photo["x2"]) - int(photo["x1"]), int(photo["y2"]) - int(photo["y1"]))


def save_dataset(photos):
    """Save the photos in train, dev and test, and write the new image list."""
    columns = ["split"] + list(read_csv(IMAGE_LIST)[0])
    CROPS.rename(OLD_CROPS)
    IMAGE_LIST.rename(OLD_LIST)
    number = Counter()
    for photo in photos:
        split = photo["split"]
        old_file = OLD_CROPS / photo["file"].name
        photo["filename"] = f"{number[split]:04d}.jpg"
        number[split] += 1
        (CROPS / split).mkdir(parents=True, exist_ok=True)
        shutil.copy(old_file, CROPS / split / photo["filename"])
    write_labels(photos)
    write_csv(IMAGE_LIST, photos, columns)


def main():
    """Remove the copies, split the photos and save them."""
    if OLD_LIST.exists() or OLD_CROPS.exists():
        raise SystemExit(f"already done; rename {OLD_LIST.name} and {OLD_CROPS.name} to do it again")
    photos = load_photos()
    print(f"comparing {len(photos)} photos ...", flush=True)
    normal, mirrored = photos_to_numbers(photos)
    kept = remove_copies(photos, find_pairs(normal, mirrored))
    final = split_photos(kept)
    save_dataset(final)
    print(f"{len(final)} photos left: {dict(Counter(p['split'] for p in final))}")


if __name__ == "__main__":
    main()

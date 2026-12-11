"""Label every image in data/raw/, remove duplicates, save the labels to data/all_labels.csv,
split them into data/train_labels.csv (with sampling weights) and data/dev_labels.csv."""

import ast
import csv
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
LABELS_CSV = DATA_DIR / "all_labels.csv"
TRAIN_CSV = DATA_DIR / "train_labels.csv"
DEV_CSV = DATA_DIR / "dev_labels.csv"
REJECT_LABEL = 20

DEV_FRACTION = 0.15
REJECT_SHARE = 0.20  # starting point, tuned after evaluation
SEED = 0

# Near-duplicates of validation images (validation 0073.jpg)
EXCLUDE = {"raw/oxford/images/Birman_177.jpg"}


def load_classes():
    """Read the CLASSES list from inference.py without importing torch etc."""
    source = (REPO_ROOT / "inference.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "CLASSES":
            return ast.literal_eval(node.value)
    raise RuntimeError("CLASSES not found in inference.py")


CLASSES = load_classes()
CLASS_TO_LABEL = {name.lower(): index for index, name in enumerate(CLASSES)}

# Look-alike breeds that get label 20 ("reject").
HARD_NEGATIVES = {
    "egyptian_mau",        # Bengal, Abyssinian
    "russian_blue",        # Bombay, British Shorthair
    "american_bulldog",    # Boxer, Pug
    "great_pyrenees",      # Samoyed
    "keeshond",            # Samoyed
    "pomeranian",          # Samoyed
    "malamute",            # Siberian Husky
    "eskimo_dog",          # Siberian Husky
    "malinois",            # German Shepherd
    "labrador_retriever",  # Golden Retriever
    "doberman",            # Rottweiler
    "french_bulldog",      # Pug, Boxer
    "bull_mastiff",        # Pug, Boxer
    "basenji",             # Shiba Inu
    "pembroke",            # Shiba Inu
}


def label_for(breed):
    """Breed name -> 0-19 (target), 20 (reject) or None (not used)."""
    breed = breed.lower()
    if breed in CLASS_TO_LABEL:
        return CLASS_TO_LABEL[breed]
    if breed in HARD_NEGATIVES or breed == "imagenet_other":
        return REJECT_LABEL
    return None


def scan_oxford():
    """Oxford: breed is in the filename, e.g. great_pyrenees_3.jpg -> great_pyrenees."""
    images = []
    for path in sorted((RAW_DIR / "oxford" / "images").glob("*.jpg")):
        breed = path.stem.rsplit("_", 1)[0]
        images.append((path, breed, "oxford"))
    return images


def scan_stanford():
    """Stanford: breed is in the folder name, e.g. n02106662-German_shepherd -> German_shepherd."""
    images = []
    for folder in sorted((RAW_DIR / "stanford" / "Images").iterdir()):
        breed = folder.name.split("-", 1)[1]
        for path in sorted(folder.glob("*.jpg")):
            images.append((path, breed, "stanford"))
    return images


def scan_imagenet_dalmatian():
    """ImageNet: only Dalmatians (train/ and validation/ are ImageNet's splits, not ours)."""
    paths = sorted((RAW_DIR / "imagenet_dalmatian").glob("*/*.jpg"))
    return [(path, "Dalmatian", "imagenet") for path in paths]


def scan_imagenet_breeds():
    """ImageNet: extra target-breed images not in Stanford; breed is the folder name, e.g. golden_retriever."""
    images = []
    for folder in sorted((RAW_DIR / "imagenet_breeds").glob("*/")):
        for path in sorted(folder.glob("*.jpg")):
            images.append((path, folder.name, "imagenet"))
    return images


def scan_imagenet_other():
    """ImageNet: non-cat/dog animals and objects (red panda, pizza, ...), all label 20."""
    paths = sorted((RAW_DIR / "imagenet_other").glob("*/*.jpg"))
    return [(path, "imagenet_other", "imagenet") for path in paths]


def remove_duplicates(labelled):
    """Same photo twice: keep one copy if the labels agree, drop all copies if they contradict."""
    by_hash = defaultdict(list)
    for item in labelled:
        by_hash[hashlib.sha256(item[0].read_bytes()).hexdigest()].append(item)

    kept, dropped_copies, dropped_conflicts = [], 0, 0
    for copies in by_hash.values():
        labels = {item[1] for item in copies}
        if len(labels) > 1:
            dropped_conflicts += len(copies)  # e.g. same photo as Siberian Husky (17) and Eskimo dog (20)
            for path, label, *_ in copies:
                print(f"  conflicting labels, dropped: {path.relative_to(DATA_DIR)} (label {label})")
        else:
            kept.append(copies[0])
            dropped_copies += len(copies) - 1
    print(f"duplicates: {dropped_copies} extra copies dropped, {dropped_conflicts} images with conflicting labels dropped")
    return kept


def write_labels(labelled, csv_path, weights=None):
    """Write one row per image to csv_path (path relative to data/), plus a weight column if weights are given."""
    names = CLASSES + ["reject"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "class", "source"] + (["weight"] if weights else []))
        for item in sorted(labelled, key=lambda item: (item[1], str(item[0]))):
            path, label, source, _ = item
            row = [path.relative_to(DATA_DIR).as_posix(), label, names[label], source]
            writer.writerow(row + ([f"{weights[path]:.8g}"] if weights else []))
    print(f"wrote {len(labelled)} labelled images to {csv_path.relative_to(REPO_ROOT)}")


def group_images(labelled):
    """(label, breed) -> images; for reject images the breed is the look-alike breed or imagenet_other."""
    by_group = defaultdict(list)
    for item in sorted(labelled, key=lambda item: str(item[0])):
        by_group[(item[1], item[3])].append(item)
    return by_group


def split_dev(labelled):
    """Keep DEV_FRACTION of every breed and every reject group as the development set, the rest for training."""
    rng = random.Random(SEED)
    train, dev = [], []
    for items in group_images(labelled).values():
        items = items[:]
        rng.shuffle(items)
        n_dev = round(len(items) * DEV_FRACTION)
        dev += items[:n_dev]
        train += items[n_dev:]
    return train, dev


def sampling_weights(train):
    """Weights for a weighted random sampler: every breed is drawn equally often, the reject class REJECT_SHARE
    of the time, half of that from other animals/objects and half spread evenly over the look-alike breeds."""
    by_group = group_images(train)
    look_alikes = [g for (l, g) in by_group if l == REJECT_LABEL and g != "imagenet_other"]
    breed_counts = Counter(label for (label, _), items in by_group.items() for _ in items if label != REJECT_LABEL)

    weights = {}
    for (label, group), items in by_group.items():
        if label != REJECT_LABEL:
            share = (1 - REJECT_SHARE) / len(CLASSES) / breed_counts[label]
        elif group == "imagenet_other":
            share = REJECT_SHARE / 2 / len(items)
        else:
            share = REJECT_SHARE / 2 / len(look_alikes) / len(items)
        for item in items:
            weights[item[0]] = share
    return weights


def main():
    """Label every raw image, remove duplicates, save all labels and the training sample, print the counts."""
    all_images = (scan_oxford() + scan_stanford() + scan_imagenet_dalmatian()
                  + scan_imagenet_breeds() + scan_imagenet_other())
    sources = ["oxford", "stanford", "imagenet"]

    labelled = []
    seen_breeds = set()
    ignored = Counter()

    for path, breed, source in all_images:
        seen_breeds.add(breed.lower())
        label = label_for(breed)
        if label is None:
            ignored[source] += 1
        elif path.relative_to(DATA_DIR).as_posix() not in EXCLUDE:
            labelled.append((path, label, source, breed.lower()))

    labelled = remove_duplicates(labelled)
    write_labels(labelled, LABELS_CSV)

    train, dev = split_dev(labelled)
    weights = sampling_weights(train)
    write_labels(train, TRAIN_CSV, weights)
    write_labels(dev, DEV_CSV)
    reject_weight = sum(weights[path] for path, label, *_ in train if label == REJECT_LABEL)
    print(f"training: {len(train)} images, development: {len(dev)} images, "
          f"reject share when sampling: {reject_weight / sum(weights.values()):.0%}\n")

    counts = Counter((label, source) for _, label, source, _ in labelled)
    names = CLASSES + ["reject"]
    print(f"{'label':>5}  {'class':<20}" + "".join(f"{s:>11}" for s in sources) + f"{'total':>8}")
    for label, name in enumerate(names):
        row = [counts[(label, s)] for s in sources]
        warning = "   <-- fewer than 80!" if sum(row) < 80 else ""
        print(f"{label:>5}  {name:<20}" + "".join(f"{n:>11}" for n in row) + f"{sum(row):>8}{warning}")

    print(f"\nimages scanned: {len(all_images)}")
    print("ignored (breed not used):", dict(ignored))
    missing = HARD_NEGATIVES - seen_breeds
    print("hard negatives not found on disk:", sorted(missing) if missing else "none")


if __name__ == "__main__":
    main()

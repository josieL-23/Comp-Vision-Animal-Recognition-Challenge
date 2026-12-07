"""Build the labelled training set from data/raw/ (currently: label mapping + coverage table)."""

import ast
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
OTHER_LABEL = 20


def load_classes():
    """Read the CLASSES list from inference.py without importing torch etc."""
    source = (REPO_ROOT / "inference.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "CLASSES":
            return ast.literal_eval(node.value)
    raise RuntimeError("CLASSES not found in inference.py")


CLASSES = load_classes()
CLASS_TO_LABEL = {name.lower(): index for index, name in enumerate(CLASSES)}

# Look-alike breeds that get label 20 ("other").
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
    """Breed name -> 0-19 (target), 20 (look-alike) or None (not used)."""
    breed = breed.lower()
    if breed in CLASS_TO_LABEL:
        return CLASS_TO_LABEL[breed]
    if breed in HARD_NEGATIVES or breed == "other":
        return OTHER_LABEL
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
    return [(path, "other", "imagenet") for path in paths]


def main():
    """Label every raw image and print how many images each source has per label."""
    all_images = (scan_oxford() + scan_stanford() + scan_imagenet_dalmatian()
                  + scan_imagenet_breeds() + scan_imagenet_other())
    sources = ["oxford", "stanford", "imagenet"]

    counts = Counter()
    seen_breeds = set()
    ignored = Counter()

    for path, breed, source in all_images:
        seen_breeds.add(breed.lower())
        label = label_for(breed)
        if label is None:
            ignored[source] += 1
        else:
            counts[(label, source)] += 1

    names = CLASSES + ["other"]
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

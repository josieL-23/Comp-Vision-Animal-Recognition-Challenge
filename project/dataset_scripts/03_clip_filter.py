"""Check breed labels with CLIP.

    .venv\\Scripts\\python project\\dataset_scripts\\03_clip_filter.py [--hf BREED ... --hf-limit N]

CLIP compares a photo with texts like "a photo of a Beagle." and picks the text that fits best. Step 04 then drops
photos where this guess does not fit the label. The guesses are saved as CSV files in data/raw/.
"""

import argparse
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import open_clip
import torch
from PIL import Image

from common import CAT_SOURCES, OI_DIR as OI, OI_LOG, RAW_DIR, cat_source_images, read_csv, write_csv
from classes import CLASSES, label_of

SIAMESE_CSV = RAW_DIR / "imagenet_breeds" / "clip_siamese.csv"

# Extra "wrong answers", so CLIP can say "this is not one of our breeds"
OTHER = ["tabby cat", "orange tabby cat", "calico cat", "black and white cat", "grey cat", "long-haired cat",
         "Egyptian Mau cat", "Russian Blue cat", "Labrador Retriever", "black Labrador", "Doberman",
         "Alaskan Malamute", "Belgian Malinois", "Great Pyrenees", "Pomeranian", "French Bulldog",
         "American Bulldog", "Basenji", "Corgi", "Foxhound", "Cocker Spaniel", "Poodle", "mixed-breed dog",
         "lion", "tiger", "lynx", "wolf", "photo without an animal"]


def check_openimages(guess, names):
    """Check with CLIP if the Open Images labels are right."""
    photos = []
    if OI_LOG.exists():
        photos = [row for row in read_csv(OI_LOG) if row["status"] == "ok"]
    if not photos:
        print("Open Images: no photos downloaded yet (step 02), skipped")
        return

    guesses = guess([OI / "images" / f"{photo['ImageID']}.jpg" for photo in photos])
    results = []
    for photo, g in zip(photos, guesses):
        label = int(photo["class_id"])
        results.append({"ImageID": photo["ImageID"], "class_id": label, "clip_guess": names[g], "keep": g == label})
    write_csv(OI / "clip_filter.csv", results)
    print(f"Open Images: kept {sum(r['keep'] for r in results)} of {len(results)}")


def check_siamese(guess, names):
    """Find ImageNet "Siamese" cats that are really Birmans or Ragdolls."""
    paths = sorted(SIAMESE_CSV.parent.glob("siamese/*.jpg"))
    results = [{"path": path.name, "clip_guess": names[g]} for path, g in zip(paths, guess(paths))]
    write_csv(SIAMESE_CSV, results)
    wrong = sum(r["clip_guess"] in ("Birman", "Ragdoll") for r in results)
    print(f"ImageNet Siamese: {wrong} of {len(results)} look like Birman/Ragdoll")


def check_cat_source(source, guess, names, hf_breeds, hf_limit):
    """Save what CLIP sees in the photos of one cat source."""
    out = RAW_DIR / source / "clip.csv"
    results = read_csv(out) if out.exists() else []
    done = {row["path"] for row in results}
    paths = photos_to_check(source, hf_breeds, done, hf_limit)
    if not paths:
        return
    for path, g in zip(paths, guess(paths)):
        results.append({"path": short_path(path), "clip_guess": names[g]})
    write_csv(out, results)
    print(f"{source}: {len(paths)} images checked")


def short_path(path):
    """Shorten a path to breed and file name: "data/raw/.../Bengal/12.jpg" -> "Bengal/12.jpg"."""
    return f"{path.parent.name}/{path.name}"


def photos_to_check(source, hf_breeds, done, hf_limit=None):
    """List the photos of a cat source that CLIP has not checked yet."""
    by_breed = defaultdict(list)
    for path, breed in cat_source_images(source):
        excluded = label_of(breed) is None
        not_wanted = source == "hf_catbreeds" and "all" not in hf_breeds and breed.lower() not in hf_breeds
        if excluded or not_wanted or short_path(path) in done:
            continue
        by_breed[breed].append(path)

    rng = random.Random(0)
    chosen = []
    for photos in by_breed.values():
        if source == "hf_catbreeds" and hf_limit is not None:
            photos = rng.sample(photos, min(hf_limit, len(photos)))
        chosen += photos
    return chosen


def load_clip(names):
    """Load CLIP and return a function that guesses the breed in photos."""
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    # half precision needs less memory and is faster, but only works on the GPU
    precision, dtype = ("fp16", torch.float16) if device == "cuda" else ("fp32", torch.float32)
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14-quickgelu", pretrained="openai",
                                                                 device=device, precision=precision)
    tokenizer = open_clip.get_tokenizer("ViT-L-14-quickgelu")

    # CLIP turns texts and photos into numbers that can be compared
    texts = tokenizer([f"a photo of a {name}." for name in names]).to(device)
    with torch.no_grad():
        text_numbers = model.encode_text(texts)
        text_numbers /= text_numbers.norm(dim=-1, keepdim=True)

    def load(path):
        """Open a photo and prepare it for CLIP."""
        return preprocess(Image.open(path).convert("RGB"))

    def guess(paths):
        """Let CLIP guess the breed in every photo. Returns the number of the breed, e.g. 10 for Beagle."""
        guesses = []
        for i in range(0, len(paths), 64):  # 64 photos at a time, because all at once need too much memory
            with ThreadPoolExecutor() as pool:
                images = torch.stack(list(pool.map(load, paths[i:i + 64]))).to(device, dtype)
            with torch.no_grad():
                image_numbers = model.encode_image(images)
                image_numbers /= image_numbers.norm(dim=-1, keepdim=True)
            # compare every photo with every text, e.g. "a photo of a Beagle."; the most similar text wins
            similarity = image_numbers @ text_numbers.T
            guesses += similarity.argmax(dim=1).tolist()
            if i % 3200 == 0:
                print(f"  {i}/{len(paths)}", flush=True)
        return guesses
    return guess


def main(hf_breeds=(), hf_limit=None):
    """Check all sources with unreliable labels."""
    names = [c.replace("_", " ") for c in CLASSES] + OTHER  # our breeds come first, so index = class id
    guess = load_clip(names)
    if not (OI / "clip_filter.csv").exists():
        check_openimages(guess, names)
    if not SIAMESE_CSV.exists():
        check_siamese(guess, names)
    for source in CAT_SOURCES:
        check_cat_source(source, guess, names, hf_breeds, hf_limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hf", nargs="+", default=[], metavar="BREED",
                        help="also check hf_catbreeds for these breeds or: all")
    parser.add_argument("--hf-limit", type=int, metavar="N", help="check only N random hf_catbreeds photos per breed")
    args = parser.parse_args()
    main([b.lower() for b in args.hf], args.hf_limit)

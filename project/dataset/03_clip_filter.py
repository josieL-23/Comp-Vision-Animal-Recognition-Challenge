"""Check breed labels with CLIP.

    .venv\\Scripts\\python project\\dataset\\03_clip_filter.py [--hf BREED ... --hf-limit N]

Open Images: keep a photo only if CLIP's best guess is its label
  -> data/raw/openimages/clip_filter.csv (ImageID, class_id, clip_guess, keep).
ImageNet Siamese: some are long-haired colourpoints (Birman/Ragdoll); 04 drops those
  -> data/raw/imagenet_breeds/clip_siamese.csv (path, clip_guess).
Extra cat sources (CAT_SOURCES): guesses for every breed folder we use; 04 filters with them
  -> data/raw/<source>/clip.csv (path = <Breed>/<file>, clip_guess).
What is already in a CSV is not checked again. hf_catbreeds is only checked for the breeds given with --hf.
"""

import argparse
import csv
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import open_clip
import torch
from PIL import Image

from common import CAT_SOURCES, OI_DIR as OI, OI_LOG, RAW_DIR, cat_source_images
from classes import CLASSES, label_of

SIAMESE_CSV = RAW_DIR / "imagenet_breeds" / "clip_siamese.csv"

# Extra "wrong answers", so CLIP can say "this is not one of our breeds"
OTHER = ["tabby cat", "orange tabby cat", "calico cat", "black and white cat", "grey cat", "long-haired cat",
         "Egyptian Mau cat", "Russian Blue cat", "Labrador Retriever", "black Labrador", "Doberman",
         "Alaskan Malamute", "Belgian Malinois", "Great Pyrenees", "Pomeranian", "French Bulldog",
         "American Bulldog", "Basenji", "Corgi", "Foxhound", "Cocker Spaniel", "Poodle", "mixed-breed dog",
         "lion", "tiger", "lynx", "wolf", "photo without an animal"]


def filter_openimages(guess, names):
    """Write clip_filter.csv: does CLIP agree with the label of each downloaded photo?"""
    photos = []
    log = OI / OI_LOG.name
    if log.exists():
        with open(log, encoding="utf-8") as f:
            photos = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    if not photos:  # no file, so the check still runs once the photos are there
        print("Open Images: no photos downloaded yet (step 02), skipped")
        return

    results = []
    for r in photos:
        g = guess(OI / "images" / f"{r['ImageID']}.jpg")
        label = int(r["class_id"])
        results.append({"ImageID": r["ImageID"], "class_id": label, "clip_guess": names[g],
                        "keep": g == label})
    write(OI / "clip_filter.csv", results)
    print(f"Open Images: kept {sum(r['keep'] for r in results)} of {len(results)}")


def photos_to_check(source, hf_breeds, done, hf_limit=None):
    """Photos of one CAT_SOURCES dataset that still need a CLIP check. hf_catbreeds has noisy labels
    and very big, so only the requested breeds (lower case, or "all") are checked: all their photos, or
    hf_limit random ones per breed."""
    photos = [p for p, breed in cat_source_images(source)
            if label_of(breed) is not None and f"{p.parent.name}/{p.name}" not in done
            and (source != "hf_catbreeds" or "all" in hf_breeds or breed.lower() in hf_breeds)]
    if source != "hf_catbreeds" or hf_limit is None:
        return photos
    by_breed = defaultdict(list)
    for p in photos:
        by_breed[p.parent.name].append(p)
    rng = random.Random(0)
    return [p for group in by_breed.values() for p in rng.sample(group, min(hf_limit, len(group)))]


def main(hf_breeds=(), hf_limit=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Half precision on the GPU: same answers, fits in 2 GB and is much faster there
    precision, dtype = ("fp16", torch.float16) if device == "cuda" else ("fp32", torch.float32)
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14-quickgelu", pretrained="openai",
                                                                 device=device, precision=precision)
    tokenizer = open_clip.get_tokenizer("ViT-L-14-quickgelu")

    # One text per answer: our 20 breeds first (index = class id), then the extra answers
    names = [c.replace("_", " ") for c in CLASSES] + OTHER
    texts = tokenizer([f"a photo of a {n}." for n in names]).to(device)
    with torch.no_grad():
        text_feat = model.encode_text(texts)
        text_feat /= text_feat.norm(dim=-1, keepdim=True)

    def guess(path):
        """Index into names of the most similar text."""
        img = preprocess(Image.open(path).convert("RGB"))
        with torch.no_grad():
            feat = model.encode_image(img.unsqueeze(0).to(device, dtype))
            feat /= feat.norm(dim=-1, keepdim=True)
        return int((feat @ text_feat.T).argmax())

    def load(path):
        return preprocess(Image.open(path).convert("RGB"))

    if not (OI / "clip_filter.csv").exists():
        filter_openimages(guess, names)

    if not SIAMESE_CSV.exists():
        results = [{"path": p.name, "clip_guess": names[guess(p)]}
                   for p in sorted(SIAMESE_CSV.parent.glob("siamese/*.jpg"))]
        write(SIAMESE_CSV, results)
        print(f"ImageNet Siamese: {sum(r['clip_guess'] in ('Birman', 'Ragdoll') for r in results)} "
              f"of {len(results)} look like Birman/Ragdoll")

    for source in CAT_SOURCES:
        out = RAW_DIR / source / "clip.csv"
        results = []
        if out.exists():
            with open(out, encoding="utf-8") as f:
                results = list(csv.DictReader(f))
        paths = photos_to_check(source, hf_breeds, {r["path"] for r in results}, hf_limit)
        if not paths:
            continue
        for i in range(0, len(paths), 64):  # batches: up to ~26k images
            batch = paths[i:i + 64]
            with ThreadPoolExecutor() as pool:
                imgs = torch.stack(list(pool.map(load, batch))).to(device, dtype)
            with torch.no_grad():
                feat = model.encode_image(imgs)
                feat /= feat.norm(dim=-1, keepdim=True)
            for p, g in zip(batch, (feat @ text_feat.T).argmax(dim=1).tolist()):
                results.append({"path": f"{p.parent.name}/{p.name}", "clip_guess": names[g]})
            if i % 3200 == 0:
                print(f"{source}: {i}/{len(paths)}")
        write(out, results)
        print(f"{source}: {len(paths)} images checked")


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hf", nargs="+", default=[], metavar="BREED",
                        help="also check hf_catbreeds for these breeds or: all")
    parser.add_argument("--hf-limit", type=int, metavar="N", help="check only N random hf_catbreeds photos per breed")
    args = parser.parse_args()
    main([b.lower() for b in args.hf], args.hf_limit)

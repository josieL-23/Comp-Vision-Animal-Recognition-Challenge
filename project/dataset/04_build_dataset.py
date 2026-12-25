"""Build data/pets in the format inference.py reads (numbered images + labels.csv with filename,label).

Every breed gets up to PER_CLASS photos, spread evenly over its sources. That is more than the 500 train +
50 dev + 50 test crops we want: 06 drops photos where YOLO finds no animal and leaves out the spare ones.

    .venv\\Scripts\\python project\\dataset\\04_build_dataset.py
"""

import csv
import json
import random
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageOps

from common import CAT_SOURCES, DATA_DIR as DATA, RAW_DIR as RAW, TRUSTED_SOURCES, cat_source_images, openimages_rows, phash
from classes import CLASSES, LOOK_ALIKES, REJECT, label_of
OUT = DATA / "pets"

SEED = 0
PER_CLASS = 680
REJECT_OTHER = 1000        # other animals and objects (YOLO finds no animal in many of the objects)
REJECT_LOOK_ALIKES = 1300  # breeds that look like a target breed
REJECT_BREEDS = 1300       # all other cat and dog breeds
MIN_EVAL = 50  # dev and test photos per class
MAX_HASH_DISTANCE = 5  # pHash bits; at most this many different bits = duplicate
SOURCES = ["oxford", "commons", "kaggle_cats_ext", "openimages", "stanford", "tsinghua", "imagenet_dalmatian",
           "imagenet_breeds", "imagenet_other", "hf_catbreeds"]  # best first: of two duplicates the better one stays
CLASS_NAMES = [c.replace("_", " ") for c in CLASSES]  # as CLIP guesses them (03)


def read_clip(path):
    """CLIP guesses from 03: path -> guessed name."""
    with open(path, encoding="utf-8") as f:
        return {r["path"]: r["clip_guess"] for r in csv.DictReader(f)}


def clip_reason(x, colourpoint, cat_clip):
    """Why CLIP rules this image out, or None to keep it."""
    if x["source"] == "imagenet_breeds" and x["breed"] == "siamese" and x["path"].name in colourpoint:
        return "CLIP: looks like Birman/Ragdoll"
    if x["source"] in CAT_SOURCES:
        guess = cat_clip[x["source"]][f"{x['path'].parent.name}/{x['path'].name}"]
        if x["label"] == REJECT and guess in CLASS_NAMES:  # look-alike that looks like a target breed
            return f"CLIP: look-alike looks like a target breed ({guess})"
        if x["label"] != REJECT and x["source"] in TRUSTED_SOURCES:
            species = CLASS_NAMES[:10] if x["label"] < 10 else CLASS_NAMES[10:]  # 0-9 cats, 10-19 dogs
            if guess not in species:
                return f"CLIP disagrees ({guess})"
        elif x["label"] != REJECT and guess != CLASS_NAMES[x["label"]]:
            return f"CLIP disagrees ({guess})"
    return None


def collect(log):
    """Every usable image as a dict: path, source, breed, label."""
    colourpoint = {p for p, g in read_clip(RAW / "imagenet_breeds" / "clip_siamese.csv").items()
                   if g in ("Birman", "Ragdoll")}
    cat_clip = {s: read_clip(RAW / s / "clip.csv") for s in CAT_SOURCES if (RAW / s / "clip.csv").exists()}
    found = []
    for p in (RAW / "oxford" / "images").glob("*.jpg"):
        found.append((p, "oxford", p.stem.rsplit("_", 1)[0]))
    for r in openimages_rows():
        if r["keep"] == "True":  # only photos where CLIP agrees with the label
            found.append((RAW / "openimages" / "images" / f"{r['ImageID']}.jpg", "openimages",
                          CLASSES[int(r["class_id"])]))
    for p in (RAW / "stanford" / "Images").glob("*/*.jpg"):
        found.append((p, "stanford", p.parent.name.split("-", 1)[1]))
    for p in (RAW / "tsinghua" / "images").glob("*/*"):
        found.append((p, "tsinghua", p.parent.name))
    for p in (RAW / "imagenet_dalmatian").glob("*/*.jpg"):
        found.append((p, "imagenet_dalmatian", "dalmatian"))
    for p in (RAW / "imagenet_breeds").glob("*/*.jpg"):
        found.append((p, "imagenet_breeds", p.parent.name))
    for p in (RAW / "imagenet_other").glob("*/*.jpg"):  # other animals/objects -> reject
        found.append((p, "imagenet_other", p.parent.name))
    for s in cat_clip:  # sources that are downloaded and CLIP-checked (03)
        found += [(p, s, b) for p, b in cat_source_images(s) if f"{p.parent.name}/{p.name}" in cat_clip[s]]

    items = [{"path": p, "source": s, "breed": b.lower(),
              "label": REJECT if s == "imagenet_other" else label_of(b)} for p, s, b in found]
    kept = []
    for x in items:
        if x["label"] is None:
            continue
        reason = clip_reason(x, colourpoint, cat_clip)
        if reason:
            log.append({**x, "reason": reason})
        else:
            kept.append(x)
    return kept


def image_hash(path):
    """Perceptual hash of an image, or None if the file can't be read."""
    try:
        with Image.open(path) as im:
            return phash(im)
    except Exception:
        return None


def remove_duplicates(items, log):
    """Go through images best source first; skip any image too similar to one already kept
    or to a course validation image (data/validation must never leak into our data)."""
    val_paths = sorted((DATA / "validation").glob("*.jpg"))
    with Pool() as pool:
        val_hashes = pool.map(image_hash, val_paths)
        hashes = pool.map(image_hash, [x["path"] for x in items], chunksize=64)

    kept_hashes = np.zeros(len(val_hashes) + len(items), dtype=np.uint64)
    kept_hashes[:len(val_hashes)] = val_hashes
    n = len(val_hashes)  # number of hashes stored so far
    kept = []
    for x, h in zip(items, hashes):
        if h is None:
            log.append({**x, "reason": "unreadable file"})
            continue
        distances = np.bitwise_count(kept_hashes[:n] ^ np.uint64(h))
        match = int(distances.argmin())
        if distances[match] <= MAX_HASH_DISTANCE:
            reason = "copy of course validation image" if match < len(val_hashes) else "duplicate"
            log.append({**x, "reason": reason})
            continue
        kept_hashes[n] = h
        n += 1
        x["phash"] = f"{h:016x}"
        kept.append(x)
    return kept


def round_robin(items, key, rng):
    """Shuffled items, one per group (e.g. source) per round: small groups are used up, big ones fill the rest."""
    groups = defaultdict(list)
    for x in items:
        groups[x[key]].append(x)
    groups = [groups[name] for name in sorted(groups)]
    for g in groups:
        rng.shuffle(g)
    return [g[i] for i in range(max(map(len, groups), default=0)) for g in groups if i < len(g)]


def choose(items, rng, log):
    """PER_CLASS photos per breed, spread evenly over the sources, and three kinds of rejects,
    each spread evenly over its breeds or animals."""
    parts = [([x for x in items if x["label"] == label], "source", PER_CLASS) for label in range(len(CLASSES))]
    rejects = [x for x in items if x["label"] == REJECT]
    other = [x for x in rejects if x["source"] == "imagenet_other"]
    breeds = [x for x in rejects if x["source"] != "imagenet_other"]
    parts += [(other, "breed", REJECT_OTHER),
              ([x for x in breeds if x["breed"] in LOOK_ALIKES], "breed", REJECT_LOOK_ALIKES),
              ([x for x in breeds if x["breed"] not in LOOK_ALIKES], "breed", REJECT_BREEDS)]
    chosen = []
    for group, key, number in parts:
        group = round_robin(group, key, rng)
        chosen += group[:number]
        log += [{**x, "reason": "not needed (enough photos)"} for x in group[number:]]
    return chosen


def split(chosen, rng):
    """Per class: 1/12 dev, 1/12 test (at least MIN_EVAL each), rest train, so 500/50/50 plus spares."""
    by_label = defaultdict(list)
    for x in chosen:
        by_label[x["label"]].append(x)
    for group in by_label.values():
        rng.shuffle(group)
        n = max(MIN_EVAL, round(len(group) / 12))
        for i, x in enumerate(group):
            x["split"] = "dev" if i < n else "test" if i < 2 * n else "train"


def write_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_dataset(chosen, rng, log):
    """Save numbered RGB JPEGs + labels.csv per split, plus manifest, attribution and log."""
    manifest = []
    for split_name in ("train", "dev", "test"):
        rows = [x for x in chosen if x["split"] == split_name]
        rng.shuffle(rows)
        (OUT / split_name).mkdir(parents=True)
        for i, x in enumerate(rows):
            x["filename"] = f"{i:04d}.jpg"
            with Image.open(x["path"]) as im:
                ImageOps.exif_transpose(im).convert("RGB").save(OUT / split_name / x["filename"], quality=95)
            x["class"] = "reject" if x["label"] == REJECT else CLASSES[x["label"]]
            x["original_path"] = x["path"].relative_to(DATA).as_posix()
            manifest.append(x)
        write_csv(OUT / split_name / "labels.csv", rows, ["filename", "label"])

    write_csv(OUT / "manifest.csv", manifest,
              ["split", "filename", "label", "class", "source", "breed", "original_path", "phash"])
    for x in log:
        x["original_path"] = x["path"].relative_to(DATA).as_posix()
    write_csv(OUT / "changes_log.csv", log, ["original_path", "source", "breed", "label", "reason"])

    # Open Images photos are CC BY 2.0: every used photo needs its author credited
    used = [x for x in manifest if x["source"] == "openimages"]
    if used:
        with open(RAW / "openimages" / "meta" / "info.csv", encoding="utf-8") as f:
            info = {r["ImageID"]: r for r in csv.DictReader(f)}
        credits = [{"split": x["split"], "filename": x["filename"], **info[x["path"].stem]} for x in used]
        write_csv(OUT / "attribution_openimages.csv", credits,
                  ["split", "filename", "ImageID", "Author", "License", "OriginalLandingURL"])
    return manifest


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists; rename it first (nothing gets overwritten)")
    rng = random.Random(SEED)
    log = []

    items = collect(log)
    items.sort(key=lambda x: (SOURCES.index(x["source"]), str(x["path"])))
    print(f"{len(items)} candidate images, hashing ...")
    items = remove_duplicates(items, log)
    chosen = choose(items, rng, log)
    split(chosen, rng)
    manifest = write_dataset(chosen, rng, log)

    counts = Counter((x["class"], x["split"]) for x in manifest)
    print(f"{'class':<20}{'train':>6}{'dev':>5}{'test':>5}{'total':>7}")
    for name in CLASSES + ["reject"]:
        c = [counts[(name, s)] for s in ("train", "dev", "test")]
        print(f"{name:<20}{c[0]:>6}{c[1]:>5}{c[2]:>5}{sum(c):>7}" + ("   < 600" if sum(c) < 600 else ""))
    print("removed/unused:", dict(Counter(x["reason"].split(" (")[0] for x in log)))
    (OUT / "build_info.json").write_text(json.dumps(
        {"seed": SEED, "sources_best_first": SOURCES, "counts": {f"{k[0]}/{k[1]}": v for k, v in counts.items()}},
        indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

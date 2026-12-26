"""Check the dataset made by step 04 (data/pets) and make contact sheets per class.

    .venv\\Scripts\\python project\\dataset\\05_audit.py
"""

import random
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from common import DATA_DIR, phash
from classes import CLASSES, REJECT

NEAR_DUP_BITS = 5


def near_duplicates(hashes):
    """All pairs with Hamming distance <= NEAR_DUP_BITS (brute force, chunked)."""
    h = np.array(hashes, dtype=np.uint64)
    pairs = []
    for start in range(0, len(h), 500):
        block = h[start:start + 500]
        dist = np.bitwise_count(block[:, None] ^ h[None, :])
        ii, jj = np.nonzero(dist <= NEAR_DUP_BITS)
        for i, j in zip(ii + start, jj):
            if i < j:
                pairs.append((int(i), int(j), int(dist[i - start, j])))
    return pairs


def _hash_file(path):
    """phash of one file, or '' if unreadable."""
    try:
        with Image.open(path) as im:
            im.load()
            return f"{phash(im):016x}"
    except Exception:
        return ""


def audit_built(root):
    """Checks a built dataset folder independently of the build script; makes contact sheets."""
    names = dict(enumerate(CLASSES)) | {REJECT: "reject"}
    problems, rows = [], []
    for split in ("train", "dev", "test"):
        df = pd.read_csv(root / split / "labels.csv")  # same way inference.py reads it
        if list(df.columns) != ["filename", "label"]:
            problems.append(f"{split}: columns {list(df.columns)}")
        on_disk = {p.name for p in (root / split).glob("*.jpg")}
        listed = set(df.filename)
        problems += [f"{split}: listed but missing {f}" for f in sorted(listed - on_disk)]
        problems += [f"{split}: unlabelled image {f}" for f in sorted(on_disk - listed)]
        if df.filename.duplicated().any():
            problems.append(f"{split}: repeated filenames")
        bad = df[~df.label.between(-1, 19)]
        problems += [f"{split}: bad label {r.filename}={r.label}" for r in bad.itertuples()]
        for r in df.itertuples():
            rows.append({"split": split, "filename": r.filename, "label": int(r.label),
                         "path": str(root / split / r.filename)})

    print(f"hashing {len(rows)} images ...")
    val_paths = sorted((DATA_DIR / "validation").glob("*.jpg"))
    with Pool() as pool:
        hashes = pool.map(_hash_file, [r["path"] for r in rows] + [str(p) for p in val_paths], chunksize=64)
    for r, h in zip(rows, hashes):
        r["phash"] = h
        if not h:
            problems.append(f"{r['split']}/{r['filename']}: unreadable")
    allh = rows + [{"split": "course_validation", "filename": p.name, "label": None, "phash": h}
                   for p, h in zip(val_paths, hashes[len(rows):])]
    ok = [x for x in allh if x["phash"]]
    dups = Counter()
    for a, b, _ in near_duplicates([int(x["phash"], 16) for x in ok]):
        sa, sb = sorted((ok[a]["split"], ok[b]["split"]))
        if sa == sb == "course_validation":
            continue
        dups[f"{sa}<->{sb}"] += 1

    man = pd.read_csv(root / "manifest.csv")
    vt_src = man[man.split.isin(["dev", "test"])].source.value_counts().to_dict()
    lab = pd.DataFrame(rows)
    m = man.merge(lab, on=["split", "filename"], how="outer", indicator=True, suffixes=("_m", "_l"))
    if (m._merge != "both").any() or (m.label_m != m.label_l).any():
        problems.append("manifest does not match labels.csv")

    table = pd.crosstab(lab.label.map(names), lab.split, margins=True)
    print(table[["train", "dev", "test", "All"]].to_string())
    print("duplicate pairs:", dict(dups) or "none")
    print("dev/test images per source:", vt_src)
    print("problems:", problems[:20] or "none", f"({len(problems)} total)")

    # contact sheets: 20 random images per class, 5x4 grid
    out = root / "contact_sheets"
    out.mkdir(exist_ok=True)
    rng = random.Random(0)
    for label, name in sorted(names.items()):
        pick = [r for r in rows if r["label"] == label]
        pick = rng.sample(pick, min(20, len(pick)))
        sheet = Image.new("RGB", (5 * 200, 4 * 220 + 30), "white")
        d = ImageDraw.Draw(sheet)
        d.text((5, 5), f"{label} {name}  (20 random of {sum(r['label'] == label for r in rows)})", fill="black")
        for i, r in enumerate(pick):
            with Image.open(r["path"]) as im:
                im = im.convert("RGB")
                im.thumbnail((196, 196))
                x, y = (i % 5) * 200, 30 + (i // 5) * 220
                sheet.paste(im, (x + 2, y))
                d.text((x + 2, y + 200), f"{r['split']}/{r['filename']}", fill="black")
        sheet.save(out / f"{label:+03d}_{name}.jpg", quality=85)
    print(f"contact sheets in {out}")


if __name__ == "__main__":
    audit_built(DATA_DIR / "pets")

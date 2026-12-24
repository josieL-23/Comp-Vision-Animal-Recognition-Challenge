"""Read-only audits.

    .venv\\Scripts\\python project\\dataset\\06_audit.py [out_dir]          raw data + course validation
    .venv\\Scripts\\python project\\dataset\\06_audit.py --dataset <folder>  a built dataset (data/pets)

Raw audit writes images.csv, duplicates.csv, stanford_boxes.csv to out_dir (default data/audit_raw).
"""

import csv
import hashlib
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from classes import CLASS_TO_LABEL, CLASSES, REJECT
from common import CAT_SOURCES, DATA_DIR, RAW_DIR, cat_source_images, phash

NEAR_DUP_BITS = 5


def scan():
    """(path, source, breed) for every raw image on disk + the course validation set."""
    items = []
    for p in sorted((RAW_DIR / "oxford" / "images").iterdir()):
        items.append((p, "oxford", p.stem.rsplit("_", 1)[0]))
    for folder in sorted((RAW_DIR / "stanford" / "Images").iterdir()):
        for p in sorted(folder.iterdir()):
            items.append((p, "stanford", folder.name.split("-", 1)[1]))
    for p in sorted((RAW_DIR / "tsinghua" / "images").glob("*/*")):
        items.append((p, "tsinghua", p.parent.name))
    with open(RAW_DIR / "openimages" / "clip_filter.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            items.append((RAW_DIR / "openimages" / "images" / f"{r['ImageID']}.jpg", "openimages",
                          CLASSES[int(r["class_id"])]))
    for p in sorted((RAW_DIR / "imagenet_dalmatian").glob("*/*.jpg")):
        items.append((p, "imagenet_dalmatian", "dalmatian"))
    for p in sorted((RAW_DIR / "imagenet_breeds").glob("*/*.jpg")):
        items.append((p, "imagenet_breeds", p.parent.name))
    for p in sorted((RAW_DIR / "imagenet_other").glob("*/*.jpg")):
        items.append((p, "imagenet_other", p.parent.name))
    for s in CAT_SOURCES:
        items += [(p, s, b) for p, b in cat_source_images(s)]
    val ={r["filename"]: int(r["label"]) for r in csv.DictReader(open(DATA_DIR / "validation" / "labels.csv"))}
    for p in sorted((DATA_DIR / "validation").glob("*.jpg")):
        lab = val.get(p.name)
        breed = "MISSING_LABEL" if lab is None else ("reject" if lab == REJECT else CLASSES[lab].lower())
        items.append((p, "validation", breed))
    return items


def inspect(path):
    """Integrity info + hashes for one file."""
    out = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "format": "", "mode": "",
           "w": 0, "h": 0, "error": "", "phash": ""}
    try:
        with Image.open(path) as im:
            out.update(format=im.format or "", mode=im.mode, w=im.width, h=im.height)
            im.load()
            out["phash"] = f"{phash(im):016x}"
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"[:120]
    return out


def stanford_boxes():
    """Check every Stanford annotation XML: count objects, bounds, zero area."""
    rows = []
    for xml in sorted((RAW_DIR / "stanford" / "Annotation").glob("*/*")):
        root = ET.parse(xml).getroot()
        w, h = int(root.find("size/width").text), int(root.find("size/height").text)
        objs = root.findall("object")
        problems = []
        for o in objs:
            b = o.find("bndbox")
            x0, y0, x1, y1 = (int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax"))
            if x1 <= x0 or y1 <= y0:
                problems.append("zero_area")
            if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
                problems.append("outside_image")
        rows.append({"annotation": xml.relative_to(DATA_DIR).as_posix(), "breed": xml.parent.name.split("-", 1)[1],
                     "n_boxes": len(objs), "img_w": w, "img_h": h, "problems": ";".join(sorted(set(problems)))})
    return rows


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


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR / "audit_raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    items = scan()
    print(f"files: {len(items)}; hashing ...")
    with Pool() as pool:
        info = pool.map(inspect, [p for p, _, _ in items], chunksize=64)

    recs = []
    for (p, src, breed), inf in zip(items, info):
        cid = CLASS_TO_LABEL.get(breed.lower())
        recs.append({"path": p.relative_to(DATA_DIR).as_posix(), "source": src, "breed": breed,
                     "class_id": "" if cid is None else cid,
                     "split": "validation" if src == "validation" else "raw", **inf})

    # exact + near duplicates (only decodable images)
    ok = [i for i, r in enumerate(recs) if r["phash"]]
    pairs = near_duplicates([int(recs[i]["phash"], 16) for i in ok])
    dup_rows = []
    for a, b, d in pairs:
        ra, rb = recs[ok[a]], recs[ok[b]]
        kind = "exact" if ra["sha256"] == rb["sha256"] else ("phash0" if d == 0 else "near")
        dup_rows.append({"a": ra["path"], "b": rb["path"], "hamming": d, "kind": kind,
                         "a_src": ra["source"], "b_src": rb["source"], "a_breed": ra["breed"], "b_breed": rb["breed"],
                         "a_split": ra["split"], "b_split": rb["split"],
                         "label_conflict": ra["class_id"] != rb["class_id"]})

    sb = stanford_boxes()

    def write(name, rows):
        with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write("images.csv", recs)
    write("duplicates.csv", dup_rows)
    write("stanford_boxes.csv", sb)
    print(f"wrote {out_dir}")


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
    import random
    import pandas as pd
    from PIL import ImageDraw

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
    if len(sys.argv) > 2 and sys.argv[1] == "--dataset":
        audit_built(Path(sys.argv[2]))
    else:
        main()

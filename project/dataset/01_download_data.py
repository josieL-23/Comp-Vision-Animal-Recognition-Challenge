"""Download all raw photos into data/raw/ (about 10 GB). Finished parts are skipped when you run it again.
Shortcut: get_dataset.py downloads our finished dataset instead of steps 1 to 7.

    .venv\\Scripts\\python project\\dataset\\01_download_data.py
"""

import csv
import json
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from common import DALMATIAN, IMAGENET_BREEDS, IMAGENET_OTHER, RAW_DIR, ZIPS
import sources

IMAGES_PER_OTHER_CLASS = 13

# Wikimedia Commons breed categories (clean, CC-licensed); folder name -> category
COMMONS_CATEGORIES = {"Birman": "Category:Birman cats"}
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
COMMONS_SKIP_CATS = ("in art", "History of", "Art ", "drawings", "paintings", "stamps", "postcards")


def rename_retry(src, dst, tries=10):
    """Rename a just-written folder; Windows (antivirus/indexer) may hold it open for a while."""
    for attempt in range(tries):
        try:
            return src.rename(dst)
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(30)


def finished_folder(target, fill):
    """Let fill(folder) write into a temporary folder and rename it at the end, so target is always complete."""
    if target.exists():
        print(f"{target.relative_to(RAW_DIR)}: already there, skipping")
        return
    print(f"{target.relative_to(RAW_DIR)}: downloading ...", flush=True)
    partial = target.with_name(target.name + "_partial")
    partial.mkdir(parents=True, exist_ok=True)
    fill(partial)
    rename_retry(partial, target)


def download_tar(url, folder):
    """Unpack a .tar with one top folder (images/ or Images/) while it downloads."""
    def fill(partial):
        with tarfile.open(fileobj=sources.ResumingDownload(url), mode="r|*") as tar:
            for member in tar:
                if member.isfile() and member.name.startswith(folder.name + "/"):
                    member.name = member.name.split("/", 1)[1]
                    tar.extract(member, partial, filter="data")
    finished_folder(folder, fill)


def download_zip(source):
    """Download a .zip and unpack its photos to images/<breed>/<file>."""
    url, our_folder = ZIPS[source]

    def fill(partial):
        archive = partial.with_name("download.zip")
        urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                path = PurePosixPath(name)
                breed = our_folder(path.parent.name)
                if name.endswith("/") or breed is None:
                    continue
                (partial / breed).mkdir(exist_ok=True)
                (partial / breed / path.name).write_bytes(z.read(name))
        archive.unlink()
    finished_folder(RAW_DIR / source / "images", fill)


def download_imagenet_breed(breed, dataset, folder, skip_ids=frozenset()):
    """All photos of one breed, without those Stanford Dogs already has (same ImageNet ID = same photo)."""
    def fill(partial):
        for split in ("train", "validation"):
            for row, original_name, content in sources.imagenet_photos(dataset, split):
                if imagenet_id(original_name or "") not in skip_ids:
                    (partial / f"{breed}_{split}_{row:04d}.jpg").write_bytes(content)
    finished_folder(folder, fill)


def imagenet_id(filename):
    """n02099601_10.jpg or n02099601_10_n02099601.JPEG -> n02099601_10"""
    return "_".join(Path(filename).stem.split("_")[:2])


def download_imagenet_other(name, dataset):
    """The first photos of one class of other animals or objects."""
    def fill(partial):
        for row, _, content in sources.imagenet_photos(dataset, "train", range(IMAGES_PER_OTHER_CLASS)):
            (partial / f"{name}_{row:04d}.jpg").write_bytes(content)
    finished_folder(RAW_DIR / "imagenet_other" / name, fill)


def commons_get(url, pause=1.5):
    """One request to Wikimedia, slowly; waits and retries on HTTP 429 / network errors."""
    for attempt in range(6):
        time.sleep(pause)
        try:
            with sources.open_url(url) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 30 * (attempt + 1)
        except urllib.error.URLError:
            wait = 30 * (attempt + 1)
        print(f"  Commons: waiting {wait} s")
        time.sleep(wait)
    raise RuntimeError(f"Commons: giving up on {url}")


def commons_api(**params):
    return json.loads(commons_get(COMMONS_API + "?" + urllib.parse.urlencode({**params, "format": "json"})))


def commons_files(root, max_depth=3):
    """File titles in a category and its subcategories (no art/stamps/... subcategories)."""
    files, seen, queue = [], set(), [(root, 0)]
    while queue:
        cat, depth = queue.pop(0)
        if cat in seen:
            continue
        seen.add(cat)
        cont = {}
        while True:
            j = commons_api(action="query", list="categorymembers", cmtitle=cat, cmtype="file|subcat",
                            cmlimit="500", **cont)
            for m in j["query"]["categorymembers"]:
                if m["ns"] == 6 and m["title"] not in files:
                    files.append(m["title"])
                elif m["ns"] == 14 and depth < max_depth and not any(s in m["title"] for s in COMMONS_SKIP_CATS):
                    queue.append((m["title"], depth + 1))
            if "continue" not in j:
                break
            cont = {"cmcontinue": j["continue"]["cmcontinue"]}
    return files


def download_commons():
    """Photos of COMMONS_CATEGORIES as previews of at most 960 px, one at a time (Wikimedia rate limits).
    Files named as mixes are skipped. Safe to stop and run again."""
    for breed, category in COMMONS_CATEGORIES.items():
        out_dir = RAW_DIR / "commons" / "images" / breed
        if (out_dir / "sources.csv").exists():
            print(f"Commons {breed}: already in {out_dir}, skipping")
            continue
        print(f"Commons {breed}: listing {category} ...")
        titles = [t for t in commons_files(category)
                  if t.lower().endswith((".jpg", ".jpeg", ".png")) and "mix" not in t.lower()]
        print(f"Commons {breed}: {len(titles)} photos, downloading (slow on purpose) ...")
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in range(0, len(titles), 50):  # imageinfo takes up to 50 titles
            j = commons_api(action="query", prop="imageinfo", iiprop="url|size|extmetadata",
                            titles="|".join(titles[i:i + 50]))
            for page in j["query"]["pages"].values():
                info = page["imageinfo"][0]
                meta = info.get("extmetadata", {})
                name = f"{page['pageid']}{Path(urllib.parse.urlparse(info["url"]).path).suffix.lower()}"
                if not (out_dir / name).exists():
                    title = page["title"].removeprefix("File:")
                    path = f"{sources.commons_width(info['width'])}/{title}"
                    _, content = next(sources.from_commons([path]))
                    (out_dir / name).write_bytes(content)
                rows.append({"filename": f"{breed}/{name}", "title": page["title"],
                             "source_url": info["descriptionurl"],
                             "license": meta.get("LicenseShortName", {}).get("value", ""),
                             "author": meta.get("Artist", {}).get("value", "")})
            print(f"  Commons {breed}: {len(rows)}/{len(titles)}")
        # written last, so it only exists if the whole breed succeeded
        with open(out_dir / "sources.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Commons {breed}: done")


def main():
    download_tar(sources.OXFORD, RAW_DIR / "oxford" / "images")
    download_tar(sources.STANFORD, RAW_DIR / "stanford" / "Images")
    for source in ZIPS:
        download_zip(source)
    stanford_ids = {imagenet_id(p.name) for p in (RAW_DIR / "stanford" / "Images").glob("*/*.jpg")}
    for breed, dataset in IMAGENET_BREEDS.items():
        download_imagenet_breed(breed, dataset, RAW_DIR / "imagenet_breeds" / breed, stanford_ids)
    download_imagenet_breed("dalmatian", DALMATIAN, RAW_DIR / "imagenet_dalmatian" / "images")
    for name, dataset in IMAGENET_OTHER.items():
        download_imagenet_other(name, dataset)
    download_commons()


if __name__ == "__main__":
    main()

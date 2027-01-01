"""Download all raw photos into data/raw/ (about 10 GB). Finished parts are skipped when you run it again.
Shortcut: get_dataset.py downloads our finished dataset instead of steps 1 to 7.

    .venv\\Scripts\\python project\\dataset_scripts\\01_download_data.py
"""

import json
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from common import DALMATIAN, IMAGENET_BREEDS, IMAGENET_OTHER, RAW_DIR, ZIPS, rename_retry, write_csv
import sources

IMAGES_PER_OTHER_CLASS = 13

# folder name -> Wikimedia Commons category
COMMONS_CATEGORIES = {"Birman": "Category:Birman cats"}
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
COMMONS_SKIP_CATS = ("in art", "History of", "Art ", "drawings", "paintings", "stamps", "postcards")


def download_folder(target, fill):
    """Download photos into a new folder. Folders that are already complete are skipped."""
    if target.exists():
        print(f"{target.relative_to(RAW_DIR)}: already there, skipping")
        return
    print(f"{target.relative_to(RAW_DIR)}: downloading ...", flush=True)
    partial = target.with_name(target.name + "_partial")
    partial.mkdir(parents=True, exist_ok=True)
    fill(partial)
    rename_retry(partial, target)


def download_tar(url, folder):
    """Download a .tar file and unpack its photos."""
    def fill(partial):
        with tarfile.open(fileobj=sources.ResumingDownload(url), mode="r|*") as tar:
            for member in tar:
                if member.isfile() and member.name.startswith(folder.name + "/"):
                    member.name = member.name.split("/", 1)[1]
                    tar.extract(member, partial, filter="data")
    download_folder(folder, fill)


def download_zip(source):
    """Download a .zip file and sort its photos into one folder per breed."""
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
    download_folder(RAW_DIR / source / "images", fill)


def download_imagenet_breed(breed, dataset, folder, skip_ids=frozenset()):
    """Download all ImageNet photos of one breed, except the photos in skip_ids."""
    def fill(partial):
        for split in ("train", "validation"):
            for row, original_name, content in sources.imagenet_photos(dataset, split):
                if imagenet_id(original_name or "") not in skip_ids:
                    (partial / f"{breed}_{split}_{row:04d}.jpg").write_bytes(content)
    download_folder(folder, fill)


def imagenet_id(filename):
    """Get the photo ID out of an ImageNet file name: "n02099601_10_n02099601.JPEG" -> "n02099601_10"."""
    return "_".join(Path(filename).stem.split("_")[:2])


def download_imagenet_other(name, dataset):
    """Download a few photos of one other animal or object, for the reject class."""
    def fill(partial):
        for row, _, content in sources.imagenet_photos(dataset, "train", range(IMAGES_PER_OTHER_CLASS)):
            (partial / f"{name}_{row:04d}.jpg").write_bytes(content)
    download_folder(RAW_DIR / "imagenet_other" / name, fill)


def commons_get(url, pause=1.5):
    """Load one page from Wikimedia. If it fails, wait and try again."""
    for attempt in range(6):
        time.sleep(pause)
        try:
            with sources.open_url(url) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:  # 429 = too many requests, 500 and more = server problem
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 30 * (attempt + 1)
        except urllib.error.URLError:
            wait = 30 * (attempt + 1)
        print(f"  Commons: waiting {wait} s")
        time.sleep(wait)
    raise RuntimeError(f"Commons: giving up on {url}")


def commons_api(**params):
    """Ask Wikimedia for information about photos or categories."""
    return json.loads(commons_get(COMMONS_API + "?" + urllib.parse.urlencode({**params, "format": "json"})))


def commons_entries(category):
    """List everything in one Wikimedia category."""
    entries = []
    next_page = {}
    while True:
        answer = commons_api(action="query", list="categorymembers", cmtitle=category, cmtype="file|subcat",
                             cmlimit="500", **next_page)
        entries += answer["query"]["categorymembers"]
        if "continue" not in answer:
            return entries
        next_page = {"cmcontinue": answer["continue"]["cmcontinue"]}


def commons_files(root, max_depth=3):
    """List all photos in a Wikimedia category and its subcategories."""
    files = []
    visited = set()
    waiting = [(root, 0)]  # categories we still have to open, with their depth
    while waiting:
        category, depth = waiting.pop(0)
        if category in visited:
            continue
        visited.add(category)

        for entry in commons_entries(category):
            title = entry["title"]
            is_file = entry["ns"] == 6  # Wikimedia's number for files; 14 = category
            is_category = entry["ns"] == 14
            unwanted = any(word in title for word in COMMONS_SKIP_CATS)
            if is_file and title not in files:
                files.append(title)
            elif is_category and depth < max_depth and not unwanted:
                waiting.append((title, depth + 1))
    return files


def save_commons_photo(page, breed, folder):
    """Download one Wikimedia photo and return its title, author and license."""
    info = page["imageinfo"][0]
    details = info.get("extmetadata", {})
    file_type = Path(urllib.parse.urlparse(info["url"]).path).suffix.lower()
    name = f"{page['pageid']}{file_type}"

    if not (folder / name).exists():
        title = page["title"].removeprefix("File:")
        width = sources.commons_width(info["width"])
        _, content = next(sources.from_commons([f"{width}/{title}"]))
        (folder / name).write_bytes(content)

    return {"filename": f"{breed}/{name}", "title": page["title"], "source_url": info["descriptionurl"],
            "license": details.get("LicenseShortName", {}).get("value", ""),
            "author": details.get("Artist", {}).get("value", "")}


def download_commons():
    """Download the Wikimedia photos one after the other."""
    for breed, category in COMMONS_CATEGORIES.items():
        folder = RAW_DIR / "commons" / "images" / breed
        if (folder / "sources.csv").exists():
            print(f"Commons {breed}: already in {folder}, skipping")
            continue

        # only photos, and no mixed breeds
        print(f"Commons {breed}: listing {category} ...")
        titles = [title for title in commons_files(category)
                  if title.lower().endswith((".jpg", ".jpeg", ".png")) and "mix" not in title.lower()]
        print(f"Commons {breed}: {len(titles)} photos, downloading (slow on purpose) ...")

        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in range(0, len(titles), 50):  # Wikimedia answers for at most 50 photos at once
            answer = commons_api(action="query", prop="imageinfo", iiprop="url|size|extmetadata",
                                 titles="|".join(titles[i:i + 50]))
            for page in answer["query"]["pages"].values():
                rows.append(save_commons_photo(page, breed, folder))
            print(f"  Commons {breed}: {len(rows)}/{len(titles)}")

        # written last, so this file only exists if all photos are there
        write_csv(folder / "sources.csv", rows)
        print(f"Commons {breed}: done")


def main():
    """Download all sources."""
    download_tar(sources.OXFORD, RAW_DIR / "oxford" / "images")
    download_tar(sources.STANFORD, RAW_DIR / "stanford" / "Images")
    for source in ZIPS:
        download_zip(source)

    # Stanford Dogs was made from ImageNet, so skip the ImageNet photos we already have
    stanford_ids = {imagenet_id(p.name) for p in (RAW_DIR / "stanford" / "Images").glob("*/*.jpg")}
    for breed, dataset in IMAGENET_BREEDS.items():
        download_imagenet_breed(breed, dataset, RAW_DIR / "imagenet_breeds" / breed, stanford_ids)
    download_imagenet_breed("dalmatian", DALMATIAN, RAW_DIR / "imagenet_dalmatian" / "images")
    for name, dataset in IMAGENET_OTHER.items():
        download_imagenet_other(name, dataset)
    download_commons()


if __name__ == "__main__":
    main()

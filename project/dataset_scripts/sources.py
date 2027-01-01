"""Where the photos come from. Each function gets a list of paths and yields (path, file content).

Only the photos we need are downloaded where the server allows it; Oxford and Stanford are one big archive
each, which is read while it downloads and not saved.
"""

import io
import shutil
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from itertools import groupby

import fsspec
import pyarrow.parquet as parquet
from huggingface_hub import HfFileSystem
from PIL import Image

OXFORD = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz"
STANFORD = "http://vision.stanford.edu/aditya86/ImageNetDogs/images.tar"
TSINGHUA = "https://cg.cs.tsinghua.edu.cn/ThuDogs/low-resolution.zip"
KAGGLE_CATS = "https://www.kaggle.com/api/v1/datasets/download/doctrinek/oxford-iiit-cats-extended-10k"
HF_CATS = "https://huggingface.co/datasets/mus4towa/cat_breeds_dataset/resolve/main/pet_breeds.zip"
OPEN_IMAGES = "https://open-images-dataset.s3.amazonaws.com/"
COMMONS = "https://commons.wikimedia.org/wiki/Special:FilePath/"
USER_AGENT = "pet-breed-dataset/1.0 (university course project; python-urllib)"
RECONNECT_PAUSE = 5  # seconds
COMMONS_BREAK = 60  # seconds
COMMONS_WIDTHS = (960, 500, 330, 250, 120)  # standard sizes from https://w.wiki/GHai


def open_url(url, start=0):
    """Open a web address, or continue a stopped download at the byte start."""
    headers = {"User-Agent": USER_AGENT}
    if start:
        headers["Range"] = f"bytes={start}-"
    response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)
    if start and response.status != 206:  # 206 = the server really skipped them
        raise OSError(f"{url} can't continue a download")
    return response


class ResumingDownload:
    """A big file read from start to end; reconnects where it stopped if the server drops the connection."""

    def __init__(self, url, size=None):
        """Open the file on the website."""
        self.url, self.position = url, 0
        self.response = open_url(url)
        self.size = size or int(self.response.headers["Content-Length"])

    def read(self, n):
        """Read the next part. If the connection breaks, connect again."""
        failures = 0
        while self.position < self.size:
            try:
                data = self.response.read(n)
            except OSError:
                data = b""
            if data:
                self.position += len(data)
                return data
            failures += 1
            if failures > 5:
                raise OSError(f"{self.url}: connection lost at byte {self.position}")
            time.sleep(RECONNECT_PAUSE)
            try:
                self.response = open_url(self.url, self.position)
            except OSError:
                pass  # tried again in the next round
        return b""


def from_tar(url):
    """Download photos out of a .tar file."""
    def fetch(paths):
        missing = set(paths)
        with tarfile.open(fileobj=ResumingDownload(url), mode="r|*") as tar:
            for member in tar:
                if member.name in missing:
                    yield member.name, tar.extractfile(member).read()
                    missing.remove(member.name)
                    if not missing:
                        return
    return fetch


def open_zip(url):
    """Open a .zip file on a website without downloading all of it."""
    return zipfile.ZipFile(fsspec.open(url, block_size=2**18).open())


def from_zip(url):
    """Download single photos out of a .zip file."""
    def fetch(paths):
        with open_zip(url) as z:
            for path in paths:
                yield path, z.read(path)
    return fetch


def from_whole_zip(url):
    """Download a whole .zip file at once, because Kaggle blocks many small downloads."""
    def fetch(paths):
        with tempfile.TemporaryFile() as file:
            shutil.copyfileobj(ResumingDownload(url), file, 2**20)
            with zipfile.ZipFile(file) as z:
                for path in paths:
                    yield path, z.read(path)
    return fetch


def imagenet_photos(dataset, split, wanted=None):
    """Read the photos of one ImageNet class, or only the photos in wanted."""
    with HfFileSystem().open(f"datasets/{dataset}/data/{split}-00000-of-00001.parquet") as f:
        table = parquet.ParquetFile(f)
        first = 0
        for i in range(table.num_row_groups):  # a file has blocks of 100 photos; skip blocks we don't need
            rows = range(first, first + table.metadata.row_group(i).num_rows)
            first = rows.stop
            if wanted is None or any(row in rows for row in wanted):
                images = table.read_row_group(i, columns=["image"])["image"]
                for row, image in zip(rows, images):
                    if wanted is None or row in wanted:
                        image = image.as_py()
                        yield row, image["path"], image["bytes"]


def from_imagenet(paths):
    """Download ImageNet photos."""
    for dataset_split, group in groupby(sorted(paths), key=lambda p: p.rsplit("/", 1)[0]):
        dataset, split = dataset_split.rsplit("/", 1)
        wanted = {int(p.rsplit("/", 1)[1]): p for p in group}
        for row, _, content in imagenet_photos(dataset, split, wanted):
            yield wanted[row], content


def from_open_images(paths):
    """Download Open Images photos and make them smaller."""
    for path in paths:
        with open_url(OPEN_IMAGES + path) as response:
            photo = Image.open(io.BytesIO(response.read())).convert("RGB")
        photo.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        small = io.BytesIO()
        photo.save(small, "JPEG", quality=95)
        yield path, small.getvalue()


def commons_width(original_width):
    """Return the largest size we may download from Wikimedia."""
    return max(w for w in COMMONS_WIDTHS if w < original_width)


def from_commons(paths):
    """Download Wikimedia photos slowly, because Wikimedia blocks fast downloads."""
    for _ in range(10):
        blocked = []
        for path in paths:
            time.sleep(2)
            width, title = path.split("/", 1)
            try:
                with open_url(f"{COMMONS}{urllib.parse.quote(title)}?width={width}") as response:
                    content = response.read()
            except urllib.error.HTTPError as error:
                if error.code != 429:
                    raise
                blocked.append(path)
                continue
            yield path, content
        if not blocked:
            return
        print(f"commons: Wikimedia blocks {len(blocked)} photos for now, waiting {COMMONS_BREAK} s", flush=True)
        time.sleep(COMMONS_BREAK)
        paths = blocked
    raise OSError(f"Wikimedia still blocks {len(paths)} photos; try again in an hour")


# source: (function that downloads its photos, how many downloads at once with --fast)
SOURCES = {
    "oxford": (from_tar(OXFORD), 1),
    "stanford": (from_tar(STANFORD), 1),
    "tsinghua": (from_zip(TSINGHUA), 6),
    "kaggle_cats_ext": (from_whole_zip(KAGGLE_CATS), 1),
    "hf_catbreeds": (from_zip(HF_CATS), 6),
    "imagenet_breeds": (from_imagenet, 4),
    "imagenet_dalmatian": (from_imagenet, 1),
    "imagenet_other": (from_imagenet, 4),
    "openimages": (from_open_images, 6),
    "commons": (from_commons, 1),
}

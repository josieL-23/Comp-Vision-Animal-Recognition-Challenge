"""Download up to CAP Open Images photos per breed (resized to MAX_SIDE) using meta/ from 02_openimages_meta.py.

    .venv\\Scripts\\python project\\dataset\\03_openimages_download.py

Only from the official S3 mirror. Photos that are not there (http_404) are skipped: their only other
copy is on Flickr, which is slow and rate-limited, and we have enough data without them.
Safe to stop (Ctrl+C) and run again: finished images are skipped.

Output: data/raw/openimages/images/<ImageID>.jpg and data/raw/openimages/download_log_run1_s3only.csv
"""

import csv
import io
import os
import queue
import random
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict

from PIL import Image

from common import BREED_MIDS, CAT, DOG, OI_DIR, OI_LOGS

OI = OI_DIR
IMG_DIR = OI / "images"
CAP = 800
MAX_SIDE = 1024
SEED = 0
S3 = "https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg"
LOG_NAME = OI_LOGS[0]

# The network blocks bursts of requests, so go slowly
WORKERS = 1  # 2 at most; the pause is shared, so more threads do not mean more requests
PAUSE = 1.0  # seconds between two requests, plus up to JITTER
JITTER = 0.5
BACKOFF = 60  # first wait after a 429/503 (or network error); doubles each time
BACKOFF_MAX = 1800
BREAKER_IN_A_ROW = 5  # this many 429/503 in a row -> long pause
BREAKER_PAUSE = 1800
BREAKER_MAX = 3  # long pauses allowed per run; one more and the script stops
PRINT_EVERY = 50

FINAL = {"ok", "http_404", "http_410"}  # not retried when the script runs again
FIELDS = ["ImageID", "OISplit", "class_id", "box_status", "status", "orig_w", "orig_h"]


def read(name):
    with open(OI / "meta" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def candidates():
    """class_id -> list of (ImageID, OISplit, box_status); also returns skip reasons."""
    pos = defaultdict(set)  # ImageID -> positive MIDs
    split = {}
    for r in read("labels.csv"):
        if float(r["Confidence"]) == 1:
            pos[r["ImageID"]].add(r["LabelName"])
            split[r["ImageID"]] = r["OISplit"]
    boxes = defaultdict(list)
    for r in read("boxes.csv"):
        if r["LabelName"] in (CAT, DOG):
            boxes[r["ImageID"]].append(r)
    rot = {r["ImageID"]: r["Rotation"] for r in read("info.csv")}

    by_class, skipped = defaultdict(list), []
    for img, mids in pos.items():
        breeds = {BREED_MIDS[m] for m in mids if m in BREED_MIDS}
        if not breeds:
            continue
        if len(breeds) > 1:
            skipped.append((img, "", "multiple_breed_labels"))
            continue
        cid = breeds.pop()
        species = CAT if cid < 10 else DOG
        if species not in mids:
            skipped.append((img, cid, "no_species_label"))
            continue
        if rot.get(img, "") not in ("", "0", "0.0"):
            skipped.append((img, cid, "rotated"))
            continue
        bx = boxes[img]
        if len(bx) > 1:
            skipped.append((img, cid, "multiple_cat_dog_boxes"))
            continue
        if len(bx) == 1:
            b = bx[0]
            if b["LabelName"] != species:
                skipped.append((img, cid, "box_wrong_species"))
                continue
            if b["IsGroupOf"] == "1" or b["IsDepiction"] == "1":
                skipped.append((img, cid, "box_group_or_depiction"))
                continue
            by_class[cid].append((img, split[img], "oi_box"))
        else:
            by_class[cid].append((img, split[img], "needs_rebox"))
    return by_class, skipped


STOP = threading.Event()
LOCK = threading.Lock()  # guards STATE, COUNTS and the log file
STATE = {"next": 0.0, "in_a_row": 0, "breaks": 0}
COUNTS = Counter()
LOG = {}  # "file", "writer", "total", "start"


def wait_turn():
    """Wait until any thread may send the next request; False if we are stopping."""
    while not STOP.is_set():
        with LOCK:
            now = time.time()
            if now >= STATE["next"]:
                STATE["next"] = now + PAUSE + random.uniform(0, JITTER)
                return True
            delay = STATE["next"] - now
        STOP.wait(delay)  # returns early on Ctrl+C
    return False


def answered():
    """The server answered normally, so reset the 429 streak."""
    with LOCK:
        STATE["in_a_row"] = 0


def slow_down(e, why):
    """429/503 or network error: pause all threads (Retry-After or doubling backoff), long pause if it keeps happening."""
    with LOCK:
        COUNTS["429_waits"] += 1
        STATE["in_a_row"] += 1
        n = STATE["in_a_row"]
        wait = min(BACKOFF * 2 ** (n - 1), BACKOFF_MAX)
        try:
            wait = max(wait, int(e.headers["Retry-After"]))  # never shorter than the server asks
        except (AttributeError, KeyError, TypeError, ValueError):
            pass
        if n >= BREAKER_IN_A_ROW:
            STATE["in_a_row"] = 0
            STATE["breaks"] += 1
            if STATE["breaks"] > BREAKER_MAX:
                STOP.set()
                print(f"\n!!! still blocked after {BREAKER_MAX} long pauses: stopping. "
                      f"Run the script again later to continue where it stopped.\n", flush=True)
                return
            wait = max(wait, BREAKER_PAUSE)
            print(f"\n!!! {BREAKER_IN_A_ROW} blocked requests in a row ({why}): long pause "
                  f"{STATE['breaks']}/{BREAKER_MAX}, {wait // 60} min (until {time.strftime('%H:%M', time.localtime(time.time() + wait))})\n",
                  flush=True)
        else:
            print(f"  {why}: waiting {wait} s", flush=True)
        STATE["next"] = max(STATE["next"], time.time() + wait)


def fetch(item):
    """Download one image from S3, resize, save; return a log row (None if stopped before finishing)."""
    img, split, cid, box_status = item
    row = {"ImageID": img, "OISplit": split, "class_id": cid, "box_status": box_status,
           "status": "", "orig_w": "", "orig_h": ""}
    tries = 0
    while tries < 3:  # 429s do not count as tries
        if not wait_turn():
            return None
        try:
            data = urllib.request.urlopen(S3.format(split=split, id=img), timeout=60).read()
        except urllib.error.HTTPError as e:
            row["status"] = f"http_{e.code}"
            if e.code in (429, 503):
                slow_down(e, row["status"])
                continue
            answered()
            if e.code in (404, 410):  # not on S3: skipped for good
                return row
            tries += 1
            continue
        except OSError as e:  # timeout, connection reset, ... maybe the network blocking us
            row["status"] = f"error_{type(e).__name__}"
            slow_down(e, row["status"])
            tries += 1
            continue
        answered()
        try:
            im = Image.open(io.BytesIO(data))
            row["orig_w"], row["orig_h"] = im.size
            im = im.convert("RGB")
            im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
            tmp = IMG_DIR / f"{img}.part"
            im.save(tmp, "JPEG", quality=95)  # no EXIF kept
            os.replace(tmp, IMG_DIR / f"{img}.jpg")  # never leave a half-written .jpg
            row["status"] = "ok"
        except Exception as e:
            row["status"] = f"error_{type(e).__name__}"
        return row
    return row


def log_row(row):
    """Append one row to the log right away, so a crash loses nothing."""
    with LOCK:
        LOG["writer"].writerow(row)
        LOG["file"].flush()
        st = row["status"]
        COUNTS["ok" if st == "ok" else "gone" if st in ("http_404", "http_410") else "error"] += 1
        done = COUNTS["ok"] + COUNTS["gone"] + COUNTS["error"]
        if done % PRINT_EVERY == 0:
            mins = (time.time() - LOG["start"]) / 60
            print(f"  {done}/{LOG['total']}  ok {COUNTS['ok']}  not on S3 {COUNTS['gone']}  "
                  f"error {COUNTS['error']}  429 waits {COUNTS['429_waits']}  "
                  f"({done / max(mins, 1e-9):.1f}/min)", flush=True)


def work(todo):
    while not STOP.is_set():
        try:
            item = todo.get_nowait()
        except queue.Empty:
            return
        row = fetch(item)
        if row is not None:
            log_row(row)


def main():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    by_class, skipped = candidates()
    rng = random.Random(SEED)
    todo = []
    for cid in sorted(by_class):
        items = sorted(by_class[cid])
        rng.shuffle(items)
        items.sort(key=lambda x: x[2] != "oi_box")  # images with a usable box first (stable)
        todo += [(img, split, cid, st) for img, split, st in items[:CAP]]
        print(f"class {cid:2d}: {len(items)} candidates, keeping {min(len(items), CAP)}", flush=True)
    print(f"skipped before download: {len(skipped)}; selected {len(todo)}", flush=True)

    # resume: skip images on disk and images with a final status in the log
    log_path = OI / LOG_NAME
    finished = set()
    if log_path.exists():
        with open(log_path, encoding="utf-8") as f:
            finished = {r["ImageID"] for r in csv.DictReader(f) if r["status"] in FINAL}
    todo = [t for t in todo if t[0] not in finished and not (IMG_DIR / f"{t[0]}.jpg").exists()]
    rate = 60 / (PAUSE + JITTER / 2)
    print(f"to download: {len(todo)} (already done: {len(finished)}); at most {rate:.0f}/min, "
          f"about {len(todo) / rate / 60:.1f} h without 429 waits", flush=True)
    if not todo:
        return

    new = not log_path.exists() or log_path.stat().st_size == 0
    LOG["file"] = open(log_path, "a", newline="", encoding="utf-8")
    LOG["writer"] = csv.DictWriter(LOG["file"], fieldnames=FIELDS)
    if new:
        LOG["writer"].writeheader()
    LOG["total"], LOG["start"] = len(todo), time.time()

    q = queue.Queue()
    for t in todo:
        q.put(t)
    threads = [threading.Thread(target=work, args=(q,), daemon=True) for _ in range(min(WORKERS, 2))]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(1)
    except KeyboardInterrupt:
        STOP.set()
        print("\nCtrl+C: finishing the current download, then stopping (Ctrl+C again to quit now)", flush=True)
        while any(t.is_alive() for t in threads):
            time.sleep(1)
    LOG["file"].close()

    print(f"done: ok {COUNTS['ok']}  not on S3 {COUNTS['gone']}  error {COUNTS['error']}  "
          f"429 waits {COUNTS['429_waits']}", flush=True)
    if STOP.is_set() or COUNTS["error"]:
        print("not finished: run the script again to continue (errors are retried, final statuses are not)", flush=True)


if __name__ == "__main__":
    main()

# Comp-Vision-Animal-Recognition-Challenge
SEP2026WiSe

Fine-grained recognition of 20 cat and dog breeds, plus "reject" (-1) when no target breed is in the image.
The class order is fixed by the chair in `inference.py`; scripts use the same list from `dataset/classes.py`.

## Layout

```
inference.py   evaluation harness from the chair (do not change the interface)
dataset/       scripts that download the raw data and build data/pets
data/          not in git, except data/validation/
report/        the paper (CVPR template)
src/           model and training code (to come)
```

## Setup

Python 3.13 (3.15 is too new for some libraries):
```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
For a GPU, install torch/torchvision from https://pytorch.org first (see `requirements.txt`).

## Data

`data/validation/` (143 images + `labels.csv`) is the course validation set. **Never train on these images.**
The build removes any training image that is a near-copy of one of them.

Everything else is downloaded into `data/raw/` and built into `data/pets/`. Run the scripts in order;
each one can be run again and continues where it stopped.

| Step | Script | What it does |
|---|---|---|
| 1 | `dataset\01_download_data.py` | Oxford-IIIT Pet, Stanford Dogs, ImageNet (Dalmatian, target breeds, other animals/objects), web-scraped cat breeds (Hugging Face), Oxford IIIT Cats Extended-10k (Kaggle, needs your `kaggle.json` API token in the project root; it is git-ignored), Birman photos from Wikimedia Commons (slow on purpose). About 6 GB. |
| – | by hand | Tsinghua Dogs: download `low-resolution.zip` (and `low-annotations.zip`) from https://cg.cs.tsinghua.edu.cn/ThuDogs/ into `data\raw\tsinghua\`. |
| 2 | `dataset\02_openimages_meta.py` | Open Images metadata for our breeds. |
| 3 | `dataset\03_openimages_download.py` | Open Images photos from the official S3 mirror (~3,900 used). **Slow on purpose** (see below). |
| 4 | `dataset\04_clip_filter.py` | Keeps an Open Images photo only if CLIP agrees with its breed label; flags ImageNet Siamese that look like Birman/Ragdoll (GPU recommended). |
| 5 | `dataset\05_build_dataset.py` | Builds `data/pets/` (train/dev/test, up to 500 per class + 500 reject). |
| 6 | `dataset\06_audit.py --dataset data\pets` | Checks the build and makes contact sheets per class. |

Run each as `.venv\Scripts\python dataset\<script>`.

`05_build_dataset.py` never overwrites: rename an existing `data/pets/` first.
Its output is in the same format `inference.py` reads (numbered images + `labels.csv`), so you can evaluate on it directly.

### Network warning (steps 1 and 3)

Many fast HTTPS requests get the PC blocked (university network). Step 3 therefore uses one thread,
~1 s between requests and backs off on 429; a full run takes about 3 hours. The Commons part of step 1
also goes one request at a time. Don't raise the thread count; if a script stops after repeated 429s,
wait and run it again.

About 6,700 Open Images photos are not on S3 (only on Flickr). They are not downloaded: Flickr is slow and
rate-limited, and the build has enough data without them.

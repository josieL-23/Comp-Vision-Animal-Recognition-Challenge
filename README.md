# Comp-Vision-Animal-Recognition-Challenge
SEP2026WiSe

Fine-grained recognition of 20 cat and dog breeds, plus "reject" (-1) when no target breed is in the image.
The class order is fixed by the chair in `inference.py`; scripts use the same list from `project/dataset/classes.py`.

## Folder structure

```
project/
  inference.py               evaluation harness from the chair (do not change the interface)
  vgg11_style.py             first candidate CNN
  preprocessing.py           padding, resizing and augmentation
  pets_loader.py             gives the crops to the CNN in batches
  dataset/
    01_download_data.py      download the raw photos
    02_open_images.py        download the Open Images photos
    03_clip_filter.py        check the breed labels with CLIP
    04_build_dataset.py      remove bad photos and duplicates, choose and split
    05_audit.py              check the result
    06_crop_animals.py       cut out the animals with YOLO
    07_write_photo_list.py   write photos.csv
    get_dataset.py           shortcut: download the finished dataset, skips steps 1 to 7
    photos.csv               the 14,961 photos we chose: source, label, split, crop box
    classes.py, common.py, sources.py    shared by the scripts
  data/                      not in git, except validation/
    raw/                     downloaded photos (steps 1 and 2)
    pets/                    chosen photos, uncropped (step 4)
    pets_crops/              the finished dataset: train/, dev/, test/, each with labels.csv
    validation/              course validation set, never train on it
prelim_report/               the preliminary report
TODO_final_report/           the final report (CVPR template)
```

## Setup

Python 3.13 (3.15 is too new for some libraries):
```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
For a GPU, install torch/torchvision from https://pytorch.org first (see `requirements.txt`).

## Building the dataset

The numbered scripts in `project/dataset/` build the dataset from the raw photos. Run them in order, each as
`.venv\Scripts\python project\dataset\<script>`. This downloads about 10 GB, and steps 3 and 6 need a GPU to be fast.

| Step | Script | What it does |
|---|---|---|
| 1 | `01_download_data.py` | Downloads all photos of our breeds, look-alike breeds and other animals: Oxford-IIIT Pet, Stanford Dogs, Tsinghua Dogs, ImageNet, two collections of web cat photos (Kaggle, Hugging Face) and Birmans from Wikimedia Commons. |
| 2 | `02_open_images.py` | Downloads the Open Images photos of our breeds. |
| 3 | `03_clip_filter.py --hf Abyssinian Bengal Bombay British_Shorthair Maine_Coon Ragdoll Sphynx Persian Siamese Munchkin Scottish_Fold Siberian Turkish_Angora --hf-limit 400` | Checks the breed labels of the web cat photos and Open Images with CLIP. Oxford, Stanford, Tsinghua and most of ImageNet are not checked. |
| 4 | `04_build_dataset.py` | Removes wrong labels, duplicates and copies of validation photos. Picks up to 680 photos per breed, spread evenly over the sources, and 3,600 rejects, and splits them into train/dev/test: `project/data/pets/`. |
| 5 | `05_audit.py` | Checks the result and makes contact sheets per class. |
| 6 | `06_crop_animals.py` | Finds the animal with YOLO26m and saves the crop: the largest cat or dog, or if there is none, the largest other animal (YOLO calls some Samoyeds "bear"). Photos without an animal are dropped. Stops at the numbers in the table above. `inference.py` must use the same rule. |
| 7 | `07_write_photo_list.py` | Writes `photos.csv`. |

Nothing is overwritten: rename `project/data/pets/` and `project/data/pets_crops/` first.

The result is `project/data/pets_crops/`:

| | train | dev | test |
|---|---|---|---|
| each breed | 500 (Birman 461) | 50 | 50 |
| reject (other breeds, other animals, objects) | 2,500 | 250 | 250 |

### Shortcut: skip steps 1 to 7

```
.venv\Scripts\python project\dataset\get_dataset.py
```

This gives you exactly our `project/data/pets_crops/` (about 300 MB) in roughly half an hour, without a GPU. It downloads
only the 14,961 photos that steps 1 to 6 chose (listed in `project/dataset/photos.csv`) and cuts out the animals. If it
stops, run it again: it continues where it stopped. On the **university network** add `--one-at-a-time`, because many
downloads at once get the PC blocked there.

## Preprocessing and augmentation

All in `project/preprocessing.py`, so that training and inference can prepare the animals in the same way.

1. **Padding:** the YOLO crop is made square with grey bars, so the animal is never stretched.
2. **Resizing:** crops are saved with at most 256 px per side (smaller ones are not enlarged). The CNN gets 128x128 RGB,
   with pixel values scaled to [-1, 1].
3. **Augmentation:** only for training, and random every time a photo is loaded, so the CNN sees a new version in every
   epoch. Nothing extra is saved on disk.

| Augmentation | Setting |
|---|---|
| Horizontal flip | half of the photos |
| Rotation | up to 15 degrees either way, corners filled with grey |
| Zoom | a random square with 60-100% of the picture |
| Brightness and contrast | up to 30% more or less |
| Random erasing | a grey patch over 2-15% of the picture, on a quarter of the photos |

We don't change the colours or flip upside down: coat colour separates some breeds (e.g. Bombay and British Shorthair).
Dev, test and inference use only padding, resizing and scaling (`eval_transform`).

## Training with the dataset

Load it in a script inside `project/`:

```python
from pets_loader import make_loader

if __name__ == "__main__":  # needed on Windows
    for images, labels in make_loader("train"):  # images: 32x3x128x128 in [-1, 1], labels: 0..20 (20 = reject)
        ...
```

`"train"` is shuffled and augmented; `"dev"` and `"test"` are not. To look at a crop as a PIL image:
`image, label = PetCrops("project/data/pets_crops/train")[0]` (also in `pets_loader.py`).

## The course validation set

`project/data/validation/` (143 images + `labels.csv`) is for the final evaluation. **Never train on these images.**
None of our photos is a near-copy of one of them.

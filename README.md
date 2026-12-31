# Comp-Vision-Animal-Recognition-Challenge
SEP2026WiSe

Fine-grained recognition of 20 cat and dog breeds, plus "reject" (-1) when no target breed is in the image.
The class order is fixed by the chair in `inference.py`; scripts use the same list from `project/dataset_scripts/classes.py`.

## Folder structure

```
project/
  inference.py               evaluation harness from the chair (do not change the interface)
  vgg11_style.py             first candidate CNN
  preprocessing.py           padding, resizing and augmentation
  pets_loader.py             gives the crops to the CNN in batches
  dataset_scripts/           code that downloads, cleans and splits the photos
    01_download_data.py      download the raw photos
    02_open_images.py        download the Open Images photos
    03_clip_filter.py        check the breed labels with CLIP
    04_build_dataset.py      remove bad photos and duplicates, choose the photos
    05_crop_animals.py       cut out the animals with YOLO
    06_write_image_list.py   write images.csv
    07_clean_and_split.py    remove near-copies with DINOv2, then split into train/dev/test
    get_dataset.py           shortcut: download the finished dataset, skips steps 1 to 7
    images.csv               the 14,560 photos we chose: source, label, split, crop box
    classes.py, common.py, sources.py    shared by the scripts
  data/                      the photos (not in git, except final_validation/)
    raw/                     downloaded photos (steps 1 and 2)
    pets/                    chosen photos, uncropped (step 4)
    pets_crops/              the finished dataset: train/, dev/, test/, each with labels.csv
    final_validation/        course validation set, never train on it
prelim_report/               the preliminary report
TODO_final_report/           the final report (CVPR template)
```

## Setup

Python 3.13 (3.15 is too new for some libraries).

Windows:
```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
Mac and Linux:
```
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```
For a GPU, install torch/torchvision from https://pytorch.org first (see `requirements.txt`).

## Building the dataset

The numbered scripts in `project/dataset_scripts/` build the dataset from the raw photos. Run them in order. This
downloads about 10 GB, and steps 3 and 5 need a GPU to be fast.

Windows:
```
.venv\Scripts\python project\dataset_scripts\<script>
```
Mac and Linux:
```
.venv/bin/python project/dataset_scripts/<script>
```

| Step | Script | What it does |
|---|---|---|
| 1 | `01_download_data.py` | Downloads all photos of our breeds, look-alike breeds and other animals: Oxford-IIIT Pet, Stanford Dogs, Tsinghua Dogs, ImageNet, two collections of web cat photos (Kaggle, Hugging Face) and Birmans from Wikimedia Commons. |
| 2 | `02_open_images.py` | Downloads the Open Images photos of our breeds. |
| 3 | `03_clip_filter.py --hf Abyssinian Bengal Bombay British_Shorthair Maine_Coon Ragdoll Sphynx Persian Siamese Munchkin Scottish_Fold Siberian Turkish_Angora --hf-limit 400` | Checks the breed labels of the web cat photos and Open Images with CLIP. Oxford, Stanford, Tsinghua and most of ImageNet are not checked. |
| 4 | `04_build_dataset.py` | Removes wrong labels, duplicates and copies of validation photos. Picks up to 680 photos per breed, spread evenly over the sources, and 3,600 rejects: `project/data/pets/`. |
| 5 | `05_crop_animals.py` | Finds the animal with YOLO26m and saves the crop: the largest cat for a cat breed, the largest dog for a dog breed, or if there is none, the largest other animal (YOLO calls some Samoyeds "bear"). Photos without an animal are dropped. Stops at 600 crops per breed and 3,000 rejects. `inference.py` must use the same YOLO model and confidence. |
| 6 | `06_write_image_list.py` | Writes `images.csv`. |
| 7 | `07_clean_and_split.py` | Removes near-copies that pHash in step 4 misses (other crop, watermark, mirrored, photo series) from all photos, then splits the photos into train/dev/test. |

Nothing is overwritten: rename `project/data/pets/` and `project/data/pets_crops/` first.

The result is `project/data/pets_crops/`:

| | train | dev | test |
|---|---|---|---|
| each breed | 452-495 (Birman 395) | 50 | 50 |
| reject (other breeds, other animals, objects) | 2,524 | 250 | 250 |

What each set is for:

| Set | Used for |
|---|---|
| `pets_crops/train/` | the CNN learns from these photos |
| `pets_crops/dev/` | checked after every epoch, to choose the best model |
| `pets_crops/test/` | used once at the end, to evaluate the chosen model |
| `final_validation/` | from the course, final evaluation of the whole system |

**Near-copies removed:** step 7 compares all photos (also mirrored) with DINOv2. Of two photos with a similarity of 0.90 or
more, only one stays; if their labels differ, both go. This removes 352 photos. The split is
made after this, so train, dev and test share no copies.

**Wrong labels:** after step 7, we checked 162 suspicious photos by hand, corrected 53 labels and removed 48 photos.
The corrected labels are in `images.csv`.

### Shortcut: skip steps 1 to 7

Windows:
```
.venv\Scripts\python project\dataset_scripts\get_dataset.py
```
Mac and Linux:
```
.venv/bin/python project/dataset_scripts/get_dataset.py
```

This gives you exactly our `project/data/pets_crops/` (about 300 MB) without a GPU. It takes about an hour, because it
downloads one photo after the other, which networks rarely block. With `--fast` it takes about 10 minutes, but some
networks, like the university, block that many downloads at once.

If photos are missing at the end, a website has blocked the download for a while: wait a few minutes and run the script
again, it continues where it stopped. The dataset is only needed for training, not for `inference.py`.

## Preprocessing and augmentation

All in `project/preprocessing.py`, so that training and inference can prepare the animals in the same way.

1. **Padding:** the YOLO crop is made square with grey bars, so the animal is never stretched.
2. **Resizing:** crops are saved with at most 256 px per side (smaller ones are not enlarged). The CNN gets 224x224 RGB,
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
    for images, labels in make_loader("train"):  # images: 32x3x224x224 in [-1, 1], labels: 0..20 (20 = reject)
        ...
```

`"train"` is shuffled and augmented; `"dev"` and `"test"` are not. To look at a crop as a PIL image:
`image, label = PetCrops("project/data/pets_crops/train")[0]` (also in `pets_loader.py`).

## The course validation set

`project/data/final_validation/` (143 images + `labels.csv`) is for the final evaluation. **Never train on these images.**
We removed the one photo that was a near-copy of one of them (`images/Abyssinian_5.jpg`, like `0095.jpg`).

## Libraries and models from others

We did not train these ourselves. The papers and photo sources are cited in the report, and the download addresses are in
`project/dataset_scripts/sources.py`.

| Used for | GitHub |
|---|---|
| YOLO26m, finds the animals | https://github.com/ultralytics/ultralytics |
| CLIP, checks labels | https://github.com/openai/CLIP, loaded with https://github.com/mlfoundations/open_clip |
| DINOv2, finds near-copies | https://github.com/facebookresearch/dinov2, loaded with https://github.com/huggingface/pytorch-image-models |
| pHash, finds simple copies | https://github.com/JohannesBuchner/imagehash |

Our own CNNs follow the ideas of VGG and ResNet (papers cited in the report) and are trained from scratch.

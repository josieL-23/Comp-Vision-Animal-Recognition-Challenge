"""Loads the crops in data/pets_crops (made by the steps in dataset_scripts/ or by dataset_scripts/get_dataset.py) and feeds them to the CNN.

    from pets_loader import make_loader
    for images, labels in make_loader("train"):   # images: 32x3x224x224 in [-1, 1], labels: 0..20
        ...

To look at the crops as plain PIL images:  image, label = PetCrops("data/pets_crops/train")[0]
"""

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from preprocessing import eval_transform, train_transform

CROPS_DIR = Path(__file__).resolve().parent / "data" / "pets_crops"
REJECT_CLASS = 20  # the CNN can't have a class -1, so reject is its 21st output


class PetCrops(Dataset):
    """One split. data[i] = (image, label); the image is a PIL image, or a tensor if a transform is given."""

    def __init__(self, folder, transform=None):
        self.folder, self.transform = Path(folder), transform
        labels = self.folder / "labels.csv"
        if not labels.exists():
            raise FileNotFoundError(f"{labels} not found; run the steps in dataset_scripts/ or dataset_scripts/get_dataset.py first")
        with open(labels, encoding="utf-8") as f:
            self.items = [(r["filename"], int(r["label"])) for r in csv.DictReader(f)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        filename, label = self.items[i]
        with Image.open(self.folder / filename) as im:
            image = im.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, REJECT_CLASS if label == -1 else label


def make_loader(split, batch_size=32, workers=2, root=CROPS_DIR):
    """Batches of one split. "train" is shuffled and augmented; "dev" and "test" always stay the same.
    On Windows, call this from code under  if __name__ == "__main__":  (or use workers=0)."""
    train = split == "train"
    data = PetCrops(Path(root) / split, train_transform if train else eval_transform)
    return DataLoader(data, batch_size=batch_size, shuffle=train, num_workers=workers,
                      persistent_workers=workers > 0, pin_memory=torch.cuda.is_available())

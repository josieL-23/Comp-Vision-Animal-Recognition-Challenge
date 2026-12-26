"""Crop -> CNN input. Shared by building the dataset, training and inference.py,
so the CNN always sees animals prepared in the same way.

    from preprocessing import eval_transform    # dev, test, inference: always the same result
    from preprocessing import train_transform   # training: random changes every time

Both take a PIL crop of one animal (any size) and return a 3x128x128 tensor in [-1, 1].
"""

from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as F

INPUT_SIZE = 128        # CNN input in pixels (width = height)
CROP_SIZE = 256         # crops with a longer side than this are shrunk to it
GREY = (128, 128, 128)  # colour of the bars (R, G, B); becomes about 0 after normalize()

# Random changes, only used in train_transform.
# No hue change, grayscale or vertical flip: colour separates some breeds (e.g. Bombay / British Shorthair)
flip = T.RandomHorizontalFlip(p=0.5)
rotate = T.RandomRotation(degrees=15, interpolation=T.InterpolationMode.BILINEAR, fill=GREY)
zoom = T.RandomResizedCrop(INPUT_SIZE, scale=(0.6, 1.0), ratio=(1.0, 1.0))  # keeps 60-100% of the area
change_light = T.ColorJitter(brightness=0.3, contrast=0.3)
erase = T.RandomErasing(p=0.25, scale=(0.02, 0.15), value=0)  # covers a small patch with grey (0)


def square_crop(crop):
    """Shrink a large crop to CROP_SIZE and make it square with grey bars, so the animal is never stretched."""
    crop = crop.convert("RGB")

    # shrink both sides by the same factor
    longest = max(crop.size)
    if longest > CROP_SIZE:
        scale = CROP_SIZE / longest
        width = max(1, round(crop.width * scale))
        height = max(1, round(crop.height * scale))
        crop = crop.resize((width, height), Image.Resampling.LANCZOS)

    # put the crop in the middle of a grey square
    side = max(crop.size)
    square = Image.new("RGB", (side, side), GREY)
    x = (side - crop.width) // 2
    y = (side - crop.height) // 2
    square.paste(crop, (x, y))
    return square


def normalize(image):
    """PIL image -> tensor, pixel values 0..255 -> -1..1."""
    x = F.pil_to_tensor(image).float()
    return x / 127.5 - 1


def eval_transform(crop):
    """For dev, test and inference: no random changes."""
    image = square_crop(crop)
    image = F.resize(image, [INPUT_SIZE, INPUT_SIZE])
    return normalize(image)


def train_transform(crop):
    """For training: random changes every time."""
    image = square_crop(crop)
    image = flip(image)
    image = rotate(image)
    image = zoom(image)  # also resizes to INPUT_SIZE
    image = change_light(image)
    x = normalize(image)
    return erase(x)

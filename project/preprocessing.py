"""Crop -> CNN input. Shared by building the dataset, training and inference.py,
so the CNN always sees animals prepared in the same way.

    from preprocessing import eval_transform    # dev, test, inference: always the same result
    from preprocessing import train_transform   # training: random changes every time

Both take a PIL crop of one animal (any size) and return a 3x128x128 tensor in [-1, 1].
"""

from PIL import Image
from torchvision import transforms as T

INPUT_SIZE = 128        # CNN input (width = height)
CROP_SIZE = 256         # largest side of the crops saved by step 06
GREY = (128, 128, 128)  # about 0 after scaling to [-1, 1]


def square_crop(crop):
    """Make a crop square with grey bars. The animal is never stretched or enlarged."""
    crop = crop.convert("RGB")
    scale = min(1, CROP_SIZE / max(crop.size))
    if scale < 1:
        crop = crop.resize([max(1, round(side * scale)) for side in crop.size], Image.Resampling.LANCZOS)
    side = max(crop.size)
    square = Image.new("RGB", (side, side), GREY)
    square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return square


_to_tensor = [T.ToTensor(), T.Normalize(mean=[0.5] * 3, std=[0.5] * 3)]  # 0..255 -> [-1, 1]

eval_transform = T.Compose([square_crop, T.Resize((INPUT_SIZE, INPUT_SIZE)), *_to_tensor])

# No hue change, grayscale or vertical flip: colour separates some breeds (e.g. Bombay / British Shorthair)
train_transform = T.Compose([
    square_crop,
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=15, interpolation=T.InterpolationMode.BILINEAR, fill=GREY),
    T.RandomResizedCrop(INPUT_SIZE, scale=(0.6, 1.0), ratio=(1.0, 1.0)),
    T.ColorJitter(brightness=0.3, contrast=0.3),
    *_to_tensor,
    T.RandomErasing(p=0.25, scale=(0.02, 0.15), value=0),  # cover a small patch with grey
])

"""Find the animals in a photo with YOLO."""

from pathlib import Path

from ultralytics import YOLO

DETECTOR_WEIGHTS = Path(__file__).resolve().parent / "yolo26m.pt"
DETECTOR_THRESHOLD = 0.1
COCO_CAT, COCO_DOG = 15, 16  # coco class ids
DETECTOR = YOLO(DETECTOR_WEIGHTS)  # loaded only once, for all photos


def calculate_area(box):
    """Calculate how big a box is."""
    x1, y1, x2, y2 = box  # top left: (x1, y1)  bottom right: (x2, y2)
    return (x2 - x1) * (y2 - y1)


def find_animals(photo):
    """Find all cats and dogs. Return the cut out animals and how big they are."""
    result = DETECTOR(photo, conf=DETECTOR_THRESHOLD, classes=[COCO_CAT, COCO_DOG], verbose=False)[0]
    boxes = result.boxes.xyxy.tolist()

    # cut out every cat and dog
    animals = []
    areas = []
    for box in boxes:
        animals.append(photo.crop(box))
        areas.append(calculate_area(box))

    return animals, areas

"""Find the animals in a photo with YOLO."""

from ultralytics import YOLO

from inference import COCO_CAT, COCO_DOG, DETECTOR_THRESHOLD, DETECTOR_WEIGHTS


def calculate_area(box):
    """Calculate how big a box is."""
    x1, y1, x2, y2 = box  # top left: (x1, y1)  bottom right: (x2, y2)
    return (x2 - x1) * (y2 - y1)


def find_animals(photo):
    """Find all cats and dogs. Return the cut out animals and how big they are."""
    detector = YOLO(DETECTOR_WEIGHTS)
    result = detector(photo, conf=DETECTOR_THRESHOLD, classes=[COCO_CAT, COCO_DOG], verbose=False)[0]
    boxes = result.boxes.xyxy.tolist()

    # cut out every cat and dog
    animals = []
    areas = []
    for box in boxes:
        animals.append(photo.crop(box))
        areas.append(calculate_area(box))

    return animals, areas

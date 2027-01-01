"""Cut the animal out of every image in data/pets and save it as a square crop.

For a cat breed we cut out the largest cat, for a dog breed the largest dog. If YOLO finds none, we take the
largest other animal, because YOLO sometimes gets the species wrong (it calls some Samoyeds "bear").

    .venv\\Scripts\\python project\\dataset_scripts\\05_crop_animals.py

Every breed gets up to 600 crops. crops.csv has the label, the source and the box of every crop.
inference.py must use the same YOLO model and CONFIDENCE.
"""

from collections import Counter, namedtuple

from PIL import Image
from torchvision.ops import nms

from common import DATA_DIR, read_csv, rename_retry, write_csv
from classes import REJECT

from preprocessing import square_crop

PHOTOS = DATA_DIR / "pets"
CROPS = DATA_DIR / "pets_crops"
# the animals YOLO knows, with their numbers
COCO_ANIMALS = {14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow", 20: "elephant",
                21: "bear", 22: "zebra", 23: "giraffe"}
CONFIDENCE = 0.1  # YOLO only needs to be 10% sure, so it misses few animals
SAME_BOX = 0.9  # two boxes that overlap by 90% are the same animal
WANTED = 600  # crops per breed: 500 for train, 50 for dev, 50 for test
WANTED_REJECT = 3000

Detection = namedtuple("Detection", "box confidence species")  # box = (x1, y1, x2, y2)


def yolo_detector():
    """Load YOLO and return a function that finds the animals in a photo."""
    from ultralytics import YOLO
    model = YOLO("yolo26m.pt")

    def detect(image):
        """Find all animals in one photo."""
        boxes = model(image, conf=CONFIDENCE, classes=list(COCO_ANIMALS), verbose=False)[0].boxes
        # YOLO sometimes calls the same animal "cat" and "dog"; keep only the name it is more sure about
        boxes = boxes[nms(boxes.xyxy, boxes.conf, SAME_BOX)]
        return [Detection(tuple(box), confidence, COCO_ANIMALS[int(species)]) for box, confidence, species
                in zip(boxes.xyxy.round().int().tolist(), boxes.conf.tolist(), boxes.cls.tolist())]
    return detect


def area(detection):
    """Calculate how big a box is."""
    x1, y1, x2, y2 = detection.box
    return (x2 - x1) * (y2 - y1)


def largest_animal(detections, label):
    """Return the largest cat for a cat breed, or the largest dog for a dog breed."""
    usable = []
    for d in detections:
        x1, y1, x2, y2 = d.box
        if x2 - x1 >= 1 and y2 - y1 >= 1:  # skip empty boxes
            usable.append(d)

    if label == REJECT:
        right_species = []
    elif label < 10:  # 0-9 are cat breeds, 10-19 are dog breeds
        right_species = [d for d in usable if d.species == "cat"]
    else:
        right_species = [d for d in usable if d.species == "dog"]

    # YOLO sometimes gets the species wrong, so without a match we take any cat or dog, then any animal
    pets = [d for d in usable if d.species in ("cat", "dog")]
    return max(right_species or pets or usable, key=area, default=None)


def crop_photos(detector):
    """Cut out the animal of every photo, until every breed has enough."""
    unfinished = CROPS.with_name("pets_crops_unfinished")
    if CROPS.exists() or unfinished.exists():
        raise SystemExit(f"rename or delete {CROPS} and {unfinished} first (nothing gets overwritten)")
    unfinished.mkdir()

    photos = read_csv(PHOTOS / "images.csv")
    crops = []
    count = Counter()  # crops per breed so far
    for i, photo in enumerate(photos):
        if i % 500 == 0:
            print(f"{i}/{len(photos)}", flush=True)
        label = int(photo["label"])
        if count[label] == (WANTED_REJECT if label == REJECT else WANTED):
            continue
        with Image.open(PHOTOS / photo["filename"]) as im:
            image = im.convert("RGB")
        animal = largest_animal(detector(image), label)
        if animal is None:
            continue
        photo["x1"], photo["y1"], photo["x2"], photo["y2"] = animal.box
        square_crop(image.crop(animal.box)).save(unfinished / photo["filename"], quality=95)
        crops.append(photo)
        count[label] += 1

    write_csv(unfinished / "crops.csv", crops)
    rename_retry(unfinished, CROPS)
    print(f"{len(crops)} crops saved in {CROPS}")


if __name__ == "__main__":
    crop_photos(yolo_detector())

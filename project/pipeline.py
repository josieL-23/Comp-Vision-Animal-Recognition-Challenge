"""Run our whole pipeline on a folder of photos: YOLO finds the animals, our CNN predicts the breed,
the heatmaps explain why. At the end, we see the accuracy.

<<<<<<< HEAD
    Windows:    .venv\\Scripts\\python project\\pipeline.py
    Mac/Linux:  .venv/bin/python project/pipeline.py
=======
    Mac and Linux:  .venv/bin/python project/pipeline.py
    Windows:        .venv\\Scripts\\python project\\pipeline.py
>>>>>>> efa786ad164243f4f417261af90b7f1bf0bd6692

The training is not part of this file: run train.py first, it saves the trained CNN in project/runs/.
"""

import pandas as pd
from PIL import Image

from classifier import classify, load_cnn
from detector import find_animals
from inference import CLASSES, PROJECT_DIR, REJECT
from xai import explain

FINAL_VALIDATION = PROJECT_DIR / "data" / "final_validation"  # the photos from the instructors
TEST_SET = PROJECT_DIR / "data" / "pets_crops" / "test"  # our own test set,


def breed_name(label):
    """Turn a class number into the name of the breed."""
    if label == REJECT:
        return "reject"
    return CLASSES[label]


def run_pipeline(model, photos=FINAL_VALIDATION, number_of_photos=None, number_of_heatmaps=3):
    """Run the whole pipeline on a folder of photos.

    model: the CNN to use, "vgg11", "vgg16" or "resnet18"
    photos: folder with the photos and their labels.csv, default: the photos from the instructors
    number_of_photos: how many photos to use, None = all
    number_of_heatmaps: for how many animals to show the heatmaps, 0 = none
    """
    table = pd.read_csv(photos / "labels.csv")[:number_of_photos]
    cnn = load_cnn(model)
    correct = 0
    heatmaps = 0

    for i in range(len(table)):
        filename = table["filename"][i]
        true_label = table["label"][i]  # the correct answer
        photo = Image.open(photos / filename).convert("RGB")

        # 1. YOLO finds the animals
        animals, areas = find_animals(photo)

        # 2. our CNN predicts the breed
        animal, label = classify(cnn, animals, areas)
        print(f"{filename}: predicted {breed_name(label)}, correct is {breed_name(true_label)}")
        if label == true_label:
            correct += 1

        # 3. the heatmaps show why (not for reject)
        if label != REJECT and heatmaps < number_of_heatmaps:
            explain(cnn, animal, label)
            heatmaps += 1

    # 4. the final result
    # TODO: call the functions from evaluation.py here once they are ready (precision, recall, F1-score)
    print(f"Accuracy: {correct} of {len(table)} photos correct = {correct / len(table):.4f}")


if __name__ == "__main__":
    run_pipeline("vgg16")

"""Run our whole pipeline on a folder of photos: YOLO finds the animals, our CNN predicts the breed,
the heatmaps explain why. At the end, we see the accuracy.

    .venv/bin/python project/pipeline.py

The training is not part of this file: run train.py first, it saves the trained CNN in project/runs/.
"""

import pandas as pd
from PIL import Image

from classifier import classify, load_cnn
from detector import find_animals
from inference import CLASSES, PROJECT_DIR, REJECT
from xai import explain, last_conv_layer

PHOTOS = PROJECT_DIR / "data" / "final_validation"  # folder with the photos and their labels.csv
NUMBER_OF_PHOTOS = None  # how many photos to use, None = all
NUMBER_OF_HEATMAPS = 3  # for how many animals to show the heatmaps, 0 = none
MODEL = "vgg16"  # the CNN you want to use: "vgg11", "vgg16" or "resnet18"


def breed_name(label):
    """Turn a class number into the name of the breed."""
    if label == REJECT:
        return "reject"
    return CLASSES[label]


def main():
    """Run the whole pipeline."""
    table = pd.read_csv(PHOTOS / "labels.csv")[:NUMBER_OF_PHOTOS]
    cnn = load_cnn(MODEL)
    correct = 0
    heatmaps = 0

    for i in range(len(table)):
        filename = table["filename"][i]
        true_label = table["label"][i]  # the correct answer
        photo = Image.open(PHOTOS / filename).convert("RGB")

        # 1. YOLO finds the animals
        animals, areas = find_animals(photo)

        # 2. our CNN predicts the breed
        animal, label = classify(cnn, animals, areas)
        print(f"{filename}: predicted {breed_name(label)}, correct is {breed_name(true_label)}")
        if label == true_label:
            correct += 1

        # 3. the heatmaps show why (not for reject)
        if label != REJECT and heatmaps < NUMBER_OF_HEATMAPS:
            explain(cnn, animal, last_conv_layer(cnn), label)
            heatmaps += 1

    # 4. the final result
    # TODO: call the functions from evaluation.py here once they are ready (precision, recall, F1-score)
    print(f"Accuracy: {correct} of {len(table)} photos correct = {correct / len(table):.4f}")


if __name__ == "__main__":
    main()

"""Evaluation harness for the Fine-grained Animal Recognition project.

We run this script on the held-out test set, so do not change the interface.
Implement your solution as the `Model` below: an `nn.Module` whose `forward`
takes a PIL image and returns a predicted class index, an integer in
{-1, 0, ..., 19}, where -1 means "reject", i.e. no target species is present.
Inside `forward` you are free to do anything you like: run an off-the-shelf
detector, find bounding boxes, crop the largest animal, classify the crop,
decide when to return -1, and so on.

The script reads `labels.csv` from the image folder, with columns
`filename,label`, where `label` is the integer class
index from CLASSES (or -1 for confounders / images with no target species). 
The images themselves are a flat, numbered set (0001.jpg, 0002.jpg, ...) sitting
next to `labels.csv`. The script runs your model on every image and prints the 
standard classification metrics.

    python inference.py --image-folder <folder>
"""

import argparse
import random
from pathlib import Path


import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm
from ultralytics import YOLO

from preprocessing import eval_transform
from vgg11_style import VGG11Style
from vgg16_style import VGG16Style
from resnet18_style import ResNet18Style

REJECT = -1

# Official class mapping fixed by the chair (index -> species). Train your
# classifier against this exact order so your labels match our evaluation.
CLASSES = [
    "Abyssinian",         #  0
    "Bengal",             #  1
    "Birman",             #  2
    "Bombay",             #  3
    "British_Shorthair",  #  4
    "Maine_Coon",         #  5
    "Ragdoll",            #  6
    "Sphynx",             #  7
    "Persian",            #  8
    "Siamese",            #  9
    "Beagle",             # 10
    "Pug",                # 11
    "Boxer",              # 12
    "Shiba_Inu",          # 13
    "Samoyed",            # 14
    "Golden_Retriever",   # 15
    "German_Shepherd",    # 16
    "Siberian_Husky",     # 17
    "Dalmatian",          # 18
    "Rottweiler",         # 19
]

NUM_CLASSES = len(CLASSES)
COCO_CAT, COCO_DOG = 15, 16  # coco class ids
DETECTOR_THRESHOLD = 0.1
REJECT_CLASS = 20 

PROJECT_DIR = Path(__file__).resolve().parent
DETECTOR_WEIGHTS = PROJECT_DIR / "yolo26m.pt"  
MODELS = {"vgg11": VGG11Style, "vgg16": VGG16Style, "resnet18": ResNet18Style}
MODEL = "vgg16"  # the model to use: "vgg11" or "vgg16" or "resnet18"
CNN_WEIGHTS = PROJECT_DIR / "runs" / f"{MODEL}_best.pt"  # made by train.py

class Model(nn.Module):     
  
    def __init__(self):
        super().__init__()
       
        self.detect = YOLO(DETECTOR_WEIGHTS).predict
        self.cnn = MODELS[MODEL]()
        self.cnn.load_state_dict(torch.load(CNN_WEIGHTS, map_location="cpu"))
        self.cnn.eval()

    # param: forward takes a PIL image
    # return: predicted class index
    def forward(self, image: Image.Image) -> int:
        # 1. detect cats and dogs
        result = self.detect(image, conf=DETECTOR_THRESHOLD, classes=[COCO_CAT, COCO_DOG], verbose=False)[0]
        boxes = result.boxes.xyxy.tolist()

        # 2. no cat or dog found -> reject
        if len(boxes) == 0:
            return REJECT

        # 3. cut out every cat and dog and prepare it for the cnn
        crops = []
        areas = []
        for box in boxes :
            x1, y1, x2, y2 = box  # top left : (x1,y1)  bottom-right : (x2,y2)
            crop = image.crop((x1,y1,x2,y2))
            crop = eval_transform(crop)
            crops.append(crop) 
            area =  (x2 - x1) * (y2 - y1)  
            areas.append(area)
           
        crops = torch.stack(crops)  # list of tensors -> one tensor  with all the crops 

        # 4. the cnn gives one label per crop
        scores = self.cnn(crops)
        labels = scores.argmax(dim=1).tolist() 

        # 5. the largest animal of a target breed wins; if there is none -> reject
        largest_area = 0
        prediction = REJECT
        for i in range (len(labels)):
            if labels[i] == REJECT_CLASS: 
                continue
            if areas[i]> largest_area :
                prediction = labels[i]
                largest_area = areas[i]

        return prediction


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-folder", type=Path, default="images")
    args = parser.parse_args()

    df = pd.read_csv(args.image_folder / "labels.csv")
    model = Model().eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for filename, label in tqdm(zip(df["filename"], df["label"]), total=len(df)):
            image = Image.open(args.image_folder / filename).convert("RGB")
            pred = model(image)
            y_true.append(int(label))
            y_pred.append(int(pred))

    labels = [REJECT] + list(range(NUM_CLASSES))
    target_names = ["reject(-1)"] + CLASSES
    print(f"\nAccuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(classification_report(y_true, y_pred, labels=labels,
                                target_names=target_names, digits=3,
                                zero_division=0))
    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_true, y_pred, labels=labels))

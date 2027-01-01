"""Predict the breed of an animal with our trained CNN."""

from pathlib import Path

import torch

from preprocessing import eval_transform
from resnet18_style import ResNet18Style
from vgg11_style import VGG11Style
from vgg16_style import VGG16Style

MODELS = {"vgg11": VGG11Style, "vgg16": VGG16Style, "resnet18": ResNet18Style}
PROJECT_DIR = Path(__file__).resolve().parent
REJECT_CLASS = 20  # reject inside the cnn
REJECT = -1  # reject in our final answer


def load_cnn(name):
    """Load one trained CNN: "vgg11", "vgg16" or "resnet18"."""
    cnn = MODELS[name]()
    weights = PROJECT_DIR / "runs" / f"{name}_best.pt"  # get the best weights of all epochs 
    if weights.exists():
        cnn.load_state_dict(torch.load(weights, map_location="cpu")) # load teh weights
    else:
        print(f"NOTE: {weights.name} not found. CNN is not trained")
    return cnn


def predict(model,image):
        model.eval() # using the fixed paparemeter while training 
        with torch.no_grad():
                prediction = model(image)
        return  prediction.argmax(dim=1).item() 


def classify(cnn, animals, areas):
    """The CNN predicts the breed of every animal. We keep the largest one that is not reject."""
    largest_area = 0
    largest_animal = None
    prediction = REJECT
    for i in range(len(animals)):
        batch = eval_transform(animals[i]).unsqueeze(0)  # the cnn expects a batch, here with one image
        label = predict(cnn, batch)
        if label == REJECT_CLASS:
            continue
        if areas[i] > largest_area:
            prediction = label
            largest_animal = animals[i]
            largest_area = areas[i]

    return largest_animal, prediction

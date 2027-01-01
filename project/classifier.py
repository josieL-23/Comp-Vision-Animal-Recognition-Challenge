"""Predict the breed of an animal with our trained CNN."""

import torch

from inference import MODELS, PROJECT_DIR, REJECT, REJECT_CLASS
from preprocessing import eval_transform
from xai import predict


def load_cnn(name):
    """Load one trained CNN: "vgg11", "vgg16" or "resnet18"."""
    cnn = MODELS[name]()
    weights = PROJECT_DIR / "runs" / f"{name}_best.pt"  # get the best weights of all epochs 
    if weights.exists():
        cnn.load_state_dict(torch.load(weights, map_location="cpu")) # load teh weights
    else:
        print(f"NOTE: {weights.name} not found. CNN is not trained")
    return cnn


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

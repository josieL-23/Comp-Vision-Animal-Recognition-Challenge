"""Train one candidate CNN from scratch. 
All candidates use the same settings, so the comparison is fair.

First check that the model can learn at all (it must memorize 50 images):
    Windows:    .venv\\Scripts\\python project\\train.py --model vgg16 --overfit
    Mac/Linux:  .venv/bin/python project/train.py --model vgg16 --overfit

Then train it for real:
    Windows:    .venv\\Scripts\\python project\\train.py --model vgg16
    Mac/Linux:  .venv/bin/python project/train.py --model vgg16

Output in project/runs/:
    <model>_best.pt   the weights of the epoch with the best macro-F1 
                      on the development set
    <model>_log.csv   loss, macro-F1 and learning rate of every epoch, 
                      for the plots in the report
"""

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Subset

from pets_loader import CROPS_DIR, PetCrops, make_loader
from preprocessing import eval_transform
from vgg11_style import VGG11Style
from vgg16_style import VGG16Style
from resnet18_style import ResNet18Style

MODELS = {"vgg11": VGG11Style, "vgg16": VGG16Style, "resnet18": ResNet18Style} 
RUNS_DIR = Path(__file__).resolve().parent / "runs"
NUM_CLASSES = 21  # 20 breeds + reject

# The settings from our report (section Training Strategy)
BATCH_SIZE = 32
LEARNING_RATE = 0.01
MOMENTUM = 0.9
MAX_EPOCHS = 100
LR_PATIENCE = 5     # epochs without improvement before the learning rate is divided by 10
STOP_PATIENCE = 12  # epochs without improvement before training stops
SEED = 0


def set_seed(seed):
    """Same random numbers in every run, so results can be repeated (almost exactly, on a GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device():
    """The fastest device available: NVIDIA GPU, then Mac GPU, then Intel GPU, then CPU."""
    if torch.cuda.is_available():
        return "cuda"  # NVIDIA GPU
    if torch.backends.mps.is_available():
        return "mps"   # Mac GPU (Apple's Metal)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"   # Intel GPU
    return "cpu"


def train_one_epoch(model, loader, loss_function, optimizer, device):
    """Show the model every training image once. Returns the average loss."""
    model.train()  # batch norm uses the statistics of the current batch
    total_loss, total_images = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()                  # 1. forget the gradients of the last batch
        scores = model(images)                 # 2. forward pass: 21 scores per image
        loss = loss_function(scores, labels)   # 3. how wrong are the scores?
        loss.backward()                        # 4. backpropagation: gradient of every weight
        optimizer.step()                       # 5. change the weights a little

        total_loss += loss.item() * len(labels)
        total_images += len(labels)
    return total_loss / total_images


@torch.no_grad()  # no gradients needed: we only measure here
def evaluate(model, loader, loss_function, device):
    """Returns the average loss, the accuracy and the macro-F1 on one split."""
    model.eval()  # batch norm uses the statistics it learned during training
    total_loss = 0.0
    y_true, y_pred = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        scores = model(images)
        total_loss += loss_function(scores, labels).item() * len(labels)
        y_true += labels.tolist()
        y_pred += scores.argmax(dim=1).tolist()
    macro_f1 = f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0)
    return total_loss / len(y_true), accuracy_score(y_true, y_pred), macro_f1


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)


def overfit(name, model, loss_function, device):
    """Quick test for bugs: a working model and training loop must be able to memorize 50 images."""
    data = PetCrops(CROPS_DIR / "train", eval_transform)  # no augmentation: the images must stay the same
    chosen = random.sample(range(len(data)), 50)
    loader = DataLoader(Subset(data, chosen), batch_size=10, shuffle=True)
    optimizer = make_optimizer(model)
    for epoch in range(1, 101):
        loss = train_one_epoch(model, loader, loss_function, optimizer, device)
        _, accuracy, _ = evaluate(model, loader, loss_function, device)
        if epoch % 5 == 0 or accuracy == 1:
            print(f"epoch {epoch:3d}  loss {loss:.3f}  accuracy on the 50 images {accuracy:.0%}", flush=True)
        if accuracy == 1:
            print(f"OK: {name} memorized all 50 images")
            return
    print(f"PROBLEM: {name} could not memorize 50 images, look for a bug before the real training")


def report_epoch(log_path, epoch, train_loss, dev_loss, dev_accuracy, dev_f1, lr, seconds, improved):
    """Show the results of one epoch in the terminal and add them to the CSV log."""
    print(f"epoch {epoch:3d}  train loss {train_loss:.3f}  dev loss {dev_loss:.3f}  "
          f"dev accuracy {dev_accuracy:.3f}  dev macro-F1 {dev_f1:.3f}  lr {lr:g}  {seconds:.0f} s"
          + ("  <- best so far" if improved else ""), flush=True)
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([epoch, f"{train_loss:.4f}", f"{dev_loss:.4f}", f"{dev_accuracy:.4f}",
                                f"{dev_f1:.4f}", f"{lr:g}", f"{seconds:.0f}"])


def train(name, model, loss_function, device, max_epochs, workers):
    """The real training. Keeps the weights of the best epoch."""
    train_loader = make_loader("train", BATCH_SIZE, workers)
    dev_loader = make_loader("dev", BATCH_SIZE, workers)
    optimizer = make_optimizer(model)
    # PyTorch waits for MORE than `patience` bad epochs, so 4 means: divide by 10 at the 5th bad epoch
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.1, patience=LR_PATIENCE - 1, threshold=0)

    RUNS_DIR.mkdir(exist_ok=True)
    weights_path = RUNS_DIR / f"{name}_best.pt"
    log_path = RUNS_DIR / f"{name}_log.csv"
    if weights_path.exists() or log_path.exists():
        raise SystemExit(f"{name} was already trained; rename {weights_path} and {log_path.name} first")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "dev_loss", "dev_accuracy", "dev_macro_f1", "lr", "seconds"])

    best_f1, best_epoch = -1.0, 0
    for epoch in range(1, max_epochs + 1):
        start = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_loss = train_one_epoch(model, train_loader, loss_function, optimizer, device)
        dev_loss, dev_accuracy, dev_f1 = evaluate(model, dev_loader, loss_function, device)
        seconds = time.time() - start

        improved = dev_f1 > best_f1
        if improved:
            best_f1, best_epoch = dev_f1, epoch
            torch.save(model.state_dict(), weights_path)

        report_epoch(log_path, epoch, train_loss, dev_loss, dev_accuracy, dev_f1, lr, seconds, improved)

        scheduler.step(dev_f1)
        if epoch - best_epoch >= STOP_PATIENCE:
            print(f"no improvement for {STOP_PATIENCE} epochs, stopping")
            break
    print(f"best dev macro-F1: {best_f1:.3f} (epoch {best_epoch}), weights in {weights_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--overfit", action="store_true", help="only test that the model can memorize 50 images")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS, help="maximum number of epochs")
    parser.add_argument("--workers", type=int, default=2, help="processes that load images")
    args = parser.parse_args()

    set_seed(SEED)
    device = pick_device()
    model = MODELS[args.model]().to(device)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"{args.model}: {parameters:,} parameters, training on {device}")
    if device == "cpu":
        print("WARNING: no GPU found, the real training will be very slow")

    loss_function = nn.CrossEntropyLoss()  # softmax + cross-entropy
    if args.overfit:
        overfit(args.model, model, loss_function, device)
    else:
        train(args.model, model, loss_function, device, args.epochs, args.workers)


if __name__ == "__main__":  # needed on Windows
    main()

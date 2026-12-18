# Comp-Vision-Animal-Recognition-Challenge
SEP2026WiSe

## Getting the data

The validation set (143 images + `labels.csv`) is already in `project/data/validation/`. Never train on these images.

The training images are not in git. Everyone downloads them into `project/data/` with these steps:

1. Create a Python 3.13 environment (3.15 is too new for some libraries):
   ```
   py -3.13 -m venv .venv
   .venv\Scripts\python -m pip install datasets pillow
   ```

2. Download the training data (about 1.8 GB; if it stops, run it again and it continues):
   ```
   .venv\Scripts\python project\dataset\download_data.py
   ```
   It prints the image counts at the end so you can check the download is complete.

3. Check the labels:
   ```
   .venv\Scripts\python project\dataset\build_dataset.py
   ```
   It prints how many images each class has.

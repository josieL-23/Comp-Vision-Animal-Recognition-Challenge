"""Class list shared by all scripts. Order = CLASSES in inference.py (fixed by the chair)."""

import ast
from pathlib import Path

REJECT = -1  # no target species in the image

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

# lower-case name -> label, e.g. "golden_retriever" -> 15
CLASS_TO_LABEL = {name.lower(): label for label, name in enumerate(CLASSES)}

# Non-target breeds that look like a target breed: 04 takes extra many of them as rejects
LOOK_ALIKES = {
    "egyptian_mau",        # Bengal, Abyssinian
    "russian_blue",        # Bombay, British Shorthair
    "american_bulldog",    # Boxer, Pug
    "great_pyrenees",      # Samoyed
    "keeshond",            # Samoyed
    "pomeranian",          # Samoyed
    "malamute",            # Siberian Husky
    "malinois",            # German Shepherd
    "labrador_retriever",  # Golden Retriever
    "doberman",            # Rottweiler
    "french_bulldog",      # Pug, Boxer
    "bull_mastiff",        # Pug, Boxer
    "basenji",             # Shiba Inu
    "pembroke",            # Shiba Inu
}

# Can't be told apart from a target breed by eye, so they would only confuse the CNN: never used
EXCLUDED = {
    "eskimo_dog",          # Siberian Husky
    "exotic_shorthair",    # Persian with short hair
}


def label_of(breed):
    """Breed name -> 0..19, REJECT (any other breed) or None (EXCLUDED)."""
    breed = breed.lower()
    if breed in CLASS_TO_LABEL:
        return CLASS_TO_LABEL[breed]
    return None if breed in EXCLUDED else REJECT


def _check_inference_order():
    """Fail early if this list ever drifts from inference.py."""
    source = (Path(__file__).resolve().parent.parent / "inference.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "CLASSES":
            if ast.literal_eval(node.value) != CLASSES:
                raise RuntimeError("dataset/classes.py CLASSES differs from inference.py")
            return


_check_inference_order()

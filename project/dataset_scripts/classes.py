"""Class list shared by all scripts. Order = CLASSES in inference.py (fixed by the chair)."""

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

# Look the same as a target breed, so we never use them
EXCLUDED = {
    "eskimo_dog",          # Siberian Husky
    "exotic_shorthair",    # Persian with short hair
}


def label_of(breed):
    """Return the label of a breed: 0-19 for our breeds, -1 for reject, None for breeds we never use."""
    breed = breed.lower()
    if breed in CLASS_TO_LABEL:
        return CLASS_TO_LABEL[breed]
    return None if breed in EXCLUDED else REJECT

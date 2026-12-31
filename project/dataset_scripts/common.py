"""Folders, lists and functions that several dataset scripts need."""

import csv
import sys
import time
from pathlib import Path

import imagehash
from PIL import Image

import sources
from classes import CLASS_TO_LABEL

DATASET_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DATASET_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
OI_DIR = RAW_DIR / "openimages"
sys.path.append(str(PROJECT_DIR))  # so that the scripts can import preprocessing.py


def tsinghua_folder(name):
    """Change a Tsinghua folder name into our breed name: "1043-n000001-Shiba_Dog" -> "shiba_inu"."""
    breed = name.split("-", 2)[-1].lower()
    if breed == "shiba_dog":
        breed = "shiba_inu"
    if breed in CLASS_TO_LABEL:
        return breed
    return None


# Open Images uses a code instead of the breed name. The number is our class number.
BREED_MIDS = {
    "/m/09747c": 0,     # Abyssinian
    "/m/0gzxy": 1,      # Bengal
    "/m/012ltm": 2,     # Birman
    "/m/02zfy2": 3,     # Bombay
    "/m/0cb37": 4,      # British_Shorthair
    "/m/0j60j": 5,      # Maine_Coon
    "/m/02w7c7": 6,     # Ragdoll
    "/m/0h5fb": 7,      # Sphynx
    "/m/0j46v": 8,      # Persian
    "/m/0g_3r": 9,      # Siamese
    "/m/01dj7": 10,     # Beagle
    "/m/016wkx": 11,    # Pug
    "/m/01llgk": 12,    # Boxer
    "/m/077hh": 13,     # Shiba_Inu
    "/m/017lg8": 14,    # Samoyed
    "/m/01t032": 15,    # Golden_Retriever
    "/m/0km5c": 16,     # German_Shepherd
    "/m/071jj": 17,     # Siberian_Husky
    "/m/02rjc05": 18,   # Dalmatian
    "/m/01nw62": 19,    # Rottweiler
}
CAT, DOG = "/m/01yrx", "/m/0bt9lr"  # their codes for "cat" and "dog"

# Sources that are one .zip file: the address, and a function that turns their folder name into our breed name
ZIPS = {
    "tsinghua": (sources.TSINGHUA, tsinghua_folder),
    "kaggle_cats_ext": (sources.KAGGLE_CATS, lambda n: n.replace("Bristish", "British").replace(" ", "_")),
    "hf_catbreeds": (sources.HF_CATS, lambda n: n.replace(" ", "_")),
}

# ImageNet-1k, one Hugging Face dataset per class. Dalmatian is in neither Oxford nor Stanford.
DALMATIAN = "mlnomad/imnet1k_dalmatian_coach_dog_carriage_dog"
IMAGENET_BREEDS = {
    "golden_retriever": "mlnomad/imnet1k_golden_retriever",
    "german_shepherd": "mlnomad/imnet1k_German_shepherd_German_shepherd_dog_German_police_dog_alsatian",
    "rottweiler": "mlnomad/imnet1k_Rottweiler",
    "siberian_husky": "mlnomad/imnet1k_Siberian_husky",
    "beagle": "mlnomad/imnet1k_beagle",
    "pug": "mlnomad/imnet1k_pug_pug-dog",
    "boxer": "mlnomad/imnet1k_boxer",
    "samoyed": "mlnomad/imnet1k_Samoyed_Samoyede",
    "persian": "mlnomad/imnet1k_Persian_cat",
    "siamese": "mlnomad/imnet1k_Siamese_cat_Siamese",
}
# Rejects: other animals a detector could mistake for a cat or dog, and some objects
IMAGENET_OTHER = {
    "red_panda": "mlnomad/imnet1k_lesser_panda_red_panda_panda_bear_cat_cat_bear_Ailurus_fulgens",
    "red_fox": "mlnomad/imnet1k_red_fox_Vulpes_vulpes",
    "arctic_fox": "mlnomad/imnet1k_Arctic_fox_white_fox_Alopex_lagopus",
    "coyote": "mlnomad/imnet1k_coyote_prairie_wolf_brush_wolf_Canis_latrans",
    "timber_wolf": "mlnomad/imnet1k_timber_wolf_grey_wolf_gray_wolf_Canis_lupus",
    "dingo": "mlnomad/imnet1k_dingo_warrigal_warragal_Canis_dingo",
    "lynx": "mlnomad/imnet1k_lynx_catamount",
    "cougar": "mlnomad/imnet1k_cougar_puma_catamount_mountain_lion_painter_panther_Felis_concolor",
    "koala": "mlnomad/imnet1k_koala_koala_bear_kangaroo_bear_native_bear_Phascolarctos_cinereus",
    "meerkat": "mlnomad/imnet1k_meerkat_mierkat",
    "llama": "mlnomad/imnet1k_llama",
    "ibex": "mlnomad/imnet1k_ibex_Capra_ibex",
    "ram": "mlnomad/imnet1k_ram_tup",
    "hare": "mlnomad/imnet1k_hare",
    "african_elephant": "mlnomad/imnet1k_African_elephant_Loxodonta_africana",
    "indian_elephant": "mlnomad/imnet1k_Indian_elephant_Elephas_maximus",
    "teddy_bear": "mlnomad/imnet1k_teddy_teddy_bear",
    "hen": "mlnomad/imnet1k_hen",
    "goldfinch": "mlnomad/imnet1k_goldfinch_Carduelis_carduelis",
    "great_white_shark": "mlnomad/imnet1k_great_white_shark_white_shark_man-eater_man-eating_shark_Carcharodon_carcharias",
    "tree_frog": "mlnomad/imnet1k_tree_frog_tree-frog",
    "pizza": "mlnomad/imnet1k_pizza_pizza_pie",
    "laptop": "mlnomad/imnet1k_laptop_laptop_computer",
    "studio_couch": "mlnomad/imnet1k_studio_couch_day_bed",
    "mountain_bike": "mlnomad/imnet1k_mountain_bike_all-terrain_bike_off-roader",
    "seashore": "mlnomad/imnet1k_seashore_coast_seacoast_sea-coast",
    "alp": "mlnomad/imnet1k_alp",
    # more animals YOLO finds, so they reach the CNN
    "zebra": "mlnomad/imnet1k_zebra",
    "hippopotamus": "mlnomad/imnet1k_hippopotamus_hippo_river_horse_Hippopotamus_amphibius",
    "warthog": "mlnomad/imnet1k_warthog",
    "wild_boar": "mlnomad/imnet1k_wild_boar_boar_Sus_scrofa",
    "hog": "mlnomad/imnet1k_hog_pig_grunter_squealer_Sus_scrofa",
    "ox": "mlnomad/imnet1k_ox",
    "water_buffalo": "mlnomad/imnet1k_water_buffalo_water_ox_Asiatic_buffalo_Bubalus_bubalis",
    "bison": "mlnomad/imnet1k_bison",
    "hartebeest": "mlnomad/imnet1k_hartebeest",
    "impala": "mlnomad/imnet1k_impala_Aepyceros_melampus",
    "gazelle": "mlnomad/imnet1k_gazelle",
    "arabian_camel": "mlnomad/imnet1k_Arabian_camel_dromedary_Camelus_dromedarius",
    "horse": "mlnomad/imnet1k_sorrel",
    "brown_bear": "mlnomad/imnet1k_brown_bear_bruin_Ursus_arctos",
    "black_bear": "mlnomad/imnet1k_American_black_bear_black_bear_Ursus_americanus_Euarctos_americanus",
    "polar_bear": "mlnomad/imnet1k_ice_bear_polar_bear_Ursus_Maritimus_Thalarctos_maritimus",
    "giant_panda": "mlnomad/imnet1k_giant_panda_panda_panda_bear_coon_bear_Ailuropoda_melanoleuca",
    "weasel": "mlnomad/imnet1k_weasel",
    "mink": "mlnomad/imnet1k_mink",
    "otter": "mlnomad/imnet1k_otter",
    "skunk": "mlnomad/imnet1k_skunk_polecat_wood_pussy",
    "badger": "mlnomad/imnet1k_badger",
    "hyena": "mlnomad/imnet1k_hyena_hyaena",
    "grey_fox": "mlnomad/imnet1k_grey_fox_gray_fox_Urocyon_cinereoargenteus",
    "kit_fox": "mlnomad/imnet1k_kit_fox_Vulpes_macrotis",
    "red_wolf": "mlnomad/imnet1k_red_wolf_maned_wolf_Canis_rufus_Canis_niger",
    "white_wolf": "mlnomad/imnet1k_white_wolf_Arctic_wolf_Canis_lupus_tundrarum",
    "leopard": "mlnomad/imnet1k_leopard_Panthera_pardus",
    "snow_leopard": "mlnomad/imnet1k_snow_leopard_ounce_Panthera_uncia",
    "jaguar": "mlnomad/imnet1k_jaguar_panther_Panthera_onca_Felis_onca",
    "lion": "mlnomad/imnet1k_lion_king_of_beasts_Panthera_leo",
    "tiger": "mlnomad/imnet1k_tiger_Panthera_tigris",
    "cheetah": "mlnomad/imnet1k_cheetah_chetah_Acinonyx_jubatus",
    "mongoose": "mlnomad/imnet1k_mongoose",
    "wood_rabbit": "mlnomad/imnet1k_wood_rabbit_cottontail_cottontail_rabbit",
    "angora_rabbit": "mlnomad/imnet1k_Angora_Angora_rabbit",
    "hamster": "mlnomad/imnet1k_hamster",
    "hedgehog": "mlnomad/imnet1k_porcupine_hedgehog",
    "fox_squirrel": "mlnomad/imnet1k_fox_squirrel_eastern_fox_squirrel_Sciurus_niger",
    "marmot": "mlnomad/imnet1k_marmot",
    "beaver": "mlnomad/imnet1k_beaver",
    "guinea_pig": "mlnomad/imnet1k_guinea_pig_Cavia_cobaya",
    "gorilla": "mlnomad/imnet1k_gorilla_Gorilla_gorilla",
    "chimpanzee": "mlnomad/imnet1k_chimpanzee_chimp_Pan_troglodytes",
    "macaque": "mlnomad/imnet1k_macaque",
    "baboon": "mlnomad/imnet1k_baboon",
    "squirrel_monkey": "mlnomad/imnet1k_squirrel_monkey_Saimiri_sciureus",
    "lemur": "mlnomad/imnet1k_Madagascar_cat_ring-tailed_lemur_Lemur_catta",
    "wallaby": "mlnomad/imnet1k_wallaby_brush_kangaroo",
    "wombat": "mlnomad/imnet1k_wombat",
    "bald_eagle": "mlnomad/imnet1k_bald_eagle_American_eagle_Haliaeetus_leucocephalus",
    "vulture": "mlnomad/imnet1k_vulture",
    "great_grey_owl": "mlnomad/imnet1k_great_grey_owl_great_gray_owl_Strix_nebulosa",
    "macaw": "mlnomad/imnet1k_macaw",
    "flamingo": "mlnomad/imnet1k_flamingo",
    "pelican": "mlnomad/imnet1k_pelican",
    "king_penguin": "mlnomad/imnet1k_king_penguin_Aptenodytes_patagonica",
    "ostrich": "mlnomad/imnet1k_ostrich_Struthio_camelus",
    "peacock": "mlnomad/imnet1k_peacock",
    "goose": "mlnomad/imnet1k_goose",
}

OI_LOG = OI_DIR / "download_log.csv"  # written by 02: which photos could be downloaded

# Extra sources for cat photos, saved in data/raw/<source>/images/<breed>/
CAT_SOURCES = ["kaggle_cats_ext", "hf_catbreeds", "commons"]
TRUSTED_SOURCES = {"commons"}  # good labels, so step 04 is less strict with them


def cat_source_images(name):
    """List all photos of one cat source with their breeds."""
    return [(p, p.parent.name) for p in sorted((RAW_DIR / name / "images").glob("*/*"))
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]


def openimages_rows():
    """Read what CLIP saw in the Open Images photos."""
    path = OI_DIR / "clip_filter.csv"
    if not path.exists():
        print("NOTE: Open Images not downloaded/checked yet (steps 02-03), continuing without it")
        return []
    return read_csv(path)


def read_csv(path):
    """Read a CSV file."""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns=None):
    """Save a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns or list(rows[0]), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rename_retry(old, new, tries=10):
    """Rename a folder. Try again if Windows blocks it."""
    for attempt in range(tries):
        try:
            return old.rename(new)
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(30)


def image_hash(path):
    """Turn a photo into a number with pHash. Similar photos get similar numbers."""
    try:
        with Image.open(path) as im:
            return int(str(imagehash.phash(im)), 16)
    except Exception:
        return None

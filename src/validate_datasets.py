
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def get_files(folder):
    if not folder.exists():
        return {}

    return {
        p.stem: p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    }


def validate_pair(image_path, mask_path):
    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        return False, "Image unreadable"

    if mask is None:
        return False, "Mask unreadable"

    if image.shape[:2] != mask.shape[:2]:
        return False, "Image-mask dimensions differ"

    values = np.unique(mask)

    if len(values) < 2:
        return False, "Mask contains only one pixel value"

    return True, f"Valid | Mask values: {values[:10]}"


def check_dataset(name, image_folder, mask_folder, suffix=""):
    print(f"\n--- {name} ---")

    images = get_files(image_folder)
    masks = get_files(mask_folder)

    matched = 0
    invalid = 0

    for image_stem, image_path in images.items():
        mask_stem = image_stem + suffix
        mask_path = masks.get(mask_stem)

        if mask_path is None:
            print("Missing mask:", image_path.name)
            continue

        matched += 1
        valid, message = validate_pair(image_path, mask_path)

        if not valid:
            invalid += 1
            print("Invalid:", image_path.name, "-", message)

    print("Images:", len(images))
    print("Masks:", len(masks))
    print("Matching pairs:", matched)
    print("Invalid pairs:", invalid)
    print("Unmatched images:", len(images) - matched)


# CFD
check_dataset(
    "CFD",
    DATASETS / "CFD" / "Images",
    DATASETS / "CFD" / "Masks",
    suffix="_label"
)

# Crack500
for split in ["train", "val", "test"]:
    check_dataset(
        f"Crack500 {split}",
        DATASETS / "Crack500" / split / "images",
        DATASETS / "Crack500" / split / "masks"
    )

# DeepCrack
check_dataset(
    "DeepCrack train",
    DATASETS / "Deep crack" / "train_img",
    DATASETS / "Deep crack" / "train_lab"
)

check_dataset(
    "DeepCrack test",
    DATASETS / "Deep crack" / "test_img",
    DATASETS / "Deep crack" / "test_lab"
)

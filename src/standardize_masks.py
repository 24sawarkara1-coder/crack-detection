
import cv2
from pathlib import Path

# Project root directory
ROOT = Path(__file__).resolve().parent.parent


def convert_masks(source_folder, output_folder):

    source_folder = ROOT / source_folder
    output_folder = ROOT / output_folder

    output_folder.mkdir(parents=True, exist_ok=True)

    extensions = {
        ".png", ".jpg", ".jpeg",
        ".bmp", ".tif", ".tiff"
    }

    if not source_folder.exists():
        print(f"\nERROR: Folder not found: {source_folder}")
        return 0

    mask_files = [
        file for file in source_folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in extensions
    ]

    converted = 0
    failed = 0

    for mask_path in mask_files:

        # Read original mask
        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if mask is None:
            print("Could not read:", mask_path)
            failed += 1
            continue

        # Binary conversion:
        # Background = 0
        # Crack = 255
        binary_mask = (mask > 127).astype("uint8") * 255

        # Preserve original folder structure and filename
        relative_path = mask_path.relative_to(source_folder)
        output_path = output_folder / relative_path

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        success = cv2.imwrite(
            str(output_path),
            binary_mask
        )

        if success:
            converted += 1
        else:
            print("Could not save:", output_path)
            failed += 1

    print(f"\nSource: {source_folder}")
    print("Masks found:", len(mask_files))
    print("Successfully converted:", converted)
    print("Failed:", failed)

    return converted


# Keep track of total conversions
total = 0


# --------------------------------
# 1. CFD DATASET
# --------------------------------

total += convert_masks(
    "datasets/CFD/Masks",
    "data/processed/masks_clean/CFD"
)


# --------------------------------
# 2. CRACK500 DATASET
# --------------------------------

# Convert only masks, not original images
# Separate train, validation and test folders

for split in ["train", "val", "test"]:

    total += convert_masks(
        f"datasets/Crack500/{split}/masks",
        f"data/processed/masks_clean/Crack500/{split}/masks"
    )


# --------------------------------
# 3. DEEPCRACK TRAIN DATASET
# --------------------------------

total += convert_masks(
    "datasets/Deep crack/train_lab",
    "data/processed/masks_clean/DeepCrack/train"
)


# --------------------------------
# 4. DEEPCRACK TEST DATASET
# --------------------------------

total += convert_masks(
    "datasets/Deep crack/test_lab",
    "data/processed/masks_clean/DeepCrack/test"
)


# --------------------------------
# FINAL SUMMARY
# --------------------------------

print("\n" + "=" * 40)
print("MASK STANDARDIZATION SUMMARY")
print("=" * 40)

print("Total masks converted:", total)
print("Expected total masks: 4018")

if total == 4018:
    print("SUCCESS: All expected masks converted!")
else:
    print("WARNING: Converted count differs from expected count.")

print("\nStandardization completed.")

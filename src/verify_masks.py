
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

mask_folder = ROOT / "data/processed/masks_clean"

mask_files = [
    p for p in mask_folder.rglob("*")
    if p.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]
]

valid = 0
invalid = 0

for path in mask_files:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        print("Unreadable:", path)
        invalid += 1
        continue

    values = np.unique(mask)

    if set(values.tolist()).issubset({0, 255}):
        valid += 1
    else:
        print("Invalid pixel values:", path, values)
        invalid += 1

print("\n===== MASK VERIFICATION =====")
print("Total masks:", len(mask_files))
print("Valid binary masks:", valid)
print("Invalid masks:", invalid)

if invalid == 0 and valid == 4018:
    print("SUCCESS: All masks are binary!")
else:
    print("Please investigate the invalid masks.")

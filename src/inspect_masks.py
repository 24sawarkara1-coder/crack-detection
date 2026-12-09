
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

samples = [
    (
        "CFD",
        "datasets/CFD/Images/001.jpg",
        "datasets/CFD/Masks/001_label.PNG"
    ),
    (
        "Crack500",
        "datasets/Crack500/train/images",
        "datasets/Crack500/train/masks"
    ),
    (
        "DeepCrack",
        "datasets/Deep crack/train_img",
        "datasets/Deep crack/train_lab"
    )
]

for name, image_path, mask_path in samples:

    if Path(image_path).is_dir():
        image_file = next(Path(image_path).glob("*"))
        mask_file = Path(mask_path) / (image_file.stem + ".jpg")

        if name == "DeepCrack":
            mask_file = Path(mask_path) / (image_file.stem + ".png")

        image_path = str(image_file)
        mask_path = str(mask_file)

    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        print(f"{name}: Could not load image or mask")
        continue

    print(f"\n{name}")
    print("Image shape:", image.shape)
    print("Mask shape:", mask.shape)
    print("Mask pixel values:", np.unique(mask)[:30])
    print("Pixels > 0:", np.count_nonzero(mask > 0))
    print("Pixels > 127:", np.count_nonzero(mask > 127))

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if name == "Crack500":
        binary_mask = (mask > 127).astype("uint8") * 255

        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.imshow(mask, cmap="gray")
        plt.title("Original Crack500 Mask")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(binary_mask, cmap="gray")
        plt.title("Binary Mask - Threshold 127")
        plt.axis("off")

        plt.tight_layout()
        plt.show()

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title(f"{name} - Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(mask, cmap="gray")
    plt.title(f"{name} - Ground Truth Mask")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

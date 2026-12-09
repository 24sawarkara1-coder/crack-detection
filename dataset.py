
import cv2
import torch
import numpy as np
import albumentations as A

from pathlib import Path
from torch.utils.data import Dataset
from albumentations.pytorch import ToTensorV2


def get_transforms(split):

    if split == "train":
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.Normalize(),
            ToTensorV2()
        ])

    return A.Compose([
        A.Normalize(),
        ToTensorV2()
    ])


class CrackDataset(Dataset):

    def __init__(self, root, split="train"):

        self.image_dir = Path(root) / split / "images"
        self.mask_dir = Path(root) / split / "masks"

        self.files = sorted(
            self.image_dir.glob("*.png")
        )

        self.transforms = get_transforms(split)

        if not self.files:
            raise ValueError("No images found")

        assert {p.name for p in self.files} == {
            p.name for p in self.mask_dir.glob("*.png")
        }

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        image_path = self.files[idx]
        mask_path = self.mask_dir / image_path.name

        image = cv2.imread(str(image_path))
        mask = cv2.imread(str(mask_path), 0)

        assert image is not None
        assert mask is not None

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = (mask > 127).astype(np.float32)

        transformed = self.transforms(
            image=image,
            mask=mask
        )

        image = transformed["image"]
        mask = transformed["mask"].unsqueeze(0).float()

        return image, mask

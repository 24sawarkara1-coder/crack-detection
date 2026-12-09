
# Crack Detection – Dataset Taxonomy and Label Mapping

## 1. Purpose

This document defines the common label taxonomy used for the CFD, Crack500, and DeepCrack datasets.

The objective is to standardize crack annotations into a common binary segmentation format for crack detection.

## 2. Common Project Classes

The project uses two classes:

| Class ID | Class Name | Pixel Value | Description |
|---|---|---|---|
| 0 | Background | 0 (Black) | Surface regions without annotated cracks |
| 1 | Crack | 255 (White) | Regions annotated as cracks |

## 3. Dataset Label Mapping

| Dataset | Original Mask Format | Standardized Format |
|---|---|---|
| CFD | Binary grayscale (0, 255) | Binary (0, 255) |
| Crack500 | Grayscale values (0–255) | Binary (0, 255) |
| DeepCrack | Binary grayscale (0, 255) | Binary (0, 255) |

All datasets are mapped to the same two project classes:

- Background → Class ID 0
- Crack → Class ID 1

## 4. Mask Standardization

All original masks are preserved.

Standardized copies are generated using the following thresholding rule:

- Pixel values greater than 127 are converted to 255 (Crack).
- Pixel values less than or equal to 127 are converted to 0 (Background).

Python implementation:

```python
binary_mask = (mask > 127).astype("uint8") * 255
```

This produces binary masks containing only two pixel values:

- 0 = Background
- 255 = Crack

## 5. Dataset Statistics

| Dataset | Split | Number of Image-Mask Pairs |
|---|---|---:|
| CFD | Complete | 118 |
| Crack500 | Train | 1,896 |
| Crack500 | Validation | 348 |
| Crack500 | Test | 1,119 |
| DeepCrack | Train | 300 |
| DeepCrack | Test | 237 |
| **Total** | | **4,018** |

## 6. Output Directory

Standardized masks are stored separately from original datasets.

```text
data/
└── processed/
    └── masks_clean/
        ├── CFD/
        ├── Crack500/
        │   ├── train/
        │   ├── val/
        │   └── test/
        └── DeepCrack/
            ├── train/
            └── test/
```

## 7. Important Notes

1. Original dataset images and masks must not be modified.
2. Standardized masks use a common binary pixel representation.
3. The binary taxonomy identifies crack and background regions only.
4. Crack width, crack length, orientation, and severity are not separate segmentation classes.
5. Severity categories and engineering thresholds must be defined and approved by the project engineering team.
6. Threshold-based mask conversion is a preprocessing decision and should be checked against representative original annotations.

## 8. Verification

The dataset validation and mask standardization scripts are:

- `src/validate_datasets.py`
- `src/inspect_masks.py`
- `src/standardize_masks.py`
- `src/verify_masks.py`

The standardization process successfully converted 4,018 masks with zero conversion failures.
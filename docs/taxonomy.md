
# Crack Detection – Dataset Taxonomy and Label Mapping

## 1. Purpose

This document defines the common label taxonomy used for the CFD, Crack500, and DeepCrack datasets.

The objective is to standardize crack annotations into a common binary segmentation format for crack detection and field-image evaluation.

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

### 3.1 Reference Mapping for Other Datasets

| Project Class | CODEBRIM | SDNET2018 | Field Set |
|---|---|---|---|
| Crack | Crack | Cracked | Mask 255 |
| Background | No box | Non-cracked | Mask 0 |
| Not used in v1 | Spallation, Corrosion, etc. | Other defect classes | Not applicable |

These are reference mappings; the current project taxonomy remains binary.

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

### Mask Rules

- Masks should be single-channel grayscale PNG files.
- Standardized masks should contain only pixel values 0 and 255.
- Each mask must have the same dimensions as its corresponding image.
- Image and mask filenames should follow a consistent naming convention.

## 5. What Counts as a Crack?

Examples of positive crack annotations:

- Thin cracks
- Branching cracks
- Hairline cracks
- Visible crack lines

Examples that should not be labelled as cracks:

- Construction joints
- Paint lines
- Stains
- Shadows
- Pen marks

Field annotations should follow these rules consistently.

## 6. Field Photo Naming

Field images should use sequential filenames:

```text
field_0001.jpg
field_0002.jpg
field_0003.jpg
```

Corresponding masks should use matching filenames, with the appropriate mask extension:

```text
field_0001.png
field_0002.png
field_0003.png
```

## 7. Dataset Statistics

| Dataset | Split | Number of Image-Mask Pairs |
|---|---|---:|
| CFD | Complete | 118 |
| Crack500 | Train | 1,896 |
| Crack500 | Validation | 348 |
| Crack500 | Test | 1,119 |
| DeepCrack | Train | 300 |
| DeepCrack | Test | 237 |
| **Total** | | **4,018** |

## 8. Output Directory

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

## 9. Important Notes

1. Original dataset images and masks must not be modified.
2. Standardized masks use a common binary pixel representation.
3. The binary taxonomy identifies crack and background regions only.
4. Crack width, crack length, orientation, and severity are not separate segmentation classes.
5. Severity categories and engineering thresholds must be defined and approved by the project engineering team.
6. Threshold-based mask conversion is a preprocessing decision and should be checked against representative original annotations.
7. Field annotations should use consistent labelling rules.

## 10. Verification

The dataset validation and mask standardization scripts are:

- `src/validate_datasets.py`
- `src/inspect_masks.py`
- `src/standardize_masks.py`
- `src/verify_masks.py`

The standardization process successfully converted 4,018 masks with zero conversion failures.

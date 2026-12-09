
import sys
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

# Allow Python to find metrics.py in this folder
sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import (
    calculate_iou,
    calculate_dice,
    calculate_precision,
    calculate_recall,
    calculate_f1,
    calculate_boundary_fscore,
)


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def load_mask(path):
    """Load an image as a binary mask."""
    image = Image.open(path).convert("L")
    return np.asarray(image) > 0


def get_mask_files(folder):
    """Find all supported image files."""
    return [
        path for path in Path(folder).rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]


def evaluate_dataset(gt_dir, pred_dir, output_file, tolerance=2):

    gt_dir = Path(gt_dir)
    pred_dir = Path(pred_dir)

    if not gt_dir.is_dir():
        raise FileNotFoundError(f"Ground-truth folder not found: {gt_dir}")

    if not pred_dir.is_dir():
        raise FileNotFoundError(f"Prediction folder not found: {pred_dir}")

    gt_files = get_mask_files(gt_dir)
    pred_files = get_mask_files(pred_dir)

    predictions = {
        str(path.relative_to(pred_dir).with_suffix("")).lower(): path
        for path in pred_files
    }

    results = []
    missing = []
    failed = []

    for gt_path in gt_files:

        key = str(gt_path.relative_to(gt_dir).with_suffix("")).lower()
        pred_path = predictions.get(key)

        if pred_path is None:
            missing.append(str(gt_path))
            continue

        try:
            y_true = load_mask(gt_path)
            y_pred = load_mask(pred_path)

            if y_true.shape != y_pred.shape:
                raise ValueError(
                    f"Shape mismatch: GT {y_true.shape}, "
                    f"Prediction {y_pred.shape}"
                )

            row = {
                "image": str(gt_path.relative_to(gt_dir)),
                "IoU": calculate_iou(y_true, y_pred),
                "Dice": calculate_dice(y_true, y_pred),
                "Precision": calculate_precision(y_true, y_pred),
                "Recall": calculate_recall(y_true, y_pred),
                "F1": calculate_f1(y_true, y_pred),
                "Boundary_F1": calculate_boundary_fscore(
                    y_true, y_pred, tolerance=tolerance
                ),
            }

            results.append(row)

        except Exception as error:
            failed.append((str(gt_path), str(error)))

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "image", "IoU", "Dice", "Precision",
        "Recall", "F1", "Boundary_F1"
    ]

    with output_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    print("\n========== EVALUATION RESULTS ==========")
    print(f"Ground-truth masks: {len(gt_files)}")
    print(f"Prediction masks: {len(pred_files)}")
    print(f"Successfully evaluated: {len(results)}")
    print(f"Missing predictions: {len(missing)}")
    print(f"Failed evaluations: {len(failed)}")

    if results:
        print("\nAverage Metrics:")

        for metric in columns[1:]:
            average = np.mean([row[metric] for row in results])
            print(f"{metric:12s}: {average:.4f}")

    if missing:
        print("\nMissing prediction examples:")
        for path in missing[:5]:
            print(" -", path)

    if failed:
        print("\nFailed evaluation examples:")
        for path, error in failed[:5]:
            print(f" - {path}: {error}")

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate crack segmentation predictions."
    )

    parser.add_argument("--gt", required=True)
    parser.add_argument("--pred", required=True)

    parser.add_argument(
        "--output",
        default="data/measurements/evaluation_results.csv"
    )

    parser.add_argument("--tolerance", type=int, default=2)

    args = parser.parse_args()

    evaluate_dataset(
        args.gt,
        args.pred,
        args.output,
        args.tolerance
    )

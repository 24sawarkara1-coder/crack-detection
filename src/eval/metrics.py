
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def prepare_masks(y_true, y_pred):
    """
    Convert ground-truth and predicted masks into binary masks.
    White pixels (or any non-zero value) represent cracks.
    """
    y_true = np.asarray(y_true) > 0
    y_pred = np.asarray(y_pred) > 0

    if y_true.shape != y_pred.shape:
        raise ValueError("Ground truth and prediction must have the same shape.")

    return y_true, y_pred


def calculate_iou(y_true, y_pred):
    """Calculate Intersection over Union."""
    y_true, y_pred = prepare_masks(y_true, y_pred)

    intersection = np.logical_and(y_true, y_pred).sum()
    union = np.logical_or(y_true, y_pred).sum()

    if union == 0:
        return 1.0

    return intersection / union


def calculate_dice(y_true, y_pred):
    """Calculate Dice Score."""
    y_true, y_pred = prepare_masks(y_true, y_pred)

    intersection = np.logical_and(y_true, y_pred).sum()
    total = y_true.sum() + y_pred.sum()

    if total == 0:
        return 1.0

    return (2 * intersection) / total


def calculate_precision(y_true, y_pred):
    """Calculate Precision."""
    y_true, y_pred = prepare_masks(y_true, y_pred)

    true_positive = np.logical_and(y_true, y_pred).sum()
    predicted_positive = y_pred.sum()

    if predicted_positive == 0:
        return 1.0 if y_true.sum() == 0 else 0.0

    return true_positive / predicted_positive


def calculate_recall(y_true, y_pred):
    """Calculate Recall."""
    y_true, y_pred = prepare_masks(y_true, y_pred)

    true_positive = np.logical_and(y_true, y_pred).sum()
    actual_positive = y_true.sum()

    if actual_positive == 0:
        return 1.0 if y_pred.sum() == 0 else 0.0

    return true_positive / actual_positive


def calculate_f1(y_true, y_pred):
    """Calculate F1 Score."""
    precision = calculate_precision(y_true, y_pred)
    recall = calculate_recall(y_true, y_pred)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)



def calculate_boundary_fscore(y_true, y_pred, tolerance=2):
    """
    Calculate Boundary F-score.

    A predicted boundary pixel is considered correct if it
    lies within the specified tolerance of a true boundary pixel.
    """

    y_true, y_pred = prepare_masks(y_true, y_pred)

    # Extract boundaries from both masks
    true_boundary = y_true & ~binary_erosion(y_true)
    pred_boundary = y_pred & ~binary_erosion(y_pred)

    true_count = true_boundary.sum()
    pred_count = pred_boundary.sum()

    # Handle empty boundaries
    if true_count == 0 and pred_count == 0:
        return 1.0

    if true_count == 0 or pred_count == 0:
        return 0.0

    # Distance of every pixel to the nearest boundary pixel
    distance_to_true = distance_transform_edt(~true_boundary)
    distance_to_pred = distance_transform_edt(~pred_boundary)

    # Count boundary pixels within tolerance
    matched_pred = (distance_to_true <= tolerance) & pred_boundary
    matched_true = (distance_to_pred <= tolerance) & true_boundary

    precision = matched_pred.sum() / pred_count
    recall = matched_true.sum() / true_count

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


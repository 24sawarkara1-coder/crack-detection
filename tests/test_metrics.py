
import numpy as np
from src.eval.metrics import calculate_boundary_fscore

from src.eval.metrics import (
    calculate_iou,
    calculate_dice,
    calculate_precision,
    calculate_recall,
    calculate_f1
)


def test_identical_masks():
    actual = np.array([[1, 1], [0, 0]])
    predicted = np.array([[1, 1], [0, 0]])

    assert calculate_iou(actual, predicted) == 1.0
    assert calculate_dice(actual, predicted) == 1.0


def test_no_overlap():
    actual = np.array([[1, 1], [0, 0]])
    predicted = np.array([[0, 0], [1, 1]])

    assert calculate_iou(actual, predicted) == 0.0
    assert calculate_dice(actual, predicted) == 0.0


def test_precision_recall():
    actual = np.array([[1, 1], [1, 0]])
    predicted = np.array([[1, 1], [0, 1]])

    assert calculate_precision(actual, predicted) == 2 / 3
    assert calculate_recall(actual, predicted) == 2 / 3


def test_f1_score():
    actual = np.array([[1, 1], [1, 0]])
    predicted = np.array([[1, 1], [0, 1]])

    assert np.isclose(calculate_f1(actual, predicted), 2 / 3)


def test_both_masks_empty():
    actual = np.zeros((3, 3))
    predicted = np.zeros((3, 3))

    assert calculate_iou(actual, predicted) == 1.0
    assert calculate_dice(actual, predicted) == 1.0

def test_boundary_identical_masks():
    actual = np.zeros((10, 10))
    actual[3:7, 3:7] = 1

    predicted = actual.copy()

    assert calculate_boundary_fscore(actual, predicted) == 1.0


def test_boundary_shift_within_tolerance():
    actual = np.zeros((20, 20))
    actual[5:10, 5:10] = 1

    predicted = np.zeros((20, 20))
    predicted[6:11, 5:10] = 1

    assert calculate_boundary_fscore(actual, predicted, tolerance=2) > 0.5


def test_boundary_beyond_tolerance():
    actual = np.zeros((30, 30))
    actual[3:8, 3:8] = 1

    predicted = np.zeros((30, 30))
    predicted[15:20, 15:20] = 1

    assert calculate_boundary_fscore(actual, predicted, tolerance=2) == 0.0
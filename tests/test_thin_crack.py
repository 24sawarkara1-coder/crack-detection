
import numpy as np

from src.eval.thin_crack import identify_thin_cracks


def test_thin_crack_detection():
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:15, 5] = 255

    result = identify_thin_cracks(mask, max_width=3)

    assert result.sum() > 0
    assert np.all(result <= (mask > 0))


def test_thick_crack_excluded():
    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[5:25, 10:17] = 255

    result = identify_thin_cracks(mask, max_width=3)

    assert result.sum() == 0


def test_empty_mask():
    mask = np.zeros((20, 20), dtype=np.uint8)

    result = identify_thin_cracks(mask)

    assert result.sum() == 0


def test_invalid_mask():
    mask = np.zeros((10, 10, 3), dtype=np.uint8)

    try:
        identify_thin_cracks(mask)
        assert False, "Expected ValueError"
    except ValueError:
        pass

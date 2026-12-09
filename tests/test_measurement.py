
import numpy as np
import pytest
from PIL import Image

from src.measurement import analyze_crack_mask


def test_measurement_on_crack_mask(tmp_path):
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:80, 48:52] = 255

    path = tmp_path / "test_crack.png"
    Image.fromarray(mask).save(path)

    result = analyze_crack_mask(path, pixel_size_mm=0.5)

    assert result["crack_length_mm"] > 0
    assert result["max_width_mm"] > 0
    assert result["average_width_mm"] > 0
    assert result["crack_area_pixels"] == 240


def test_empty_mask_raises_error(tmp_path):
    mask = np.zeros((50, 50), dtype=np.uint8)
    path = tmp_path / "empty.png"
    Image.fromarray(mask).save(path)

    with pytest.raises(ValueError):
        analyze_crack_mask(path, 0.5)

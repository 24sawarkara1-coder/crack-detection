
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize


def identify_thin_cracks(mask, max_width=3):
    """
    Identify crack pixels belonging to locally thin crack regions.

    Args:
        mask: Binary ground-truth mask (0 = background, non-zero = crack).
        max_width: Maximum estimated crack width in pixels.

    Returns:
        Boolean mask containing thin crack regions.
    """

    binary_mask = np.asarray(mask) > 0

    if binary_mask.ndim != 2:
        raise ValueError("Mask must be a 2D image.")

    if max_width <= 0:
        raise ValueError("max_width must be positive.")

    if not binary_mask.any():
        return np.zeros_like(binary_mask, dtype=bool)

    # Find the crack centreline
    skeleton = skeletonize(binary_mask)

    # Calculate distance from foreground pixels to background
    distance = distance_transform_edt(binary_mask)

    # Estimate width along the skeleton
    estimated_width = (2 * distance) - 1

    # Find the nearest skeleton pixel for every image pixel
    _, nearest_indices = distance_transform_edt(
        ~skeleton,
        return_indices=True
    )

    nearest_width = estimated_width[
        nearest_indices[0],
        nearest_indices[1]
    ]

    # Keep foreground pixels belonging to thin regions
    thin_mask = (
        binary_mask
        & (nearest_width <= max_width)
    )

    return thin_mask

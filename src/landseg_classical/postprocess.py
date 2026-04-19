"""Light morphological cleanup for predicted masks."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter


def majority_filter(mask: np.ndarray, size: int = 3) -> np.ndarray:
    """Replace each pixel with the local majority class. Smooths salt-and-pepper noise."""
    if size <= 1:
        return mask
    return median_filter(mask, size=size, mode="nearest").astype(mask.dtype, copy=False)

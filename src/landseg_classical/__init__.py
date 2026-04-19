"""Classical (non deep learning) baseline for satellite land cover segmentation.

Public API kept intentionally small so it is easy to plug into other projects:

    from landseg_classical import RandomForestSegmenter, CLASS_NAMES, CLASS_COLORS

    seg = RandomForestSegmenter.load("rf_deepglobe.joblib")
    mask, probs = seg.predict(image_rgb_uint8)
"""

from ._version import __version__
from .constants import CLASS_NAMES, CLASS_COLORS, NUM_CLASSES
from .random_forest import RandomForestSegmenter

__all__ = [
    "__version__",
    "CLASS_NAMES",
    "CLASS_COLORS",
    "NUM_CLASSES",
    "RandomForestSegmenter",
]

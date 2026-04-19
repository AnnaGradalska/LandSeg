"""Per-pixel feature extraction for the classical baseline.

Features are intentionally hand-crafted and lightweight so the classifier stays
in the "classical ML" regime. They cover color (RGB / HSV / Lab), simple
RGB-only vegetation and water indices, and a couple of texture descriptors.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List

import cv2
import numpy as np
from scipy.ndimage import uniform_filter

EPS = 1e-6


@dataclass
class FeatureConfig:
    """What feature groups to compute. Toggle to keep things small if needed."""

    use_rgb: bool = True
    use_hsv: bool = True
    use_lab: bool = True
    use_indices: bool = True
    use_texture: bool = True
    texture_window: int = 5

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FeatureConfig":
        return cls(**data)


def _rgb_channels(image_f: np.ndarray) -> List[np.ndarray]:
    return [image_f[..., 0], image_f[..., 1], image_f[..., 2]]


def _vegetation_water_indices(image_f: np.ndarray) -> List[np.ndarray]:
    r, g, b = _rgb_channels(image_f)
    exg = 2.0 * g - r - b
    ngrdi = (g - r) / (g + r + EPS)
    vari = (g - r) / (g + r - b + EPS)
    vdvi = (2.0 * g - r - b) / (2.0 * g + r + b + EPS)
    water_bg = (b - g) / (b + g + EPS)
    water_br = b - r
    return [exg, ngrdi, vari, vdvi, water_bg, water_br]


def _texture(image_f: np.ndarray, window: int) -> List[np.ndarray]:
    # local mean and local standard deviation on luminance.
    # Var(X) = E[X^2] - E[X]^2. Computed via uniform_filter for speed.
    lum = 0.299 * image_f[..., 0] + 0.587 * image_f[..., 1] + 0.114 * image_f[..., 2]
    mean = uniform_filter(lum, size=window, mode="reflect")
    mean_sq = uniform_filter(lum * lum, size=window, mode="reflect")
    var = np.clip(mean_sq - mean * mean, 0.0, None)
    std = np.sqrt(var)
    return [mean, std]


def feature_names(config: FeatureConfig) -> List[str]:
    names: List[str] = []
    if config.use_rgb:
        names += ["r", "g", "b"]
    if config.use_hsv:
        names += ["h", "s", "v"]
    if config.use_lab:
        names += ["L", "a", "b_lab"]
    if config.use_indices:
        names += ["exg", "ngrdi", "vari", "vdvi", "water_bg", "water_br"]
    if config.use_texture:
        names += ["lum_mean", "lum_std"]
    return names


def extract_feature_stack(image_rgb: np.ndarray, config: FeatureConfig) -> np.ndarray:
    """Compute features as a (H, W, F) float32 stack.

    The stack form is convenient for slicing and for downstream sampling.
    """
    if image_rgb.dtype != np.uint8:
        raise TypeError("image_rgb must be uint8 in [0, 255]")
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must have shape (H, W, 3)")

    image_f = image_rgb.astype(np.float32) / 255.0

    layers: List[np.ndarray] = []

    if config.use_rgb:
        layers.extend(_rgb_channels(image_f))

    if config.use_hsv:
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        # H is in [0, 179] for 8-bit OpenCV, S and V in [0, 255]. Normalize.
        layers.extend([hsv[..., 0] / 179.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0])

    if config.use_lab:
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        # L in [0, 255], a and b in [0, 255] for 8-bit. Center a, b around 0.
        layers.extend([lab[..., 0] / 255.0, (lab[..., 1] - 128.0) / 128.0, (lab[..., 2] - 128.0) / 128.0])

    if config.use_indices:
        layers.extend(_vegetation_water_indices(image_f))

    if config.use_texture:
        layers.extend(_texture(image_f, config.texture_window))

    stack = np.stack(layers, axis=-1).astype(np.float32, copy=False)
    return stack


def stack_to_matrix(stack: np.ndarray) -> np.ndarray:
    """Reshape (H, W, F) into (H*W, F)."""
    h, w, f = stack.shape
    return stack.reshape(h * w, f)

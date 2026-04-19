"""Filesystem helpers: pair images with their masks the same way the DL pipeline does."""

from __future__ import annotations

import os
from typing import Iterator, List, Tuple

import numpy as np
from PIL import Image

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def list_image_files(directory: str) -> List[str]:
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Directory not found: {directory}")
    files = [f for f in os.listdir(directory) if f.lower().endswith(IMAGE_EXTS)]
    files.sort()
    return files


def find_mask_path(masks_dir: str, image_filename: str) -> str | None:
    stem = os.path.splitext(image_filename)[0]
    for ext in IMAGE_EXTS:
        candidate = os.path.join(masks_dir, stem + ext)
        if os.path.exists(candidate):
            return candidate
    return None


def load_rgb(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def load_mask_indexed(path: str) -> np.ndarray:
    """Load an indexed mask. If RGB is provided we assume the first channel holds class ids."""
    mask = np.array(Image.open(path))
    if mask.ndim == 3:
        mask = mask[..., 0]
    return mask.astype(np.uint8)


def iter_pairs(
    images_dir: str, masks_dir: str
) -> Iterator[Tuple[str, np.ndarray, np.ndarray]]:
    """Yield (filename, image_rgb_uint8, mask_indexed_uint8) for each labelled image."""
    for filename in list_image_files(images_dir):
        mask_path = find_mask_path(masks_dir, filename)
        if mask_path is None:
            continue
        image = load_rgb(os.path.join(images_dir, filename))
        mask = load_mask_indexed(mask_path)
        if mask.shape != image.shape[:2]:
            mask_img = Image.fromarray(mask).resize((image.shape[1], image.shape[0]), Image.NEAREST)
            mask = np.array(mask_img, dtype=np.uint8)
        yield filename, image, mask


def resize_rgb(image: np.ndarray, longest_side: int) -> np.ndarray:
    h, w = image.shape[:2]
    longer = max(h, w)
    if longer <= longest_side:
        return image
    scale = longest_side / float(longer)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return np.array(Image.fromarray(image).resize((new_w, new_h), Image.BILINEAR), dtype=np.uint8)


def resize_mask(mask: np.ndarray, longest_side: int) -> np.ndarray:
    h, w = mask.shape[:2]
    longer = max(h, w)
    if longer <= longest_side:
        return mask
    scale = longest_side / float(longer)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return np.array(Image.fromarray(mask).resize((new_w, new_h), Image.NEAREST), dtype=np.uint8)

"""Random Forest segmenter operating on per-pixel hand-crafted features.

The classifier is trained on a balanced subsample of pixels drawn from the
DeepGlobe training images. At inference time we recompute the feature stack
for the whole input image, run the classifier, and reshape probabilities back
to (C, H, W) so the output mirrors the format used by the deep learning
inference path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterable, Optional, Tuple

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier

from ._version import __version__
from .constants import NUM_CLASSES
from .features import FeatureConfig, extract_feature_stack, stack_to_matrix
from .postprocess import majority_filter

ARTIFACT_FORMAT = "landseg-classical-rf/v1"


@dataclass
class TrainConfig:
    samples_per_image: int = 30000
    balance_classes: bool = True
    resize_longest_side: Optional[int] = 1024
    random_state: int = 42
    # If set, after collecting all rows randomly keep at most this many (RAM safety).
    max_total_samples: Optional[int] = None


@dataclass
class ForestConfig:
    n_estimators: int = 200
    max_depth: Optional[int] = None
    min_samples_leaf: int = 1
    n_jobs: int = -1
    class_weight: Optional[str] = "balanced"


@dataclass
class PredictConfig:
    resize_longest_side: Optional[int] = None
    postprocess_size: int = 0


def _balanced_pixel_indices(
    mask: np.ndarray, total: int, rng: np.random.Generator
) -> np.ndarray:
    """Pick `total` flat pixel indices from `mask`, distributing across present classes."""
    flat = mask.reshape(-1)
    classes_present = [c for c in range(NUM_CLASSES) if np.any(flat == c)]
    if not classes_present:
        return np.empty(0, dtype=np.int64)

    per_class = max(1, total // len(classes_present))
    chosen = []
    for c in classes_present:
        idx = np.flatnonzero(flat == c)
        if idx.size == 0:
            continue
        if idx.size <= per_class:
            chosen.append(idx)
        else:
            chosen.append(rng.choice(idx, size=per_class, replace=False))
    return np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)


def _resize_pair(
    image: np.ndarray, mask: np.ndarray, longest_side: Optional[int]
) -> Tuple[np.ndarray, np.ndarray]:
    if longest_side is None:
        return image, mask
    h, w = image.shape[:2]
    longer = max(h, w)
    if longer <= longest_side:
        return image, mask
    scale = longest_side / float(longer)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    image_r = np.array(Image.fromarray(image).resize((new_w, new_h), Image.BILINEAR), dtype=np.uint8)
    mask_r = np.array(Image.fromarray(mask).resize((new_w, new_h), Image.NEAREST), dtype=np.uint8)
    return image_r, mask_r


class RandomForestSegmenter:
    """Random Forest based 4-class segmenter.

    Typical use:

        seg = RandomForestSegmenter()
        seg.fit(iter_pairs(images_dir, masks_dir))
        seg.save("rf_deepglobe.joblib")

        seg = RandomForestSegmenter.load("rf_deepglobe.joblib")
        mask, probs = seg.predict(image_rgb_uint8)
    """

    def __init__(
        self,
        feature_config: Optional[FeatureConfig] = None,
        forest_config: Optional[ForestConfig] = None,
        train_config: Optional[TrainConfig] = None,
        predict_config: Optional[PredictConfig] = None,
    ) -> None:
        self.feature_config = feature_config or FeatureConfig()
        self.forest_config = forest_config or ForestConfig()
        self.train_config = train_config or TrainConfig()
        self.predict_config = predict_config or PredictConfig()
        self._model: Optional[RandomForestClassifier] = None
        self._classes: Optional[np.ndarray] = None

    @property
    def is_fitted(self) -> bool:
        return self._model is not None

    def fit(
        self,
        pairs: Iterable[Tuple[str, np.ndarray, np.ndarray]],
        progress: Optional[Iterable] = None,
    ) -> "RandomForestSegmenter":
        """Train on an iterable of (filename, image_rgb_uint8, mask_indexed_uint8)."""
        rng = np.random.default_rng(self.train_config.random_state)

        feature_chunks: list[np.ndarray] = []
        label_chunks: list[np.ndarray] = []

        iterator = pairs if progress is None else progress(pairs)

        for filename, image, mask in iterator:
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"{filename}: expected uint8 RGB image")
            if mask.ndim != 2:
                raise ValueError(f"{filename}: expected 2D indexed mask")

            image_r, mask_r = _resize_pair(image, mask, self.train_config.resize_longest_side)

            stack = extract_feature_stack(image_r, self.feature_config)
            x = stack_to_matrix(stack)
            y = mask_r.reshape(-1).astype(np.int64)

            valid = (y >= 0) & (y < NUM_CLASSES)
            if not np.all(valid):
                x = x[valid]
                y = y[valid]
                mask_for_sampling = y.reshape(-1)
            else:
                mask_for_sampling = y

            if self.train_config.balance_classes:
                idx = _balanced_pixel_indices(
                    mask_for_sampling, self.train_config.samples_per_image, rng
                )
            else:
                n = min(self.train_config.samples_per_image, x.shape[0])
                idx = rng.choice(x.shape[0], size=n, replace=False)

            if idx.size == 0:
                continue

            feature_chunks.append(x[idx])
            label_chunks.append(y[idx])

        if not feature_chunks:
            raise RuntimeError("No training samples were collected. Check input directories.")

        X = np.concatenate(feature_chunks, axis=0)
        y = np.concatenate(label_chunks, axis=0)

        cap = self.train_config.max_total_samples
        if cap is not None and X.shape[0] > cap:
            idx = rng.choice(X.shape[0], size=cap, replace=False)
            X = X[idx]
            y = y[idx]
            print(f"Subsampling training rows to {cap} (was above cap).")

        clf = RandomForestClassifier(
            n_estimators=self.forest_config.n_estimators,
            max_depth=self.forest_config.max_depth,
            min_samples_leaf=self.forest_config.min_samples_leaf,
            n_jobs=self.forest_config.n_jobs,
            class_weight=self.forest_config.class_weight,
            random_state=self.train_config.random_state,
        )
        clf.fit(X, y)

        self._model = clf
        self._classes = clf.classes_.astype(np.int64)
        return self

    def predict(self, image_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict a class mask and per-class probability volume.

        Returns
        -------
        mask  : np.ndarray, shape (H, W), uint8, values in [0, NUM_CLASSES)
        probs : np.ndarray, shape (NUM_CLASSES, H, W), float32 in [0, 1]
        """
        if self._model is None:
            raise RuntimeError("Segmenter is not fitted. Call fit() or load() first.")
        if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("image_rgb must be uint8 with shape (H, W, 3)")

        original_h, original_w = image_rgb.shape[:2]

        if self.predict_config.resize_longest_side is not None:
            longer = max(original_h, original_w)
            if longer > self.predict_config.resize_longest_side:
                scale = self.predict_config.resize_longest_side / float(longer)
                new_w = max(1, int(round(original_w * scale)))
                new_h = max(1, int(round(original_h * scale)))
                image_for_pred = np.array(
                    Image.fromarray(image_rgb).resize((new_w, new_h), Image.BILINEAR),
                    dtype=np.uint8,
                )
            else:
                image_for_pred = image_rgb
        else:
            image_for_pred = image_rgb

        h, w = image_for_pred.shape[:2]
        stack = extract_feature_stack(image_for_pred, self.feature_config)
        x = stack_to_matrix(stack)

        proba = self._model.predict_proba(x)
        full_proba = np.zeros((x.shape[0], NUM_CLASSES), dtype=np.float32)
        for col, class_id in enumerate(self._classes):
            full_proba[:, int(class_id)] = proba[:, col].astype(np.float32, copy=False)

        probs_small = full_proba.reshape(h, w, NUM_CLASSES).transpose(2, 0, 1)
        mask_small = np.argmax(probs_small, axis=0).astype(np.uint8)

        if self.predict_config.postprocess_size and self.predict_config.postprocess_size > 1:
            mask_small = majority_filter(mask_small, size=self.predict_config.postprocess_size)

        if (h, w) != (original_h, original_w):
            mask = np.array(
                Image.fromarray(mask_small).resize((original_w, original_h), Image.NEAREST),
                dtype=np.uint8,
            )
            probs = np.zeros((NUM_CLASSES, original_h, original_w), dtype=np.float32)
            for c in range(NUM_CLASSES):
                probs[c] = np.array(
                    Image.fromarray(probs_small[c]).resize((original_w, original_h), Image.BILINEAR),
                    dtype=np.float32,
                )
        else:
            mask = mask_small
            probs = probs_small.astype(np.float32, copy=False)

        return mask, probs

    def feature_importances(self) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Segmenter is not fitted.")
        return self._model.feature_importances_

    def save(self, path: str) -> None:
        if self._model is None:
            raise RuntimeError("Segmenter is not fitted.")
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        artifact = {
            "format": ARTIFACT_FORMAT,
            "version": __version__,
            "model": self._model,
            "classes": self._classes,
            "feature_config": self.feature_config.to_dict(),
            "forest_config": self.forest_config.__dict__,
            "train_config": self.train_config.__dict__,
            "predict_config": self.predict_config.__dict__,
        }
        joblib.dump(artifact, path)

    @classmethod
    def load(cls, path: str) -> "RandomForestSegmenter":
        artifact = joblib.load(path)
        if not isinstance(artifact, dict) or artifact.get("format") != ARTIFACT_FORMAT:
            raise ValueError(f"Unsupported artifact format at {path}")

        instance = cls(
            feature_config=FeatureConfig.from_dict(artifact["feature_config"]),
            forest_config=ForestConfig(**artifact["forest_config"]),
            train_config=TrainConfig(**artifact["train_config"]),
            predict_config=PredictConfig(**artifact["predict_config"]),
        )
        instance._model = artifact["model"]
        instance._classes = np.asarray(artifact["classes"], dtype=np.int64)
        return instance

"""Smoke tests: build a tiny synthetic dataset and check the API end to end."""

from __future__ import annotations

import numpy as np
import pytest

from landseg_classical import (
    CLASS_COLORS,
    CLASS_NAMES,
    NUM_CLASSES,
    RandomForestSegmenter,
)
from landseg_classical.features import FeatureConfig, extract_feature_stack, feature_names
from landseg_classical.metrics import confusion_matrix, report_from_confusion
from landseg_classical.random_forest import ForestConfig, TrainConfig


def _synthetic_pair(seed: int) -> tuple[str, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    h, w = 64, 64
    image = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)

    # left half = vegetation (green), right half = water (blue)
    image[:, : w // 2] = [40, 160, 60]
    mask[:, : w // 2] = 3
    image[:, w // 2 :] = [30, 60, 180]
    mask[:, w // 2 :] = 2

    # add some noise so the classifier has to work a little
    noise = rng.integers(-15, 15, size=image.shape, dtype=np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return f"sample_{seed}.png", image, mask


def test_constants_match_dl_scheme():
    assert NUM_CLASSES == 4
    assert set(CLASS_NAMES.keys()) == {0, 1, 2, 3}
    assert set(CLASS_COLORS.keys()) == {0, 1, 2, 3}


def test_feature_stack_shape_and_names():
    image = np.zeros((16, 24, 3), dtype=np.uint8)
    config = FeatureConfig()
    stack = extract_feature_stack(image, config)
    assert stack.shape[:2] == (16, 24)
    assert stack.shape[2] == len(feature_names(config))
    assert stack.dtype == np.float32


def test_fit_predict_roundtrip(tmp_path):
    pairs = [_synthetic_pair(i) for i in range(4)]

    seg = RandomForestSegmenter(
        forest_config=ForestConfig(n_estimators=20, n_jobs=1),
        train_config=TrainConfig(samples_per_image=500, resize_longest_side=None),
    )
    seg.fit(pairs)

    _, image, mask = pairs[0]
    pred, probs = seg.predict(image)

    assert pred.shape == mask.shape
    assert pred.dtype == np.uint8
    assert probs.shape == (NUM_CLASSES, *mask.shape)
    assert probs.dtype == np.float32

    cm = confusion_matrix(pred, mask)
    report = report_from_confusion(cm)
    assert report.pixel_accuracy > 0.7

    artifact = tmp_path / "model.joblib"
    seg.save(str(artifact))
    loaded = RandomForestSegmenter.load(str(artifact))
    pred2, _ = loaded.predict(image)
    assert np.array_equal(pred, pred2)

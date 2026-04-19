"""Per-class IoU and Dice. Same flavor as the deep learning training script."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .constants import NUM_CLASSES, CLASS_NAMES


@dataclass
class ClassMetrics:
    iou: float
    dice: float
    support: int


@dataclass
class EvalReport:
    per_class: Dict[int, ClassMetrics]
    mean_iou: float
    mean_dice: float
    pixel_accuracy: float

    def to_dict(self) -> dict:
        return {
            "per_class": {
                int(k): {
                    "name": CLASS_NAMES[int(k)],
                    "iou": float(v.iou),
                    "dice": float(v.dice),
                    "support": int(v.support),
                }
                for k, v in self.per_class.items()
            },
            "mean_iou": float(self.mean_iou),
            "mean_dice": float(self.mean_dice),
            "pixel_accuracy": float(self.pixel_accuracy),
        }


def confusion_matrix(pred: np.ndarray, target: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {target.shape}")
    valid = (target >= 0) & (target < num_classes)
    p = pred[valid].astype(np.int64)
    t = target[valid].astype(np.int64)
    indices = t * num_classes + p
    cm = np.bincount(indices, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    return cm


def report_from_confusion(cm: np.ndarray) -> EvalReport:
    num_classes = cm.shape[0]
    per_class: Dict[int, ClassMetrics] = {}
    ious: List[float] = []
    dices: List[float] = []

    total = cm.sum()
    correct = np.trace(cm)
    pixel_acc = float(correct) / float(total) if total > 0 else 0.0

    for c in range(num_classes):
        tp = float(cm[c, c])
        fn = float(cm[c, :].sum() - tp)
        fp = float(cm[:, c].sum() - tp)
        support = int(cm[c, :].sum())
        denom_iou = tp + fp + fn
        denom_dice = 2.0 * tp + fp + fn
        iou = tp / denom_iou if denom_iou > 0 else float("nan")
        dice = (2.0 * tp) / denom_dice if denom_dice > 0 else float("nan")
        per_class[c] = ClassMetrics(iou=iou, dice=dice, support=support)
        if support > 0:
            ious.append(iou)
            dices.append(dice)

    mean_iou = float(np.mean(ious)) if ious else 0.0
    mean_dice = float(np.mean(dices)) if dices else 0.0

    return EvalReport(
        per_class=per_class,
        mean_iou=mean_iou,
        mean_dice=mean_dice,
        pixel_accuracy=pixel_acc,
    )

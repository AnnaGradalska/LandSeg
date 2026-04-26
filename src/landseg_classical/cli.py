"""Command line entry points: train, evaluate, predict.

Usage examples:

    landseg-classical train --images data_deepglobe/train/images \\
                            --masks  data_deepglobe/train/masks \\
                            --output rf_deepglobe.joblib

    landseg-classical evaluate --model rf_deepglobe.joblib \\
                               --images data_deepglobe/val/images \\
                               --masks  data_deepglobe/val/masks \\
                               --report report.json

    landseg-classical predict --model rf_deepglobe.joblib \\
                              --image foo.png --out-mask foo_mask.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List, Optional

import numpy as np
from PIL import Image
from tqdm import tqdm

from ._version import __version__
from .constants import CLASS_COLORS, NUM_CLASSES
from .features import FeatureConfig
from .io_utils import iter_pairs, load_rgb, load_mask_indexed
from .metrics import confusion_matrix, report_from_confusion
from .random_forest import (
    ForestConfig,
    PredictConfig,
    RandomForestSegmenter,
    TrainConfig,
)


def _add_feature_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--no-rgb", action="store_true")
    parser.add_argument("--no-hsv", action="store_true")
    parser.add_argument("--no-lab", action="store_true")
    parser.add_argument("--no-indices", action="store_true")
    parser.add_argument("--no-texture", action="store_true")
    parser.add_argument("--texture-window", type=int, default=5)


def _feature_config_from_args(args: argparse.Namespace) -> FeatureConfig:
    return FeatureConfig(
        use_rgb=not args.no_rgb,
        use_hsv=not args.no_hsv,
        use_lab=not args.no_lab,
        use_indices=not args.no_indices,
        use_texture=not args.no_texture,
        texture_window=args.texture_window,
    )


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape[:2]
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id, color in CLASS_COLORS.items():
        out[mask == class_id] = color
    return out


def cmd_train(args: argparse.Namespace) -> int:
    feature_config = _feature_config_from_args(args)
    train_config = TrainConfig(
        samples_per_image=args.samples_per_image,
        balance_classes=not args.no_balance,
        resize_longest_side=args.resize,
        random_state=args.random_state,
        max_total_samples=args.max_total_samples,
    )
    forest_config = ForestConfig(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        n_jobs=args.n_jobs,
        class_weight=None if args.no_class_weight else "balanced",
    )

    seg = RandomForestSegmenter(
        feature_config=feature_config,
        forest_config=forest_config,
        train_config=train_config,
    )

    pairs = iter_pairs(args.images, args.masks)
    print(f"Training random forest on images={args.images} masks={args.masks}")
    seg.fit(pairs, progress=lambda it: tqdm(it, desc="sampling", unit="img"))

    seg.save(args.output)
    print(f"Saved model to {args.output}")

    importances = seg.feature_importances()
    print("Top feature importances:")
    order = np.argsort(importances)[::-1]
    for rank, idx in enumerate(order[:10], 1):
        print(f"  {rank:2d}. feature[{idx}] = {importances[idx]:.4f}")

    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    seg = RandomForestSegmenter.load(args.model)
    if args.resize is not None:
        seg.predict_config.resize_longest_side = args.resize
    if args.postprocess_size is not None:
        seg.predict_config.postprocess_size = args.postprocess_size

    cm_total = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    times: List[float] = []
    n_images = 0

    for filename, image, mask in tqdm(
        iter_pairs(args.images, args.masks), desc="evaluating", unit="img"
    ):
        t0 = time.perf_counter()
        pred, _ = seg.predict(image)
        dt = time.perf_counter() - t0
        times.append(dt)
        cm_total += confusion_matrix(pred, mask)
        n_images += 1

    if n_images == 0:
        print("No image/mask pairs were found.")
        return 1

    report = report_from_confusion(cm_total)
    out = report.to_dict()
    out["num_images"] = n_images
    out["mean_inference_seconds"] = float(np.mean(times)) if times else 0.0
    out["model"] = os.path.abspath(args.model)
    out["version"] = __version__

    text = json.dumps(out, indent=2)
    print(text)
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)) or ".", exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Report saved to {args.report}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    seg = RandomForestSegmenter.load(args.model)
    if args.resize is not None:
        seg.predict_config.resize_longest_side = args.resize
    if args.postprocess_size is not None:
        seg.predict_config.postprocess_size = args.postprocess_size

    image = load_rgb(args.image)
    t0 = time.perf_counter()
    mask, probs = seg.predict(image)
    dt = time.perf_counter() - t0
    print(f"Predicted in {dt:.3f} s, mask shape={mask.shape}, probs shape={probs.shape}")

    if args.out_mask:
        Image.fromarray(mask).save(args.out_mask)
        print(f"Saved mask to {args.out_mask}")
    if args.out_overlay:
        colored = colorize_mask(mask)
        blended = (0.5 * image.astype(np.float32) + 0.5 * colored.astype(np.float32)).astype(np.uint8)
        Image.fromarray(blended).save(args.out_overlay)
        print(f"Saved overlay to {args.out_overlay}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="landseg-classical")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train a Random Forest on labelled images.")
    train.add_argument("--images", required=True, help="Directory with training images.")
    train.add_argument("--masks", required=True, help="Directory with training masks (indexed 0..3).")
    train.add_argument("--output", required=True, help="Path to write the .joblib artifact.")
    train.add_argument("--samples-per-image", type=int, default=30000)
    train.add_argument("--no-balance", action="store_true", help="Disable class-balanced sampling.")
    train.add_argument("--resize", type=int, default=1024, help="Resize longest side before sampling.")
    train.add_argument("--n-estimators", type=int, default=200)
    train.add_argument("--max-depth", type=int, default=None)
    train.add_argument("--min-samples-leaf", type=int, default=1)
    train.add_argument("--n-jobs", type=int, default=-1)
    train.add_argument("--no-class-weight", action="store_true")
    train.add_argument("--random-state", type=int, default=42)
    train.add_argument(
        "--max-total-samples",
        type=int,
        default=None,
        help="Cap total training rows after sampling (use on low-RAM machines, e.g. 5000000).",
    )
    _add_feature_flags(train)
    train.set_defaults(func=cmd_train)

    evaluate = sub.add_parser("evaluate", help="Evaluate a trained model on a labelled set.")
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--images", required=True)
    evaluate.add_argument("--masks", required=True)
    evaluate.add_argument("--report", default=None, help="Optional path to dump JSON metrics.")
    evaluate.add_argument("--resize", type=int, default=None)
    evaluate.add_argument("--postprocess-size", type=int, default=None)
    evaluate.set_defaults(func=cmd_evaluate)

    predict = sub.add_parser("predict", help="Run inference on a single image.")
    predict.add_argument("--model", required=True)
    predict.add_argument("--image", required=True)
    predict.add_argument("--out-mask", default=None)
    predict.add_argument("--out-overlay", default=None)
    predict.add_argument("--resize", type=int, default=None)
    predict.add_argument("--postprocess-size", type=int, default=None)
    predict.set_defaults(func=cmd_predict)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

# landseg-classical

Classical (non deep learning) baseline for satellite land cover segmentation on the
DeepGlobe 4-class scheme used in the `PredicitonMapProject` master thesis project.

The package implements a Random Forest classifier on per-pixel hand-crafted
features (RGB, HSV, Lab, simple RGB-only vegetation and water indices, and a
couple of texture descriptors). It is intentionally designed as a fair but
limited baseline: same training images, same labels, same evaluation
protocol as the deep learning models, so the comparison in the thesis is
apples to apples.

Class scheme (matches the deep learning models):

| id | name       | color   |
|----|------------|---------|
| 0  | Other      | grey    |
| 1  | Urban      | red     |
| 2  | Water      | blue    |
| 3  | Vegetation | green   |

## Install

```bash
pip install git+https://github.com/AnnaGradalska/landseg-classical@v0.1.0
```

For local development:

```bash
pip install -e .
```

## Train a model

DeepGlobe folder layout expected (already produced by `download_deepglobe.py` in
`PredicitonMapProject`):

```
data_deepglobe/
  train/
    images/*.png
    masks/*.png   # indexed values 0..3
  val/
    images/*.png
    masks/*.png
```

Train the Random Forest:

```bash
landseg-classical train \
  --images data_deepglobe/train/images \
  --masks  data_deepglobe/train/masks \
  --output rf_deepglobe.joblib \
  --samples-per-image 30000 \
  --resize 1024 \
  --n-estimators 200
```

`--resize 1024` shrinks each training image so that the longest side is at most
1024 pixels before sampling. It speeds up training a lot and keeps the model
file small. Drop the flag if you want full resolution.

## Evaluate

```bash
landseg-classical evaluate \
  --model rf_deepglobe.joblib \
  --images data_deepglobe/val/images \
  --masks  data_deepglobe/val/masks \
  --report report.json
```

The report contains per-class IoU and Dice, mean IoU and Dice, pixel accuracy
and mean inference time per image. Numbers are computed the same way as in the
deep learning training script so they go side by side in the thesis tables.

## Predict on a single image

```bash
landseg-classical predict \
  --model rf_deepglobe.joblib \
  --image foo.png \
  --out-mask foo_mask.png \
  --out-overlay foo_overlay.png
```

## Use from Python

```python
import numpy as np
from PIL import Image
from landseg_classical import RandomForestSegmenter, CLASS_NAMES, CLASS_COLORS

seg = RandomForestSegmenter.load("rf_deepglobe.joblib")
image = np.array(Image.open("foo.png").convert("RGB"))

mask, probs = seg.predict(image)
# mask:  uint8, shape (H, W), values in {0, 1, 2, 3}
# probs: float32, shape (4, H, W)
```

The output format intentionally mirrors what the deep learning inference path
produces (`mask H x W`, `probs C x H x W`), so the same downstream rendering
and statistics code can be reused without changes.

"""Shared constants. Mirrors the class scheme used by the deep learning models."""

NUM_CLASSES = 4

CLASS_NAMES = {
    0: "Other",
    1: "Urban",
    2: "Water",
    3: "Vegetation",
}

CLASS_COLORS = {
    0: (128, 128, 128),
    1: (255, 0, 0),
    2: (0, 0, 255),
    3: (0, 255, 0),
}

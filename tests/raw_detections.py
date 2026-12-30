"""Raw detector output for tests, built from the finished boxes a test wants back"""
from __future__ import annotations

import numpy as np

# more anchors than 4 + n_classes rows, so the output can't be mistaken for an export with NMS built in
N_ANCHORS = 32


def v1000_raw(boxes, n_classes=3):
    """
    Raw MegaDetector v1000 output for one image, [4 + n_classes, N_ANCHORS], that non-max suppression turns
    back into the given boxes (as long as no two of the same class overlap much)

    Args:
        boxes: (x1, y1, x2, y2, conf, class) rows in model-input pixels, class counted from 0
        n_classes: number of classes the model has

    Returns:
        np.ndarray: the raw output; unused anchors score 0, so they're filtered out
    """
    out = np.zeros((4 + n_classes, N_ANCHORS), np.float32)
    for anchor, (x1, y1, x2, y2, conf, cls) in enumerate(boxes):
        # YOLO gives centre x, centre y, width, height
        out[:4, anchor] = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        out[4 + int(cls), anchor] = conf
    return out

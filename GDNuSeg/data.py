import math
from typing import Tuple

import cv2
import numpy as np


# (output channels, GLCM distance, Gaussian radius) from Sections 4.1 and 4.6.
DATASET_SETTINGS = {
    "monuseg": (1, 5, 2),
    "tnbc": (1, 4, 3),
    "dsb2018": (1, 4, 4),
    "conic": (7, 6, 4),
    "consep": (5, 7, 6),
}


def compute_glcm_matrix(
    image_rgb: np.ndarray,
    levels: int = 256,
    distance: int = 4,
    angles: Tuple[float, ...] = (0.0, math.pi / 4.0, math.pi / 2.0),
) -> np.ndarray:
    """Compute the symmetric probability matrices in Eq. (2), one per angle."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    quantized = gray.astype(np.int32) * levels // 256
    matrices = []
    for theta in angles:
        dx = round(math.cos(theta) * distance)
        dy = round(math.sin(theta) * distance)
        y0, y1 = max(0, -dy), min(height, height - dy)
        x0, x1 = max(0, -dx), min(width, width - dx)
        if y1 <= y0 or x1 <= x0:
            matrices.append(np.zeros((levels, levels), dtype=np.float32))
            continue

        first = quantized[y0:y1, x0:x1].ravel()
        second = quantized[y0 + dy:y1 + dy, x0 + dx:x1 + dx].ravel()
        counts = np.bincount(first * levels + second, minlength=levels ** 2)
        counts = counts.reshape(levels, levels)
        symmetric = counts + counts.T
        matrices.append((symmetric / (symmetric.sum() + 1e-12)).astype(np.float32))

    return np.stack(matrices, axis=-1)

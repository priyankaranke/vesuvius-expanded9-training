"""Pinned Youssef coverage and Gaussian blend helpers."""
import math
import numpy as np
import cv2

def gkern(kernlen: int = 64, nsig: float = 1.0) -> np.ndarray:
    """2D Gaussian kernel built from the normal CDF (identical to the training-time kernel)."""
    x = np.linspace(-nsig, nsig, kernlen + 1)
    cdf = 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))
    kern1d = np.diff(cdf)
    kern2d = np.outer(kern1d, kern1d)
    return kern2d / kern2d.sum()

def coverage_mask(stack: np.ndarray) -> np.ndarray:
    coverage = (stack.max(axis=2) > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    return cv2.morphologyEx(coverage, cv2.MORPH_CLOSE, kernel)

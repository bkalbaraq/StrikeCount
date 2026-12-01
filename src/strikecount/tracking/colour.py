"""A fighter's colour signature: what their top looks like, as a colour histogram.

In sparring the two fighters cross, clinch and overlap. Box positions alone
can't say who is who after that, but clothes can: the rule for sparring is
that the fighters wear clearly different colours.

The signature is a hue/saturation/brightness histogram of the torso (the area
between the shoulders and the hips, found from the skeleton). Brightness is
included so that black vs white shirts, which have no real hue, still differ.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..pose.keypoints import KP

BINS = (8, 4, 4)  # hue, saturation, value
TORSO = [KP.LEFT_SHOULDER, KP.RIGHT_SHOULDER, KP.RIGHT_HIP, KP.LEFT_HIP]
SHRINK = 0.8  # stay inside the torso, so arms and background at the edges don't leak in
MIN_PIXELS = 40


def torso_signature(frame_bgr: np.ndarray, keypoints: np.ndarray, scores: np.ndarray,
                    threshold: float) -> np.ndarray | None:
    """Colour histogram of the torso (sums to 1), or None if the torso isn't clearly visible."""
    if any(scores[i] < threshold for i in TORSO):
        return None
    quad = keypoints[TORSO].astype(np.float32)
    centre = quad.mean(axis=0)
    quad = centre + SHRINK * (quad - centre)
    h, w = frame_bgr.shape[:2]
    x1, y1 = np.floor(quad.min(axis=0)).astype(int)
    x2, y2 = np.ceil(quad.max(axis=0)).astype(int)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    patch = frame_bgr[y1:y2, x1:x2]
    mask = np.zeros(patch.shape[:2], np.uint8)
    hull = cv2.convexHull((quad - [x1, y1]).astype(np.int32))  # a side-on torso can make a "twisted" quad
    cv2.fillConvexPoly(mask, hull, 255)
    if int(np.count_nonzero(mask)) < MIN_PIXELS:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, list(BINS), [0, 180, 0, 256, 0, 256]).ravel()
    total = float(hist.sum())
    return (hist / total).astype(np.float32) if total > 0 else None


def colour_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Bhattacharyya distance of two signatures: 0 = identical colours, 1 = nothing in common."""
    overlap = float(np.sum(np.sqrt(a * b)))
    return math.sqrt(max(0.0, 1.0 - overlap))

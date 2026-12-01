"""Turn raw keypoints into body-relative arm measurements.

Why "body-relative"? If we watched the wrist in plain image pixels, two things
would break the counter:

1. **Distance to the camera.** A jab at 4 m moves the wrist half as many pixels
   as the same jab at 2 m. So every distance here is divided by your **torso
   length** (mid-shoulder to mid-hip). "0.5" means "half a torso", whatever the
   distance. We use the torso and not the shoulder width because a boxing stance
   turns the shoulders sideways to the camera, which shrinks the shoulder width
   in the picture, while the torso length barely changes.
2. **Moving your whole body.** Stepping forward moves the wrist too, but it isn't
   a punch. So the wrist is measured **relative to the shoulder on the same
   side**: if the whole body moves, wrist and shoulder move together and the
   difference stays the same.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..pose.keypoints import ARM_JOINTS, KP


def elbow_angle_deg(shoulder: np.ndarray, elbow: np.ndarray, wrist: np.ndarray) -> float:
    """Angle at the elbow in degrees: about 180 = straight arm, about 60-90 = tight guard."""
    a = shoulder - elbow
    b = wrist - elbow
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return float("nan")
    cos = float(np.dot(a, b)) / (na * nb)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


class TorsoScale:
    """Keeps a steady estimate of the torso length in pixels.

    The torso length changes slowly (only when you walk closer or further
    away), so it is heavily smoothed: a single bad hip keypoint must not make
    every distance on that frame jump.
    """

    def __init__(self, keypoint_threshold: float = 0.3, smoothing: float = 0.05):
        self.threshold = keypoint_threshold
        self.smoothing = smoothing
        self.value: float | None = None

    def reset(self) -> None:
        self.value = None

    def update(self, kpts: np.ndarray, scores: np.ndarray) -> float | None:
        thr = self.threshold
        ls, rs, lh, rh = KP.LEFT_SHOULDER, KP.RIGHT_SHOULDER, KP.LEFT_HIP, KP.RIGHT_HIP
        measured = None
        if min(scores[ls], scores[rs], scores[lh], scores[rh]) >= thr:
            mid_s = (kpts[ls] + kpts[rs]) / 2.0
            mid_h = (kpts[lh] + kpts[rh]) / 2.0
            measured = float(np.linalg.norm(mid_s - mid_h))
        else:
            # One side hidden (e.g. turned sideways): use whichever side is visible.
            for s, h in ((ls, lh), (rs, rh)):
                if scores[s] >= thr and scores[h] >= thr:
                    measured = float(np.linalg.norm(kpts[s] - kpts[h]))
                    break
        if measured is None or measured < 10.0:  # nothing usable on this frame
            return self.value
        if self.value is None:
            self.value = measured
        else:
            self.value += self.smoothing * (measured - self.value)
        return self.value


@dataclass
class ArmPoint:
    """One arm on one frame, in torso units, relative to its shoulder."""

    wrist: np.ndarray | None  # (2,) wrist minus shoulder, divided by torso length; None if not visible
    elbow_deg: float  # NaN if not visible
    elbow: np.ndarray | None = None  # (2,) elbow minus shoulder, torso units; backup when wrist is hidden


def arm_points(kpts: np.ndarray, scores: np.ndarray, torso: float, threshold: float) -> dict[str, ArmPoint]:
    """Body-relative wrist position, elbow angle, and elbow position for both arms."""
    out: dict[str, ArmPoint] = {}
    for side, (s, e, w) in ARM_JOINTS.items():
        wrist = None
        if scores[s] >= threshold and scores[w] >= threshold:
            wrist = (kpts[w] - kpts[s]) / torso
        elbow_pos = None
        if scores[s] >= threshold and scores[e] >= threshold:
            elbow_pos = (kpts[e] - kpts[s]) / torso
        elbow = float("nan")
        if min(scores[s], scores[e], scores[w]) >= threshold:
            elbow = elbow_angle_deg(kpts[s], kpts[e], kpts[w])
        out[side] = ArmPoint(wrist, elbow, elbow_pos)
    return out

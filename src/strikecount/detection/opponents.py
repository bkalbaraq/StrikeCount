"""Sparring: two fighters face each other, so each one's "forward" is toward the other.

The strike rules reject movements that head *backward* (winding up a punch).
In shadowboxing, "forward" is learned from your first straight punches. In
sparring that went wrong: in the first sparring sessions one fighter's
learned direction was backwards most of the time, and their real punches
were rejected as wind-ups. But in sparring the answer is simply known: each
fighter faces the opponent.
"""

from __future__ import annotations

import numpy as np

from ..pose.keypoints import KP
from .strikes import StrikeDetector

TORSO = [KP.LEFT_SHOULDER, KP.RIGHT_SHOULDER, KP.LEFT_HIP, KP.RIGHT_HIP]


def body_x(kpts: np.ndarray | None, scores: np.ndarray | None, threshold: float) -> float | None:
    """Horizontal position of the torso (pixels), if enough of it is visible."""
    if kpts is None or scores is None or np.isnan(kpts[0, 0]):
        return None
    visible = [j for j in TORSO if scores[j] >= threshold]
    if len(visible) < 2:
        return None
    return float(np.mean(kpts[visible, 0]))


MIN_APART_PX = 40.0  # closer than this (e.g. one in front of the other) says nothing about direction


def face_each_other(detectors: dict[str, StrikeDetector], xs: dict[str, float | None]) -> None:
    """Point fighter A's "forward" at B and B's at A, when both are in view and apart (else keep the last)."""
    a, b = xs.get("A"), xs.get("B")
    if a is None or b is None or abs(a - b) < MIN_APART_PX:
        return
    detectors["A"].face(b - a)
    detectors["B"].face(a - b)


class OpponentFacing:
    """Keeps sparring fighters facing each other, and clears stale facing when one leaves view.

    While both fighters are visible and apart, each faces the other. If one
    fighter disappears for longer than ``timeout`` seconds, the locked facing
    is cleared so the remaining fighter isn't stuck with a stale direction if
    they cross to the other side of the frame.
    """

    def __init__(self, timeout: float = 1.0):
        self.timeout = timeout
        self._last_both_t: float | None = None

    def reset(self) -> None:
        self._last_both_t = None

    def update(self, t: float, detectors: dict[str, StrikeDetector], xs: dict[str, float | None]) -> None:
        a, b = xs.get("A"), xs.get("B")
        if a is not None and b is not None and abs(a - b) >= MIN_APART_PX:
            detectors["A"].face(b - a)
            detectors["B"].face(a - b)
            self._last_both_t = t
        elif self._last_both_t is not None and self.timeout > 0 and t - self._last_both_t > self.timeout:
            for d in detectors.values():
                d.facing.reset()
            self._last_both_t = None

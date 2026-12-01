"""The One Euro filter: smoothing that gets out of the way when things move fast.

Keypoints from a pose model jitter by a few pixels from frame to frame, even
when you stand still. A plain moving average would remove the jitter, but it
would also make every punch look slower and shorter (the average lags behind
a fast wrist), which is exactly what a strike counter can't afford.

The One Euro filter (Casiez, Roussel & Vogel, CHI 2012) solves this by
changing how much it smooths depending on speed:

- **slow movement** (standing in guard): heavy smoothing, so jitter disappears;
- **fast movement** (a punch): almost no smoothing, so there's almost no lag.

Two knobs control it:

- ``min_cutoff`` (Hz): how much to smooth when still. Lower = smoother.
- ``beta``: how quickly smoothing turns off as speed rises. Higher = less lag
  on fast moves (but a bit more jitter at medium speed).

Reference: https://gery.casiez.net/1euro/
"""

from __future__ import annotations

import math

import numpy as np


def _alpha(cutoff_hz: float, dt: float) -> float:
    """Smoothing factor of a first-order low-pass filter for this cutoff and time step."""
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """One Euro filter for a vector (e.g. an (x, y) point). Works with any shape."""

    def __init__(self, min_cutoff: float = 1.5, beta: float = 0.5, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None  # last filtered value
        self._dx: np.ndarray | None = None  # last filtered derivative
        self._t: float | None = None

    @property
    def value(self) -> np.ndarray | None:
        return None if self._x is None else self._x.copy()

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._x is None or self._t is None or t <= self._t:
            # First sample (or a repeated timestamp): nothing to smooth against yet.
            if self._x is None or self._t is None:
                self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return self._x.copy()
        dt = t - self._t
        self._t = t

        # 1. Smooth the derivative (speed), with a fixed cutoff.
        dx = (x - self._x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1.0 - a_d) * self._dx

        # 2. Faster movement -> higher cutoff -> less smoothing, less lag.
        speed = float(np.linalg.norm(self._dx))
        cutoff = self.min_cutoff + self.beta * speed
        a = _alpha(cutoff, dt)
        self._x = a * x + (1.0 - a) * self._x
        return self._x.copy()

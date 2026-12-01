"""Synthetic boxers: keypoint sequences with known punches, for testing the detector.

A fake orthodox boxer stands in guard in the middle of a 1280x720 frame. You
describe what each hand does (a jab out and back, a slow reach, a small guard
adjustment...) and :func:`render` produces the 17 COCO keypoints for every
frame at 30 FPS, with a little pixel noise like a real pose model.

Everything is described in torso lengths, so the same "script" can be
rendered for a boxer near the camera (big torso in pixels) or far away.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from strikecount.pose.keypoints import KP

FPS = 30.0
UPPER_ARM = 0.5  # torso lengths
FOREARM = 0.5


@dataclass
class Move:
    """The wrist goes from guard to guard + ``offset`` and back."""

    start: float  # seconds
    side: str  # "left" or "right"
    offset: tuple[float, float]  # (dx, dy) in torso lengths, image directions (x right, y down)
    t_out: float = 0.15  # seconds to full extension
    hold: float = 0.0  # seconds held at full extension
    t_back: float = 0.2  # seconds to come back
    via: tuple[float, float] | None = None  # optional mid-point, to bend the path into an arc (hooks)


def jab(start: float, reach: float = 0.8, **kw) -> Move:
    return Move(start, "left", (-reach, -0.05), **kw)


def cross(start: float, reach: float = 0.9, **kw) -> Move:
    return Move(start, "right", (-reach, -0.05), **kw)


def _smooth(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _move_offset(move: Move, t: np.ndarray) -> np.ndarray:
    """(N, 2) offset from guard produced by one move at times t."""
    out_end = move.start + move.t_out
    back_start = out_end + move.hold
    up = _smooth((t - move.start) / move.t_out)
    down = _smooth((t - back_start) / move.t_back)
    amount = np.where(t < back_start, up, 1.0 - down)
    target = np.asarray(move.offset, dtype=float)
    path = amount[:, None] * target[None, :]
    if move.via is not None:
        # Bulge the straight path sideways in the middle: an arc like a hook.
        bulge = np.sin(np.pi * amount)[:, None] * np.asarray(move.via, dtype=float)[None, :]
        path = path + bulge
    return path


def _elbow(shoulder: np.ndarray, wrist: np.ndarray, side_sign: float) -> np.ndarray:
    """Two-link arm: put the elbow where an upper arm and forearm of fixed length meet."""
    d = wrist - shoulder
    dist = float(np.linalg.norm(d))
    reach = UPPER_ARM + FOREARM
    dist_c = min(max(dist, 1e-6), reach * 0.999)
    a = (UPPER_ARM**2 - FOREARM**2 + dist_c**2) / (2 * dist_c)
    h = np.sqrt(max(UPPER_ARM**2 - a * a, 0.0))
    u = d / max(dist, 1e-6)
    perp = np.array([-u[1], u[0]]) * side_sign
    if perp[1] < 0:  # a real elbow hangs below the shoulder-wrist line, not above the head
        perp = -perp
    return shoulder + u * a + perp * h


def render(moves: list[Move], duration: float, torso_px: float = 200.0, center=(640.0, 330.0),
           noise_px: float = 1.0, body_shift: tuple[float, float] | None = None,
           hide: dict[str, list[tuple[float, float]]] | None = None, seed: int = 0):
    """Return (times, keypoints (N,17,2), scores (N,17)).

    ``body_shift``: the whole body slides by this many torso lengths over the clip
    (a step), to check that moving your feet isn't a punch.
    ``hide``: {"left": [(t0, t1), ...]} makes that wrist invisible in those intervals.
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration * FPS))
    t = np.arange(n) / FPS
    tp = torso_px
    cx, cy = center

    base = np.zeros((17, 2))
    base[KP.NOSE] = (cx - 0.05 * tp, cy - 0.45 * tp)
    base[KP.LEFT_EYE] = (cx - 0.08 * tp, cy - 0.5 * tp)
    base[KP.RIGHT_EYE] = (cx - 0.02 * tp, cy - 0.5 * tp)
    base[KP.LEFT_EAR] = (cx - 0.12 * tp, cy - 0.47 * tp)
    base[KP.RIGHT_EAR] = (cx + 0.04 * tp, cy - 0.47 * tp)
    # Orthodox stance seen from the side-front: lead (left) shoulder towards the camera's left.
    base[KP.LEFT_SHOULDER] = (cx - 0.18 * tp, cy - 0.2 * tp)
    base[KP.RIGHT_SHOULDER] = (cx + 0.12 * tp, cy - 0.2 * tp)
    base[KP.LEFT_HIP] = (cx - 0.12 * tp, cy + 0.8 * tp)
    base[KP.RIGHT_HIP] = (cx + 0.1 * tp, cy + 0.8 * tp)
    base[KP.LEFT_KNEE] = (cx - 0.2 * tp, cy + 1.3 * tp)
    base[KP.RIGHT_KNEE] = (cx + 0.15 * tp, cy + 1.3 * tp)
    base[KP.LEFT_ANKLE] = (cx - 0.25 * tp, cy + 1.8 * tp)
    base[KP.RIGHT_ANKLE] = (cx + 0.2 * tp, cy + 1.8 * tp)
    guard = {"left": np.array([-0.15, -0.05]), "right": np.array([-0.2, 0.0])}  # wrist - shoulder, torso units

    kpts = np.repeat(base[None], n, axis=0)
    offsets = {s: np.zeros((n, 2)) for s in ("left", "right")}
    for m in moves:
        offsets[m.side] += _move_offset(m, t)

    for side, (s_i, e_i, w_i), sign in (("left", (KP.LEFT_SHOULDER, KP.LEFT_ELBOW, KP.LEFT_WRIST), 1.0),
                                        ("right", (KP.RIGHT_SHOULDER, KP.RIGHT_ELBOW, KP.RIGHT_WRIST), 1.0)):
        sh = base[s_i]
        for i in range(n):
            rel = guard[side] + offsets[side][i]  # torso units
            w = sh + rel * tp
            kpts[i, w_i] = w
            kpts[i, e_i] = _elbow(sh / tp, w / tp, sign) * tp

    if body_shift is not None:
        frac = (t / max(duration, 1e-6))[:, None, None]
        kpts = kpts + frac * np.asarray(body_shift)[None, None, :] * tp

    kpts = kpts + rng.normal(0.0, noise_px, kpts.shape)
    scores = np.full((n, 17), 0.9)
    for side, intervals in (hide or {}).items():
        w_i = KP.LEFT_WRIST if side == "left" else KP.RIGHT_WRIST
        for t0, t1 in intervals:
            scores[(t >= t0) & (t < t1), w_i] = 0.05
    return t, kpts, scores


def run(detector, t, kpts, scores):
    """Feed a rendered clip to a detector; return all events."""
    events = []
    for i in range(len(t)):
        events.extend(detector.update(float(t[i]), kpts[i], scores[i]).events)
    return events

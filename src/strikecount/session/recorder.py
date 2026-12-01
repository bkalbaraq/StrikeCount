"""Records the skeleton of every frame, so a session can be replayed later.

Only the 17 keypoints and their confidences per frame are saved here, with
timestamps (about 4 MB for 10 minutes). Together with markers for
Start/Pause/Reset, that's enough to run the strike detector again over a
real session with different thresholds: ``python scripts/replay.py``.
The raw video is optional and saved separately (F9, see ``video_recorder.py``).
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

from ..pose.keypoints import NUM_KEYPOINTS

log = logging.getLogger(__name__)


class KeypointRecorder:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._t: list[float] = []
        self._kpts: list[np.ndarray] = []
        self._scores: list[np.ndarray] = []
        self._marker_t: list[float] = []
        self._marker_name: list[str] = []
        self._empty_k = np.full((NUM_KEYPOINTS, 2), np.nan, np.float32)
        self._empty_s = np.zeros(NUM_KEYPOINTS, np.float32)
        # Sparring: Fighter B's skeleton per frame ("keypoints" is then Fighter A).
        self._kpts_b: list[np.ndarray] = []
        self._scores_b: list[np.ndarray] = []
        self._has_b = False

    def add(self, t: float, kpts: np.ndarray | None, scores: np.ndarray | None,
            kpts_b: np.ndarray | None = None, scores_b: np.ndarray | None = None) -> None:
        """One processed frame (called from the engine thread). None = nobody in view.

        In sparring, ``kpts``/``scores`` are Fighter A and ``kpts_b``/``scores_b`` Fighter B.
        """
        with self._lock:
            self._t.append(t)
            self._kpts.append(self._empty_k if kpts is None else np.asarray(kpts, np.float32))
            self._scores.append(self._empty_s if scores is None else np.asarray(scores, np.float32))
            self._kpts_b.append(self._empty_k if kpts_b is None else np.asarray(kpts_b, np.float32))
            self._scores_b.append(self._empty_s if scores_b is None else np.asarray(scores_b, np.float32))
            self._has_b = self._has_b or kpts_b is not None

    def marker(self, t: float, name: str) -> None:
        with self._lock:
            self._marker_t.append(t)
            self._marker_name.append(name)

    def __len__(self) -> int:
        return len(self._t)

    def save(self) -> None:
        """Write everything so far (safe to call repeatedly; the file is replaced)."""
        with self._lock:
            if not self._t:
                return
            data = {
                "t": np.asarray(self._t, np.float64),
                "keypoints": np.stack(self._kpts),
                "scores": np.stack(self._scores),
                "marker_t": np.asarray(self._marker_t, np.float64),
                "marker_name": np.asarray(self._marker_name, dtype=str),
            }
            if self._has_b:
                data["keypoints_b"] = np.stack(self._kpts_b)
                data["scores_b"] = np.stack(self._scores_b)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.stem + ".tmp.npz")
            np.savez_compressed(tmp, **data)
            tmp.replace(self.path)
        except OSError as exc:
            log.warning("Could not save the keypoint recording: %s", exc)


def load_recording(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}

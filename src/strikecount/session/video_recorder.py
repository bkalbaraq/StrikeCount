"""Non-blocking raw video recording paired with the skeleton recording.

Pressing F9 in the app starts writing raw camera frames to
``data/logs/video_<stamp>.avi`` alongside ``keypoints_<stamp>.npz`` and
``strikes_<stamp>.csv`` (same session stamp).

Design choices:
- **MJPG in AVI**: every frame is an independent keyframe, so OpenCV seeking
  (``CAP_PROP_POS_FRAMES``) is frame-exact for frame-by-frame review.
- **Background writer thread with a small bounded queue**: :meth:`add` never
  blocks the pose pipeline. If disk encoding falls behind, video frames are
  dropped and counted rather than adding latency to live punch counting.
- **Exact timestamp index**: ``video_<stamp>.npz`` stores the ``perf_counter``
  timestamp of every frame actually written to the AVI (same clock as
  ``keypoints_<stamp>.npz``), so dropped frames never shift video/skeleton
  alignment.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

_CLIP_SUFFIX_RE = re.compile(r"_(\d+)$")


def next_video_path(folder: Path, stamp: str) -> Path:
    """Return the first unused ``video_<stamp>[_N].avi`` path in ``folder``."""
    first = folder / f"video_{stamp}.avi"
    if not first.exists():
        return first
    n = 2
    while True:
        candidate = folder / f"video_{stamp}_{n}.avi"
        if not candidate.exists():
            return candidate
        n += 1


def find_paired_videos(keypoints_path: Path) -> list[Path]:
    """Return all ``video_<stamp>[_N].avi`` clips paired with ``keypoints_<stamp>.npz``."""
    stem = keypoints_path.stem
    if not stem.startswith("keypoints_"):
        return []
    stamp = stem.removeprefix("keypoints_")
    folder = keypoints_path.parent
    found: list[tuple[int, Path]] = []
    first = folder / f"video_{stamp}.avi"
    if first.exists():
        found.append((1, first))
    for p in folder.glob(f"video_{stamp}_*.avi"):
        m = _CLIP_SUFFIX_RE.search(p.stem)
        if m:
            found.append((int(m.group(1)), p))
    found.sort(key=lambda item: item[0])
    return [p for _, p in found]


def find_paired_keypoints(video_path: Path) -> Path | None:
    """Return the ``keypoints_<stamp>.npz`` file paired with a ``video_<stamp>[_N].avi`` clip."""
    stem = video_path.stem
    if not stem.startswith("video_"):
        return None
    rest = stem.removeprefix("video_")
    direct = video_path.with_name(f"keypoints_{rest}.npz")
    if direct.exists():
        return direct
    m = _CLIP_SUFFIX_RE.search(rest)
    if m:
        base = rest[: m.start()]
        candidate = video_path.with_name(f"keypoints_{base}.npz")
        if candidate.exists():
            return candidate
    return None


def load_video_index(path: Path) -> dict[str, np.ndarray]:
    """Load the ``.npz`` timestamp index for a video clip (accepts ``.avi`` or ``.npz``)."""
    index_path = path.with_suffix(".npz") if path.suffix.lower() != ".npz" else path
    with np.load(index_path) as f:
        return {k: f[k] for k in f.files}


def read_frame_at(cap: cv2.VideoCapture, index: int) -> np.ndarray | None:
    """Seek directly to frame ``index`` in an MJPG AVI and return it (BGR), or None."""
    if index < 0:
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, float(index))
    ok, frame = cap.read()
    return frame if ok else None


class VideoRecorder:
    """Writes raw BGR frames to an MJPG AVI in a background thread without blocking."""

    def __init__(self, path: Path, fps: float = 30.0, max_queue: int = 4, codec: str = "MJPG"):
        self.path = Path(path)
        self.index_path = self.path.with_suffix(".npz")
        self.fps = max(1.0, float(fps))
        self.codec = codec
        self._queue: queue.Queue[tuple[np.ndarray, float] | None] = queue.Queue(maxsize=max(1, int(max_queue)))
        self._lock = threading.Lock()
        self._t: list[float] = []
        self._width = 0
        self._height = 0
        self._started = False
        self._closed = False
        self._failed = False
        self._resized_warned = False
        self._thread: threading.Thread | None = None

        self.frames_written = 0
        self.frames_dropped = 0
        self.error: str | None = None

    @property
    def is_recording(self) -> bool:
        return self._started and not self._closed and not self._failed

    def start(self) -> None:
        with self._lock:
            if self._started or self._closed:
                return
            self._started = True
        self._thread = threading.Thread(target=self._run, name="video-writer", daemon=True)
        self._thread.start()

    def add(self, image: np.ndarray, t: float, *, copy: bool = True) -> bool:
        """Queue one BGR frame for background encoding. Never blocks; drops if full.

        Pass ``copy=False`` only when the caller guarantees ``image`` will not be
        mutated afterwards (e.g. a freshly captured :class:`Frame` in the engine).
        """
        if not self._started or self._closed or self._failed:
            return False
        if self._queue.full():
            with self._lock:
                self.frames_dropped += 1
            return False
        payload = image.copy() if copy else image
        try:
            self._queue.put_nowait((payload, float(t)))
            return True
        except queue.Full:
            with self._lock:
                self.frames_dropped += 1
            return False

    def save_index(self) -> None:
        """Atomically save the timestamp index (.npz) for all frames written so far."""
        with self._lock:
            if not self._t:
                return
            data = {
                "t": np.asarray(self._t, np.float64),
                "fps": np.float64(self.fps),
                "width": np.int32(self._width),
                "height": np.int32(self._height),
                "codec": np.str_(self.codec),
                "dropped": np.int64(self.frames_dropped),
                "video_file": np.str_(self.path.name),
            }
        try:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.index_path.with_name(self.index_path.stem + ".tmp.npz")
            np.savez_compressed(tmp, **data)
            tmp.replace(self.index_path)
        except OSError as exc:
            log.warning("Could not save the video timestamp index: %s", exc)

    def close(self, timeout: float = 5.0) -> None:
        """Stop accepting frames, flush queued frames, release the AVI, and save the index."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            started = self._started
        if started and self._thread is not None:
            try:
                self._queue.put(None, timeout=timeout)
            except queue.Full:
                log.warning("Timed out waiting to flush video queue for %s", self.path.name)
            self._thread.join(timeout=timeout)
            self._thread = None
        self.save_index()

    # -- worker thread -------------------------------------------------------
    def _open_writer(self, width: int, height: int) -> cv2.VideoWriter:
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        return cv2.VideoWriter(str(self.path), fourcc, self.fps, (width, height))

    def _run(self) -> None:
        writer: cv2.VideoWriter | None = None
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                if self._failed:
                    continue
                frame, t = item
                h, w = frame.shape[:2]
                if writer is None:
                    try:
                        self.path.parent.mkdir(parents=True, exist_ok=True)
                        writer = self._open_writer(w, h)
                    except Exception as exc:  # noqa: BLE001
                        with self._lock:
                            self._failed = True
                            self.error = f"Could not open video writer for {self.path.name}: {exc}"
                        log.warning("%s", self.error)
                        writer = None
                        continue
                    if not writer.isOpened():
                        with self._lock:
                            self._failed = True
                            self.error = f"Could not open video writer ({self.codec}) for {self.path.name}"
                        log.warning("%s", self.error)
                        writer.release()
                        writer = None
                        continue
                    with self._lock:
                        self._width = w
                        self._height = h
                elif w != self._width or h != self._height:
                    if not self._resized_warned:
                        log.warning("Video frame size changed (%dx%d -> %dx%d); resizing to keep AVI valid",
                                    self._width, self._height, w, h)
                        self._resized_warned = True
                    frame = cv2.resize(frame, (self._width, self._height))
                try:
                    writer.write(frame)
                except Exception as exc:  # noqa: BLE001
                    with self._lock:
                        self._failed = True
                        self.error = f"Video write failed for {self.path.name}: {exc}"
                    log.warning("%s", self.error)
                    continue
                with self._lock:
                    self._t.append(t)
                    self.frames_written += 1
        finally:
            if writer is not None:
                writer.release()

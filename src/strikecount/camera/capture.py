"""Low-latency camera capture on a background thread.

The problem this solves
-----------------------
OpenCV's ``cap.read()`` hands you the *oldest* frame waiting in the driver's
buffer. If processing a frame takes longer than the camera interval even
once, frames pile up and the app starts showing (and counting) what you did
half a second ago.

The fix: a dedicated thread reads frames as fast as the camera delivers them
and keeps only the newest one in a single slot. The processing loop always
takes whatever is newest, and anything it was too slow to look at is simply
overwritten (and counted as "dropped" so we can see it happening).
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import CameraConfig

log = logging.getLogger(__name__)

_BACKENDS = {
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "any": cv2.CAP_ANY,
}


@dataclass
class Frame:
    image: np.ndarray  # BGR, as OpenCV delivers it
    timestamp: float  # time.perf_counter() when the frame arrived
    index: int  # 0, 1, 2, ... in arrival order


def backend_order(name: str) -> list[int]:
    """Which OpenCV capture backends to try, in order."""
    name = name.lower()
    if name == "auto":
        if sys.platform == "win32":
            # DirectShow opens fast and sees virtual cameras such as DroidCam;
            # Media Foundation is the fallback.
            return [cv2.CAP_DSHOW, cv2.CAP_MSMF]
        return [cv2.CAP_ANY]
    if name not in _BACKENDS:
        raise ValueError(f"camera.backend must be auto, dshow, msmf or any, not {name!r}")
    return [_BACKENDS[name]]


def parse_source(cfg: CameraConfig) -> int | str:
    """Camera index, stream URL or file path."""
    if cfg.source is None or str(cfg.source).strip() == "":
        return int(cfg.index)
    src = str(cfg.source).strip()
    return int(src) if src.isdigit() else src


def open_capture(source: int | str, cfg: CameraConfig) -> cv2.VideoCapture | None:
    """Open and configure a capture device. Returns None if nothing works."""
    if isinstance(source, str):
        cap = cv2.VideoCapture(source)
        return cap if cap.isOpened() else None
    for backend in backend_order(cfg.backend):
        cap = cv2.VideoCapture(source, backend)
        if not cap.isOpened():
            cap.release()
            continue
        # Order matters with DirectShow: FOURCC first, then size and FPS.
        if cfg.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cfg.fourcc[:4]))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        cap.set(cv2.CAP_PROP_FPS, cfg.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # ignored by some drivers; our thread handles it anyway
        ok, _ = cap.read()
        if ok:
            return cap
        cap.release()
    return None


class CameraCapture:
    """Reads frames on a thread; :meth:`latest` returns the newest one."""

    def __init__(self, cfg: CameraConfig, loop_files: bool = True):
        self.cfg = cfg
        self.source = parse_source(cfg)
        self.loop_files = loop_files
        self.is_file = isinstance(self.source, str) and Path(self.source).exists()

        self._cond = threading.Condition()
        self._frame: Frame | None = None
        self._consumed = True
        self._running = False
        self._thread: threading.Thread | None = None

        self.status = "not started"
        self.error: str | None = None
        self.actual_size: tuple[int, int] = (0, 0)
        self.reported_fps = 0.0
        self.capture_fps = 0.0  # measured arrival rate
        self._mean_dt = 0.0
        self.frames_captured = 0
        self.frames_dropped = 0  # overwritten before anyone looked at them

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None

    def __enter__(self) -> CameraCapture:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # -- consumer side ----------------------------------------------------
    def latest(self, newer_than: int = -1, timeout: float = 0.5) -> Frame | None:
        """Newest frame with ``index > newer_than``; waits up to ``timeout`` s for one."""
        deadline = time.perf_counter() + timeout
        with self._cond:
            while self._running and (self._frame is None or self._frame.index <= newer_than):
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
            if self._frame is None or self._frame.index <= newer_than:
                return None
            self._consumed = True
            return self._frame

    # -- producer thread --------------------------------------------------
    def _publish(self, image: np.ndarray) -> None:
        now = time.perf_counter()
        with self._cond:
            if self._frame is not None:
                if not self._consumed:
                    self.frames_dropped += 1
                # Average the *interval* between frames, then invert it. This is
                # steadier than averaging instantaneous FPS values, which a
                # single quick pair of frames can blow up.
                dt = now - self._frame.timestamp
                self._mean_dt = dt if self._mean_dt == 0 else 0.9 * self._mean_dt + 0.1 * dt
                if self._mean_dt > 0:
                    self.capture_fps = 1.0 / self._mean_dt
            self._frame = Frame(image, now, self.frames_captured)
            self._consumed = False
            self.frames_captured += 1
            self._cond.notify_all()

    def _run(self) -> None:
        cap: cv2.VideoCapture | None = None
        failures = 0
        file_t0, file_n = time.perf_counter(), 0
        try:
            while self._running:
                if cap is None:
                    self.status = "opening camera…"
                    cap = open_capture(self.source, self.cfg)
                    if cap is None:
                        self.error = f"Could not open camera {self.source!r}"
                        self.status = "camera not available — retrying"
                        time.sleep(1.0)
                        continue
                    self.error = None
                    self.actual_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                    self.reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    self.status = "live"
                    log.info("Camera %r open: %dx%d @ %.1f FPS (reported)", self.source,
                             *self.actual_size, self.reported_fps)
                    file_t0, file_n = time.perf_counter(), 0

                ok, image = cap.read()
                if not ok or image is None:
                    if self.is_file and self.loop_files:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        file_t0, file_n = time.perf_counter(), 0
                        continue
                    failures += 1
                    if failures > 30:  # about a second of failures: reconnect
                        self.status = "camera disconnected — reconnecting"
                        cap.release()
                        cap = None
                        failures = 0
                        time.sleep(0.5)
                    continue
                failures = 0
                if self.is_file:
                    # Play files at their real speed, so they behave like a live camera.
                    file_n += 1
                    fps = self.reported_fps if self.reported_fps > 0 else 30.0
                    wait = file_t0 + file_n / fps - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                    elif wait < -2.0 / fps:
                        # We fell behind (e.g. the PC was busy). Don't burst
                        # through the backlog; carry on from "now".
                        file_t0 = time.perf_counter() - file_n / fps
                self._publish(image)
        finally:
            if cap is not None:
                cap.release()
            self.status = "stopped"

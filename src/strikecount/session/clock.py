"""Session timer with start / pause / reset."""

from __future__ import annotations

import time
from collections.abc import Callable


class SessionClock:
    def __init__(self, now: Callable[[], float] = time.monotonic):
        self._now = now
        self._accumulated = 0.0
        self._started_at: float | None = None

    @property
    def running(self) -> bool:
        return self._started_at is not None

    def start(self) -> None:
        if self._started_at is None:
            self._started_at = self._now()

    def pause(self) -> None:
        if self._started_at is not None:
            self._accumulated += self._now() - self._started_at
            self._started_at = None

    def toggle(self) -> bool:
        """Start if paused, pause if running. Returns the new running state."""
        if self.running:
            self.pause()
        else:
            self.start()
        return self.running

    def reset(self) -> None:
        self._accumulated = 0.0
        self._started_at = None

    @property
    def elapsed(self) -> float:
        """Seconds of active (unpaused) time."""
        live = self._now() - self._started_at if self._started_at is not None else 0.0
        return self._accumulated + live

    @staticmethod
    def format(seconds: float) -> str:
        seconds = int(seconds)
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

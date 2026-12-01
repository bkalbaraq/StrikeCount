"""A CSV log of every strike decision, for tuning the thresholds afterwards.

Each app run writes ``data/logs/strikes_<date>-<time>.csv``. One row per
punch attempt (counted or rejected, with its numbers), plus marker rows when
you press Start/Pause or Reset. So a test like "20 jabs, then R" can be
checked afterwards: count the rows between two resets.
"""

from __future__ import annotations

import csv
import logging
import math
import time
from pathlib import Path

from ..config import DATA_DIR
from ..detection import StrikeEvent

log = logging.getLogger(__name__)

COLUMNS = ["clock", "t", "session_s", "row", "side", "counted", "reason", "reach", "travel",
           "peak_speed", "elbow_deg", "kind", "session_running", "fighter"]


class StrikeLog:
    def __init__(self, folder: Path | None = None, stamp: str | None = None):
        folder = folder or DATA_DIR / "logs"
        self.stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
        self.path = folder / f"strikes_{self.stamp}.csv"
        self._file = None
        self._writer = None
        try:
            folder.mkdir(parents=True, exist_ok=True)
            self._file = open(self.path, "w", newline="", encoding="utf-8")  # kept open for the whole run
            self._writer = csv.writer(self._file)
            self._writer.writerow(COLUMNS)
            self._file.flush()
        except OSError as exc:  # logging must never stop the app
            log.warning("Could not create the strike log: %s", exc)

    def _row(self, values: list) -> None:
        if self._writer is None or self._file is None:
            return
        self._writer.writerow(values)
        self._file.flush()

    def event(self, e: StrikeEvent, session_s: float, running: bool) -> None:
        elbow = "" if math.isnan(e.elbow_deg) else f"{e.elbow_deg:.0f}"
        self._row([time.strftime("%H:%M:%S"), f"{e.t:.3f}", f"{session_s:.2f}", "punch", e.side, int(e.counted),
                   e.reason, f"{e.reach:.3f}", f"{e.travel:.3f}", f"{e.peak_speed:.2f}", elbow, e.kind, int(running),
                   e.fighter])

    def marker(self, name: str, session_s: float, running: bool, t: float | None = None) -> None:
        t = time.perf_counter() if t is None else t
        self._row([time.strftime("%H:%M:%S"), f"{t:.3f}", f"{session_s:.2f}", name, "", "", "", "", "", "", "", "",
                   int(running), ""])

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None

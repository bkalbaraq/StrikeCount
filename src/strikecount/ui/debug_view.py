"""The debug view (press D): live plots of what the strike detector sees.

Three plots over the last few seconds, blue = left arm, orange = right arm:

Units: torso lengths (mid-shoulder to mid-hip) and torso lengths per second.

1. **Reach**: how far each fist is from its guard position, in torso lengths.
   The dashed line is ``min_reach``: a punch must end beyond it (uppercuts,
   which finish near the chin, are the exception).
2. **Wrist speed**, in torso lengths per second. The dashed line is
   ``min_peak_speed``: a punch must cross it to count.
3. **Elbow angle** in degrees (about 180 = straight arm). The dashed line is
   ``straight_elbow_deg``, above which a punch is labelled "straight".

Every decided punch gets a vertical line: solid green = counted, dashed red =
rejected. The list under the plots says, for the last few punches, what the
numbers were and *why* a rejected one didn't count. That turns tuning into
"look at the plot, move the line", instead of guessing.
"""

from __future__ import annotations

import html
import math
import os

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")

import numpy as np  # noqa: E402
import pyqtgraph as pg  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget  # noqa: E402

from ..config import StrikeConfig  # noqa: E402
from ..detection import DetectorOutput, StrikeEvent  # noqa: E402
from . import theme  # noqa: E402

WINDOW_S = 6.0  # seconds of history shown
SIDE_COLORS = {"left": theme.LEFT, "right": theme.RIGHT}
MAX_LISTED = 4


def describe(event: StrikeEvent, cfg: StrikeConfig) -> str:
    """One line for the event list, e.g. 'LEFT  counted · reach 0.74 · travel 0.70 · 7.4 /s · elbow 139°'."""
    elbow = "–" if math.isnan(event.elbow_deg) else f"{event.elbow_deg:.0f}°"
    numbers = (f"reach {event.reach:.2f} · travel {event.travel:.2f} · speed {event.peak_speed:.1f}/s"
               f" · elbow {elbow} · {event.kind}")
    if event.counted:
        verdict = "counted"
    elif event.reason == "too short":
        verdict = f"rejected: too short (moved {event.travel:.2f} < {cfg.min_travel:.2f})"
    elif event.reason.startswith("too short (stayed"):
        verdict = f"rejected: stayed near the guard (reach {event.reach:.2f} < {cfg.min_reach:.2f})"
    elif event.reason == "too slow":
        verdict = f"rejected: too slow (speed {event.peak_speed:.1f} < {cfg.min_peak_speed:.1f})"
    elif event.reason.startswith("bent arm"):
        verdict = (f"rejected: bent arm (elbow {elbow} < {cfg.min_open_elbow_deg:.0f}°) and too slow"
                   f" (speed {event.peak_speed:.1f} < {cfg.bent_arm_min_speed:.1f})")
    elif event.reason == "back up to the guard":
        verdict = f"rejected: back up to the guard (reach {event.reach:.2f} < {cfg.uppercut_min_reach:.2f})"
    elif event.reason.startswith("short bent-arm"):
        verdict = f"rejected: short bent-arm move, feint? (moved {event.travel:.2f} < {cfg.bent_min_travel:.2f})"
    elif event.reason.startswith("moving down"):
        verdict = f"rejected: moving down (direction {event.downward:+.2f} > {cfg.max_downward:+.2f})"
    elif event.reason.startswith("ended too low"):
        verdict = f"rejected: ended too low (y {event.peak_y:+.2f} > {cfg.max_peak_y:+.2f})"
    elif event.reason.startswith("folded arm"):
        verdict = f"rejected: folded arm back to chin (elbow {elbow} < {cfg.folded_upward_elbow_deg:.0f}°)"
    else:
        verdict = f"rejected: {event.reason}"
    return f"{event.side.upper():5s}  {verdict}   [{numbers}]"


class DebugView(QWidget):
    def __init__(self, cfg: StrikeConfig, parent: QWidget | None = None):
        super().__init__(parent)
        self.cfg = cfg
        self.setObjectName("debug")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(f"QWidget#debug {{ background: {theme.BG}; border-top: 1px solid {theme.BORDER}; }}")
        pg.setConfigOptions(antialias=True, background=theme.BG, foreground=theme.MUTED)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)
        self.graphs = pg.GraphicsLayoutWidget()
        layout.addWidget(self.graphs, 1)

        self.plots: dict[str, pg.PlotItem] = {}
        self.curves: dict[tuple[str, str], pg.PlotDataItem] = {}
        specs = [
            ("reach", "Reach", cfg.min_reach, (0.0, 1.2)),
            ("speed", "Speed /s", cfg.min_peak_speed, (0.0, 10.0)),
            ("elbow", "Elbow °", cfg.straight_elbow_deg, (30.0, 185.0)),
        ]
        for row, (key, title, threshold, yrange) in enumerate(specs):
            plot = self.graphs.addPlot(row=row, col=0)
            plot.setLabel("left", title)
            plot.getAxis("left").setWidth(56)
            plot.setXRange(-WINDOW_S, 0.0, padding=0)
            plot.setYRange(*yrange, padding=0.02)
            plot.setMouseEnabled(x=False, y=False)
            plot.hideButtons()
            plot.showGrid(x=True, y=True, alpha=0.15)
            if row < len(specs) - 1:
                plot.getAxis("bottom").setStyle(showValues=False)
            else:
                plot.setLabel("bottom", "seconds ago")
            line = pg.InfiniteLine(threshold, angle=0,
                                   pen=pg.mkPen(theme.TEXT, width=1, style=Qt.PenStyle.DashLine))
            line.setOpacity(0.5)
            plot.addItem(line)
            for side, color in SIDE_COLORS.items():
                self.curves[(key, side)] = plot.plot(pen=pg.mkPen(color, width=2), connect="finite")
            self.plots[key] = plot
        self._markers: list[tuple[pg.PlotItem, pg.InfiniteLine]] = []

        self.event_list = QLabel("Throw a punch: the last decisions appear here.")
        self.event_list.setTextFormat(Qt.TextFormat.RichText)
        self.event_list.setStyleSheet(f"color: {theme.MUTED}; font-family: Consolas, monospace;")
        layout.addWidget(self.event_list)
        self._recent: list[StrikeEvent] = []

    # -- data in -----------------------------------------------------------
    def add_events(self, events: list[StrikeEvent]) -> None:
        if not events:
            return
        self._recent = (self._recent + events)[-MAX_LISTED:]
        lines = []
        for e in reversed(self._recent):
            color = theme.GOOD if e.counted else theme.BAD
            lines.append(f'<span style="color:{color}">{html.escape(describe(e, self.cfg))}</span>')
        self.event_list.setText("<br>".join(lines))

    def set_history(self, history: list[DetectorOutput], events: list[StrikeEvent]) -> None:
        """Redraw the plots. ``events`` are recent strike events to mark."""
        if not history:
            return
        now = history[-1].t
        t = np.array([h.t for h in history]) - now
        for side in SIDE_COLORS:
            samples = [h.samples.get(side) for h in history]
            reach = np.array([s.extension if s else math.nan for s in samples], dtype=float)
            speed = np.array([s.speed if s else math.nan for s in samples], dtype=float)
            elbow = np.array([s.elbow_deg if s else math.nan for s in samples], dtype=float)
            self.curves[("reach", side)].setData(t, reach)
            self.curves[("speed", side)].setData(t, speed)
            self.curves[("elbow", side)].setData(t, elbow)

        for plot, line in self._markers:
            plot.removeItem(line)
        self._markers.clear()
        for e in events:
            x = e.t - now
            if x < -WINDOW_S:
                continue
            color = theme.GOOD if e.counted else theme.BAD
            style = Qt.PenStyle.SolidLine if e.counted else Qt.PenStyle.DashLine
            for plot in self.plots.values():
                line = pg.InfiniteLine(x, angle=90, pen=pg.mkPen(color, width=2, style=style))
                plot.addItem(line)
                self._markers.append((plot, line))

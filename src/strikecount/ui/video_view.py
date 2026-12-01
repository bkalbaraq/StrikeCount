"""Left side of the window: the live picture with the skeleton drawn on top.

The skeleton is drawn with QPainter in *screen* coordinates (not baked into
the camera image), so lines and text stay sharp at any window size.
"""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..engine import ProcessedFrame
from ..pose.keypoints import KP, LEFT_SIDE, RIGHT_SIDE, SKELETON
from ..pose.runtime import RuntimeInfo
from . import theme


def joint_color(index: int) -> str:
    if index in LEFT_SIDE:
        return theme.LEFT
    if index in RIGHT_SIDE:
        return theme.RIGHT
    return theme.CENTER


FIGHTER_COLORS = {"A": theme.FIGHTER_A, "B": theme.FIGHTER_B}


class VideoView(QWidget):
    # A click on the picture, in camera-image pixels (x, y), mirroring undone.
    clicked = Signal(float, float)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(480, 270)
        self.result: ProcessedFrame | None = None
        self._image: QImage | None = None
        self._image_buf: np.ndarray | None = None  # keeps the pixels alive for QImage

        self.mirror = False
        self.show_skeleton = True
        self.show_boxes = False
        self.show_perf = True
        self.recording = False
        self.keypoint_threshold = 0.3
        self.status_text = "Starting…"
        self.error_text: str | None = None
        self.pose_runtime: RuntimeInfo | None = None
        self.detector_runtime: RuntimeInfo | None = None
        self.model_names: tuple[str, str] | None = None
        # (fighter, side) -> time.monotonic() of the last counted punch; fighter is "" outside sparring
        self._flashes: dict[tuple[str, str], float] = {}
        self._hint: tuple[str, float] | None = None  # (text, show until)
        self.banner: tuple[str, str] | None = None  # workout step: (big line, small line)

    # -- feedback ----------------------------------------------------------
    def flash_hand(self, side: str, fighter: str = "") -> None:
        """Draw a ring around that wrist for a moment: "this hand's punch was counted"."""
        self._flashes[(fighter, side)] = time.monotonic()
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self._image is None or event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        rect = self._target_rect()
        pos = event.position()
        if not rect.contains(pos):
            return None
        s = rect.width() / self._image.width()
        x = (pos.x() - rect.x()) / s
        y = (pos.y() - rect.y()) / s
        if self.mirror:
            x = self._image.width() - 1 - x
        self.clicked.emit(float(x), float(y))
        return None

    def show_hint(self, text: str, seconds: float = 2.5) -> None:
        self._hint = (text, time.monotonic() + seconds)
        self.update()

    # -- data in ---------------------------------------------------------
    def set_result(self, result: ProcessedFrame) -> None:
        self.result = result
        img = result.frame.image
        if self.mirror:
            img = img[:, ::-1]
        self._image_buf = np.ascontiguousarray(img)
        h, w = self._image_buf.shape[:2]
        self._image = QImage(self._image_buf.data, w, h, self._image_buf.strides[0], QImage.Format.Format_BGR888)
        self.update()

    def clear(self) -> None:
        self.result = None
        self._image = None
        self._image_buf = None
        self.update()

    # -- geometry --------------------------------------------------------
    def _target_rect(self) -> QRectF:
        assert self._image is not None
        iw, ih = self._image.width(), self._image.height()
        scale = min(self.width() / iw, self.height() / ih)
        w, h = iw * scale, ih * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _mapper(self, rect: QRectF):
        assert self._image is not None
        iw = self._image.width()
        s = rect.width() / iw

        def to_screen(x: float, y: float) -> QPointF:
            if self.mirror:
                x = iw - 1 - x
            return QPointF(rect.x() + x * s, rect.y() + y * s)

        return to_screen

    # -- painting --------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), theme.qcolor(theme.BG))

        if self._image is None or self.result is None:
            self._draw_center_text(p, self.status_text)
            if self.recording:
                self._draw_recording_badge(p)
            if self.error_text:
                self._draw_banner(p, self.error_text)
            p.end()
            return

        rect = self._target_rect()
        p.drawImage(rect, self._image)
        to_screen = self._mapper(rect)
        unit = max(1.5, rect.height() / 300.0)  # line width that scales with the picture

        if self.show_boxes:
            pen = QPen(theme.qcolor(theme.MUTED, 200), unit * 0.8, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            for person in self.result.poses.people:
                a = to_screen(person.box[0], person.box[1])
                b = to_screen(person.box[2], person.box[3])
                p.drawRect(QRectF(a, b).normalized())

        if self.show_skeleton:
            for person in self.result.poses.people:
                self._draw_skeleton(p, person.keypoints, person.scores, to_screen, unit,
                                    FIGHTER_COLORS.get(person.fighter))
                if person.fighter:
                    self._draw_name_tag(p, person, to_screen, unit)

        self._draw_flashes(p, to_screen, unit)
        if self.show_perf:
            self._draw_perf(p)
        if self.recording:
            self._draw_recording_badge(p)
        self._draw_workout_banner(p)
        self._draw_hint(p)
        if self.error_text:
            self._draw_banner(p, self.error_text)
        p.end()

    def _draw_skeleton(self, p: QPainter, kpts: np.ndarray, scores: np.ndarray, to_screen, unit: float,
                       bone_color: str | None = None) -> None:
        """Bones in left/right colours, or all in the fighter's colour in sparring.

        The joints keep their left/right colours either way, so you can still
        tell which hand is which.
        """
        thr = self.keypoint_threshold
        for a, b in SKELETON:
            if scores[a] < thr or scores[b] < thr:
                continue
            color = bone_color or (joint_color(a) if joint_color(a) == joint_color(b) else theme.CENTER)
            p.setPen(QPen(theme.qcolor(color, 230), unit * 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(to_screen(*kpts[a]), to_screen(*kpts[b]))
        p.setPen(QPen(theme.qcolor(theme.BG, 220), unit * 0.6))
        for i, (x, y) in enumerate(kpts):
            if scores[i] < thr:
                continue
            p.setBrush(theme.qcolor(joint_color(i)))
            r = unit * (3.2 if i in (9, 10) else 2.2)  # wrists drawn bigger: they matter most
            p.drawEllipse(to_screen(x, y), r, r)

    def _draw_name_tag(self, p: QPainter, person, to_screen, unit: float) -> None:
        """A round "A" or "B" badge above the fighter's head."""
        visible = person.scores >= self.keypoint_threshold
        if int(visible.sum()) < 3:
            return
        pts = person.keypoints[visible]
        top = pts[np.argmin(pts[:, 1])]
        centre = to_screen(float(top[0]), float(top[1]))
        r = unit * 9
        centre = QPointF(centre.x(), centre.y() - r * 2.2)
        p.setPen(QPen(theme.qcolor(theme.BG, 230), unit * 0.8))
        p.setBrush(theme.qcolor(FIGHTER_COLORS.get(person.fighter, theme.MUTED), 235))
        p.drawEllipse(centre, r, r)
        font = QFont()
        font.setPixelSize(max(10, int(r * 1.3)))
        font.setWeight(QFont.Weight.Black)
        p.setFont(font)
        p.setPen(theme.qcolor(theme.BG))
        p.drawText(QRectF(centre.x() - r, centre.y() - r, 2 * r, 2 * r), Qt.AlignmentFlag.AlignCenter,
                   person.fighter)

    FLASH_S = 0.4

    def _draw_flashes(self, p: QPainter, to_screen, unit: float) -> None:
        if self.result is None or not self.result.poses.people:
            return
        people = self.result.poses.people
        now = time.monotonic()
        for (fighter, side), t0 in list(self._flashes.items()):
            age = now - t0
            if age > self.FLASH_S:
                del self._flashes[(fighter, side)]
                continue
            person = next((q for q in people if q.fighter == fighter), people[0] if not fighter else None)
            if person is None:
                continue
            wrist = KP.LEFT_WRIST if side == "left" else KP.RIGHT_WRIST
            color = theme.LEFT if side == "left" else theme.RIGHT
            fade = 1.0 - age / self.FLASH_S
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(theme.qcolor(color, int(255 * fade)), unit * 2.2))
            r = unit * (10 + 14 * (age / self.FLASH_S))  # an expanding ring
            p.drawEllipse(to_screen(*person.keypoints[wrist]), r, r)
        if self._flashes:
            self.update()  # keep animating until the rings have faded

    def _draw_workout_banner(self, p: QPainter) -> None:
        """The current workout step, big enough to read from a few metres away."""
        if self.banner is None:
            return
        title, subtitle = self.banner
        big = QFont()
        big.setPixelSize(max(18, int(self.height() / 24)))
        big.setWeight(QFont.Weight.Bold)
        small = QFont()
        small.setPixelSize(max(13, int(self.height() / 40)))
        small.setWeight(QFont.Weight.DemiBold)
        pad = big.pixelSize() * 0.45
        width = self.width() * 0.94
        flags = Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap
        p.setFont(big)
        title_rect = p.fontMetrics().boundingRect(QRectF(0, 0, width - 2 * pad, 10_000).toRect(), flags, title)
        p.setFont(small)
        sub_rect = p.fontMetrics().boundingRect(QRectF(0, 0, width - 2 * pad, 10_000).toRect(), flags, subtitle)
        h = title_rect.height() + sub_rect.height() + pad * 2.4
        # At the bottom, so the boxer's head and hands stay visible above it
        # (at the top instead while an error message occupies the bottom).
        top = self.height() * 0.02 if self.error_text else self.height() * 0.98 - h
        box = QRectF((self.width() - width) / 2, top, width, h)
        path = QPainterPath()
        path.addRoundedRect(box, 14, 14)
        p.fillPath(path, theme.qcolor("#000000", 190))
        p.setFont(big)
        p.setPen(theme.qcolor(theme.ACCENT))
        p.drawText(QRectF(box.left() + pad, box.top() + pad, width - 2 * pad, title_rect.height()), flags, title)
        p.setFont(small)
        p.setPen(theme.qcolor(theme.TEXT))
        p.drawText(QRectF(box.left() + pad, box.top() + pad * 1.4 + title_rect.height(), width - 2 * pad,
                          sub_rect.height()), flags, subtitle)

    def _draw_hint(self, p: QPainter) -> None:
        if self._hint is None:
            return
        text, until = self._hint
        if time.monotonic() > until:
            self._hint = None
            return
        font = QFont()
        font.setPixelSize(max(14, int(self.height() / 28)))
        font.setWeight(QFont.Weight.DemiBold)
        p.setFont(font)
        fm = p.fontMetrics()
        pad = font.pixelSize() * 0.7
        w = fm.horizontalAdvance(text) + pad * 2
        h = fm.height() + pad
        top = self.height() * 0.06
        box = QRectF((self.width() - w) / 2, top, w, h)
        path = QPainterPath()
        path.addRoundedRect(box, 10, 10)
        p.fillPath(path, theme.qcolor("#000000", 170))
        p.setPen(theme.qcolor(theme.TEXT))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_perf(self, p: QPainter) -> None:
        assert self.result is not None
        perf = self.result.perf
        lines = []
        if self.pose_runtime is not None:
            on_gpu = self.pose_runtime.provider == "DirectML"
            lines.append(("Pose: " + self.pose_runtime.label, theme.GOOD if on_gpu else theme.WARN))
        if self.model_names is not None:
            lines.append((f"Models {self.model_names[0]} + {self.model_names[1]}", theme.MUTED))
        lines.append((f"Pose {perf.pose_ms:5.1f} ms   Detector {perf.detect_ms:5.1f} ms", theme.TEXT))
        fps_color = theme.GOOD if perf.process_fps >= 25 else (theme.WARN if perf.process_fps >= 18 else theme.BAD)
        lines.append((f"Processing {perf.process_fps:4.1f} FPS   Camera {perf.capture_fps:4.1f} FPS", fps_color))
        lines.append((f"Latency {perf.latency_ms:4.0f} ms   Skipped frames {perf.dropped}", theme.TEXT))
        lines.append((f"Frame {perf.frame_size[0]}×{perf.frame_size[1]}", theme.MUTED))

        font = QFont("Consolas")
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPixelSize(max(11, int(self.height() / 48)))
        p.setFont(font)
        fm = p.fontMetrics()
        pad = font.pixelSize() * 0.6
        w = max(fm.horizontalAdvance(t) for t, _ in lines) + pad * 2
        h = fm.height() * len(lines) + pad * 2
        box = QRectF(pad, pad, w, h)
        path = QPainterPath()
        path.addRoundedRect(box, 8, 8)
        p.fillPath(path, theme.qcolor("#000000", 150))
        y = box.y() + pad + fm.ascent()
        for text, color in lines:
            p.setPen(theme.qcolor(color))
            p.drawText(QPointF(box.x() + pad, y), text)
            y += fm.height()

    def _draw_recording_badge(self, p: QPainter) -> None:
        """Top-right red REC pill shown while F9 raw video recording is active."""
        font = QFont()
        font.setPixelSize(max(12, int(self.height() / 36)))
        font.setWeight(QFont.Weight.Bold)
        p.setFont(font)
        fm = p.fontMetrics()
        pad = font.pixelSize() * 0.55
        dot_r = font.pixelSize() * 0.32
        text = "REC"
        w = pad * 2 + dot_r * 2 + pad * 0.55 + fm.horizontalAdvance(text)
        h = fm.height() + pad * 1.1
        margin = max(10.0, pad)
        box = QRectF(self.width() - w - margin, margin, w, h)
        path = QPainterPath()
        path.addRoundedRect(box, h / 2, h / 2)
        p.fillPath(path, theme.qcolor("#000000", 185))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.qcolor(theme.BAD))
        dot_cx = box.left() + pad + dot_r
        dot_cy = box.center().y()
        p.drawEllipse(QPointF(dot_cx, dot_cy), dot_r, dot_r)
        p.setPen(theme.qcolor("#ffffff"))
        text_rect = QRectF(dot_cx + dot_r + pad * 0.55, box.top(), fm.horizontalAdvance(text) + 2, box.height())
        p.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)

    def _draw_center_text(self, p: QPainter, text: str) -> None:
        font = QFont()
        font.setPixelSize(max(14, int(self.height() / 30)))
        p.setFont(font)
        p.setPen(theme.qcolor(theme.MUTED))
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, text)

    def _draw_banner(self, p: QPainter, text: str) -> None:
        font = QFont()
        font.setPixelSize(max(12, int(self.height() / 45)))
        p.setFont(font)
        margin = 12
        rect = QRectF(margin, 0, self.width() - 2 * margin, 0)
        bounds = p.fontMetrics().boundingRect(rect.toRect(), Qt.TextFlag.TextWordWrap, text)
        h = bounds.height() + 20
        banner = QRectF(margin, self.height() - h - margin, self.width() - 2 * margin, h)
        path = QPainterPath()
        path.addRoundedRect(banner, 8, 8)
        p.fillPath(path, theme.qcolor(theme.BAD, 215))
        p.setPen(theme.qcolor("#ffffff"))
        p.drawText(banner.adjusted(10, 10, -10, -10), Qt.TextFlag.TextWordWrap, text)

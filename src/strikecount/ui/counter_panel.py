"""Right side of the window: the counters and the controls.

Fonts are resized whenever the panel changes size, so the total stays
readable from a few metres away on both a 1080p monitor and a laptop screen.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from . import theme

MODES = [("shadow", "Shadow"), ("bag", "Bag"), ("sparring", "Sparring")]


class StatCard(QFrame):
    """A small card: caption on top, big number below, coloured stripe."""

    def __init__(self, caption: str, color: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("class", "card")
        self.setObjectName("card")
        self.color = color
        self._set_style(flash=False)
        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(lambda: self._set_style(flash=False))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(0)
        self.caption = QLabel(caption.upper())
        self.caption.setStyleSheet(f"color: {theme.MUTED}; border: none; letter-spacing: 1px;")
        self.value = QLabel("0")
        self.value.setStyleSheet(f"color: {theme.TEXT}; border: none;")
        self.value.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.caption)
        layout.addWidget(self.value)

    def _set_style(self, flash: bool) -> None:
        bg = theme.blend(self.color, theme.CARD, 0.35) if flash else theme.CARD
        border = self.color if flash else theme.BORDER
        self.setStyleSheet(
            f"QFrame#card {{ background: {bg}; border: 1px solid {border};"
            f" border-top: 3px solid {self.color}; border-radius: 10px; }}"
        )

    def flash(self, ms: int = 350) -> None:
        """Light the card up briefly, e.g. when that hand throws a counted punch."""
        self._set_style(flash=True)
        self._flash_timer.start(ms)

    def set_value(self, text: str) -> None:
        self.value.setText(text)

    def set_caption(self, text: str) -> None:
        self.caption.setText(text.upper())

    def set_font_sizes(self, caption_px: int, value_px: int) -> None:
        f = QFont()
        f.setPixelSize(caption_px)
        f.setWeight(QFont.Weight.DemiBold)
        self.caption.setFont(f)
        v = QFont()
        v.setPixelSize(value_px)
        v.setWeight(QFont.Weight.Bold)
        self.value.setFont(v)


class CounterPanel(QWidget):
    mode_changed = Signal(str)
    start_pause_clicked = Signal()
    reset_clicked = Signal()
    camera_selected = Signal(int)
    refresh_cameras_clicked = Signal()
    camera_position_clicked = Signal()
    record_video_clicked = Signal()
    workout_clicked = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setMinimumWidth(300)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 14)
        root.setSpacing(12)

        # Mode selector (segmented buttons)
        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_buttons: dict[str, QPushButton] = {}
        for i, (key, label) in enumerate(MODES):
            btn = QPushButton(f"{label}  {i + 1}")
            btn.setCheckable(True)
            btn.setToolTip(f"{label} mode (key {i + 1})")
            btn.clicked.connect(lambda _=False, k=key: self.mode_changed.emit(k))
            self.mode_group.addButton(btn)
            self.mode_buttons[key] = btn
            mode_row.addWidget(btn)
        root.addLayout(mode_row)

        # Total
        self.total_caption = QLabel("TOTAL STRIKES")
        self.total_caption.setStyleSheet(f"color: {theme.MUTED}; letter-spacing: 2px;")
        self.total_value = QLabel("0")
        self.total_value.setStyleSheet(f"color: {theme.ACCENT};")
        self.total_value.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        root.addWidget(self.total_caption)
        root.addWidget(self.total_value)

        # Per hand
        grid = QGridLayout()
        grid.setSpacing(10)
        self.left_card = StatCard("Left hand", theme.LEFT)
        self.right_card = StatCard("Right hand", theme.RIGHT)
        grid.addWidget(self.left_card, 0, 0)
        grid.addWidget(self.right_card, 0, 1)
        # Per fighter (sparring only)
        self.fighter_a_card = StatCard("Fighter A", theme.FIGHTER_A)
        self.fighter_b_card = StatCard("Fighter B", theme.FIGHTER_B)
        grid.addWidget(self.fighter_a_card, 1, 0)
        grid.addWidget(self.fighter_b_card, 1, 1)
        # Rate and time
        self.rate_card = StatCard("Strikes / min", theme.MUTED)
        self.time_card = StatCard("Session time", theme.MUTED)
        self.rate_card.set_value("0.0")
        self.time_card.set_value("00:00")
        grid.addWidget(self.rate_card, 2, 0)
        grid.addWidget(self.time_card, 2, 1)
        root.addLayout(grid)

        # Start / pause and reset
        buttons = QHBoxLayout()
        self.start_button = QPushButton("▶  Start")
        self.start_button.setObjectName("primary")
        self.start_button.setToolTip("Start / pause the session (Space)")
        self.start_button.clicked.connect(self.start_pause_clicked.emit)
        self.reset_button = QPushButton("Reset")
        self.reset_button.setToolTip("Reset counts and timer (R)")
        self.reset_button.clicked.connect(self.reset_clicked.emit)
        buttons.addWidget(self.start_button, 2)
        buttons.addWidget(self.reset_button, 1)
        root.addLayout(buttons)

        # Guided workout
        workout_caption = QLabel("WORKOUT")
        workout_caption.setStyleSheet(f"color: {theme.MUTED}; letter-spacing: 1px;")
        root.addWidget(workout_caption)
        workout_row = QHBoxLayout()
        self.workout_combo = QComboBox()
        self.workout_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.workout_button = QPushButton("Start  W")
        self.workout_button.setToolTip("Start or end the selected workout (W). "
                                       "N = step done, U = lost count, Space = go")
        self.workout_button.clicked.connect(self.workout_clicked.emit)
        workout_row.addWidget(self.workout_combo, 1)
        workout_row.addWidget(self.workout_button)
        root.addLayout(workout_row)

        root.addStretch(1)

        # Camera picker
        cam_caption = QLabel("CAMERA")
        cam_caption.setStyleSheet(f"color: {theme.MUTED}; letter-spacing: 1px;")
        root.addWidget(cam_caption)
        cam_row = QHBoxLayout()
        self.camera_combo = QComboBox()
        self.camera_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.camera_combo.activated.connect(self._on_camera_activated)
        self.refresh_button = QPushButton("↻")
        self.refresh_button.setToolTip("Search for cameras again")
        self.refresh_button.setFixedWidth(40)
        self.refresh_button.clicked.connect(self.refresh_cameras_clicked.emit)
        cam_row.addWidget(self.camera_combo, 1)
        cam_row.addWidget(self.refresh_button)
        root.addLayout(cam_row)

        self.camera_pos_button = QPushButton("Position: chest · 3m · right")
        self.camera_pos_button.setToolTip("Set camera height, distance and side (saved in every recording)")
        self.camera_pos_button.clicked.connect(self.camera_position_clicked.emit)
        root.addWidget(self.camera_pos_button)

        self.record_video_button = QPushButton("● Record video  F9")
        self.record_video_button.setCheckable(True)
        self.record_video_button.setToolTip("Start or stop recording raw video alongside skeletons (F9)")
        self.record_video_button.clicked.connect(self.record_video_clicked.emit)
        root.addWidget(self.record_video_button)

        self.hint = QLabel("Space start/pause · R reset · W workout · N step done · F9 record video · 1 2 3 mode"
                           " · D debug plots · M mirror · F11 full screen"
                           " · Sparring: S swap A/B, click a fighter to make them A")
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet(f"color: {theme.MUTED};")
        root.addWidget(self.hint)

        # Buttons never take keyboard focus, so Space/R/1/2/3 always reach the
        # window shortcuts instead of "clicking" whichever button was last used.
        for b in [self.start_button, self.reset_button, self.refresh_button, self.workout_button,
                  self.camera_pos_button, self.record_video_button, *self.mode_buttons.values()]:
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.camera_combo.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.workout_combo.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

        self.set_mode("shadow")
        self._apply_font_sizes()

    # -- updates from the main window ---------------------------------------
    def set_mode(self, mode: str) -> None:
        self.mode_buttons[mode].setChecked(True)
        sparring = mode == "sparring"
        self.fighter_a_card.setVisible(sparring)
        self.fighter_b_card.setVisible(sparring)
        # In sparring the fighter cards carry the per-hand numbers themselves.
        self.left_card.setVisible(not sparring)
        self.right_card.setVisible(not sparring)

    def set_workouts(self, names: list[str]) -> None:
        self.workout_combo.clear()
        self.workout_combo.addItems(names)
        self.workout_button.setEnabled(bool(names))

    def set_workout_active(self, active: bool) -> None:
        self.workout_button.setText("End  W" if active else "Start  W")
        self.workout_combo.setEnabled(not active)

    def set_running(self, running: bool) -> None:
        self.start_button.setText("❚❚  Pause" if running else "▶  Start")

    def set_counts(self, total: int, left: int, right: int, fighter_a: int = 0, fighter_b: int = 0) -> None:
        self.total_value.setText(str(total))
        self.left_card.set_value(str(left))
        self.right_card.set_value(str(right))
        self.fighter_a_card.set_value(str(fighter_a))
        self.fighter_b_card.set_value(str(fighter_b))

    def set_fighter_counts(self, a: tuple[int, int], b: tuple[int, int]) -> None:
        """Sparring: (left, right) punches of Fighter A and Fighter B."""
        for card, name, (left, right) in ((self.fighter_a_card, "A", a), (self.fighter_b_card, "B", b)):
            card.set_value(str(left + right))
            card.set_caption(f"Fighter {name}   L {left} · R {right}")

    def flash_hand(self, side: str) -> None:
        (self.left_card if side == "left" else self.right_card).flash()

    def flash_fighter(self, fighter: str) -> None:
        (self.fighter_a_card if fighter == "A" else self.fighter_b_card).flash()

    def set_time(self, elapsed_text: str, per_minute: float) -> None:
        self.time_card.set_value(elapsed_text)
        self.rate_card.set_value(f"{per_minute:.1f}")

    def set_camera_position(self, label: str) -> None:
        self.camera_pos_button.setText(f"Position: {label}")

    def set_video_recording(self, active: bool) -> None:
        self.record_video_button.setChecked(active)
        self.record_video_button.setText("■ Stop video  F9" if active else "● Record video  F9")

    def set_cameras(self, cameras: list[tuple[int, str]], current: int | None) -> None:
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        for index, name in cameras:
            self.camera_combo.addItem(name, index)
        if not cameras:
            self.camera_combo.addItem("No cameras found", -1)
        if current is not None:
            pos = self.camera_combo.findData(current)
            if pos >= 0:
                self.camera_combo.setCurrentIndex(pos)
        self.camera_combo.blockSignals(False)

    def _on_camera_activated(self, pos: int) -> None:
        index = self.camera_combo.itemData(pos)
        self.camera_combo.clearFocus()
        if isinstance(index, int) and index >= 0:
            self.camera_selected.emit(index)

    # -- responsive fonts ------------------------------------------------------
    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        super().resizeEvent(event)
        self._apply_font_sizes()

    def _apply_font_sizes(self) -> None:
        w, h = max(self.width(), 300), max(self.height(), 400)
        base = min(w / 26.0, h / 40.0)  # ~15-20 px on typical screens
        total = QFont()
        total.setPixelSize(int(min(w * 0.42, h * 0.20)))
        total.setWeight(QFont.Weight.Black)
        self.total_value.setFont(total)
        cap = QFont()
        cap.setPixelSize(int(base * 0.85))
        cap.setWeight(QFont.Weight.DemiBold)
        self.total_caption.setFont(cap)
        for card in (self.left_card, self.right_card, self.fighter_a_card, self.fighter_b_card):
            card.set_font_sizes(int(base * 0.75), int(min(w * 0.13, h * 0.075)))
        for card in (self.rate_card, self.time_card):
            card.set_font_sizes(int(base * 0.75), int(min(w * 0.09, h * 0.05)))
        btn = QFont()
        btn.setPixelSize(int(base * 0.95))
        for b in [self.start_button, self.reset_button, self.refresh_button, *self.mode_buttons.values()]:
            b.setFont(btn)
        small = QFont()
        small.setPixelSize(int(base * 0.75))
        self.hint.setFont(small)
        self.camera_combo.setFont(btn)

"""One-click dialog to confirm or update where the camera is placed."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..session.camera_position import DISTANCES, HEIGHTS, SIDES, CameraPosition
from . import theme


class CameraPositionDialog(QDialog):
    """Pick camera height, distance and side. Pre-filled with the last choice: one click / Enter if unchanged."""

    def __init__(self, current: CameraPosition, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Camera position")
        self.setModal(True)
        self.setStyleSheet(theme.STYLESHEET)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        intro = QLabel("Where is the phone placed? Saved with this recording (press Enter if unchanged).")
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color: {theme.MUTED};")
        layout.addWidget(intro)

        self._height_buttons = self._add_row(layout, "HEIGHT", HEIGHTS, current.height)
        self._distance_buttons = self._add_row(layout, "DISTANCE", DISTANCES, current.distance)
        self._side_buttons = self._add_row(layout, "SIDE (RELATIVE TO YOU)", SIDES, current.side)

        actions = QHBoxLayout()
        actions.addStretch(1)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        ok_btn = QPushButton("OK")
        ok_btn.setObjectName("primary")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self.accept)
        actions.addWidget(cancel_btn)
        actions.addWidget(ok_btn)
        layout.addLayout(actions)
        ok_btn.setFocus()

    def _add_row(
        self, layout: QVBoxLayout, title: str, options: tuple[tuple[str, str], ...], selected: str
    ) -> dict[str, QPushButton]:
        cap = QLabel(title)
        cap.setStyleSheet(f"color: {theme.MUTED}; letter-spacing: 1px;")
        layout.addWidget(cap)
        row = QHBoxLayout()
        row.setSpacing(6)
        group = QButtonGroup(self)
        group.setExclusive(True)
        buttons: dict[str, QPushButton] = {}
        for key, label in options:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setChecked(key == selected)
            group.addButton(btn)
            buttons[key] = btn
            row.addWidget(btn)
        layout.addLayout(row)
        return buttons

    def position(self) -> CameraPosition:
        height = next((k for k, b in self._height_buttons.items() if b.isChecked()), "chest")
        distance = next((k for k, b in self._distance_buttons.items() if b.isChecked()), "3m")
        side = next((k for k, b in self._side_buttons.items() if b.isChecked()), "right")
        return CameraPosition(height=height, distance=distance, side=side)

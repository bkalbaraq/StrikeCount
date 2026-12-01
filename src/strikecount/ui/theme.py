"""Colours and the Qt stylesheet. One place to change the look of the app."""

from __future__ import annotations

from PySide6.QtGui import QColor

BG = "#0e1014"
PANEL = "#151920"
CARD = "#1c212b"
BORDER = "#2a313d"
TEXT = "#eef1f6"
MUTED = "#8c95a8"
ACCENT = "#e5484d"  # boxing red: totals, primary button
LEFT = "#38bdf8"  # left hand / left side of the body
RIGHT = "#f59e0b"  # right hand / right side of the body
CENTER = "#e6e9ef"
FIGHTER_A = "#a78bfa"
FIGHTER_B = "#34d399"
GOOD = "#22c55e"
WARN = "#f59e0b"
BAD = "#ef4444"


def qcolor(hex_color: str, alpha: int = 255) -> QColor:
    c = QColor(hex_color)
    c.setAlpha(alpha)
    return c


def blend(hex_a: str, hex_b: str, amount_a: float) -> str:
    """Mix two colours: ``amount_a`` of the first, the rest of the second."""
    a, b = QColor(hex_a), QColor(hex_b)
    mix = [round(x * amount_a + y * (1 - amount_a)) for x, y in
           ((a.red(), b.red()), (a.green(), b.green()), (a.blue(), b.blue()))]
    return "#{:02x}{:02x}{:02x}".format(*mix)


STYLESHEET = f"""
QMainWindow, QWidget#root {{ background: {BG}; }}
QWidget {{ color: {TEXT}; font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif; }}
QWidget#panel {{ background: {PANEL}; border-left: 1px solid {BORDER}; }}
QFrame.card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; }}
QLabel.caption {{ color: {MUTED}; letter-spacing: 1px; }}
QLabel.hint {{ color: {MUTED}; }}
QPushButton {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px;
    padding: 8px 12px; color: {TEXT};
}}
QPushButton:hover {{ border-color: #3b4454; }}
QPushButton:pressed {{ background: #232a35; }}
QPushButton:checked {{ background: #2a3140; border-color: {ACCENT}; color: white; }}
QPushButton#primary {{ background: {ACCENT}; border-color: {ACCENT}; color: white; font-weight: 600; }}
QPushButton#primary:hover {{ background: #ec5d61; }}
QComboBox {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 6px 10px;
}}
QComboBox QAbstractItemView {{ background: {CARD}; selection-background-color: #2a3140; }}
QStatusBar {{ background: {PANEL}; color: {MUTED}; border-top: 1px solid {BORDER}; }}
QToolTip {{ background: {CARD}; color: {TEXT}; border: 1px solid {BORDER}; }}
"""

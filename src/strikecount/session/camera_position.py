"""Camera placement metadata saved alongside every recording and workout summary.

Knowing where the phone stood (height, distance, side) matters when comparing
sessions or checking rules that behave differently from hip vs. chest height.
The last choice is kept in ``data/camera_position.json`` (git-ignored) so
confirming it when nothing moved is one click or Enter.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from ..config import DATA_DIR

HEIGHTS: tuple[tuple[str, str], ...] = (
    ("knee", "Knee"),
    ("hip", "Hip"),
    ("chest", "Chest"),
    ("head", "Head"),
)
DISTANCES: tuple[tuple[str, str], ...] = (
    ("2m", "~2 m"),
    ("3m", "~3 m"),
    ("4m", "~4 m"),
    ("5m+", "5+ m"),
)
SIDES: tuple[tuple[str, str], ...] = (
    ("left", "My left"),
    ("front", "Front"),
    ("right", "My right"),
)

VALID_HEIGHTS = {k for k, _ in HEIGHTS}
VALID_DISTANCES = {k for k, _ in DISTANCES}
VALID_SIDES = {k for k, _ in SIDES}

DEFAULT_CAMERA_POSITION_PATH = DATA_DIR / "camera_position.json"
_MARKER_RE = re.compile(r"^camera:\s+height=(\S+)\s+distance=(\S+)\s+side=(\S+)$")


@dataclass(frozen=True)
class CameraPosition:
    """Where the camera is placed relative to the boxer."""

    height: str = "chest"
    distance: str = "3m"
    side: str = "right"

    def marker(self) -> str:
        """Text stored as a recording/CSV marker and read back by replay."""
        return f"camera: height={self.height} distance={self.distance} side={self.side}"

    def short_label(self) -> str:
        return f"{self.height} · {self.distance} · {self.side}"

    def to_dict(self) -> dict[str, str]:
        return {"height": self.height, "distance": self.distance, "side": self.side}

    @classmethod
    def from_dict(cls, data: dict) -> CameraPosition:
        h = str(data.get("height", "chest"))
        d = str(data.get("distance", "3m"))
        s = str(data.get("side", "right"))
        return cls(
            height=h if h in VALID_HEIGHTS else "chest",
            distance=d if d in VALID_DISTANCES else "3m",
            side=s if s in VALID_SIDES else "right",
        )

    @classmethod
    def from_marker(cls, text: str) -> CameraPosition | None:
        m = _MARKER_RE.match(text.strip())
        if not m:
            return None
        return cls.from_dict({"height": m.group(1), "distance": m.group(2), "side": m.group(3)})


def load_last_camera_position(path: Path = DEFAULT_CAMERA_POSITION_PATH) -> CameraPosition:
    """Load the last saved camera position, or defaults if none exists yet."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return CameraPosition.from_dict(data)
    except (OSError, ValueError, TypeError):
        pass
    return CameraPosition()


def save_last_camera_position(pos: CameraPosition, path: Path = DEFAULT_CAMERA_POSITION_PATH) -> None:
    """Persist the user's last choice so next time it's one click to confirm."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(pos.to_dict(), indent=2), encoding="utf-8")
    except OSError:
        pass


def recording_camera_position(recording: dict) -> CameraPosition | None:
    """Return the camera position stored in a recording's markers, if any."""
    found: CameraPosition | None = None
    for name in recording.get("marker_name", []):
        parsed = CameraPosition.from_marker(str(name))
        if parsed is not None:
            found = parsed
    return found

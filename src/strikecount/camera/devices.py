"""Find the cameras Windows can see, with their names when possible."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass

import cv2

from ..config import CameraConfig
from .capture import open_capture

log = logging.getLogger(__name__)


@dataclass
class CameraInfo:
    index: int
    name: str

    def __str__(self) -> str:
        return f"{self.index}: {self.name}"


def directshow_names() -> list[str] | None:
    """DirectShow device names in index order (Windows only, needs pygrabber).

    These indices match ``cv2.VideoCapture(i, cv2.CAP_DSHOW)``, which is what
    the app uses by default on Windows.
    """
    if sys.platform != "win32":
        return None
    try:
        from pygrabber.dshow_graph import FilterGraph
    except ImportError:
        return None
    try:
        return list(FilterGraph().get_input_devices())
    except Exception as exc:  # noqa: BLE001 - COM errors vary by machine
        log.debug("pygrabber failed: %s", exc)
        return None


def list_cameras(max_index: int = 6, probe: bool = True, in_use: int | None = None) -> list[CameraInfo]:
    """Return available cameras. Uses names if we can get them, else probes indices.

    ``in_use`` is the index the app already has open; it is listed without
    probing, because opening a camera twice fails on some drivers.
    """
    names = directshow_names()
    if names:
        return [CameraInfo(i, n) for i, n in enumerate(names)]
    if not probe:
        return []
    found = []
    cfg = CameraConfig(width=640, height=480, fourcc=None)
    for i in range(max_index):
        if i == in_use:
            found.append(CameraInfo(i, f"Camera {i} (in use)"))
            continue
        cap = open_capture(i, cfg)
        if cap is None:
            continue
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        found.append(CameraInfo(i, f"Camera {i} ({w}x{h})"))
    return found

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # UI tests without a screen

from fakes import make_fake_rtmpose, make_fake_yolox  # noqa: E402


@pytest.fixture
def fake_models(tmp_path, monkeypatch):
    """Put fake rtmpose-m / yolox-tiny files in a temporary models folder."""
    from strikecount.pose import models

    monkeypatch.setattr(models, "MODELS_DIR", tmp_path)
    make_fake_rtmpose(tmp_path / "rtmpose-m.onnx")
    # One person in the middle of a 1280x720 frame. Letterbox ratio for
    # 1280x720 -> 416x416 is 0.325, so this is (480, 80)-(800, 680) in the frame.
    make_fake_yolox(tmp_path / "yolox-tiny.onnx", np.array([[156.0, 26.0, 260.0, 221.0, 0.92]]))
    return tmp_path

"""Tests for non-blocking MJPG AVI video recording."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from strikecount.session.video_recorder import (
    VideoRecorder,
    find_paired_keypoints,
    find_paired_videos,
    load_video_index,
    next_video_path,
    read_frame_at,
)


def _numbered_frame(index: int, width: int = 320, height: int = 180) -> np.ndarray:
    """Render a frame with an 8-bit tile barcode (JPEG-robust) and visible index number."""
    frame = np.full((height, width, 3), 30, dtype=np.uint8)
    # 8 tiles of 32x32 px encoding bits 0..7 of ``index`` (white = 1, black = 0).
    for bit in range(8):
        x0 = 16 + bit * 36
        val = 240 if (index >> bit) & 1 else 10
        frame[20:52, x0:x0 + 32] = val
    cv2.putText(frame, f"F{index:03d}", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 3)
    return frame


def _decode_frame_number(frame: np.ndarray) -> int:
    value = 0
    for bit in range(8):
        x0 = 16 + bit * 36
        patch = frame[24:48, x0 + 4:x0 + 28]
        if float(patch.mean()) > 125.0:
            value |= 1 << bit
    return value


def test_frame_exact_stepping_and_seeking(tmp_path: Path):
    """MJPG AVI must land on the exact right frame during sequential stepping and random seeks."""
    avi = tmp_path / "video_20261201-120000.avi"
    n_frames = 60
    expected_t = [100.0 + i / 30.0 for i in range(n_frames)]

    rec = VideoRecorder(avi, fps=30.0, max_queue=64)
    rec.start()
    for i, t in enumerate(expected_t):
        assert rec.add(_numbered_frame(i), t)
    rec.close()

    assert rec.error is None
    assert rec.frames_written == n_frames
    assert rec.frames_dropped == 0
    assert avi.exists() and rec.index_path.exists()

    idx = load_video_index(avi)
    assert len(idx["t"]) == n_frames
    assert np.allclose(idx["t"], expected_t)
    assert int(idx["width"]) == 320 and int(idx["height"]) == 180
    assert str(idx["codec"]) == "MJPG"

    cap = cv2.VideoCapture(str(avi))
    assert cap.isOpened()
    try:
        # 1. Sequential stepping through every frame 0..59.
        for i in range(n_frames):
            ok, frame = cap.read()
            assert ok, f"sequential read failed at frame {i}"
            assert _decode_frame_number(frame) == i

        # 2. Random seeks: forward, backward, edges, and single-frame backward steps.
        seek_order = [42, 0, 59, 17, 16, 15, 3, 58, 1, 59, 0, 30, 29, 31]
        for target in seek_order:
            frame = read_frame_at(cap, target)
            assert frame is not None, f"seek to {target} returned None"
            assert _decode_frame_number(frame) == target, f"seek({target}) landed on wrong frame"
    finally:
        cap.release()


def test_non_blocking_drops_frames_when_writer_is_slow(tmp_path: Path):
    """If encoding falls behind, add() returns immediately and drops video frames cleanly."""

    class _SlowWriter:
        def __init__(self):
            self.written: list[int] = []

        def isOpened(self) -> bool:  # noqa: N802 (OpenCV naming)
            return True

        def write(self, frame: np.ndarray) -> None:
            time.sleep(0.03)
            self.written.append(_decode_frame_number(frame))

        def release(self) -> None:
            pass

    slow = _SlowWriter()

    class _SlowVideoRecorder(VideoRecorder):
        def _open_writer(self, width: int, height: int):
            return slow

    rec = _SlowVideoRecorder(tmp_path / "video_slow.avi", fps=30.0, max_queue=2)
    rec.start()
    accepted_t: list[float] = []
    t0 = time.perf_counter()
    for i in range(25):
        t = 10.0 + i * 0.01
        if rec.add(_numbered_frame(i), t):
            accepted_t.append(t)
    enqueue_s = time.perf_counter() - t0
    rec.close()

    # 25 frames * 30 ms would take 0.75 s if blocking; non-blocking add() is near-instant.
    assert enqueue_s < 0.2
    assert rec.frames_dropped > 0
    assert rec.frames_written == len(accepted_t) == len(slow.written)
    assert rec.frames_written + rec.frames_dropped == 25

    idx = load_video_index(rec.index_path)
    assert np.allclose(idx["t"], accepted_t)
    assert int(idx["dropped"]) == rec.frames_dropped


def test_frame_resize_on_camera_resolution_change(tmp_path: Path):
    """If camera resolution changes mid-recording, frames are resized to keep the AVI valid."""
    avi = tmp_path / "video_resize.avi"
    rec = VideoRecorder(avi, fps=30.0, max_queue=16)
    rec.start()
    for i in range(3):
        assert rec.add(_numbered_frame(i, width=320, height=180), 1.0 + i * 0.033)
    for i in range(3, 6):
        assert rec.add(_numbered_frame(i, width=640, height=360), 1.0 + i * 0.033)
    rec.close()

    assert rec.error is None
    assert rec.frames_written == 6
    cap = cv2.VideoCapture(str(avi))
    try:
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.shape == (180, 320, 3)
            count += 1
        assert count == 6
    finally:
        cap.release()


def test_no_files_left_when_zero_frames_written(tmp_path: Path):
    avi = tmp_path / "video_empty.avi"
    rec = VideoRecorder(avi, fps=30.0)
    rec.start()
    rec.close()
    assert rec.frames_written == 0
    assert not avi.exists()
    assert not rec.index_path.exists()


def test_writer_open_failure_sets_error_without_crashing(tmp_path: Path):
    class _BrokenWriter:
        def isOpened(self) -> bool:  # noqa: N802
            return False

        def release(self) -> None:
            pass

    class _BrokenRecorder(VideoRecorder):
        def _open_writer(self, width: int, height: int):
            return _BrokenWriter()

    rec = _BrokenRecorder(tmp_path / "video_fail.avi")
    rec.start()
    rec.add(_numbered_frame(0), 1.0)
    rec.close()
    assert rec.error is not None
    assert rec.frames_written == 0
    assert not rec.is_recording


def test_paired_naming_helpers(tmp_path: Path):
    stamp = "20261201-153000"
    kp = tmp_path / f"keypoints_{stamp}.npz"
    kp.write_bytes(b"")

    p1 = next_video_path(tmp_path, stamp)
    assert p1.name == f"video_{stamp}.avi"
    p1.write_bytes(b"")

    p2 = next_video_path(tmp_path, stamp)
    assert p2.name == f"video_{stamp}_2.avi"
    p2.write_bytes(b"")

    p3 = next_video_path(tmp_path, stamp)
    assert p3.name == f"video_{stamp}_3.avi"
    p3.write_bytes(b"")

    assert find_paired_videos(kp) == [p1, p2, p3]
    for p in (p1, p2, p3):
        assert find_paired_keypoints(p) == kp

"""Camera thread and engine tests, using a generated video file as the 'camera'."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from strikecount.camera.capture import CameraCapture, backend_order, parse_source
from strikecount.config import AppConfig, CameraConfig, load_config
from strikecount.engine import Engine


@pytest.fixture
def video_file(tmp_path):
    """3-second 30 FPS video; each frame has its number written into pixel (0, 0)."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for i in range(90):
        frame = np.full((240, 320, 3), 40, np.uint8)
        cv2.putText(frame, str(i), (100, 140), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        writer.write(frame)
    writer.release()
    return path


def test_parse_source_and_backends():
    assert parse_source(CameraConfig(index=2)) == 2
    assert parse_source(CameraConfig(source="1")) == 1
    assert parse_source(CameraConfig(source="http://phone:4747/video")) == "http://phone:4747/video"
    assert backend_order("dshow") == [cv2.CAP_DSHOW]
    with pytest.raises(ValueError):
        backend_order("v4l3")


def test_capture_delivers_newest_frame_and_counts_drops(video_file):
    cam = CameraCapture(CameraConfig(source=str(video_file)))
    with cam:
        first = cam.latest(timeout=3.0)
        assert first is not None and first.image.shape == (240, 320, 3)
        time.sleep(0.5)  # a "slow consumer": ~15 frames arrive meanwhile
        newest = cam.latest(newer_than=first.index, timeout=1.0)
        assert newest is not None
        assert newest.index >= first.index + 10  # we skipped ahead instead of queuing
        assert cam.frames_dropped >= 8
        t0 = time.perf_counter()
        cam.latest(newer_than=newest.index + 1000, timeout=0.05)
        assert time.perf_counter() - t0 < 0.5  # waiting for a frame never blocks past the timeout
        assert 20 <= cam.capture_fps <= 40  # file is paced like a live 30 FPS camera
    assert cam.status == "stopped"


def test_capture_reports_missing_camera():
    cam = CameraCapture(CameraConfig(source="does-not-exist.mp4"))
    with cam:
        assert cam.latest(timeout=1.5) is None
        assert cam.error is not None and "Could not open" in cam.error


def test_engine_runs_without_models_and_reports_error(video_file, tmp_path, monkeypatch):
    from strikecount.pose import models

    monkeypatch.setattr(models, "MODELS_DIR", tmp_path / "empty")
    cfg = load_config(overrides={"camera": {"source": str(video_file)}, "runtime": {"provider": "cpu"}})
    engine = Engine(cfg)
    engine.start()
    try:
        result = None
        deadline = time.time() + 5
        while result is None and time.time() < deadline:
            result = engine.latest()
            time.sleep(0.05)
        assert result is not None, "engine produced no frames"
        assert result.poses.people == []
        assert engine.model_error and "download_models.py" in engine.model_error
    finally:
        engine.stop()


def test_engine_with_fake_models_finds_the_person(video_file, fake_models):
    cfg: AppConfig = load_config(overrides={"camera": {"source": str(video_file)}, "runtime": {"provider": "cpu"}})
    engine = Engine(cfg)
    engine.start()
    try:
        seen_ids = []
        deadline = time.time() + 6
        while len(seen_ids) < 20 and time.time() < deadline:
            r = engine.latest(seen_ids[-1] if seen_ids else -1)
            if r is not None:
                seen_ids.append(r.result_id)
                assert len(r.poses.people) == 1
            time.sleep(0.01)
        assert len(seen_ids) >= 20
        assert seen_ids == sorted(set(seen_ids))  # strictly increasing, nothing repeated
        assert engine.model_error is None
        assert engine.pose_runtime is not None and engine.pose_runtime.provider == "CPU"
        perf = engine.latest().perf
        assert perf.frame_size == (320, 240)
        assert perf.process_fps > 15
        assert perf.latency_ms < 200
    finally:
        engine.stop()


def test_engine_switches_camera(video_file, fake_models, tmp_path):
    cfg = load_config(overrides={"camera": {"source": str(video_file)}, "runtime": {"provider": "cpu"}})
    engine = Engine(cfg)
    engine.start()
    try:
        deadline = time.time() + 5
        while engine.latest() is None and time.time() < deadline:
            time.sleep(0.05)
        other = tmp_path / "other.avi"
        w = cv2.VideoWriter(str(other), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 360))
        for _ in range(30):
            w.write(np.zeros((360, 640, 3), np.uint8))
        w.release()
        engine.set_camera(CameraConfig(source=str(other)))
        deadline = time.time() + 5
        size = None
        while time.time() < deadline:
            r = engine.latest()
            size = r.perf.frame_size if r else None
            if size == (640, 360):
                break
            time.sleep(0.05)
        assert size == (640, 360)
    finally:
        engine.stop()


def test_engine_sparring_mode_names_the_fighters(video_file, fake_models):
    cfg = load_config(overrides={"camera": {"source": str(video_file)}, "runtime": {"provider": "cpu"}})
    engine = Engine(cfg)
    engine.start()
    try:
        deadline = time.time() + 5
        while engine.latest() is None and time.time() < deadline:
            time.sleep(0.05)
        assert engine.sparring is not None  # built from the same models
        engine.set_mode("sparring")
        deadline = time.time() + 5
        people = []
        while time.time() < deadline:
            r = engine.latest()
            people = r.poses.people if r else []
            if people and people[0].fighter:
                break
            time.sleep(0.05)
        assert [p.fighter for p in people] == ["A"]  # the fake detector shows one person
        engine.request_swap()
        deadline = time.time() + 3
        while engine.swap_count == 0 and time.time() < deadline:
            time.sleep(0.05)
        assert engine.swap_count == 1
        assert any("Swapped" in n for n in engine.take_notices())
        engine.set_mode("shadow")
        deadline = time.time() + 3
        while time.time() < deadline:
            r = engine.latest()
            if r and r.poses.people and not r.poses.people[0].fighter:
                break
            time.sleep(0.05)
        assert r.poses.people[0].fighter == ""
    finally:
        engine.stop()


def test_engine_runs_the_strike_detector_and_keeps_events(video_file, fake_models):
    cfg = load_config(overrides={"camera": {"source": str(video_file)}, "runtime": {"provider": "cpu"}})
    engine = Engine(cfg)
    engine.start()
    try:
        deadline = time.time() + 5
        while time.time() < deadline and len(engine.debug_history()) < 10:
            time.sleep(0.05)
        history = engine.debug_history()
        assert len(history) >= 10
        assert set(history[-1].samples) == {"left", "right"}
        assert engine.latest().strikes is not None
        assert engine.events_since(-1) == []  # a still fake boxer throws nothing
    finally:
        engine.stop()

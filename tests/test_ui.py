"""Smoke test: the window opens, shows frames with a skeleton, and the controls respond."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from strikecount.config import load_config  # noqa: E402
from strikecount.session.event_log import StrikeLog  # noqa: E402
from strikecount.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def pump(app, seconds: float) -> None:
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


def test_main_window_shows_live_frames(qapp, fake_models, tmp_path):
    clip = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
    for _ in range(60):
        w.write(np.full((720, 1280, 3), 60, np.uint8))
    w.release()

    cfg = load_config(overrides={"camera": {"source": str(clip)}, "runtime": {"provider": "cpu"}})
    win = MainWindow(cfg, strike_log=StrikeLog(tmp_path / "logs"), camera_position_path=tmp_path / "cam.json")
    win.resize(1280, 720)
    win.show()
    try:
        pump(qapp, 2.0)
        assert win.video.result is not None, "no frame reached the video view"
        assert len(win.video.result.poses.people) == 1
        assert "CPU" in win.status_label.text()

        win.toggle_running()
        assert win.clock.running and "Pause" in win.panel.start_button.text()
        win.set_mode("sparring")
        assert win.panel.fighter_a_card.isVisibleTo(win.panel)
        win.set_mode("bag")
        assert not win.panel.fighter_a_card.isVisibleTo(win.panel)
        win.reset_session()
        assert not win.clock.running and win.panel.total_value.text() == "0"

        image = win.grab()
        assert not image.isNull()
        image.save(str(tmp_path / "window.png"))
    finally:
        win.close()
        pump(qapp, 0.2)


def test_counted_punches_update_the_panel_only_while_running(qapp, fake_models, tmp_path):
    from strikecount.detection import StrikeEvent

    cfg = load_config(overrides={"camera": {"source": str(tmp_path / "none.mp4")}, "runtime": {"provider": "cpu"}})
    log = StrikeLog(tmp_path / "logs")
    win = MainWindow(cfg, strike_log=log, camera_position_path=tmp_path / "cam.json")
    queue: list[StrikeEvent] = []
    win.engine.events_since = lambda last: [e for e in queue if e.event_id > last]
    try:
        def punch(side, counted=True):
            queue.append(StrikeEvent(time.perf_counter(), side, counted, "counted" if counted else "too short",
                                     0.8, 0.7, 6.0, 170.0, "straight", event_id=len(queue)))
            win._poll_engine()

        punch("left")  # paused: not counted
        assert win.panel.total_value.text() == "0"
        win.toggle_running()
        punch("left")
        punch("right")
        punch("right", counted=False)
        assert win.panel.total_value.text() == "2"
        assert win.panel.left_card.value.text() == "1" and win.panel.right_card.value.text() == "1"
        assert "counted" in win.debug.event_list.text() and "too short" in win.debug.event_list.text()

        assert not win.debug.isVisible()
        win.show()
        win.toggle_debug()
        assert win.debug.isVisible()
        pump(qapp, 0.2)
        win.reset_session()
        assert win.tally.total == 0 and win.panel.total_value.text() == "0"
        rows = log.path.read_text(encoding="utf-8").splitlines()
        assert rows[0].startswith("clock,t,session_s,row")
        assert sum(",punch," in r for r in rows) == 4
        assert any("reset (count was 2: L1 R1)" in r for r in rows)
    finally:
        win.close()
        pump(qapp, 0.2)


def test_sparring_counts_each_fighter_and_swaps(qapp, fake_models, tmp_path):
    from strikecount.detection import StrikeEvent

    cfg = load_config(overrides={"camera": {"source": str(tmp_path / "none.mp4")}, "runtime": {"provider": "cpu"}})
    log = StrikeLog(tmp_path / "logs")
    win = MainWindow(cfg, strike_log=log, camera_position_path=tmp_path / "cam.json")
    queue: list[StrikeEvent] = []
    win.engine.events_since = lambda last: [e for e in queue if e.event_id > last]
    try:
        win.set_mode("sparring")
        assert not win.panel.left_card.isVisibleTo(win.panel)
        win.toggle_running()

        def punch(fighter, side):
            queue.append(StrikeEvent(time.perf_counter(), side, True, "counted", 0.8, 0.7, 6.0, 170.0, "straight",
                                     event_id=len(queue), fighter=fighter))

        for args in (("A", "left"), ("A", "left"), ("A", "right"), ("B", "right")):
            punch(*args)
        win._poll_engine()
        assert win.panel.total_value.text() == "4"
        assert win.panel.fighter_a_card.value.text() == "3" and "L 2 · R 1" in win.panel.fighter_a_card.caption.text()
        assert win.panel.fighter_b_card.value.text() == "1"

        win.engine.swap_count += 1  # what the engine does after S or a click
        win._poll_engine()
        assert win.panel.fighter_a_card.value.text() == "1" and win.panel.fighter_b_card.value.text() == "3"

        win.reset_session()
        rows = log.path.read_text(encoding="utf-8")
        assert "reset (count was 4: L2 R2, A L0 R1, B L2 R1)" in rows
        assert rows.splitlines()[0].endswith(",fighter")
        assert win.panel.fighter_a_card.value.text() == "0"
    finally:
        win.close()
        pump(qapp, 0.2)


def test_guided_workout_flow_with_keys(qapp, fake_models, tmp_path):
    from strikecount.detection import StrikeEvent

    cfg = load_config(overrides={"camera": {"source": str(tmp_path / "none.mp4")}, "runtime": {"provider": "cpu"}})
    log = StrikeLog(tmp_path / "logs")
    win = MainWindow(cfg, strike_log=log, camera_position_path=tmp_path / "cam.json")
    queue: list[StrikeEvent] = []
    win.engine.events_since = lambda last: [e for e in queue if e.event_id > last]
    try:
        names = [w.name for w in win.workouts]
        win.panel.workout_combo.setCurrentIndex(names.index("Quick warm-up"))
        win.toggle_workout()
        assert win.workout_run is not None and "Step 1 of 3" in win.video.banner[0]
        assert "No time limit" in win.video.banner[1]
        win.toggle_running()  # Space: go
        for _ in range(3):
            queue.append(StrikeEvent(time.perf_counter(), "left", True, "counted", 0.8, 0.7, 6, 170, "straight",
                                     event_id=len(queue)))
        win._poll_engine()
        assert "left 3" in win.video.banner[1]

        win.workout_step_done()  # N
        assert not win.clock.running and win.prompt is not None
        win._digit(3)
        win._digit(2)  # threw 32, not the planned 30
        win._digit(9)
        win._backspace()
        win.workout_confirm()  # Enter
        assert win.workout_run.index == 1 and win.panel.total_value.text() == "0"

        win.workout_lost_count()  # U on step 2
        win.workout_step_done()
        win.workout_confirm()  # step 3 exactly as planned
        assert win.workout_run is None and "Workout done" in win.video.banner[0]

        rows = log.path.read_text(encoding="utf-8")
        assert "step 1: Jabs expect L32 R0" in rows
        assert "step 2: Crosses unsure" in rows
        assert "step 3: 1-2 expect L20 R20" in rows
        assert list((tmp_path / "logs").glob("workout_*.json"))
    finally:
        win.close()
        pump(qapp, 0.2)


def test_camera_position_dialog_prompts_once_and_saves_everywhere(qapp, fake_models, tmp_path):
    import json

    from strikecount.session.camera_position import CameraPosition, load_last_camera_position
    from strikecount.ui.camera_position_dialog import CameraPositionDialog

    # Dialog pre-selects the given position and updates when buttons are toggled.
    dlg = CameraPositionDialog(CameraPosition("hip", "5m+", "front"))
    assert dlg.position() == CameraPosition("hip", "5m+", "front")
    dlg._height_buttons["chest"].setChecked(True)
    dlg._side_buttons["left"].setChecked(True)
    assert dlg.position() == CameraPosition("chest", "5m+", "left")
    dlg.close()

    pos_path = tmp_path / "cam.json"
    prompts: list[CameraPosition] = []
    # First attempt cancels -> session does not start; second attempt picks hip / 4m / right.
    answers = [None, CameraPosition("hip", "4m", "right")]

    def prompter(cur: CameraPosition) -> CameraPosition | None:
        prompts.append(cur)
        return answers.pop(0)

    cfg = load_config(overrides={"camera": {"source": str(tmp_path / "none.mp4")}, "runtime": {"provider": "cpu"}})
    log = StrikeLog(tmp_path / "logs")
    win = MainWindow(cfg, strike_log=log, camera_position_path=pos_path, camera_position_prompter=prompter)
    try:
        win.toggle_running()  # cancelled dialog -> stays paused
        assert not win.clock.running
        win.toggle_running()  # accepted -> starts, saves default, writes marker
        assert win.clock.running
        assert win.panel.camera_pos_button.text() == "Position: hip · 4m · right"
        assert load_last_camera_position(pos_path) == CameraPosition("hip", "4m", "right")
        # Pausing and resuming again does NOT prompt a second time in the same run.
        win.toggle_running()
        win.toggle_running()
        assert len(prompts) == 2

        # Starting a workout inherits the confirmed position and stores it in the workout JSON.
        names = [w.name for w in win.workouts]
        win.panel.workout_combo.setCurrentIndex(names.index("Quick warm-up"))
        win.toggle_workout()
        assert len(prompts) == 2  # still not re-prompted
        win.workout_step_done()
        win.workout_confirm()
        win.toggle_workout()  # end early -> saves workout JSON
        w_json = json.loads(next((tmp_path / "logs").glob("workout_*.json")).read_text(encoding="utf-8"))
        assert w_json["camera_position"] == {"height": "hip", "distance": "4m", "side": "right"}
        assert "camera: height=hip distance=4m side=right" in log.path.read_text(encoding="utf-8")
    finally:
        win.close()
        pump(qapp, 0.2)


def test_f9_video_recording_pairs_with_keypoints_and_stays_in_sync(qapp, fake_models, tmp_path):
    from strikecount.session.recorder import load_recording
    from strikecount.session.video_recorder import find_paired_videos, load_video_index

    clip = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 180))
    for i in range(90):
        img = np.full((180, 320, 3), (i * 3) % 255, np.uint8)
        w.write(img)
    w.release()

    logs_dir = tmp_path / "logs"
    cfg = load_config(overrides={"camera": {"source": str(clip)}, "runtime": {"provider": "cpu"}})
    log = StrikeLog(logs_dir)
    win = MainWindow(cfg, strike_log=log, camera_position_path=tmp_path / "cam.json")
    win.resize(960, 540)
    win.show()
    try:
        pump(qapp, 1.0)
        assert win.video.result is not None

        # Start clip 1 via F9 toggle.
        win.toggle_video_recording()
        assert win.video.recording and win.panel.record_video_button.isChecked()
        pump(qapp, 0.5)
        win._update_slow()
        assert "REC" in win.status_label.text()

        # Stop clip 1 via F9 toggle.
        win.toggle_video_recording()
        assert not win.video.recording and not win.panel.record_video_button.isChecked()

        # Start clip 2 and let closeEvent finalize it cleanly.
        win.toggle_video_recording()
        pump(qapp, 0.35)
    finally:
        win.close()
        pump(qapp, 0.2)

    kp_files = list(logs_dir.glob("keypoints_*.npz"))
    assert len(kp_files) == 1, "F9 must pair with the single always-on keypoints recording"
    kp_path = kp_files[0]
    videos = find_paired_videos(kp_path)
    assert len(videos) == 2
    assert videos[0].name == f"video_{log.stamp}.avi"
    assert videos[1].name == f"video_{log.stamp}_2.avi"

    kp = load_recording(kp_path)
    kp_t = kp["t"]
    for avi in videos:
        idx = load_video_index(avi)
        vt = idx["t"]
        assert len(vt) > 0
        # Every recorded video frame timestamp matches an exact frame in keypoints_<stamp>.npz.
        for t in vt:
            assert np.any(np.isclose(kp_t, t, atol=1e-9))
        cap = cv2.VideoCapture(str(avi))
        n = 0
        while cap.read()[0]:
            n += 1
        cap.release()
        assert n == len(vt)

    csv_text = log.path.read_text(encoding="utf-8")
    assert f"video rec start: video_{log.stamp}.avi" in csv_text
    assert f"video rec stop: video_{log.stamp}.avi" in csv_text
    assert f"video rec start: video_{log.stamp}_2.avi" in csv_text
    assert f"video rec stop: video_{log.stamp}_2.avi" in csv_text

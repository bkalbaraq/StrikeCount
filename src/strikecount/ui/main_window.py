"""The main application window: video on the left, counters on the right."""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QMainWindow, QVBoxLayout, QWidget

from ..camera.devices import CameraInfo, list_cameras
from ..config import AppConfig
from ..detection import StrikeEvent
from ..engine import Engine
from ..session.camera_position import (
    DEFAULT_CAMERA_POSITION_PATH,
    CameraPosition,
    load_last_camera_position,
    save_last_camera_position,
)
from ..session.clock import SessionClock
from ..session.event_log import StrikeLog
from ..session.recorder import KeypointRecorder
from ..session.tally import StrikeTally
from ..session.video_recorder import VideoRecorder, next_video_path
from ..session.workout import Prompt, Workout, WorkoutRun, load_workouts
from . import theme
from .camera_position_dialog import CameraPositionDialog
from .counter_panel import CounterPanel
from .debug_view import DebugView
from .video_view import VideoView

log = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    def __init__(
        self,
        cfg: AppConfig,
        engine: Engine | None = None,
        strike_log: StrikeLog | None = None,
        camera_position_path: Path | None = None,
        camera_position_prompter: Callable[[CameraPosition], CameraPosition | None] | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.engine = engine or Engine(cfg)
        self.clock = SessionClock()
        self.tally = StrikeTally()  # everything counted (both fighters in sparring)
        self.fighter_tally = {"A": StrikeTally(), "B": StrikeTally()}  # sparring only
        self._seen_swaps = 0  # engine.swap_count already applied to the fighter tallies
        self._camera_pos_path = camera_position_path or DEFAULT_CAMERA_POSITION_PATH
        self._camera_pos_prompter = camera_position_prompter
        self.camera_position = load_last_camera_position(self._camera_pos_path)
        self._camera_pos_confirmed = False
        self.strike_log = strike_log or StrikeLog()
        log.info("Strike decisions are logged to %s", self.strike_log.path)
        if cfg.recording.keypoints and self.engine.recorder is None:
            path = self.strike_log.path.with_name(f"keypoints_{self.strike_log.stamp}.npz")
            self.engine.recorder = KeypointRecorder(path)
            log.info("Skeletons are recorded to %s", path)
        self._last_save = time.monotonic()
        self.workouts: list[Workout] = load_workouts()
        self.workout_run: WorkoutRun | None = None
        self.prompt: Prompt | None = None  # "how many did you throw?" after N
        self._banner_until: float | None = None  # end-of-workout summary stays a while
        self.mode = "shadow"
        self._last_result_id = -1
        self._last_event_id = -1
        self._recent_events: list[StrikeEvent] = []  # for the debug plot markers
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._camera_future: Future[list[CameraInfo]] | None = None

        self.setWindowTitle("StrikeCount")
        self.setStyleSheet(theme.STYLESHEET)
        self.resize(1440, 810)

        root = QWidget()
        root.setObjectName("root")
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.video = VideoView()
        self.video.mirror = cfg.camera.mirror
        self.video.show_skeleton = cfg.ui.show_skeleton
        self.video.show_boxes = cfg.ui.show_boxes
        self.video.show_perf = cfg.ui.show_perf
        self.video.keypoint_threshold = cfg.pose.keypoint_threshold
        self.video.clicked.connect(self._video_clicked)
        self.debug = DebugView(cfg.strikes)
        self.debug.setVisible(cfg.ui.show_debug)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)
        left_layout.addWidget(self.video, 5)
        left_layout.addWidget(self.debug, 4)
        self.panel = CounterPanel()
        layout.addWidget(left, 3)
        layout.addWidget(self.panel, 1)
        self.setCentralWidget(root)

        self.status_label = QLabel()
        self.statusBar().addWidget(self.status_label, 1)

        # Panel signals
        self.panel.mode_changed.connect(self.set_mode)
        self.panel.start_pause_clicked.connect(self.toggle_running)
        self.panel.reset_clicked.connect(self.reset_session)
        self.panel.camera_selected.connect(self.select_camera)
        self.panel.refresh_cameras_clicked.connect(self.refresh_cameras)
        self.panel.camera_position_clicked.connect(self.edit_camera_position)
        self.panel.set_camera_position(self.camera_position.short_label())
        self.panel.record_video_clicked.connect(self.toggle_video_recording)
        self.panel.workout_clicked.connect(self.toggle_workout)
        self.panel.set_workouts([w.name for w in self.workouts])

        # Keyboard shortcuts
        self._shortcut("Space", self.toggle_running)
        self._shortcut("R", self.reset_session)
        # Number keys switch mode (1/2/3), except while the app asks how many
        # punches you threw: then they type the number.
        for digit in range(10):
            self._shortcut(str(digit), lambda d=digit: self._digit(d))
        self._shortcut("W", self.toggle_workout)
        self._shortcut("N", self.workout_step_done)
        self._shortcut("U", self.workout_lost_count)
        self._shortcut("Return", self.workout_confirm)
        self._shortcut("Enter", self.workout_confirm)
        self._shortcut("Backspace", self._backspace)
        self._shortcut("S", self.swap_fighters)
        self._shortcut("M", self.toggle_mirror)
        self._shortcut("P", self.toggle_perf)
        self._shortcut("B", self.toggle_boxes)
        self._shortcut("D", self.toggle_debug)
        self._shortcut("F9", self.toggle_video_recording)
        self._shortcut("F11", self.toggle_fullscreen)
        self._shortcut("Esc", self._escape)

        # Poll the engine for new results ~60 times a second. Polling a
        # "latest result" slot (instead of queuing a signal per frame) means
        # a slow repaint can never make the display fall behind.
        self.frame_timer = QTimer(self)
        self.frame_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.frame_timer.timeout.connect(self._poll_engine)
        self.frame_timer.start(15)
        self.slow_timer = QTimer(self)
        self.slow_timer.timeout.connect(self._update_slow)
        self.slow_timer.start(250)
        self.debug_timer = QTimer(self)
        self.debug_timer.timeout.connect(self._update_debug)
        self.debug_timer.start(40)  # 25 redraws a second is plenty for the plots

        self.set_mode("shadow")
        self.engine.start()
        self.refresh_cameras()

    def _shortcut(self, key: str, slot) -> None:
        sc = QShortcut(QKeySequence(key), self)
        sc.setContext(Qt.ShortcutContext.ApplicationShortcut)
        sc.activated.connect(slot)

    # -- actions -----------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        changed = mode != self.mode
        self.mode = mode
        self.panel.set_mode(mode)
        self.engine.set_mode(mode)
        if mode == "sparring" and changed:
            self.video.show_hint("Sparring: the fighter on the LEFT is A · S swaps · click a fighter to make them A",
                                 seconds=6.0)
        elif mode == "bag" and changed:
            self.video.show_hint("Bag mode: occlusion bridging, elbow backup and impact-stop detection active",
                                 seconds=5.0)

    # -- sparring ------------------------------------------------------------
    def swap_fighters(self) -> None:
        """S: swap the names A and B (their counts move with them)."""
        if self.mode != "sparring":
            self.video.show_hint("S swaps the fighters in sparring mode (key 3)")
            return
        self.engine.request_swap()

    def _video_clicked(self, x: float, y: float) -> None:
        """Click on a fighter in sparring: that fighter becomes A."""
        if self.mode == "sparring":
            self.engine.request_make_a(x, y)

    def _apply_swaps(self) -> None:
        """The engine swapped A and B: the counts follow the people."""
        swaps = self.engine.swap_count
        if (swaps - self._seen_swaps) % 2 == 1:
            ft = self.fighter_tally
            ft["A"], ft["B"] = ft["B"], ft["A"]
            self._show_fighter_counts()
        self._seen_swaps = swaps

    def _show_fighter_counts(self) -> None:
        a, b = self.fighter_tally["A"], self.fighter_tally["B"]
        self.panel.set_fighter_counts((a.left, a.right), (b.left, b.right))

    def _count_text(self) -> str:
        """For the markers: "count was 12: L7 R5", plus each fighter in sparring."""
        text = f"count was {self.tally.total}: L{self.tally.left} R{self.tally.right}"
        a, b = self.fighter_tally["A"], self.fighter_tally["B"]
        if self.mode == "sparring" or a.total or b.total:
            text += f", A L{a.left} R{a.right}, B L{b.left} R{b.right}"
        return text

    def _marker(self, name: str) -> None:
        """Note Start/Pause/Reset in the strike log and the skeleton recording (same clock)."""
        t = time.perf_counter()
        self.strike_log.marker(name, self.clock.elapsed, self.clock.running, t)
        if self.engine.recorder is not None:
            self.engine.recorder.marker(t, name)

    def _ask_camera_position(self) -> CameraPosition | None:
        if self._camera_pos_prompter is not None:
            return self._camera_pos_prompter(self.camera_position)
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            return self.camera_position  # never block headless tests on a modal dialog
        dlg = CameraPositionDialog(self.camera_position, self)
        return dlg.position() if dlg.exec() == QDialog.DialogCode.Accepted else None

    def _ensure_camera_position(self) -> bool:
        """Ask once per run before the first session/workout starts; save and log as a marker."""
        if self._camera_pos_confirmed:
            return True
        chosen = self._ask_camera_position()
        if chosen is None:
            return False
        self._set_camera_position(chosen)
        return True

    def _set_camera_position(self, pos: CameraPosition) -> None:
        self.camera_position = pos
        self._camera_pos_confirmed = True
        save_last_camera_position(pos, self._camera_pos_path)
        self.panel.set_camera_position(pos.short_label())
        self._marker(pos.marker())
        if self.workout_run is not None:
            self.workout_run.camera_position = pos

    def edit_camera_position(self) -> None:
        """Change the camera position anytime (e.g. after moving the phone)."""
        chosen = self._ask_camera_position()
        if chosen is not None:
            self._set_camera_position(chosen)

    def toggle_running(self) -> None:
        if self.prompt is not None:
            return  # answer the "how many?" question first
        if not self.clock.running and not self._ensure_camera_position():
            return
        running = self.clock.toggle()
        self.panel.set_running(running)
        self._marker("start" if running else "pause")
        self._update_banner()

    def reset_session(self) -> None:
        self._marker(f"reset ({self._count_text()})")
        self.clock.reset()
        self.tally.reset()
        for t in self.fighter_tally.values():
            t.reset()
        self.panel.set_running(False)
        self.panel.set_counts(0, 0, 0)
        self._show_fighter_counts()
        self.panel.set_time(SessionClock.format(0), 0.0)

    def toggle_mirror(self) -> None:
        self.video.mirror = not self.video.mirror
        if self.engine.latest() is not None:
            self.video.set_result(self.engine.latest())

    def toggle_perf(self) -> None:
        self.video.show_perf = not self.video.show_perf
        self.video.update()

    def toggle_boxes(self) -> None:
        self.video.show_boxes = not self.video.show_boxes
        self.video.update()

    def toggle_video_recording(self) -> None:
        """F9: start or stop saving raw camera video next to the skeleton recording."""
        if self.engine.video_recorder is not None:
            self._stop_video_recording(show_hint=True)
            return
        path = next_video_path(self.strike_log.path.parent, self.strike_log.stamp)
        rec = VideoRecorder(
            path,
            fps=float(self.cfg.camera.fps),
            max_queue=self.cfg.recording.video_queue_size,
            codec=self.cfg.recording.video_codec,
        )
        rec.start()
        self.engine.video_recorder = rec
        self._marker(f"video rec start: {path.name}")
        self.video.recording = True
        self.video.update()
        self.panel.set_video_recording(True)
        self.video.show_hint(f"Recording video: {path.name} (F9 to stop)", seconds=3.5)
        log.info("Video recording started: %s", path)

    def _stop_video_recording(self, show_hint: bool = True) -> VideoRecorder | None:
        rec = self.engine.video_recorder
        if rec is None:
            return None
        self.engine.video_recorder = None
        rec.close()
        self.video.recording = False
        self.video.update()
        self.panel.set_video_recording(False)
        self._marker(f"video rec stop: {rec.path.name} ({rec.frames_written} frames, {rec.frames_dropped} dropped)")
        log.info("Video recording stopped: %s (%d frames, %d dropped)",
                 rec.path, rec.frames_written, rec.frames_dropped)
        if show_hint:
            if rec.error:
                self.video.show_hint(f"Video recording error: {rec.error}", seconds=5.0)
            elif rec.frames_written:
                extra = f", {rec.frames_dropped} dropped" if rec.frames_dropped else ""
                self.video.show_hint(f"Video saved: {rec.path.name} ({rec.frames_written} frames{extra})", seconds=4.0)
            else:
                self.video.show_hint("Video recording stopped (no frames recorded)", seconds=3.0)
        return rec

    # -- guided workout ------------------------------------------------------
    def toggle_workout(self) -> None:
        if self.workout_run is not None:
            self._finish_workout(early=True)
            return
        if not self.workouts:
            self.video.show_hint("No workouts found in config/workouts")
            return
        if not self._ensure_camera_position():
            return
        workout = self.workouts[max(0, self.panel.workout_combo.currentIndex())]
        if workout.mode in ("shadow", "bag", "sparring") and self.mode != workout.mode:
            self.set_mode(workout.mode)
        self.reset_session()  # closes whatever came before as its own block
        self._marker(f"workout start: {workout.name}")
        self.workout_run = WorkoutRun(workout, camera_position=self.camera_position)
        self.prompt = None
        self._banner_until = None
        self.panel.set_workout_active(True)
        self._update_banner()

    def workout_step_done(self) -> None:
        """N: the step is done. Pause, then ask how many punches were really thrown."""
        if self.workout_run is None or self.prompt is not None:
            return
        if self.clock.running:
            self.toggle_running()
        self.prompt = Prompt(self.workout_run.step)
        self._update_banner()

    def workout_lost_count(self) -> None:
        """U: step done, but the true number is unknown (it won't be used for tuning)."""
        if self.workout_run is None:
            return
        self.prompt = None
        if self.clock.running:
            self.toggle_running()
        self._close_step(None)

    def workout_confirm(self) -> None:
        if self.prompt is not None:
            self._close_step(self.prompt.reps())

    def _close_step(self, reps_done: int | None) -> None:
        run = self.workout_run
        assert run is not None
        self.prompt = None
        fighter = run.step.fighter
        if fighter:
            # Sparring drill: the puncher's counts, and what the defender got (should be 0).
            me, them = self.fighter_tally[fighter], self.fighter_tally["B" if fighter == "A" else "A"]
            result = run.finish_step(reps_done, me.left, me.right, self.clock.elapsed, them.left, them.right)
        else:
            # Solo step, or a sparring step where nobody punches (then both fighters' counts are errors).
            result = run.finish_step(reps_done, self.tally.left, self.tally.right, self.clock.elapsed)
        self._marker(run.marker(result))
        self.clock.reset()
        self.tally.reset()
        for t in self.fighter_tally.values():
            t.reset()
        self.panel.set_running(False)
        self.panel.set_counts(0, 0, 0)
        self._show_fighter_counts()
        if run.done:
            self._finish_workout(early=False)
        else:
            self._update_banner()

    def _finish_workout(self, early: bool) -> None:
        run = self.workout_run
        if run is None:
            return
        self.workout_run = None
        self.prompt = None
        self.panel.set_workout_active(False)
        if self.clock.running:
            self.toggle_running()
        if not run.results:
            self.video.banner = None
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = run.save(self.strike_log.path.with_name(f"workout_{stamp}.json"))
        if self.engine.recorder is not None:
            self.engine.recorder.save()
        summary = run.summary()
        log.info("Workout saved to %s", path)
        title = ("Workout ended early" if early else "Workout done!") + f"  {summary['punches_thrown']} punches thrown"
        subtitle = (f"The app counted {summary['punches_counted']}, off by {summary['miscounted']}."
                    f" Saved to data/logs/{path.name}")
        self.video.banner = (title, subtitle)
        self._banner_until = time.monotonic() + 20.0

    def _update_banner(self) -> None:
        run = self.workout_run
        if run is None:
            if self._banner_until is not None and time.monotonic() > self._banner_until:
                self.video.banner = None
                self._banner_until = None
            return
        title = f"{run.progress}: {run.step.say}"
        if self.prompt is not None:
            subtitle = self.prompt.text()
        elif not self.clock.running:
            subtitle = "Press Space when you're ready. No time limit."
        elif run.workout.mode == "sparring":
            a, b = self.fighter_tally["A"], self.fighter_tally["B"]
            subtitle = (f"Counted so far: A left {a.left} right {a.right} · B left {b.left} right {b.right}."
                        "   N = done   U = lost count   Space = pause")
        else:
            subtitle = (f"Counted so far: left {self.tally.left}, right {self.tally.right}."
                        "   N = done   U = lost count   Space = pause")
        self.video.banner = (title, subtitle)
        self.video.update()

    def _digit(self, digit: int) -> None:
        if self.prompt is not None:
            if len(self.prompt.typed) < 3:
                self.prompt.typed += str(digit)
            self._update_banner()
        elif 1 <= digit <= 3:
            self.set_mode(("shadow", "bag", "sparring")[digit - 1])

    def _backspace(self) -> None:
        if self.prompt is not None:
            self.prompt.typed = self.prompt.typed[:-1]
            self._update_banner()

    def _escape(self) -> None:
        if self.prompt is not None:
            self.prompt = None  # back to the step (still paused)
            self._update_banner()
        else:
            self.exit_fullscreen()

    def toggle_debug(self) -> None:
        self.debug.setVisible(not self.debug.isVisible())

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def exit_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()

    def select_camera(self, index: int) -> None:
        if index == self.cfg.camera.index and self.cfg.camera.source is None:
            return
        log.info("Switching to camera %d", index)
        new_cfg = dataclasses.replace(self.cfg.camera, index=index, source=None)
        self.video.clear()
        self._last_result_id = -1
        self.engine.set_camera(new_cfg)

    def refresh_cameras(self) -> None:
        if self._camera_future is not None and not self._camera_future.done():
            return
        self.panel.set_cameras([], None)
        self.panel.camera_combo.setItemText(0, "Searching for cameras…")
        # Probing cameras can take a second or two, so do it off the UI thread.
        in_use = self.cfg.camera.index if self.cfg.camera.source is None else None
        self._camera_future = self._executor.submit(list_cameras, 6, True, in_use)

    # -- timers ------------------------------------------------------------
    def _poll_engine(self) -> None:
        self._apply_swaps()
        for notice in self.engine.take_notices():
            self.video.show_hint(notice)
        self._take_events()
        result = self.engine.latest(self._last_result_id)
        if result is None:
            return
        self._last_result_id = result.result_id
        self.video.pose_runtime = self.engine.pose_runtime
        self.video.detector_runtime = self.engine.detector_runtime
        self.video.model_names = self.engine.model_names
        self.video.error_text = self.engine.model_error
        self.video.set_result(result)

    def _take_events(self) -> None:
        """Apply every new strike event (counted or rejected) exactly once."""
        events = self.engine.events_since(self._last_event_id)
        if not events:
            return
        self._last_event_id = events[-1].event_id
        changed = False
        for e in events:
            self.strike_log.event(e, self.clock.elapsed, self.clock.running)
            if not e.counted:
                continue
            if self.clock.running:
                self.tally.add(e)
                if e.fighter in self.fighter_tally:
                    self.fighter_tally[e.fighter].add(e)
                    self.panel.flash_fighter(e.fighter)
                else:
                    self.panel.flash_hand(e.side)
                self.video.flash_hand(e.side, e.fighter)
                changed = True
            else:
                self.video.show_hint("Paused: press Space to start counting")
        if changed:
            self.panel.set_counts(self.tally.total, self.tally.left, self.tally.right)
            self._show_fighter_counts()
            if self.workout_run is not None:
                self._update_banner()
        self._recent_events = (self._recent_events + events)[-40:]
        self.debug.add_events(events)

    def _update_debug(self) -> None:
        if self.debug.isVisible():
            self.debug.set_history(self.engine.debug_history(), self._recent_events)

    def _update_slow(self) -> None:
        self._update_banner()
        if time.monotonic() - self._last_save > 30.0:
            if self.engine.recorder is not None:
                self.engine.recorder.save()  # every 30 s, so a crash loses at most that much
            if self.engine.video_recorder is not None:
                self.engine.video_recorder.save_index()
            self._last_save = time.monotonic()
        elapsed = self.clock.elapsed
        self.panel.set_time(SessionClock.format(elapsed), self.tally.per_minute(elapsed))

        self.video.status_text = self.engine.status
        self.video.error_text = self.engine.model_error
        if self.video.result is None:
            self.video.update()

        vrec = self.engine.video_recorder
        if vrec is not None and vrec.error:
            self._stop_video_recording(show_hint=True)
            vrec = None

        parts = [f"Camera: {self.engine.camera.status}"]
        if vrec is not None:
            drop_note = f", {vrec.frames_dropped} dropped" if vrec.frames_dropped else ""
            parts.append(f"● REC {vrec.path.name} ({vrec.frames_written} frames{drop_note})")
        if self.engine.pose_runtime is not None:
            parts.append(f"Pose model on {self.engine.pose_runtime.label}")
        if self.engine.detector_runtime is not None:
            parts.append(f"Detector on {self.engine.detector_runtime.label}")
        rt = self.engine.pose_runtime
        if rt is not None and rt.fell_back and rt.reason:
            parts.append(f"⚠ {rt.reason}")
        if self.mode == "sparring":
            parts.append("Sparring: A = purple, B = green · S swaps · click a fighter to make them A")
        elif self.mode == "bag":
            parts.append("Bag mode: occlusion bridging · elbow backup · impact stop")
        self.status_label.setText("   ·   ".join(parts))

        if self._camera_future is not None and self._camera_future.done():
            try:
                cams = self._camera_future.result()
            except Exception as exc:  # noqa: BLE001
                log.warning("Camera search failed: %s", exc)
                cams = []
            self._camera_future = None
            current = self.cfg.camera.index if self.cfg.camera.source is None else None
            self.panel.set_cameras([(c.index, str(c)) for c in cams], current)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        self.frame_timer.stop()
        self.slow_timer.stop()
        self.debug_timer.stop()
        vrec = self.engine.video_recorder
        self.engine.video_recorder = None
        self.engine.stop()
        if vrec is not None:
            vrec.close()
            self._marker(
                f"video rec stop: {vrec.path.name} ({vrec.frames_written} frames, {vrec.frames_dropped} dropped)"
            )
        self._marker(f"close ({self._count_text()})")
        self.strike_log.close()
        if self.engine.recorder is not None:
            self.engine.recorder.save()
        self._executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)

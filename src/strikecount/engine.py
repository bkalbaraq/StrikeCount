"""The live processing loop, independent of any GUI.

    camera thread ──newest frame──▶ processing thread ──newest result──▶ UI timer
    (CameraCapture)                 (pose + strikes)                      (paints)

Each arrow is a single "latest value" slot rather than a queue, so no stage
can ever build up a backlog: if a later stage is slow, it simply skips to
the newest data. That is what keeps the counter in sync with your punches.

Strike events are the one exception: the UI may skip *frames*, but it must
never miss a *punch*. So every strike event is also kept in a list that the
UI reads with :meth:`Engine.events_since`.

Keeping this free of Qt means the same engine can be driven by scripts
(benchmarks, tests, recording tools) without opening a window.

Sparring mode swaps in :class:`~strikecount.tracking.SparringPipeline` (same
models, two fighters) and runs one strike detector per fighter; every strike
event then carries ``fighter`` = "A" or "B".
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from .camera.capture import CameraCapture, Frame
from .config import AppConfig, CameraConfig
from .detection import DetectorOutput, StrikeDetector, StrikeEvent
from .detection.opponents import OpponentFacing, body_x
from .pose.pipeline import PoseFrame, SinglePersonPipeline
from .pose.runtime import RuntimeInfo
from .session.recorder import KeypointRecorder
from .session.video_recorder import VideoRecorder
from .tracking import FIGHTERS, SparringPipeline

log = logging.getLogger(__name__)


class Ema:
    """Exponential moving average, so the numbers on screen don't flicker."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.value: float | None = None

    def update(self, x: float) -> float:
        self.value = x if self.value is None else (1 - self.alpha) * self.value + self.alpha * x
        return self.value

    def get(self, default: float = 0.0) -> float:
        return default if self.value is None else self.value


@dataclass
class PerfStats:
    capture_fps: float = 0.0  # frames/s arriving from the camera
    process_fps: float = 0.0  # frames/s we actually processed
    pose_ms: float = 0.0  # RTMPose time per frame
    detect_ms: float = 0.0  # detector time when it runs
    latency_ms: float = 0.0  # frame arrival -> result ready
    dropped: int = 0  # camera frames we skipped to stay current
    frame_size: tuple[int, int] = (0, 0)


@dataclass
class ProcessedFrame:
    frame: Frame
    poses: PoseFrame
    perf: PerfStats = field(default_factory=PerfStats)
    result_id: int = 0  # increases by one for every processed frame
    strikes: DetectorOutput | None = None  # arm signals + any punch decided on this frame


# How much signal history the debug plots can show (seconds at 30 FPS).
DEBUG_HISTORY_FRAMES = 30 * 12
MAX_KEPT_EVENTS = 2000


class Engine:
    def __init__(self, cfg: AppConfig,
                 pipeline_factory: Callable[[AppConfig], SinglePersonPipeline] | None = None):
        self.cfg = cfg
        self._pipeline_factory = pipeline_factory or (lambda c: SinglePersonPipeline(c.pose, c.runtime))
        self.pipeline: SinglePersonPipeline | None = None
        self.camera = CameraCapture(cfg.camera)
        self.shadow_detector = StrikeDetector(cfg.strikes, cfg.pose.keypoint_threshold)
        self.bag_detector = StrikeDetector(cfg.strikes, cfg.pose.keypoint_threshold, bag=cfg.bag)
        self.detector = self.shadow_detector
        self.recorder: KeypointRecorder | None = None  # set by the app to save skeletons for replay
        self.video_recorder: VideoRecorder | None = None  # optional F9 raw video writer (non-blocking)
        # Sparring: one pipeline for two fighters (built once the models load)
        # and one strike detector per fighter.
        self.sparring: SparringPipeline | None = None
        self.fighter_detectors = {f: StrikeDetector(cfg.strikes, cfg.pose.keypoint_threshold) for f in FIGHTERS}
        self._opponent_facing = OpponentFacing(cfg.sparring.facing_timeout)
        self.mode = "shadow"
        self._requested_mode: str | None = None
        self._swap_requested = False
        self._make_a_at: tuple[float, float] | None = None
        self.swap_count = 0  # how many times A and B were swapped on request (the UI swaps its counts too)
        self._notices: deque[str] = deque(maxlen=10)  # short messages for the UI
        self._next_event_id = 0

        self.status = "starting"
        self.model_error: str | None = None
        self.pose_runtime: RuntimeInfo | None = None
        self.detector_runtime: RuntimeInfo | None = None
        self.model_names: tuple[str, str] | None = None  # (pose, detector) in use

        self._lock = threading.Lock()
        self._result: ProcessedFrame | None = None
        self._result_id = -1
        self._events: deque[StrikeEvent] = deque(maxlen=MAX_KEPT_EVENTS)
        self._history: deque[DetectorOutput] = deque(maxlen=DEBUG_HISTORY_FRAMES)
        self._reset_detector = False
        self._running = False
        self._thread: threading.Thread | None = None

        self._fps = Ema(0.1)
        self._pose_ms = Ema(0.1)
        self._detect_ms = Ema(0.3)
        self._latency = Ema(0.1)

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        self._running = True
        self.camera.start()
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None
        self.camera.stop()

    def set_camera(self, camera_cfg: CameraConfig) -> None:
        """Switch to another camera without restarting the models."""
        old = self.camera
        self.cfg.camera = camera_cfg
        new = CameraCapture(camera_cfg)
        new.start()
        self.camera = new  # the worker picks up the new camera on its next loop
        old.stop()
        if self.pipeline is not None:
            self.pipeline.reset()
        if self.sparring is not None:
            self.sparring.reset()
        self._reset_detector = True  # done by the worker thread, which owns the detector

    # -- sparring controls (applied by the worker thread before the next frame) --
    def set_mode(self, mode: str) -> None:
        """"shadow", "bag" or "sparring"."""
        self._requested_mode = mode

    def request_swap(self) -> None:
        """Swap the names of the two fighters (A becomes B and back)."""
        self._swap_requested = True

    def request_make_a(self, x: float, y: float) -> None:
        """Make the fighter at this point of the picture (pixels) Fighter A."""
        self._make_a_at = (x, y)

    def take_notices(self) -> list[str]:
        with self._lock:
            out = list(self._notices)
            self._notices.clear()
        return out

    def _notice(self, text: str) -> None:
        with self._lock:
            self._notices.append(text)

    @property
    def sparring_active(self) -> bool:
        return self.mode == "sparring" and self.sparring is not None

    def _apply_requests(self, t: float) -> None:
        mode, self._requested_mode = self._requested_mode, None
        if mode is not None and mode != self.mode:
            was_sparring = self.mode == "sparring"
            self.mode = mode
            self.detector = self.bag_detector if mode == "bag" else self.shadow_detector
            self.shadow_detector.reset()
            self.bag_detector.reset()
            if self.recorder is not None:
                self.recorder.marker(t, f"mode: {mode}")
            if mode == "sparring" or was_sparring:
                # Different pipeline from the next frame on: start both cleanly.
                if self.pipeline is not None:
                    self.pipeline.reset()
                if self.sparring is not None:
                    self.sparring.reset()
                self._opponent_facing.reset()
                for d in self.fighter_detectors.values():
                    d.reset()
        if self._make_a_at is not None:
            x, y = self._make_a_at
            self._make_a_at = None
            name = self.sparring.fighter_at(x, y) if self.sparring_active else None
            if name is None:
                self._notice("No fighter there: click on a fighter's body")
            elif name == "A":
                self._notice("That fighter is already A")
            else:
                self._swap_requested = True
        if self._swap_requested:
            self._swap_requested = False
            if self.sparring_active:
                self.sparring.swap()
                fd = self.fighter_detectors
                fd["A"], fd["B"] = fd["B"], fd["A"]  # each counter stays with the same person
                self.swap_count += 1
                if self.recorder is not None:
                    self.recorder.marker(t, "swap A/B")
                self._notice("Swapped: A ⇄ B")

    def events_since(self, event_id: int) -> list[StrikeEvent]:
        """Every strike event (counted or rejected) with ``event_id`` greater than the given one."""
        with self._lock:
            return [e for e in self._events if e.event_id > event_id]

    def debug_history(self) -> list[DetectorOutput]:
        """The last few seconds of arm signals, oldest first (for the debug plots)."""
        with self._lock:
            return list(self._history)

    # -- results ---------------------------------------------------------
    def latest(self, newer_than: int = -1) -> ProcessedFrame | None:
        """Newest result whose ``result_id`` is greater than ``newer_than`` (non-blocking)."""
        with self._lock:
            if self._result is None or self._result.result_id <= newer_than:
                return None
            return self._result

    # -- worker ----------------------------------------------------------
    def _load_models(self) -> None:
        self.status = "loading models (the first GPU run compiles shaders, this can take a few seconds)…"
        try:
            self.pipeline = self._pipeline_factory(self.cfg)
            self.pose_runtime = self.pipeline.runtime_info
            self.detector_runtime = self.pipeline.detector_runtime_info
            self.model_names = self.pipeline.model_names
            self.model_error = None
            # Sparring reuses the very same model objects (no second load).
            detector = getattr(self.pipeline, "detector", None)
            estimator = getattr(self.pipeline, "estimator", None)
            if detector is not None and estimator is not None:
                self.sparring = SparringPipeline(detector, estimator, self.cfg.pose, self.cfg.sparring)
        except FileNotFoundError as exc:
            self.model_error = str(exc)
            log.error("%s", exc)
        except Exception as exc:  # noqa: BLE001 - show any model error in the UI instead of crashing
            self.model_error = f"Could not load the pose models: {exc}"
            log.exception("Model loading failed")

    def _run(self) -> None:
        self._load_models()
        last_index = -1
        last_camera = self.camera
        last_done = time.perf_counter()
        while self._running:
            camera = self.camera
            if camera is not last_camera:  # camera was switched
                last_camera, last_index = camera, -1
            frame = camera.latest(newer_than=last_index, timeout=0.25)
            if frame is None:
                self.status = camera.error or camera.status
                continue
            last_index = frame.index
            self.status = "live" if self.model_error is None else "live (no pose model)"

            self._apply_requests(frame.timestamp)
            video_rec = self.video_recorder
            if video_rec is not None:
                video_rec.add(frame.image, frame.timestamp, copy=False)
            if self.sparring_active:
                poses = self.sparring(frame.image)
            else:
                poses = self.pipeline(frame.image) if self.pipeline is not None else PoseFrame()

            if self._reset_detector:
                self.detector.reset()
                self._opponent_facing.reset()
                for d in self.fighter_detectors.values():
                    d.reset()
                self._reset_detector = False
            if self.sparring_active:
                strikes, events = self._sparring_strikes(frame.timestamp, poses)
            else:
                person = poses.people[0] if poses.people else None
                kpts = None if person is None else person.keypoints
                scores = None if person is None else person.scores
                strikes = self.detector.update(frame.timestamp, kpts, scores)
                events = strikes.events
                if self.recorder is not None:
                    self.recorder.add(frame.timestamp, kpts, scores)
            for e in events:  # one numbering for all detectors, so the UI never misses one
                e.event_id = self._next_event_id
                self._next_event_id += 1

            now = time.perf_counter()
            self._fps.update(1.0 / max(now - last_done, 1e-6))
            last_done = now
            if poses.people or poses.pose_ms:
                self._pose_ms.update(poses.pose_ms)
            if poses.detector_ran:
                self._detect_ms.update(poses.detect_ms)
            self._latency.update((now - frame.timestamp) * 1000.0)

            perf = PerfStats(
                capture_fps=camera.capture_fps,
                process_fps=self._fps.get(),
                pose_ms=self._pose_ms.get(),
                detect_ms=self._detect_ms.get(),
                latency_ms=self._latency.get(),
                dropped=camera.frames_dropped,
                frame_size=(frame.image.shape[1], frame.image.shape[0]),
            )
            with self._lock:
                self._result_id += 1
                self._result = ProcessedFrame(frame, poses, perf, self._result_id, strikes)
                self._history.append(strikes)
                self._events.extend(events)
            for e in events:
                log.debug("%s%s %s: %s (reach %.2f, travel %.2f, peak speed %.1f, elbow %.0f)",
                          f"{e.fighter} " if e.fighter else "", e.side, e.kind, e.reason, e.reach, e.travel,
                          e.peak_speed, e.elbow_deg)

    def _sparring_strikes(self, t: float, poses: PoseFrame) -> tuple[DetectorOutput, list[StrikeEvent]]:
        """One strike detector per fighter. Returns (Fighter A's output for the debug plots, all events)."""
        if poses.identity_changed:
            # The colours showed A and B had been mixed up and the names were
            # fixed: the skeletons jump, so restart the arm tracking.
            for d in self.fighter_detectors.values():
                d.interrupt()
            if self.recorder is not None:
                self.recorder.marker(t, "identity fix")
        by_name = {p.fighter: p for p in poses.people}
        thr = self.cfg.pose.keypoint_threshold
        self._opponent_facing.update(t, self.fighter_detectors,
                                     {n: body_x(p.keypoints, p.scores, thr) for n, p in by_name.items()})
        outputs = {}
        events: list[StrikeEvent] = []
        for name in FIGHTERS:
            person = by_name.get(name)
            out = self.fighter_detectors[name].update(t, None if person is None else person.keypoints,
                                                      None if person is None else person.scores)
            for e in out.events:
                e.fighter = name
            outputs[name] = out
            events.extend(out.events)
        if self.recorder is not None:
            a, b = by_name.get("A"), by_name.get("B")
            self.recorder.add(t, None if a is None else a.keypoints, None if a is None else a.scores,
                              None if b is None else b.keypoints, None if b is None else b.scores)
        return outputs["A"], events

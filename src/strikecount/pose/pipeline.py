"""Pose pipelines: frame in, people with keypoints out.

This module has the single-person pipeline used by shadowboxing and bag mode.
The sparring pipeline (two fighters, :mod:`strikecount.tracking.sparring`)
reuses the same models and returns the same :class:`PoseFrame` type, so the
UI and the strike detector don't care which one produced it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import PoseConfig, RuntimeConfig
from .cropping import box_from_keypoints, iou, pick_person
from .detector import PersonDetector
from .keypoints import KP
from .models import resolve_model
from .rtmpose import RTMPoseEstimator
from .runtime import RuntimeInfo, diagnose_directml

# Periodic detections overlapping our crop at least this much are taken to be
# the same person.
SAME_PERSON_IOU = 0.3

# Joints that matter for tracking quality (face points are often hidden by gloves).
CORE_JOINTS = [KP.LEFT_SHOULDER, KP.RIGHT_SHOULDER, KP.LEFT_ELBOW, KP.RIGHT_ELBOW,
               KP.LEFT_WRIST, KP.RIGHT_WRIST, KP.LEFT_HIP, KP.RIGHT_HIP]


@dataclass
class PersonPose:
    keypoints: np.ndarray  # (17, 2) image pixels
    scores: np.ndarray  # (17,)
    box: np.ndarray  # (4,) the crop box the pose model looked at
    track_id: int = 0
    fighter: str = ""  # "A" or "B" in sparring, "" otherwise

    @property
    def core_score(self) -> float:
        return float(self.scores[CORE_JOINTS].mean())


@dataclass
class PoseFrame:
    people: list[PersonPose] = field(default_factory=list)
    detector_ran: bool = False
    detect_ms: float = 0.0
    pose_ms: float = 0.0
    # Sparring: the colours showed that A and B had been mixed up, and the
    # names were corrected on this frame (punch tracking should restart).
    identity_changed: bool = False

    @property
    def total_ms(self) -> float:
        return self.detect_ms + self.pose_ms


class SinglePersonPipeline:
    """Detector when needed + RTMPose on a crop that follows the boxer."""

    def __init__(self, pose_cfg: PoseConfig, runtime_cfg: RuntimeConfig):
        self.cfg = pose_cfg
        rt = runtime_cfg
        expect_gpu = rt.provider != "cpu" and diagnose_directml() is None

        def make_detector(on_gpu: bool) -> PersonDetector:
            name = resolve_model(pose_cfg.detector, "detector", on_gpu)
            return PersonDetector(name, rt.provider, rt.device_id, rt.cpu_threads,
                                  score_threshold=pose_cfg.det_score_threshold)

        def make_estimator(on_gpu: bool) -> RTMPoseEstimator:
            return RTMPoseEstimator(resolve_model(pose_cfg.model, "pose", on_gpu),
                                    rt.provider, rt.device_id, rt.cpu_threads)

        self.detector = make_detector(expect_gpu)
        self.estimator = make_estimator(expect_gpu)
        # If DirectML looked available but a model still landed on the CPU,
        # swap any "auto" model for its smaller CPU choice.
        if expect_gpu and pose_cfg.detector == "auto" and self.detector.runtime_info.provider != "DirectML":
            self.detector = make_detector(False)
        if expect_gpu and pose_cfg.model == "auto" and self.estimator.runtime_info.provider != "DirectML":
            self.estimator = make_estimator(False)
        self.box: np.ndarray | None = None
        self.frames_since_detect = 0

    @property
    def runtime_info(self) -> RuntimeInfo:
        return self.estimator.runtime_info

    @property
    def detector_runtime_info(self) -> RuntimeInfo:
        return self.detector.runtime_info

    @property
    def model_names(self) -> tuple[str, str]:
        """(pose model, detector) actually in use, e.g. ("rtmpose-l", "yolox-m")."""
        return self.estimator.spec.name, self.detector.spec.name

    def reset(self) -> None:
        self.box = None
        self.frames_since_detect = 0

    def _detect(self, frame: np.ndarray, result: PoseFrame) -> np.ndarray | None:
        dets = self.detector(frame)
        result.detector_ran = True
        result.detect_ms += dets.ms
        self.frames_since_detect = 0
        idx = pick_person(dets.boxes, dets.scores, frame.shape, self.box)
        return None if idx is None else dets.boxes[idx]

    def __call__(self, frame: np.ndarray) -> PoseFrame:
        result = PoseFrame()
        self.frames_since_detect += 1
        box = self.box
        if box is None:
            box = self._detect(frame, result)
            if box is None:
                return result
        elif self.frames_since_detect >= self.cfg.detect_every:
            # Periodic check that we're still following the right person.
            # If the detector agrees with our keypoint-based crop, keep the
            # crop (switching to the detector's tighter box every N frames
            # would make the keypoints jump slightly). If it disagrees, the
            # crop has drifted: switch to the detection.
            detected = self._detect(frame, result)
            if detected is not None and iou(detected, box) < SAME_PERSON_IOU:
                box = detected

        person = self._estimate(frame, box, result)
        if person.core_score < self.cfg.track_lost_threshold and not result.detector_ran:
            # The crop drifted off the boxer: re-detect right away, in this
            # same frame, rather than showing a bad skeleton.
            box = self._detect(frame, result)
            if box is None:
                self.box = None
                return result
            person = self._estimate(frame, box, result)

        if person.core_score < self.cfg.track_lost_threshold:
            self.box = None  # lost; the next frame starts with a detection
        else:
            self.box = box_from_keypoints(person.keypoints, person.scores, self.cfg.keypoint_threshold,
                                          self.cfg.track_margin, self.cfg.track_margin_horizontal, frame.shape)
        result.people.append(person)
        return result

    def _estimate(self, frame: np.ndarray, box: np.ndarray, result: PoseFrame) -> PersonPose:
        kpts, scores, ms = self.estimator(frame, box[None])
        result.pose_ms += ms
        return PersonPose(kpts[0], scores[0], box.copy())

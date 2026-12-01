"""Sparring: two fighters, one skeleton each, with names (A and B) that stay right.

How it works, every frame
-------------------------
1. Each fighter has a **slot** ("A" and "B") with a crop box that follows
   their skeleton from the previous frame, exactly like shadowboxing. So each
   fighter gets the pose model's full attention: one small model run per
   fighter per frame.
2. The person detector runs every ``detect_every`` frames, every
   ``search_every`` frames while one fighter is missing, and right away when
   nobody is followed or a skeleton was lost. Its boxes fix crops that
   drifted (matched to the slots by overlap, Hungarian assignment) and give
   a free slot to a fighter who steps in. At the very start the fighter on
   the left of the picture becomes A.
3. If both crops found the **same** person (in a clinch a crop can slide onto
   the opponent), the worse skeleton is dropped and that slot is searched
   for again on the next frame.
4. **Names.** Each slot remembers its fighter's colours (:mod:`.colour`).
   Box overlap can't tell two people apart after they cross or clinch, but
   their clothes can. While the fighters are apart, if the colours fit
   better the other way round for a few frames in a row, the names are
   swapped back, and ``PoseFrame.identity_changed`` tells the punch counters
   to restart their tracking.

The app adds two manual fixes on top: ``swap()`` (the S key) and
``fighter_at()`` (click a fighter to make them A).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..config import PoseConfig, SparringConfig
from ..pose.cropping import box_from_keypoints, iou
from ..pose.detector import Detections
from ..pose.keypoints import KP
from ..pose.pipeline import CORE_JOINTS, SAME_PERSON_IOU, PersonPose, PoseFrame
from ..pose.runtime import RuntimeInfo
from .colour import colour_distance, torso_signature

FIGHTERS = ("A", "B")
MIN_MATCH_IOU = 0.1  # a detection overlapping a crop less than this is somebody else
FREE_MAX_IOU = 0.5  # an unmatched detection overlapping a followed fighter this much is that fighter again
LEARN_MIN_SCORE = 0.5  # only learn colours from clearly seen skeletons


def other(name: str) -> str:
    return "B" if name == "A" else "A"


@dataclass
class Slot:
    """One fighter: where to look next, and what their clothes look like."""

    name: str
    box: np.ndarray | None = None  # crop for the next frame; None = not being followed
    signature: np.ndarray | None = None  # learned colours (see colour.py)
    samples: int = 0  # how many frames the colours were learned from

    def known(self, min_samples: int) -> bool:
        return self.signature is not None and self.samples >= min_samples


def torso_px(kpts: np.ndarray, scores: np.ndarray, threshold: float) -> float | None:
    """Mid-shoulder to mid-hip distance in pixels, if those joints are visible."""
    joints = [KP.LEFT_SHOULDER, KP.RIGHT_SHOULDER, KP.LEFT_HIP, KP.RIGHT_HIP]
    if any(scores[j] < threshold for j in joints):
        return None
    shoulders = (kpts[KP.LEFT_SHOULDER] + kpts[KP.RIGHT_SHOULDER]) / 2
    hips = (kpts[KP.LEFT_HIP] + kpts[KP.RIGHT_HIP]) / 2
    return float(np.linalg.norm(shoulders - hips))


def same_skeleton(a: PersonPose, b: PersonPose, threshold: float, limit: float) -> bool:
    """True if two skeletons are really the same person found twice."""
    joints = [j for j in CORE_JOINTS if a.scores[j] >= threshold and b.scores[j] >= threshold]
    if len(joints) < 4:
        return False
    sizes = [s for s in (torso_px(a.keypoints, a.scores, threshold), torso_px(b.keypoints, b.scores, threshold))
             if s is not None and s > 1.0]
    if not sizes:
        return False
    dist = float(np.mean(np.linalg.norm(a.keypoints[joints] - b.keypoints[joints], axis=1)))
    return dist / float(np.mean(sizes)) < limit


class SparringPipeline:
    """Detector when needed + one RTMPose crop per fighter, with colour-checked names."""

    def __init__(self, detector, estimator, pose_cfg: PoseConfig, cfg: SparringConfig):
        # ``detector(frame) -> Detections`` and ``estimator(frame, boxes) -> (kpts, scores, ms)``:
        # the same model objects the single-person pipeline uses (loaded once).
        self.detector = detector
        self.estimator = estimator
        self.pose_cfg = pose_cfg
        self.cfg = cfg
        self.reset()

    # -- same interface as SinglePersonPipeline -------------------------------
    @property
    def runtime_info(self) -> RuntimeInfo:
        return self.estimator.runtime_info

    @property
    def detector_runtime_info(self) -> RuntimeInfo:
        return self.detector.runtime_info

    @property
    def model_names(self) -> tuple[str, str]:
        return self.estimator.spec.name, self.detector.spec.name

    def reset(self) -> None:
        """Forget both fighters completely (new camera, or switching into sparring)."""
        self.slots = {name: Slot(name) for name in FIGHTERS}
        self.since_detect = 0
        self._evidence = 0
        self._last: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # -- manual fixes -----------------------------------------------------------
    def swap(self) -> None:
        """Swap the names: whoever was A is now B (crops and learned colours move along)."""
        a, b = self.slots["A"], self.slots["B"]
        a.box, b.box = b.box, a.box
        a.signature, b.signature = b.signature, a.signature
        a.samples, b.samples = b.samples, a.samples
        self._evidence = 0
        self._last = {other(n): v for n, v in self._last.items()}

    def fighter_at(self, x: float, y: float) -> str | None:
        """Which fighter is at this point of the picture (pixels), if any."""
        best, best_d = None, float("inf")
        thr = self.pose_cfg.keypoint_threshold
        for name, (kpts, scores) in self._last.items():
            visible = scores >= thr
            if int(visible.sum()) < 4:
                continue
            pts = kpts[visible]
            (x1, y1), (x2, y2) = pts.min(axis=0), pts.max(axis=0)
            pad = 0.15 * max(x2 - x1, y2 - y1)
            if not (x1 - pad <= x <= x2 + pad and y1 - pad <= y <= y2 + pad):
                continue
            d = float(np.linalg.norm(pts.mean(axis=0) - (x, y)))
            if d < best_d:
                best, best_d = name, d
        return best

    # -- the frame loop ---------------------------------------------------------
    def __call__(self, frame: np.ndarray) -> PoseFrame:
        cfg, pc = self.cfg, self.pose_cfg
        result = PoseFrame()
        self.since_detect += 1
        empty = sum(s.box is None for s in self.slots.values())
        if (empty == len(self.slots) or self.since_detect >= cfg.detect_every
                or (empty and self.since_detect >= cfg.search_every)):
            self._detect(frame, result)

        people: dict[str, PersonPose] = {}
        for name, slot in self.slots.items():
            if slot.box is not None:
                people[name] = self._estimate(frame, slot.box, result)

        lost = [n for n, p in people.items() if p.core_score < pc.track_lost_threshold]
        if lost and not result.detector_ran:
            # A crop slid off its fighter: look again right away, in this same frame.
            before = {n: None if s.box is None else s.box.copy() for n, s in self.slots.items()}
            for n in lost:
                self.slots[n].box = None
            self._detect(frame, result)
            for n, slot in self.slots.items():
                changed = before[n] is None or slot.box is None or not np.array_equal(before[n], slot.box)
                if slot.box is not None and (n in lost or n not in people or changed):
                    people[n] = self._estimate(frame, slot.box, result)

        for n in list(people):
            if people[n].core_score < pc.track_lost_threshold:
                del people[n]

        if len(people) == 2 and same_skeleton(people["A"], people["B"], pc.keypoint_threshold, cfg.same_skeleton):
            del people[self._worse_duplicate(frame, people)]
            self.since_detect = cfg.detect_every  # search for the missing fighter on the next frame

        sigs = {n: torso_signature(frame, p.keypoints, p.scores, pc.keypoint_threshold) for n, p in people.items()}
        apart = self._apart(people, frame.shape)
        if self._names_look_swapped(people, sigs, apart):
            people = {other(n): p for n, p in people.items()}
            sigs = {other(n): s for n, s in sigs.items()}
            result.identity_changed = True
        self._learn_colours(people, sigs, apart)

        for n, slot in self.slots.items():
            person = people.get(n)
            if person is None:
                slot.box = None
                continue
            person.fighter = n
            person.track_id = FIGHTERS.index(n)
            slot.box = box_from_keypoints(person.keypoints, person.scores, pc.keypoint_threshold,
                                          pc.track_margin, pc.track_margin_horizontal, frame.shape)
        self._last = {n: (p.keypoints, p.scores) for n, p in people.items()}
        result.people = [people[n] for n in FIGHTERS if n in people]
        return result

    # -- helpers ------------------------------------------------------------------
    def _estimate(self, frame: np.ndarray, box: np.ndarray, result: PoseFrame) -> PersonPose:
        kpts, scores, ms = self.estimator(frame, box[None])
        result.pose_ms += ms
        return PersonPose(kpts[0], scores[0], box.copy())

    def _people_boxes(self, dets: Detections) -> np.ndarray:
        """Detections that can be fighters: tall enough (not far in the background), biggest first."""
        boxes = dets.boxes
        if len(boxes) == 0:
            return boxes
        heights = boxes[:, 3] - boxes[:, 1]
        boxes = boxes[heights >= self.cfg.min_person_height * heights.max()]
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return boxes[np.argsort(-areas)][: self.cfg.max_people]

    def _detect(self, frame: np.ndarray, result: PoseFrame) -> None:
        dets = self.detector(frame)
        result.detector_ran = True
        result.detect_ms += dets.ms
        self.since_detect = 0
        boxes = self._people_boxes(dets)
        active = [s for s in self.slots.values() if s.box is not None]
        used: set[int] = set()
        if active and len(boxes):
            overlap = np.array([[iou(s.box, b) for b in boxes] for s in active])
            rows, cols = linear_sum_assignment(-overlap)  # Hungarian: the pairing with the most overlap
            for r, c in zip(rows, cols, strict=True):
                if overlap[r, c] < MIN_MATCH_IOU:
                    continue
                used.add(int(c))
                if overlap[r, c] < SAME_PERSON_IOU:
                    active[r].box = boxes[c].copy()  # the crop had drifted: trust the detector
        empty = [s for s in self.slots.values() if s.box is None]
        if not empty:
            return
        free = [i for i in range(len(boxes))
                if i not in used and all(iou(boxes[i], s.box) < FREE_MAX_IOU for s in active)]
        chosen = free[: len(empty)]  # already biggest first
        if len(chosen) == 2:
            chosen.sort(key=lambda i: float(boxes[i][0] + boxes[i][2]))  # the one on the left becomes A
        for slot, i in zip(empty, chosen, strict=False):
            slot.box = boxes[i].copy()

    def _worse_duplicate(self, frame: np.ndarray, people: dict[str, PersonPose]) -> str:
        """Both crops found the same person: which name should let go?"""
        thr = self.pose_cfg.keypoint_threshold
        fits = {}
        for n, p in people.items():
            slot = self.slots[n]
            sig = torso_signature(frame, p.keypoints, p.scores, thr)
            if slot.known(self.cfg.colour_min_samples) and sig is not None:
                fits[n] = colour_distance(slot.signature, sig)
        if len(fits) == 2:
            return max(fits, key=fits.get)  # the one whose colours fit worse
        return min(people, key=lambda n: people[n].core_score)

    def _apart(self, people: dict[str, PersonPose], shape: tuple[int, ...]) -> bool:
        """True unless both fighters are in view and their skeletons overlap."""
        if len(people) < 2:
            return True
        thr = self.pose_cfg.keypoint_threshold
        a, b = (box_from_keypoints(people[n].keypoints, people[n].scores, thr, 0.0, 0.0, shape) for n in FIGHTERS)
        return a is not None and b is not None and iou(a, b) < self.cfg.separated_iou

    def _names_look_swapped(self, people: dict[str, PersonPose], sigs: dict, apart: bool) -> bool:
        """Do the colours say that A and B got mixed up (for confirm_frames frames in a row)?"""
        cfg = self.cfg
        evidence = False
        if apart:
            a, b = self.slots["A"], self.slots["B"]
            if (len(people) == 2 and sigs["A"] is not None and sigs["B"] is not None
                    and a.known(cfg.colour_min_samples) and b.known(cfg.colour_min_samples)):
                same = colour_distance(a.signature, sigs["A"]) + colour_distance(b.signature, sigs["B"])
                crossed = colour_distance(a.signature, sigs["B"]) + colour_distance(b.signature, sigs["A"])
                evidence = crossed + cfg.colour_margin < same
            elif len(people) == 1:
                (name,) = people
                sig, me, them = sigs[name], self.slots[name], self.slots[other(name)]
                if sig is not None and me.known(cfg.colour_min_samples):
                    mine = colour_distance(me.signature, sig)
                    if them.known(cfg.colour_min_samples):
                        evidence = colour_distance(them.signature, sig) + cfg.colour_margin < mine
                    else:
                        evidence = mine > cfg.new_person_distance  # a new person, and the other name is free
        self._evidence = self._evidence + 1 if evidence else 0
        if self._evidence >= cfg.confirm_frames:
            self._evidence = 0
            return True
        return False

    def _learn_colours(self, people: dict[str, PersonPose], sigs: dict, apart: bool) -> None:
        if not apart or self._evidence > 0:
            return  # in a clinch, or while the names are in doubt: learn nothing
        for n, p in people.items():
            sig = sigs.get(n)
            if sig is None or p.core_score < LEARN_MIN_SCORE:
                continue
            slot = self.slots[n]
            if slot.signature is None:
                slot.signature = sig.copy()
            else:
                rate = max(self.cfg.colour_learn_rate, 1.0 / (slot.samples + 1))  # plain average at first
                slot.signature = (1.0 - rate) * slot.signature + rate * sig
            slot.samples += 1

"""Run the strike detector again over a recorded session.

The app records every frame's skeleton plus the Start/Pause/Reset markers
(see :mod:`strikecount.session.recorder`). Replaying that recording gives
exactly the counts the app would have shown, but with whatever thresholds
you like, in a fraction of a second. That's how thresholds get tuned on real
punches without having to box the same test again.

A **block** is everything between two resets, e.g. "20 jabs, then R".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from ..config import AppConfig
from ..detection import StrikeDetector, StrikeEvent
from ..detection.opponents import OpponentFacing, body_x
from .camera_position import CameraPosition


@dataclass
class Block:
    index: int
    start_t: float
    end_t: float = 0.0
    app_count: str = ""  # what the app showed when the block ended, e.g. "L7 R1"
    label: str = ""  # workout step name, e.g. "Jabs"
    expected: tuple[int, int] | None = None  # true (left, right) from a workout step, if known
    unsure: bool = False  # workout step where the boxer lost count
    fighter: str = ""  # sparring drill step: who threw ("A"/"B"); the other one only defended
    camera_position: str = ""  # camera placement active during this block, e.g. "chest · 3m · right"
    left: int = 0  # in sparring: Fighter A
    right: int = 0
    b_left: int = 0  # sparring only: Fighter B
    b_right: int = 0
    events: list[tuple[StrikeEvent, bool]] = field(default_factory=list)  # (event, session was running)

    @property
    def duration(self) -> float:
        return self.end_t - self.start_t

    @property
    def total(self) -> int:
        return self.left + self.right + self.b_left + self.b_right

    def error(self, expected: tuple[int, int]) -> int:
        """Punches counted too many plus missed, against the true (left, right).

        Sparring drill steps: ``expected`` is the puncher's, and anything counted
        for the defender is wrong too. A sparring step where nobody punches
        expects 0 from both fighters.
        """
        el, er = expected
        if self.fighter == "B":
            return abs(self.b_left - el) + abs(self.b_right - er) + self.left + self.right
        # Fighter A's step, a no-punch step, or a solo session (where b_* stay 0).
        return abs(self.left - el) + abs(self.right - er) + self.b_left + self.b_right


_COUNT = re.compile(r"count was \d+: (L\d+ R\d+)")
_STEP = re.compile(r"step \d+: (.*?)(?: expect L(\d+) R(\d+)| unsure)?(?: by ([AB]))?$")


def replay(recording: dict[str, np.ndarray], cfg: AppConfig, mode: str | None = None) -> list[Block]:
    t = recording["t"]
    kpts = recording["keypoints"]
    scores = recording["scores"]
    markers = sorted(zip(recording["marker_t"].tolist(), recording["marker_name"].tolist(), strict=True))

    # Sparring recordings also hold Fighter B ("keypoints" is then Fighter A).
    sparring = "keypoints_b" in recording
    kpts_b = recording.get("keypoints_b")
    scores_b = recording.get("scores_b")
    bag_cfg = cfg.bag if mode == "bag" else None
    detectors = {"A": StrikeDetector(cfg.strikes, cfg.pose.keypoint_threshold, bag=bag_cfg)}
    opponent_facing = OpponentFacing(cfg.sparring.facing_timeout)
    if sparring:
        detectors["B"] = StrikeDetector(cfg.strikes, cfg.pose.keypoint_threshold)
    blocks = [Block(0, float(t[0]) if len(t) else 0.0)]
    running = False
    current_cam = ""
    m = 0

    def apply_marker(mt: float, name: str) -> None:
        nonlocal running, current_cam
        cam = CameraPosition.from_marker(name)
        if cam is not None:
            current_cam = cam.short_label()
            blocks[-1].camera_position = current_cam
        elif name == "mode: bag" and not sparring and mode is None:
            detectors["A"] = StrikeDetector(cfg.strikes, cfg.pose.keypoint_threshold, bag=cfg.bag)
        elif name == "mode: shadow" and not sparring and mode is None:
            detectors["A"] = StrikeDetector(cfg.strikes, cfg.pose.keypoint_threshold)
        elif name == "swap A/B" and sparring:
            # Same as the app: the counters and the counts so far follow the people.
            detectors["A"], detectors["B"] = detectors["B"], detectors["A"]
            b = blocks[-1]
            b.left, b.right, b.b_left, b.b_right = b.b_left, b.b_right, b.left, b.right
        elif name == "identity fix":
            for d in detectors.values():
                d.interrupt()
        elif name == "start":
            running = True
        elif name == "pause":
            running = False
        elif name.startswith(("reset", "close")):
            block = blocks[-1]
            block.end_t = mt
            match = _COUNT.search(name)
            block.app_count = match.group(1) if match else ""
            step = _STEP.search(name)
            if step:
                block.label = step.group(1).strip()
                block.fighter = step.group(4) or ""
                if block.fighter:
                    block.label += f" (by {block.fighter})"
                if step.group(2) is not None:
                    block.expected = (int(step.group(2)), int(step.group(3)))
                else:
                    block.unsure = " unsure" in name
            if name.startswith("reset"):
                running = False  # Reset also stops the clock
                blocks.append(Block(len(blocks), mt, camera_position=current_cam))

    for i in range(len(t)):
        while m < len(markers) and markers[m][0] <= t[i]:
            apply_marker(*markers[m])
            m += 1
        frames = {"A": (kpts[i], scores[i])}
        if sparring:
            frames["B"] = (kpts_b[i], scores_b[i])
            thr = cfg.pose.keypoint_threshold
            opponent_facing.update(float(t[i]), detectors, {n: body_x(k, s, thr) for n, (k, s) in frames.items()})
        for name, (k, s) in frames.items():
            person = not np.isnan(k[0, 0])
            out = detectors[name].update(float(t[i]), k if person else None, s if person else None)
            for e in out.events:
                if sparring:
                    e.fighter = name
                blocks[-1].events.append((e, running))
                if e.counted and running:
                    block = blocks[-1]
                    if name == "A":
                        if e.side == "left":
                            block.left += 1
                        else:
                            block.right += 1
                    elif e.side == "left":
                        block.b_left += 1
                    else:
                        block.b_right += 1
    while m < len(markers):
        apply_marker(*markers[m])
        m += 1
    if blocks[-1].end_t == 0.0 and len(t):
        blocks[-1].end_t = float(t[-1])
    # Drop empty blocks (e.g. Reset pressed twice, or only an arm coming back
    # after the last reset).
    return [b for b in blocks if b.app_count or b.total or any(e.counted for e, _ in b.events)]

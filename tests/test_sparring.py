"""Sparring tracker tests on a fake ring: two fighters in different shirts.

The fake detector returns every fighter's box. The fake pose model looks at a
crop and returns the skeleton of whichever fighter fills that crop most,
which is how the real model behaves when two people share a crop. The frame
itself is painted (grey background, each torso in its shirt colour), so the
colour signatures are computed from real pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from fakes import GUARD_POSE_CROP
from strikecount.config import PoseConfig, SparringConfig, StrikeConfig
from strikecount.detection import StrikeDetector
from strikecount.pose.cropping import iou
from strikecount.pose.detector import Detections
from strikecount.pose.keypoints import KP
from strikecount.tracking import SparringPipeline, colour_distance, torso_signature

W, H = 1280, 720
RED, BLUE = (40, 40, 210), (200, 90, 30)  # BGR shirts


@dataclass
class FakeFighter:
    cx: float  # centre of the body, pixels
    shirt: tuple[int, int, int]
    visible: bool = True
    width: float = 240.0
    height: float = 560.0
    top: float = 100.0

    @property
    def box(self) -> np.ndarray:
        return np.array([self.cx - self.width / 2, self.top, self.cx + self.width / 2, self.top + self.height],
                        np.float32)

    def keypoints(self) -> np.ndarray:
        x1, y1, x2, y2 = self.box
        return np.array([x1, y1]) + GUARD_POSE_CROP / np.array([192.0, 256.0]) * np.array([x2 - x1, y2 - y1])


class FakeRing:
    def __init__(self, *fighters: FakeFighter):
        self.fighters = list(fighters)

    def frame(self) -> np.ndarray:
        img = np.full((H, W, 3), 128, np.uint8)
        for f in sorted(self.fighters, key=lambda f: f.cx):  # later ones drawn on top
            if not f.visible:
                continue
            k = f.keypoints()
            x1 = int(min(k[KP.LEFT_SHOULDER, 0], k[KP.RIGHT_SHOULDER, 0]))
            x2 = int(max(k[KP.LEFT_SHOULDER, 0], k[KP.RIGHT_SHOULDER, 0]))
            y1, y2 = int(k[KP.LEFT_SHOULDER, 1]), int(k[KP.LEFT_HIP, 1])
            img[y1:y2, x1:x2] = f.shirt
        return img


class FakeDetector:
    def __init__(self, ring: FakeRing):
        self.ring = ring

    def __call__(self, frame) -> Detections:
        boxes = [f.box for f in self.ring.fighters if f.visible]
        b = np.array(boxes, np.float32).reshape(-1, 4)
        return Detections(b, np.full(len(b), 0.9, np.float32), ms=1.0)


class FakeEstimator:
    def __init__(self, ring: FakeRing, seed: int = 0):
        self.ring = ring
        self.rng = np.random.default_rng(seed)

    def __call__(self, frame, boxes):
        kpts, scores = [], []
        for box in boxes:
            candidates = [(iou(box, f.box), f) for f in self.ring.fighters if f.visible]
            best = max(candidates, key=lambda c: c[0], default=(0.0, None))
            if best[1] is None or best[0] < 0.05:
                kpts.append(np.zeros((17, 2), np.float32))
                scores.append(np.full(17, 0.05, np.float32))
            else:
                kpts.append((best[1].keypoints() + self.rng.normal(0, 1.0, (17, 2))).astype(np.float32))
                scores.append(np.full(17, 0.9, np.float32))
        return np.stack(kpts), np.stack(scores), 1.0


def make_pipeline(ring: FakeRing, **cfg) -> SparringPipeline:
    return SparringPipeline(FakeDetector(ring), FakeEstimator(ring), PoseConfig(), SparringConfig(**cfg))


def who(pipe_result, ring: FakeRing) -> dict[str, tuple[int, int, int]]:
    """Fighter name -> shirt colour of the person that name is following."""
    out = {}
    for person in pipe_result.people:
        centre = person.keypoints[[KP.LEFT_HIP, KP.RIGHT_HIP]].mean(axis=0)[0]
        nearest = min((f for f in ring.fighters if f.visible), key=lambda f: abs(f.cx - centre))
        out[person.fighter] = nearest.shirt
    return out


def run(pipe: SparringPipeline, ring: FakeRing, frames: int):
    result = None
    for _ in range(frames):
        result = pipe(ring.frame())
    return result


def test_colour_signature_tells_shirts_apart():
    ring = FakeRing(FakeFighter(400, RED), FakeFighter(880, BLUE))
    img = ring.frame()
    scores = np.full(17, 0.9, np.float32)
    red = torso_signature(img, ring.fighters[0].keypoints(), scores, 0.3)
    blue = torso_signature(img, ring.fighters[1].keypoints(), scores, 0.3)
    red_again = torso_signature(img, ring.fighters[0].keypoints() + 3.0, scores, 0.3)
    assert red is not None and blue is not None and red_again is not None
    assert colour_distance(red, red_again) < 0.1
    assert colour_distance(red, blue) > 0.8
    hidden = scores.copy()
    hidden[KP.LEFT_HIP] = 0.1
    assert torso_signature(img, ring.fighters[0].keypoints(), hidden, 0.3) is None


def test_two_fighters_get_names_left_one_is_a():
    ring = FakeRing(FakeFighter(880, BLUE), FakeFighter(400, RED))
    pipe = make_pipeline(ring)
    result = run(pipe, ring, 3)
    assert [p.fighter for p in result.people] == ["A", "B"]
    assert who(result, ring) == {"A": RED, "B": BLUE}  # red stands on the left
    assert result.people[0].track_id == 0 and result.people[1].track_id == 1


def test_detector_runs_every_few_frames_not_every_frame():
    ring = FakeRing(FakeFighter(400, RED), FakeFighter(880, BLUE))
    pipe = make_pipeline(ring, detect_every=5)
    ran = [pipe(ring.frame()).detector_ran for _ in range(20)]
    assert ran[0] and 3 <= sum(ran) <= 5


def test_names_survive_the_fighters_crossing():
    red, blue = FakeFighter(400, RED), FakeFighter(880, BLUE)
    ring = FakeRing(red, blue)
    pipe = make_pipeline(ring)
    run(pipe, ring, 30)  # apart: learn the colours
    # They walk past each other (overlapping in the middle), 8 px per frame.
    for step in range(60):
        red.cx = 400 + step * 8
        blue.cx = 880 - step * 8
        pipe(ring.frame())
    result = run(pipe, ring, 20)  # apart again, swapped sides
    assert red.cx > blue.cx
    assert who(result, ring) == {"A": RED, "B": BLUE}


def test_fighters_coming_back_on_the_other_sides_get_their_names_back():
    red, blue = FakeFighter(400, RED), FakeFighter(880, BLUE)
    ring = FakeRing(red, blue)
    pipe = make_pipeline(ring)
    run(pipe, ring, 30)
    red.visible = blue.visible = False
    run(pipe, ring, 10)  # both out of the picture
    red.cx, blue.cx = 880, 400
    red.visible = blue.visible = True
    first = pipe(ring.frame())
    assert who(first, ring) == {"A": BLUE, "B": RED}  # names by position at first: wrong...
    result = run(pipe, ring, 10)
    assert who(result, ring) == {"A": RED, "B": BLUE}  # ...fixed by the colours a few frames later


def test_identity_fix_is_reported_once():
    red, blue = FakeFighter(400, RED), FakeFighter(880, BLUE)
    ring = FakeRing(red, blue)
    pipe = make_pipeline(ring)
    run(pipe, ring, 30)
    red.visible = blue.visible = False
    run(pipe, ring, 5)
    red.cx, blue.cx = 880, 400
    red.visible = blue.visible = True
    fixes = [pipe(ring.frame()).identity_changed for _ in range(15)]
    assert sum(fixes) == 1


def test_a_new_person_takes_the_free_name():
    red, blue = FakeFighter(500, RED), FakeFighter(500, BLUE, visible=False)
    ring = FakeRing(red, blue)
    pipe = make_pipeline(ring)
    assert who(run(pipe, ring, 30), ring) == {"A": RED}  # alone at first: A
    red.visible, blue.visible = False, True  # red leaves, blue walks in at the same spot
    result = run(pipe, ring, 10)
    assert who(result, ring) == {"B": BLUE}  # blue doesn't look like A, and B was free


def test_one_person_seen_by_both_crops_is_kept_once():
    red, blue = FakeFighter(400, RED), FakeFighter(880, BLUE)
    ring = FakeRing(red, blue)
    pipe = make_pipeline(ring)
    run(pipe, ring, 30)
    pipe.slots["B"].box = pipe.slots["A"].box.copy()  # B's crop slid onto A in a clinch
    pipe.since_detect = 0
    result = pipe(ring.frame())
    assert who(result, ring) == {"A": RED}  # the duplicate was dropped (the one with the wrong colours)
    result = run(pipe, ring, 2)
    assert who(result, ring) == {"A": RED, "B": BLUE}  # and B was found again


def test_swap_and_click_to_make_a():
    red, blue = FakeFighter(400, RED), FakeFighter(880, BLUE)
    ring = FakeRing(red, blue)
    pipe = make_pipeline(ring)
    run(pipe, ring, 30)
    pipe.swap()
    result = run(pipe, ring, 20)
    assert who(result, ring) == {"A": BLUE, "B": RED}  # the swap sticks (colours moved along)
    assert pipe.fighter_at(400, 400) == "B"  # red is now B
    assert pipe.fighter_at(880, 400) == "A"
    assert pipe.fighter_at(10, 10) is None


def test_lone_fighter_in_sparring_is_tracked():
    ring = FakeRing(FakeFighter(640, RED))
    pipe = make_pipeline(ring)
    ran = [pipe(ring.frame()).detector_ran for _ in range(12)]
    assert who(pipe(ring.frame()), ring) == {"A": RED}
    assert 3 <= sum(ran) <= 5  # still looking for the second fighter, every 3rd frame


def test_strike_detector_interrupt_keeps_counting_afterwards():
    from synth import jab, render

    t, k, s = render([jab(0.5), jab(1.5)], 2.5)
    det = StrikeDetector(StrikeConfig())
    counted = []
    for i in range(len(t)):
        if abs(t[i] - 1.0) < 1e-6:
            det.interrupt()
        counted += [e for e in det.update(float(t[i]), k[i], s[i]).events if e.counted]
    assert len(counted) == 2


def test_fighters_face_each_other_so_punches_toward_the_opponent_count():
    """Sparring 2026-11-30: B's learned facing was backwards 70% of the time and real
    punches were rejected as "moving backward". In sparring, forward = toward the opponent."""
    from strikecount.detection.opponents import body_x, face_each_other
    from synth import Move, render

    t, k, s = render([Move(1.0, "left", (0.8, -0.05))], 2.5)  # a jab to the RIGHT of the picture
    wrong = StrikeDetector(StrikeConfig())
    wrong.facing.x, wrong.facing.seen = -1.0, 10  # "learned" that forward is to the LEFT (what happened to B)
    told = StrikeDetector(StrikeConfig())
    told.facing.x, told.facing.seen = -1.0, 10  # same wrong lesson...
    counted = {"wrong": 0, "told": 0}
    for i in range(len(t)):
        # ...but the opponent stands to the right, and sparring says: face the opponent.
        face_each_other({"A": told, "B": StrikeDetector(StrikeConfig())}, {"A": body_x(k[i], s[i], 0.3), "B": 1100.0})
        counted["wrong"] += sum(e.counted for e in wrong.update(float(t[i]), k[i], s[i]).events)
        counted["told"] += sum(e.counted for e in told.update(float(t[i]), k[i], s[i]).events)
    assert counted == {"wrong": 0, "told": 1}

    # Fighters on (almost) the same spot: no direction can be told, nothing is fixed.
    d = StrikeDetector(StrikeConfig())
    face_each_other({"A": d, "B": StrikeDetector(StrikeConfig())}, {"A": 640.0, "B": 645.0})
    assert d.facing.fixed == 0.0


def test_opponent_facing_clears_when_opponent_leaves_frame():
    """Sparring drill 2026-11-30 Block 4: A left the frame for ~9 s while B crossed to the
    left side and threw 5 jabs to the right. Without the timeout, B's facing stayed locked
    to the left and all 5 punches were rejected as "moving backward"."""
    from strikecount.detection.opponents import OpponentFacing, body_x
    from synth import Move, render

    # B throws a jab to the right at t=2.0 s, after A has been missing since t=0.5 s.
    t, k, s = render([Move(2.0, "left", (0.8, -0.05))], 3.0, center=(300.0, 330.0))

    def run_with(timeout: float) -> int:
        dets = {"A": StrikeDetector(StrikeConfig()), "B": StrikeDetector(StrikeConfig())}
        facing = OpponentFacing(timeout=timeout)
        counted = 0
        for i in range(len(t)):
            ti = float(t[i])
            # For the first 0.5 s, A is to the left (100 px) and B is to the right (900 px) -> B faces LEFT.
            # After 0.5 s, A is off-screen (None) and B is on the left throwing RIGHT.
            xs = {"A": 100.0, "B": 900.0} if ti < 0.5 else {"A": None, "B": body_x(k[i], s[i], 0.3)}
            facing.update(ti, dets, xs)
            counted += sum(e.counted for e in dets["B"].update(ti, k[i], s[i]).events)
        return counted

    assert run_with(timeout=0.0) == 0  # fails without the timeout: locked facing rejects the jab
    assert run_with(timeout=1.0) == 1  # with the timeout, stale facing clears and the jab counts


@pytest.mark.parametrize("swapped", [False, True])
def test_sparring_recording_replays_per_fighter(tmp_path, swapped):
    """The recorder keeps both fighters; replay counts each one (and follows swaps)."""
    from strikecount.config import load_config
    from strikecount.session.recorder import KeypointRecorder, load_recording
    from strikecount.session.replay import replay
    from synth import cross, jab, render

    # A stands right and punches left (toward B); B is mirrored: stands left, punches right.
    ta, ka, sa = render([jab(0.6), jab(1.4)], 3.0, center=(900.0, 330.0))
    _, kb, sb = render([cross(0.8)], 3.0, seed=1, center=(900.0, 330.0))
    kb[..., 0] = 1280.0 - kb[..., 0]
    rec = KeypointRecorder(tmp_path / "k.npz")
    rec.marker(0.0, "start")
    half = len(ta) // 2
    for i in range(len(ta)):
        if swapped and i == half:
            rec.marker(float(ta[i]), "swap A/B")  # S pressed at 1.5 s
        if swapped and i >= half:
            rec.add(float(ta[i]), kb[i], sb[i], ka[i], sa[i])  # from now on the names are the other way round
        else:
            rec.add(float(ta[i]), ka[i], sa[i], kb[i], sb[i])
    rec.marker(float(ta[-1]) + 0.1, "close (count was 3: L2 R1)")
    rec.save()
    data = load_recording(tmp_path / "k.npz")
    assert data["keypoints_b"].shape == data["keypoints"].shape
    (block,) = replay(data, load_config())
    if not swapped:
        assert (block.left, block.right, block.b_left, block.b_right) == (2, 0, 0, 1)
    else:
        # The jabber is called B after the swap, and their counts moved with them (as in the app).
        assert (block.left, block.right, block.b_left, block.b_right) == (0, 1, 2, 0)

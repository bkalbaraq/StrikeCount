"""Heavy-bag mode tests: occlusion bridging, elbow backup, and impact stop."""

from __future__ import annotations

import numpy as np

from strikecount.config import BagConfig, StrikeConfig, load_config
from strikecount.detection import StrikeDetector
from strikecount.pose.keypoints import KP
from strikecount.session.recorder import KeypointRecorder, load_recording
from strikecount.session.replay import replay
from strikecount.session.workout import WORKOUTS_DIR, load_workouts
from synth import Move, cross, jab, render, run


def detect_bag(moves, duration=3.0, bag: BagConfig | None = None, **render_kw):
    detector = StrikeDetector(StrikeConfig(), bag=bag or BagConfig())
    events = run(detector, *render(moves, duration, **render_kw))
    return [e for e in events if e.counted], events


def bag_stopped_clip(move: Move, stop_reach: float, duration: float = 3.0, torso_px: float = 200.0):
    """Render a punch that hits a heavy bag wall at ``stop_reach`` torso lengths from guard."""
    t, k, s = render([move], duration, torso_px=torso_px)
    w_kp = KP.LEFT_WRIST if move.side == "left" else KP.RIGHT_WRIST
    # Boxers in synth.py punch toward -x; clamp x so the fist halts abruptly at the bag surface.
    bag_x = k[0, w_kp, 0] - stop_reach * torso_px
    k[:, w_kp, 0] = np.maximum(k[:, w_kp, 0], bag_x)
    return t, k, s


# -- basic bag punches & non-punches -------------------------------------------
def test_normal_bag_punches_and_combos_count():
    moves = [
        jab(0.5),
        cross(0.9),
        jab(1.5, t_back=0.15),
        jab(1.8),
        Move(2.4, "left", (-0.5, -0.05), t_out=0.18, via=(-0.3, -0.3)),  # hook
    ]
    counted, _ = detect_bag(moves, duration=3.5)
    assert [e.side for e in counted] == ["left", "right", "left", "left", "left"]


def test_bag_non_punches_still_do_not_count():
    assert detect_bag([], duration=4.0, noise_px=3.0)[0] == []
    assert detect_bag([], duration=3.0, body_shift=(-0.8, 0.0))[0] == []
    assert detect_bag([Move(1.0, "left", (-0.15, 0.05), t_out=0.2)])[0] == []
    assert detect_bag([Move(1.0, "left", (-0.8, 0.0), t_out=1.0, t_back=1.0)], duration=4.0)[0] == []
    drop = [Move(1.0, side, (0.1, 0.8), t_out=0.3, hold=1.0) for side in ("left", "right")]
    assert detect_bag(drop, duration=3.0)[0] == []


# -- 1. Sudden stop on impact --------------------------------------------------
def test_short_punch_stopped_abruptly_by_bag_counts_via_impact():
    # A fast cross/jab stopped short at 0.28 torso lengths by the heavy bag.
    t, k, s = bag_stopped_clip(jab(1.0, reach=0.75, t_out=0.14, t_back=0.18), stop_reach=0.28)
    shadow = [e for e in run(StrikeDetector(StrikeConfig()), t, k, s) if e.counted]
    no_impact = [e for e in run(StrikeDetector(StrikeConfig(), bag=BagConfig(use_impact_stop=False)), t, k, s)
                 if e.counted]
    bag = [e for e in run(StrikeDetector(StrikeConfig(), bag=BagConfig()), t, k, s) if e.counted]
    assert shadow == []  # fails in shadow mode (too short without impact evidence)
    assert no_impact == []  # fails with the impact-stop rule switched off
    assert [e.side for e in bag] == ["left"]


def test_soft_feint_is_rejected_even_with_impact_stop_enabled():
    # Feints don't hit a hard surface at punch speed, so bag mode must still reject them.
    for feint in (jab(1.0, reach=0.25, t_out=0.10, t_back=0.10),
                  jab(1.0, reach=0.28, t_out=0.18, t_back=0.18)):
        counted, _ = detect_bag([feint])
        assert counted == []


# -- 2. Occlusion tolerance & elbow backup -------------------------------------
def test_wrist_occluded_behind_bag_mid_punch_is_bridged_by_elbow():
    # Wrist disappears behind the bag for 0.28 s right across impact while the elbow stays visible,
    # both when occlusion begins right at punch launch (1.03 s) and mid-extension (1.07 s).
    for interval in ((1.03, 1.31), (1.07, 1.35)):
        t, k, s = render([cross(1.0, reach=0.85, t_out=0.15, t_back=0.20)], duration=3.0,
                         hide={"right": [interval]})
        shadow = [e for e in run(StrikeDetector(StrikeConfig()), t, k, s) if e.counted]
        no_backup = [e for e in run(
            StrikeDetector(StrikeConfig(), bag=BagConfig(use_elbow_backup=False, max_gap=0.20)), t, k, s
        ) if e.counted]
        bag = [e for e in run(StrikeDetector(StrikeConfig(), bag=BagConfig()), t, k, s) if e.counted]
        assert shadow == []  # shadow mode loses the punch across the 0.28 s occlusion
        assert no_backup == []  # fails with occlusion bridging + elbow backup switched off
        assert [e.side for e in bag] == ["right"]
        assert bag[0].kind == "elbow backup"


def test_persistent_wrist_occlusion_counts_via_elbow_backup():
    # Far-side hand stays hidden behind the heavy bag for the ENTIRE clip; only shoulder + elbow are seen.
    t, k, s = render([cross(1.2, reach=0.85, t_out=0.15, t_back=0.20)], duration=3.0,
                     hide={"right": [(0.0, 3.0)]})
    no_backup = [e for e in run(
        StrikeDetector(StrikeConfig(), bag=BagConfig(use_elbow_backup=False)), t, k, s
    ) if e.counted]
    bag = [e for e in run(StrikeDetector(StrikeConfig(), bag=BagConfig()), t, k, s) if e.counted]
    assert no_backup == []  # fails without elbow backup
    assert [e.side for e in bag] == ["right"]
    assert bag[0].kind == "elbow backup"


def test_hidden_wrist_guard_and_stepping_do_not_trigger_elbow_backup():
    # Standing still with noise or stepping while the wrist is hidden behind the bag must count 0.
    assert detect_bag([], duration=3.0, noise_px=3.0, hide={"right": [(0.0, 3.0)]})[0] == []
    assert detect_bag([], duration=3.0, body_shift=(-0.8, 0.0), hide={"right": [(0.0, 3.0)]})[0] == []
    assert detect_bag([Move(1.0, "right", (-0.12, 0.04), t_out=0.2)],
                      duration=3.0, hide={"right": [(0.0, 3.0)]})[0] == []


# -- 3. Replay & guided bag workout integration --------------------------------
def test_bag_workout_loads_and_mode_marker_replays_with_bag_rules(tmp_path):
    workouts = load_workouts(WORKOUTS_DIR)
    bag_w = next(w for w in workouts if w.mode == "bag")
    assert bag_w.name == "Heavy bag test" and len(bag_w.steps) >= 5

    t, k, s = bag_stopped_clip(jab(1.0, reach=0.75, t_out=0.14, t_back=0.18), stop_reach=0.28)
    rec = KeypointRecorder(tmp_path / "keypoints_bag.npz")
    rec.marker(0.0, "mode: bag")
    rec.marker(0.2, "start")
    for i in range(len(t)):
        rec.add(float(t[i]), k[i], s[i])
    rec.marker(2.8, "reset (count was 1: L1 R0) step 1: Bag jabs expect L1 R0")
    rec.save()

    data = load_recording(rec.path)
    cfg = load_config()
    (bag_block,) = replay(data, cfg)  # auto-detects "mode: bag" marker
    assert bag_block.left == 1 and bag_block.error((1, 0)) == 0
    shadow_blocks = replay(data, cfg, mode="shadow")
    assert sum(b.left for b in shadow_blocks) == 0  # shadow rules miss the bag-stopped punch


def test_engine_switches_between_shadow_and_bag_detectors():
    from strikecount.engine import Engine

    engine = Engine(load_config())
    assert engine.detector is engine.shadow_detector
    assert engine.detector.bag is None
    engine.set_mode("bag")
    engine._apply_requests(1.0)
    assert engine.mode == "bag" and engine.detector is engine.bag_detector
    assert engine.detector.bag is not None
    engine.set_mode("shadow")
    engine._apply_requests(2.0)
    assert engine.mode == "shadow" and engine.detector is engine.shadow_detector

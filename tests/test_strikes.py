"""Strike detector tests on synthetic boxers (see tests/synth.py).

Each test is one situation from real training: a jab, a 1-2, a double jab,
a guard adjustment, a step... with the number of punches that must be counted.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from strikecount.config import StrikeConfig, load_config
from strikecount.detection import StrikeDetector
from strikecount.detection.features import TorsoScale, elbow_angle_deg
from strikecount.detection.filters import OneEuroFilter
from strikecount.session.tally import StrikeTally
from synth import Move, cross, jab, render, run


def detect(moves, duration=3.0, **render_kw):
    detector = StrikeDetector(StrikeConfig())
    events = run(detector, *render(moves, duration, **render_kw))
    counted = [e for e in events if e.counted]
    return counted, events


def sides(events):
    return [e.side for e in events]


# -- things that must count ---------------------------------------------------
def test_standing_in_guard_counts_nothing():
    counted, events = detect([], duration=5.0, noise_px=3.0)
    assert counted == [] and events == []


def test_single_jab():
    counted, _ = detect([jab(1.0)])
    assert sides(counted) == ["left"]
    assert abs(counted[0].t - 1.15) < 0.1  # counted at full extension


def test_one_two():
    counted, _ = detect([jab(1.0), cross(1.35)])
    assert sides(counted) == ["left", "right"]


def test_one_two_one():
    counted, _ = detect([jab(1.0), cross(1.25), jab(1.55)])
    assert sides(counted) == ["left", "right", "left"]


def test_ten_jabs_in_a_row():
    counted, _ = detect([jab(0.5 + 0.6 * i) for i in range(10)], duration=7.0)
    assert len(counted) == 10


def test_double_jab_from_half_retracted_arm_counts_twice():
    # My real double jabs: the second one peaks 0.29-0.39 s after the first.
    counted, _ = detect([jab(1.0, t_back=0.15), jab(1.3)])
    assert sides(counted) == ["left", "left"]


def test_fast_triple_jab():
    counted, _ = detect([jab(1.0, t_back=0.15), jab(1.3, t_back=0.15), jab(1.6)])
    assert len(counted) == 3


def test_slow_but_complete_jab_counts():
    counted, _ = detect([jab(1.0, t_out=0.35, t_back=0.35)])
    assert len(counted) == 1


def test_hook_and_uppercut_count():
    # Sized like my measured hooks (travel 0.45-0.91). A smaller arc (travel
    # ~0.4, elbow bent) is what my feints look like, and isn't counted.
    hook = Move(1.0, "left", (-0.5, -0.05), t_out=0.18, via=(-0.3, -0.3))
    # Real uppercuts mostly travel 0.6-1.0. Known cost of bent_min_travel (0.5):
    # a very short uppercut (travel < 0.5) is taken for a feint.
    uppercut = Move(1.0, "right", (-0.15, -0.6), t_out=0.15)
    assert len(detect([hook])[0]) == 1
    assert len(detect([uppercut])[0]) == 1


@pytest.mark.parametrize("torso_px", [90.0, 200.0, 320.0])
def test_same_punches_count_near_and_far(torso_px):
    counted, _ = detect([jab(1.0), cross(1.5)], torso_px=torso_px)
    assert sides(counted) == ["left", "right"]


def test_wrist_lost_briefly_at_full_extension_is_bridged():
    counted, _ = detect([jab(1.0)], hide={"left": [(1.1, 1.2)]})
    assert len(counted) == 1


def test_held_punch_counts_once_and_coming_back_does_not_count():
    held = Move(1.0, "left", (-0.8, 0.0), t_out=0.15, hold=0.8)
    wobble = Move(1.4, "left", (-0.1, 0.05), t_out=0.08, t_back=0.08)
    counted, _ = detect([held, wobble], duration=4.0)
    assert len(counted) == 1


# -- things that must NOT count ------------------------------------------------
def test_guard_adjustment_is_not_counted():
    counted, _ = detect([Move(1.0, "left", (-0.15, 0.05), t_out=0.2)])
    assert counted == []


def test_feint_is_rejected_as_too_short():
    counted, events = detect([jab(1.0, reach=0.25, t_out=0.1, t_back=0.1)])
    assert counted == []
    assert [e.reason for e in events] == ["too short"]


def test_slow_reach_is_not_counted():
    counted, _ = detect([Move(1.0, "left", (-0.8, 0.0), t_out=1.0, t_back=1.0)], duration=4.0)
    assert counted == []


def test_stepping_is_not_a_punch():
    counted, events = detect([], body_shift=(-0.8, 0.0))
    assert counted == [] and events == []


def test_new_guard_position_is_learned():
    # Drop the lead hand to a new guard and keep it there; then jab from the new guard.
    lower = Move(0.5, "left", (0.0, 0.3), t_out=0.6, hold=10.0)
    counted, _ = detect([lower, jab(3.5)], duration=5.0)
    assert sides(counted) == ["left"]


def test_nobody_in_frame_is_safe():
    detector = StrikeDetector(StrikeConfig())
    for i in range(30):
        out = detector.update(i / 30.0, None, None)
        assert out.events == [] and set(out.samples) == {"left", "right"}


# -- building blocks -----------------------------------------------------------
def test_one_euro_filter_smooths_noise_but_follows_fast_moves():
    rng = np.random.default_rng(1)
    f = OneEuroFilter(min_cutoff=2.0, beta=1.5)
    still = [f(np.array([1.0 + rng.normal(0, 0.02)]), i / 30.0)[0] for i in range(60)]
    assert np.std(still[20:]) < 0.01  # jitter of 0.02 mostly removed
    f.reset()
    fast = [f(np.array([min(i / 5.0, 1.0)]), i / 30.0)[0] for i in range(10)]
    assert fast[6] > 0.9  # reaches a fast step within a frame or two, not seconds


def test_elbow_angle():
    s, e = np.array([0.0, 0.0]), np.array([1.0, 0.0])
    assert elbow_angle_deg(s, e, np.array([2.0, 0.0])) == pytest.approx(180.0)
    assert elbow_angle_deg(s, e, np.array([1.0, 1.0])) == pytest.approx(90.0)
    assert math.isnan(elbow_angle_deg(s, s, e))


def test_torso_scale_uses_shoulders_and_hips_and_ignores_bad_frames():
    k = np.zeros((17, 2))
    k[5], k[6], k[11], k[12] = (0, 0), (40, 0), (0, 200), (40, 200)
    scores = np.full(17, 0.9)
    ts = TorsoScale()
    assert ts.update(k, scores) == pytest.approx(200.0)
    scores_bad = scores.copy()
    scores_bad[[5, 6, 11, 12]] = 0.1
    assert ts.update(k * 3, scores_bad) == pytest.approx(200.0)


def test_tally():
    tally = StrikeTally()
    counted, events = detect([jab(1.0), cross(1.35), jab(2.0, reach=0.25, t_out=0.1, t_back=0.1)])
    for e in events:
        tally.add(e)
    assert (tally.total, tally.left, tally.right) == (2, 1, 1)
    assert tally.per_minute(2.0) == 0.0  # not shown in the first seconds
    assert tally.per_minute(60.0) == pytest.approx(2.0)


def test_strike_thresholds_load_from_yaml():
    cfg = load_config(overrides={"strikes": {"min_reach": 0.5}})
    assert cfg.strikes.min_reach == 0.5
    assert cfg.strikes.min_peak_speed == StrikeConfig().min_peak_speed


def test_bursty_network_frames_do_not_fake_speed():
    # Over Wi-Fi, frames often arrive in pairs a few ms apart. Punches must still
    # count once each, and a guard adjustment must not turn into a "fast" punch.
    t, k, s = render([jab(1.0), cross(1.4), Move(2.0, "left", (-0.15, 0.05), t_out=0.2)], 3.0)
    t = t.copy()
    t[1::2] = t[0:-1:2][: len(t[1::2])] + 0.005
    events = run(StrikeDetector(StrikeConfig()), t, k, s)
    assert sides([e for e in events if e.counted]) == ["left", "right"]


def test_raising_the_guard_is_not_a_punch():
    # From low hands (by the torso) up to the chin: far and fairly quick, but the
    # elbow folds instead of opening. My first real session counted these.
    raise_guard = Move(1.0, "left", (0.05, -0.55), t_out=0.3, hold=1.5)
    lower_guard = Move(3.0, "left", (0.05, 0.55), t_out=0.3, hold=1.0)
    counted, events = detect([raise_guard, lower_guard], duration=5.0)
    assert counted == []


def test_recording_and_replay_give_the_same_counts(tmp_path):
    from strikecount.session.recorder import KeypointRecorder, load_recording
    from strikecount.session.replay import replay

    t, k, s = render([jab(1.0), cross(1.4), jab(3.0), jab(3.6)], 4.5)
    rec = KeypointRecorder(tmp_path / "keypoints_test.npz")
    rec.marker(0.5, "start")
    for i in range(len(t)):
        rec.add(float(t[i]), k[i] if not 120 <= i < 125 else None, s[i])  # nobody in view 4.0-4.17 s
    rec.marker(2.5, "reset (count was 2: L1 R1)")
    rec.marker(2.6, "start")
    rec.marker(3.45, "pause")  # the second jab of block 2 happens while paused
    rec.save()

    blocks = replay(load_recording(rec.path), load_config())
    assert [(b.left, b.right) for b in blocks] == [(1, 1), (1, 0)]
    assert blocks[0].app_count == "L1 R1"
    assert sum(1 for e, running in blocks[1].events if e.counted and not running) == 1


# -- lessons from my second real session (2026-11-11) ---------------------------
# These movements were miscounted live. Real numbers came from replaying the
# recording; the synthetic versions below copy their shape.
WARM_UP = [jab(0.5), cross(0.9), jab(1.3)]  # straight punches teach the detector which way is forward


def test_dropping_the_guard_is_not_a_punch():
    # Hands drop to the hips: arms hang straight (elbow ~180) but the fist moves DOWN.
    drop = [Move(1.0, side, (0.1, 0.8), t_out=0.3, hold=1.0) for side in ("left", "right")]
    counted, _ = detect(drop, duration=3.0)
    assert counted == []


def test_dip_then_uppercut_counts_once():
    # Rear uppercut: the hand dips first (straight down), then rises forward.
    dip = Move(2.0, "right", (0.05, 0.6), t_out=0.25, hold=0.05, t_back=0.2)
    rise = Move(2.3, "right", (-0.35, -0.45), t_out=0.15, t_back=0.3)
    counted, events = detect([*WARM_UP, dip, rise], duration=4.0)
    late = [e for e in counted if e.t > 2.0]
    assert sides(late) == ["right"]
    assert late[0].downward < 0  # the rising part was counted, not the dip


def test_loaded_hook_counts_once():
    # Rear hook: the hand loads backward and down, then swings forward.
    load = Move(2.0, "right", (0.35, 0.4), t_out=0.22, hold=0.03, t_back=0.25)
    swing = Move(2.25, "right", (-0.9, -0.35), t_out=0.17, t_back=0.3)
    counted, _ = detect([*WARM_UP, load, swing], duration=4.0)
    assert sides([e for e in counted if e.t > 2.0]) == ["right"]


def test_both_arms_up_at_once_is_not_a_punch():
    stretch = [Move(1.0, side, (dx, -1.0), t_out=0.25, hold=0.5) for side, dx in (("left", 0.4), ("right", -0.4))]
    counted, events = detect(stretch, duration=3.0)
    assert counted == []
    assert any(e.reason.startswith("both hands") for e in events)


def test_lead_hand_coming_back_up_after_a_cross_is_not_an_uppercut():
    # Workout 2026-11-30 (camera at hip height): during crosses the lead hand
    # sagged to chest height, then snapped straight back up to the chin about
    # 0.4 s later (rising, elbow 20-30 deg, ending 0.13-0.42 from the guard).
    # It rises like an uppercut, but it ends back at the guard.
    sag = Move(2.05, "left", (0.05, 0.55), t_out=0.25, hold=0.1, t_back=0.12)
    counted, _ = detect([*WARM_UP, cross(2.0), sag], duration=4.0)
    assert sides([e for e in counted if e.t > 2.0]) == ["right"]


def test_short_rising_feint_is_not_counted():
    # Workout 2026-11-30 (camera at hip height): feints looked like short, fast,
    # rising pushes with a bent elbow (travel 0.36-0.49, elbow 48-90 deg).
    feint = Move(2.0, "left", (-0.3, -0.35), t_out=0.1, hold=0.05, t_back=0.25)
    counted, _ = detect([*WARM_UP, feint], duration=4.0)
    assert [e for e in counted if e.t > 2.0] == []


def test_fast_guard_raise_from_the_hips_is_not_an_uppercut():
    # Workout 2026-11-11: hands down by the hips, then snapped back up to the chin
    # (speed 4.0-4.6, elbow folding). Rising like an uppercut, but it starts at
    # the hips and ends at the guard.
    down = Move(2.0, "right", (0.1, 0.9), t_out=0.3, hold=0.6, t_back=0.2)
    counted, events = detect([*WARM_UP, down], duration=4.0)
    assert [e for e in counted if e.t > 2.0] == []


def test_lifting_dropped_arm_partway_back_to_guard_is_not_a_punch():
    # Sparring & shadowboxing recordings (e.g. workout 2026-11-30 Jabs right arm):
    # lifting a dropped arm partway back up toward the guard (toward_guard > 0.5,
    # ending at reach ~0.55, y ~0.50) used to slip past max_return because rising
    # moves were exempt. Real uppercuts stay <= 0.42.
    t, k, s = render([
        *WARM_UP,
        Move(2.0, "right", (0.0, 1.1), t_out=0.35, hold=2.0, t_back=0.3),
        Move(2.7, "right", (0.0, -0.55), t_out=0.14, hold=0.6, t_back=0.4),
    ], duration=4.5)
    # Switching return_checks_upward off (without touching max_return) reproduces the old bug.
    loose = StrikeDetector(StrikeConfig(return_checks_upward=False))
    assert any(e.counted and e.t > 2.6 for e in run(loose, t, k, s))
    strict = StrikeDetector(StrikeConfig())
    assert [e for e in run(strict, t, k, s) if e.counted and e.t > 2.6] == []


def test_movement_ending_at_hip_level_is_not_a_punch():
    # Sparring drill 2026-11-30: swinging/lifting a hanging arm while ending
    # down by the hips (peak_y = 0.73-0.91) was counted as a punch.
    t, k, s = render([
        Move(0.5, "left", (0.0, 1.15), t_out=0.8, hold=3.0),
        Move(1.8, "left", (-0.55, -0.35), t_out=0.15, hold=0.4, t_back=0.4),
    ], duration=3.5)
    loose = StrikeDetector(StrikeConfig(max_peak_y=2.0, max_return=2.0))
    assert any(e.counted and e.t > 1.7 for e in run(loose, t, k, s))
    strict = StrikeDetector(StrikeConfig())
    assert [e for e in run(strict, t, k, s) if e.counted and e.t > 1.7] == []


def test_corrupted_overlong_arm_skeleton_is_not_a_punch():
    # Sparring drill 2026-11-30 Block 8: when a fighter walked right up to the
    # camera, RTMPose stretched the wrist to 1.5 torso lengths from the shoulder.
    # Here the wrist ends ~1.7 torso lengths out: impossible for a real arm.
    t, k, s = render([Move(1.0, "left", (-1.55, -0.05), t_out=0.15, t_back=0.2)], duration=3.0)
    loose = StrikeDetector(StrikeConfig(max_arm_length=3.0))
    assert any(e.counted for e in run(loose, t, k, s))
    strict = StrikeDetector(StrikeConfig())
    assert [e for e in run(strict, t, k, s) if e.counted] == []


def test_folded_arm_snapping_back_to_chin_is_not_an_uppercut():
    # Workout 2026-11-30 (low camera) & sparring drill: off-hand sags to chest
    # height then snaps straight up to the chin with a tightly folded elbow
    # (< 34 deg), ending near the guard (reach 0.32-0.44).
    from strikecount.pose.keypoints import KP

    t, k, s = render([*WARM_UP], duration=4.0)
    # Build a fast rising snap of the left wrist ending at reach ~0.36 with elbow ~22 deg.
    sh = k[0, KP.LEFT_SHOULDER].copy()
    tp = 200.0
    for i, ti in enumerate(t):
        if 2.0 <= ti < 2.25:
            u = (ti - 2.0) / 0.25
            k[i, KP.LEFT_WRIST] = sh + np.array([-0.15, -0.05 + 0.65 * u]) * tp
        elif 2.25 <= ti < 2.38:
            u = (ti - 2.25) / 0.13
            k[i, KP.LEFT_WRIST] = sh + np.array([-0.15 + 0.35 * u, 0.60 - 0.70 * u]) * tp
            # Tightly folded elbow: elbow hangs below shoulder while wrist snaps next to shoulder.
            k[i, KP.LEFT_ELBOW] = sh + np.array([0.05, 0.45]) * tp
        elif 2.38 <= ti < 2.65:
            k[i, KP.LEFT_WRIST] = sh + np.array([0.20, -0.10]) * tp
            k[i, KP.LEFT_ELBOW] = sh + np.array([0.05, 0.45]) * tp
    loose = StrikeDetector(StrikeConfig(folded_upward_elbow_deg=0.0))
    assert any(e.counted and e.side == "left" and e.t > 2.0 for e in run(loose, t, k, s))
    strict = StrikeDetector(StrikeConfig())
    assert [e for e in run(strict, t, k, s) if e.counted and e.side == "left" and e.t > 2.0] == []

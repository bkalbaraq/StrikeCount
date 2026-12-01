"""Tests for fair rule-checking tools: config rule toggles, scripts/ablate.py, and tune.py --loo."""

from __future__ import annotations

import sys
from pathlib import Path

from strikecount.config import CONFIG_DIR, StrikeConfig, load_config, overrides_from_pairs, parse_override_value
from strikecount.detection import StrikeDetector
from strikecount.session.recorder import KeypointRecorder, load_recording
from synth import Move, jab, render, run

SCRIPTS_DIR = CONFIG_DIR.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_parse_override_value_and_section_routing():
    assert parse_override_value("true") is True
    assert parse_override_value("False") is False
    assert parse_override_value("null") is None
    assert parse_override_value("3") == 3 and isinstance(parse_override_value("3"), int)
    assert parse_override_value("0.35") == 0.35
    assert parse_override_value("cpu") == "cpu"

    nested = overrides_from_pairs({
        "return_checks_upward": False,
        "sparring.facing_timeout": 0.0,
        "bag.use_impact_stop": False,
    })
    assert nested == {
        "strikes": {"return_checks_upward": False},
        "sparring": {"facing_timeout": 0.0},
        "bag": {"use_impact_stop": False},
    }
    cfg = load_config(overrides=nested)
    assert cfg.strikes.return_checks_upward is False
    assert cfg.sparring.facing_timeout == 0.0
    assert cfg.bag.use_impact_stop is False


def test_both_hands_rule_can_be_switched_off_from_config():
    stretch = [Move(1.0, side, (dx, -1.0), t_out=0.25, hold=0.5) for side, dx in (("left", 0.4), ("right", -0.4))]
    t, k, s = render(stretch, 3.0)
    assert [e for e in run(StrikeDetector(StrikeConfig()), t, k, s) if e.counted] == []
    off = StrikeDetector(StrikeConfig(both_hands_window=0.0))
    assert len([e for e in run(off, t, k, s) if e.counted]) == 2


def test_ablate_scores_rules_alone_left_out_and_free_deltas(tmp_path):
    from ablate import RuleSpec, parse_custom_rule, run_ablation

    assert parse_custom_rule("lbl:max_peak_y=99") == RuleSpec("lbl", "max_peak_y", 99)
    assert parse_custom_rule("return_checks_upward=false") == RuleSpec(
        "return_checks_upward", "return_checks_upward", False
    )

    # Scored recording: 1 real jab + 1 dropped-arm lift back toward guard (caught by return_checks_upward).
    t, k, s = render([
        jab(0.5),
        Move(1.5, "right", (0.0, 1.1), t_out=0.35, hold=2.0, t_back=0.3),
        Move(2.2, "right", (0.0, -0.55), t_out=0.14, hold=0.6, t_back=0.4),
    ], 4.0)
    scored_path = tmp_path / "keypoints_scored.npz"
    rec = KeypointRecorder(scored_path)
    rec.marker(0.1, "start")
    for i in range(len(t)):
        rec.add(float(t[i]), k[i], s[i])
    rec.marker(3.9, "reset (count was 1: L1 R0) step 1: Jabs expect L1 R0")
    rec.save()

    # Free recording (no true counts): same motion, so the rule reduces total counts by 1.
    free_path = tmp_path / "keypoints_free.npz"
    frec = KeypointRecorder(free_path)
    frec.marker(0.1, "start")
    for i in range(len(t)):
        frec.add(float(t[i]), k[i], s[i])
    frec.marker(3.9, "close (count was 1: L1 R0)")
    frec.save()

    rules = [
        RuleSpec("return_checks_upward", "return_checks_upward", False),
        RuleSpec("max_arm_length", "max_arm_length", 99.0),
    ]
    res = run_ablation(
        [(scored_path, None)],
        [load_recording(scored_path)],
        [free_path],
        [load_recording(free_path)],
        rules,
    )
    assert res["off_total"] == 1  # without return_checks_upward, the arm lift counts (+1 error)
    assert res["on_total"] == 0  # with all rules on, perfect
    assert res["off_free"] == [2] and res["on_free"] == [1]
    by_name = {r["rule"].name: r for r in res["rows"]}
    assert by_name["return_checks_upward"]["alone_total"] == 0
    assert by_name["return_checks_upward"]["left_total"] == 1
    assert by_name["return_checks_upward"]["alone_free_delta"] == [-1]
    assert by_name["max_arm_length"]["alone_total"] == 1  # doesn't catch the lift alone
    assert by_name["max_arm_length"]["left_total"] == 0


def test_tune_leave_one_out_picks_best_on_training_folds():
    from tune import leave_one_out

    sessions = [(Path(f"keypoints_{i}.npz"), None) for i in range(3)]
    base_each = [5, 5, 5]
    # Combo A is great on sessions 0 & 1 (err 1, 1) but terrible on session 2 (err 20): overfit!
    # Combo B is decent everywhere (err 3, 3, 3).
    evaluated = [
        (("A",), [1, 1, 20]),
        (("B",), [3, 3, 3]),
    ]
    folds = leave_one_out(sessions, base_each, evaluated)
    # Holding out session 0: train on (1, 2) -> B wins (6 vs 21), held-out err on 0 is 3.
    # Holding out session 1: train on (0, 2) -> B wins (6 vs 21), held-out err on 1 is 3.
    # Holding out session 2: train on (0, 1) -> A wins (2 vs 6), held-out err on 2 is 20!
    assert [(f[1], f[2]) for f in folds] == [(("B",), 3), (("B",), 3), (("A",), 20)]

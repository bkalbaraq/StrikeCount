"""Guided workouts: loading, the step flow, and the true counts that replay reads back."""

from __future__ import annotations

import json

from strikecount.config import load_config
from strikecount.session.recorder import KeypointRecorder, load_recording
from strikecount.session.replay import replay
from strikecount.session.workout import WORKOUTS_DIR, Prompt, Step, Workout, WorkoutRun, load_workouts
from synth import cross, jab, render


def test_the_bundled_workouts_load():
    workouts = load_workouts(WORKOUTS_DIR)
    assert {w.name for w in workouts} >= {
        "Full punch test", "Combos", "Quick warm-up", "Sparring drill (2 people)",
        "Heavy bag test", "Body shots test",
    }
    full = next(w for w in workouts if w.name == "Full punch test")
    one_twos = next(s for s in full.steps if s.name == "One-twos")
    assert one_twos.expected(10) == (10, 10)
    assert {"Body jabs", "Body crosses", "Left body hooks"} <= {s.name for s in full.steps}
    body = next(w for w in workouts if w.name == "Body shots test")
    assert body.mode == "shadow" and len(body.steps) == 5


def test_a_broken_workout_file_is_skipped(tmp_path):
    (tmp_path / "good.yaml").write_text("name: Good\nsteps:\n  - {name: Jabs, reps: 5, left: 1}\n")
    (tmp_path / "bad.yaml").write_text("name: Bad\nsteps: []\n")
    assert [w.name for w in load_workouts(tmp_path)] == ["Good"]


def test_more_punches_than_planned_are_recorded_as_thrown():
    run = WorkoutRun(Workout("t", [Step("Jabs", "20 jabs", 20, 1, 0), Step("1-2", "10 one-twos", 10, 1, 1)]))
    prompt = Prompt(run.step)
    prompt.typed = "23"  # threw 23, not the planned 20
    r1 = run.finish_step(prompt.reps(), counted_left=22, counted_right=1, seconds=40)
    assert (r1.expected_left, r1.expected_right) == (23, 0)
    assert run.marker(r1) == "reset (count was 23: L22 R1) step 1: Jabs expect L23 R0"
    r2 = run.finish_step(None, counted_left=9, counted_right=10, seconds=30)  # lost count
    assert r2.unsure and run.marker(r2).endswith("step 2: 1-2 unsure")
    assert run.done
    s = run.summary()
    assert (s["punches_thrown"], s["punches_counted"], s["miscounted"]) == (23, 23, 2)  # unsure step left out


def test_enter_without_typing_means_exactly_as_planned():
    assert Prompt(Step("Jabs", "20 jabs", 20, 1, 0)).reps() == 20


def test_replay_reads_true_counts_from_a_workout_recording(tmp_path):
    t, k, s = render([jab(1.0), jab(1.6), cross(3.5)], 4.5)
    rec = KeypointRecorder(tmp_path / "keypoints_w.npz")
    for i in range(len(t)):
        rec.add(float(t[i]), k[i], s[i])
    rec.marker(0.2, "workout start: Test")
    rec.marker(0.5, "start")
    rec.marker(2.5, "pause")
    rec.marker(2.6, "reset (count was 2: L2 R0) step 1: Jabs expect L2 R0")
    rec.marker(3.0, "start")
    rec.marker(4.2, "pause")
    rec.marker(4.3, "reset (count was 1: L0 R1) step 2: Crosses unsure")
    rec.save()
    blocks = replay(load_recording(rec.path), load_config())
    assert [(b.label, b.expected, b.unsure, b.left, b.right) for b in blocks] == [
        ("Jabs", (2, 0), False, 2, 0),
        ("Crosses", None, True, 0, 1),
    ]


def test_sparring_drill_loads_and_scores_both_fighters(tmp_path):
    drill = next(w for w in load_workouts(WORKOUTS_DIR) if w.mode == "sparring")
    assert {s.fighter for s in drill.steps} == {"", "A", "B"}
    run = WorkoutRun(Workout("d", [Step("Jabs", "B: 10 jabs", 10, 1, 0, "B")], mode="sparring"))
    r = run.finish_step(10, counted_left=9, counted_right=0, seconds=20, other_left=1, other_right=0)
    assert r.error == 2  # one jab missed for B, one false punch for the defender A
    assert run.marker(r) == "reset (count was 9: L9 R0) step 1: Jabs expect L10 R0 by B"
    assert run.summary()["miscounted"] == 2

    # Replay reads the step back and scores it per fighter: B jabs 2x (expected 2), A crosses once (wrong).
    ta, ka, sa = render([cross(1.0)], 3.0)
    _, kb, sb = render([jab(0.8), jab(1.6)], 3.0, seed=1)
    rec = KeypointRecorder(tmp_path / "keypoints_d.npz")
    for i in range(len(ta)):
        rec.add(float(ta[i]), ka[i], sa[i], kb[i], sb[i])
    rec.marker(0.2, "start")
    rec.marker(2.8, "reset (count was 2: L2 R0) step 1: Jabs expect L2 R0 by B")
    rec.save()
    (block,) = replay(load_recording(rec.path), load_config())
    assert block.fighter == "B" and block.expected == (2, 0) and block.label == "Jabs (by B)"
    assert (block.b_left, block.right) == (2, 1)
    assert block.error(block.expected) == 1  # B perfect, A's cross counts as an error


def test_summary_saves_as_json(tmp_path):
    from strikecount.session.camera_position import (
        CameraPosition,
        load_last_camera_position,
        recording_camera_position,
        save_last_camera_position,
    )

    pos = CameraPosition(height="hip", distance="4m", side="left")
    pos_file = tmp_path / "cam.json"
    save_last_camera_position(pos, pos_file)
    assert load_last_camera_position(pos_file) == pos
    assert CameraPosition.from_marker(pos.marker()) == pos

    run = WorkoutRun(Workout("t", [Step("Jabs", "5 jabs", 5, 1, 0)]), camera_position=pos)
    run.finish_step(5, 5, 0, 10)
    data = json.loads(run.save(tmp_path / "w.json").read_text())
    assert data["workout"] == "t" and data["steps"][0]["reps_done"] == 5
    assert data["camera_position"] == {"height": "hip", "distance": "4m", "side": "left"}

    # Recording marker round-trip through replay
    t, k, s = render([jab(1.0)], 2.5)
    rec = KeypointRecorder(tmp_path / "keypoints_cam.npz")
    rec.marker(0.0, pos.marker())
    rec.marker(0.2, "start")
    for i in range(len(t)):
        rec.add(float(t[i]), k[i], s[i])
    rec.marker(2.4, "close (count was 1: L1 R0)")
    rec.save()
    loaded = load_recording(rec.path)
    assert recording_camera_position(loaded) == pos
    (block,) = replay(loaded, load_config())
    assert block.camera_position == "hip · 4m · left"

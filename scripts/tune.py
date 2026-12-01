"""Score strike thresholds on ALL recorded sessions at once, search a grid, or run leave-one-out.

    python scripts/tune.py                                    # score the current settings
    python scripts/tune.py --grid uppercut_min_reach=0,0.3,0.35 --grid bent_min_travel=0,0.5
    python scripts/tune.py --grid max_peak_y=0.6,0.7,99 --loo # leave-one-session-out check
    python scripts/tune.py --set return_checks_upward=false   # score one change (bools & section.key work)

Which sessions are scored:
- every guided-workout recording in data/logs (the true counts are in the recording);
- plus any session given with --expect FILE="L/R L/R ..." (true counts per block,
  e.g. a free session where the counts were written down).

Tuning on all sessions together keeps a fix for one camera position from
quietly breaking another. Pass ``--loo`` to check whether the grid choice
generalises to a session that was NOT used to choose it.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  (adds ./src to the import path)
from strikecount.config import DATA_DIR, load_config, overrides_from_pairs, parse_override_value
from strikecount.session.recorder import load_recording
from strikecount.session.replay import replay


def parse_pairs(text: str) -> list[tuple[int, int] | None]:
    out: list[tuple[int, int] | None] = []
    for pair in text.split():
        if pair in ("-", "?"):
            out.append(None)  # block without a true count
        else:
            left, right = pair.split("/")
            out.append((int(left), int(right)))
    return out


def find_sessions(
    extra: list[str], logs_dir: Path | None = None
) -> list[tuple[Path, list[tuple[int, int] | None] | None]]:
    folder = logs_dir or (DATA_DIR / "logs")
    sessions: dict[Path, list[tuple[int, int] | None] | None] = {}
    for path in sorted(folder.glob("keypoints_*.npz")):
        names = load_recording(path)["marker_name"].tolist()
        if any(" expect L" in str(n) for n in names):
            sessions[path] = None  # workout: expected counts come from the markers
    for item in extra:
        file, _, pairs = item.partition("=")
        sessions[Path(file)] = parse_pairs(pairs)
    return list(sessions.items())


def score(sessions, recordings, overrides: dict) -> tuple[int, list[int]]:
    nested = overrides_from_pairs(overrides) if overrides else None
    cfg = load_config(None, nested)
    per_session = []
    for (_, expect), rec in zip(sessions, recordings, strict=True):
        blocks = replay(rec, cfg)
        truth = expect if expect is not None else [b.expected for b in blocks]
        err = 0
        for block, true in zip(blocks, truth, strict=False):
            if true is not None:
                err += block.error(true)
        per_session.append(err)
    return sum(per_session), per_session


def leave_one_out(sessions, base_each: list[int], evaluated: list[tuple[tuple, list[int]]]):
    """For each session k, pick the best combo on all OTHER sessions and report its error on k.

    ``evaluated`` is a list of ``(values_tuple, per_session_errors)`` already scored once.
    """
    n = len(sessions)
    folds = []
    for hold in range(n):
        best = None
        for values, each in evaluated:
            train_total = sum(e for j, e in enumerate(each) if j != hold)
            worst_train = max((each[j] - base_each[j] for j in range(n) if j != hold), default=0)
            key = (train_total, worst_train)
            if best is None or key < best[0]:
                best = (key, values, each[hold], train_total)
        assert best is not None
        _, chosen_values, held_err, train_err = best
        folds.append((sessions[hold][0].name, chosen_values, held_err, base_each[hold], train_err))
    return folds


def _fmt_val(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Score strike thresholds on all recorded sessions")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                   help="fixed override, e.g. min_travel=0.3 or sparring.facing_timeout=0 (repeatable)")
    p.add_argument("--grid", action="append", default=[], metavar="NAME=V1,V2,...",
                   help="threshold values to try (repeatable; every combination is scored)")
    p.add_argument("--expect", action="append", default=[], metavar='FILE="L/R L/R ..."',
                   help="also score a non-workout session with these true counts per block")
    p.add_argument("--loo", action="store_true",
                   help="leave-one-session-out: choose best grid combo on N-1 sessions, score on the held-out one")
    p.add_argument("--top", type=int, default=10, help="how many of the best combinations to show")
    args = p.parse_args(argv)

    sessions = find_sessions(args.expect)
    if not sessions:
        print("No scored sessions: record a guided workout, or pass --expect.")
        return 1
    recordings = [load_recording(path) for path, _ in sessions]
    fixed = {k.strip(): parse_override_value(v) for k, _, v in (s.partition("=") for s in args.set)}
    grid = [
        (k.strip(), [parse_override_value(x) for x in v.split(",")])
        for k, _, v in (g.partition("=") for g in args.grid)
    ]

    print("Sessions:", ", ".join(path.name for path, _ in sessions))
    base_total, base_each = score(sessions, recordings, fixed)
    print(f"Current settings{' + ' + str(fixed) if fixed else ''}: total error {base_total}  per session {base_each}")
    if not grid:
        if args.loo:
            print("Pass --grid with --loo to run leave-one-session-out selection.")
        return 0

    names = [name for name, _ in grid]
    evaluated: list[tuple[tuple, list[int]]] = []
    results = []
    for values in itertools.product(*(vals for _, vals in grid)):
        overrides = {**fixed, **dict(zip(names, values, strict=True))}
        total, each = score(sessions, recordings, overrides)
        evaluated.append((values, each))
        results.append((total, max(e - b for e, b in zip(each, base_each, strict=True)), values, each))

    # Best total first; on a tie, prefer the one that makes no single session worse.
    results.sort(key=lambda r: (r[0], r[1]))
    print(f"\nBest {min(args.top, len(results))} of {len(results)} combinations"
          f" (in-sample across all {len(sessions)} sessions):")
    for total, worst, values, each in results[: args.top]:
        combo = "  ".join(f"{n}={_fmt_val(v)}" for n, v in zip(names, values, strict=True))
        print(f"  total {total:3d}  per session {each}  (worst change {worst:+d})  {combo}")

    if args.loo:
        if len(sessions) < 2:
            print("\nLeave-one-out needs at least 2 scored sessions.")
            return 0
        folds = leave_one_out(sessions, base_each, evaluated)
        loo_total = sum(held_err for _, _, held_err, _, _ in folds)
        print(f"\nLeave-one-session-out held-out check (total held-out error: {loo_total} vs baseline {base_total}):")
        for sess_name, chosen, held_err, base_err, _ in folds:
            combo = "  ".join(f"{n}={_fmt_val(v)}" for n, v in zip(names, chosen, strict=True))
            print(f"  held out {sess_name:30s}: {held_err:2d}"
                  f" (base {base_err:2d}, {held_err - base_err:+d})   chosen: {combo}")
    else:
        print("(Note: scores above are in-sample. Pass --loo for a leave-one-session-out held-out check.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

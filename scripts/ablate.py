"""Per-rule ablation: score every rule ALONE and LEFT OUT on all scored AND free sessions.

    python scripts/ablate.py
    python scripts/ablate.py --group all
    python scripts/ablate.py --expect "data/logs/keypoints_20261111-223315.npz=0/0 20/0 ..."
    python scripts/ablate.py --rule "custom:min_reach=0"

For each rule in the selected group, this script reports:
- **Alone:** the score when ONLY that rule is turned ON (all other rules in the group OFF).
- **Left out:** the score when ALL rules are ON EXCEPT that one.
- **Per-session errors** on every scored recording (guided workouts + ``--expect``).
- **Count changes on free recordings** (recordings without true counts, not used for
  tuning — a quick check for whether a rule quietly drops or adds punches out-of-sample).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401  (adds ./src to the import path)
from strikecount.config import DATA_DIR, load_config, overrides_from_pairs, parse_override_value
from strikecount.session.recorder import load_recording
from strikecount.session.replay import replay
from tune import find_sessions, score


@dataclass(frozen=True)
class RuleSpec:
    """One switchable rule and the config value that turns it OFF."""

    name: str
    key: str  # config key (e.g. "max_peak_y" or "sparring.facing_timeout")
    off_value: Any


RECENT_RULES: list[RuleSpec] = [
    RuleSpec("return_checks_upward", "return_checks_upward", False),
    RuleSpec("max_peak_y", "max_peak_y", 99.0),
    RuleSpec("folded_upward_elbow", "folded_upward_elbow_deg", 0.0),
    RuleSpec("max_arm_length", "max_arm_length", 99.0),
    RuleSpec("facing_timeout", "sparring.facing_timeout", 0.0),
]

ALL_RULES: list[RuleSpec] = [
    *RECENT_RULES,
    RuleSpec("uppercut_min_reach", "uppercut_min_reach", 0.0),
    RuleSpec("bent_min_travel", "bent_min_travel", 0.0),
    RuleSpec("raising_the_guard", "raise_start_y", 99.0),
    RuleSpec("max_backward", "max_backward", 2.0),
    RuleSpec("max_downward", "max_downward", 2.0),
    RuleSpec("max_return", "max_return", 2.0),
    RuleSpec("bent_arm_min_speed", "bent_arm_min_speed", 0.0),
    RuleSpec("both_hands_window", "both_hands_window", 0.0),
]


def find_free_sessions(scored_paths: set[Path], logs_dir: Path | None = None) -> list[Path]:
    """All keypoint recordings in data/logs that aren't in the scored set."""
    folder = logs_dir or (DATA_DIR / "logs")
    scored_resolved = {p.resolve() for p in scored_paths}
    return [p for p in sorted(folder.glob("keypoints_*.npz")) if p.resolve() not in scored_resolved]


def count_free(recordings: list[dict], overrides: dict[str, Any]) -> list[int]:
    """Total counted punches in each free recording under the given overrides."""
    nested = overrides_from_pairs(overrides) if overrides else None
    cfg = load_config(None, nested)
    totals = []
    for rec in recordings:
        blocks = replay(rec, cfg)
        totals.append(sum(b.total for b in blocks))
    return totals


def parse_custom_rule(spec: str) -> RuleSpec:
    """Parse 'label:key=off_value' (or 'key=off_value')."""
    if ":" in spec:
        label, _, rest = spec.partition(":")
    else:
        rest = spec
        label = rest.partition("=")[0]
    key, sep, val = rest.partition("=")
    if not sep:
        raise ValueError(f"Invalid --rule {spec!r}: expected 'key=off_value' or 'label:key=off_value'")
    return RuleSpec(label.strip(), key.strip(), parse_override_value(val))


def run_ablation(scored_sessions, scored_recs, free_paths, free_recs, rules: list[RuleSpec]):
    """Compute Group-OFF, All-ON, and per-rule ALONE and LEFT-OUT metrics."""
    all_off = {r.key: r.off_value for r in rules}
    off_total, off_each = score(scored_sessions, scored_recs, all_off)
    off_free = count_free(free_recs, all_off)

    on_total, on_each = score(scored_sessions, scored_recs, {})
    on_free = count_free(free_recs, {})

    # Keep only free sessions that have at least one counted punch under either baseline.
    keep_idx = [i for i in range(len(free_paths)) if off_free[i] > 0 or on_free[i] > 0]
    kept_free_paths = [free_paths[i] for i in keep_idx]
    kept_free_recs = [free_recs[i] for i in keep_idx]
    off_free = [off_free[i] for i in keep_idx]
    on_free = [on_free[i] for i in keep_idx]

    rows = []
    for rule in rules:
        # ALONE: every other rule in this group is OFF; only this rule uses its default (ON).
        alone_ov = {r.key: r.off_value for r in rules if r.key != rule.key}
        a_total, a_each = score(scored_sessions, scored_recs, alone_ov)
        a_free = count_free(kept_free_recs, alone_ov)

        # LEFT OUT: all rules ON except this one.
        left_ov = {rule.key: rule.off_value}
        l_total, l_each = score(scored_sessions, scored_recs, left_ov)
        l_free = count_free(kept_free_recs, left_ov)

        rows.append({
            "rule": rule,
            "alone_total": a_total,
            "alone_each": a_each,
            "alone_free": a_free,
            "alone_free_delta": [a - b for a, b in zip(a_free, off_free, strict=True)],
            "left_total": l_total,
            "left_each": l_each,
            "left_free": l_free,
            "left_free_delta": [on - lo for on, lo in zip(on_free, l_free, strict=True)],
        })

    return {
        "off_total": off_total,
        "off_each": off_each,
        "off_free": off_free,
        "on_total": on_total,
        "on_each": on_each,
        "on_free": on_free,
        "free_paths": kept_free_paths,
        "rows": rows,
    }


def _short(path: Path) -> str:
    return path.stem.replace("keypoints_", "")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Score each strike rule ALONE and LEFT OUT on scored and free sessions")
    p.add_argument("--group", choices=["recent", "all"], default="recent",
                   help="which built-in rule set to check (default: recent)")
    p.add_argument("--rule", action="append", default=[], metavar="[LABEL:]KEY=OFF_VALUE",
                   help="check custom rule(s) instead of --group (repeatable)")
    p.add_argument("--expect", action="append", default=[], metavar='FILE="L/R L/R ..."',
                   help="also score a non-workout session with these true counts per block")
    args = p.parse_args(argv)

    rules = [parse_custom_rule(r) for r in args.rule] if args.rule else (
        RECENT_RULES if args.group == "recent" else ALL_RULES
    )
    scored_sessions = find_sessions(args.expect)
    if not scored_sessions:
        print("No scored sessions: record a guided workout, or pass --expect.")
        return 1
    scored_recs = [load_recording(path) for path, _ in scored_sessions]
    free_paths = find_free_sessions({path for path, _ in scored_sessions})
    free_recs = [load_recording(path) for path in free_paths]

    res = run_ablation(scored_sessions, scored_recs, free_paths, free_recs, rules)

    print("Scored sessions (in-sample if used for tuning):",
          ", ".join(_short(path) for path, _ in scored_sessions))
    if res["free_paths"]:
        print("Free sessions (no true counts; out-of-sample count check):",
              ", ".join(_short(p) for p in res["free_paths"]))
    print()
    print(f"Group OFF (all {len(rules)} rules off):  error {res['off_total']:3d}  per={res['off_each']}"
          + (f"   free={res['off_free']}" if res["free_paths"] else ""))
    print(f"Current   (all {len(rules)} rules on ):  error {res['on_total']:3d}  per={res['on_each']}"
          + (f"   free={res['on_free']} (delta {[a - b for a, b in zip(res['on_free'], res['off_free'], strict=True)]})"
             if res["free_paths"] else ""))
    print()
    hdr = f"{'Rule':24s}  {'Alone':>5s} {'Alone per-session':20s}  {'LeftOut':>7s} {'LeftOut per-session':20s}"
    if res["free_paths"]:
        hdr += "  Free delta (alone | adding rule)"
    print(hdr)
    print("-" * len(hdr))
    for row in res["rows"]:
        line = (f"{row['rule'].name:24s}  {row['alone_total']:5d} {str(row['alone_each']):20s}  "
                f"{row['left_total']:7d} {str(row['left_each']):20s}")
        if res["free_paths"]:
            line += f"  {row['alone_free_delta']} | {row['left_free_delta']}"
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())

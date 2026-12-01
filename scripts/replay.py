"""Replay a recorded session through the strike detector, with any thresholds.

    python scripts/replay.py                         # newest recording in data/logs
    python scripts/replay.py data/logs/keypoints_20261110-201500.npz
    python scripts/replay.py --set min_reach=0.35 --set bent_arm_min_speed=3.5
    python scripts/replay.py --events                # list every decision per block
    python scripts/replay.py --expect "0/0 20/0 0/20 10/10 20/0"   # true L/R per block

Each block is what happened between two presses of R. "App" is what the app
showed at the time; "Replay" is what the current settings (plus any --set)
would have counted.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  (adds ./src to the import path)
from strikecount.config import DATA_DIR, load_config, overrides_from_pairs, parse_override_value
from strikecount.session.camera_position import recording_camera_position
from strikecount.session.recorder import load_recording
from strikecount.session.replay import replay
from strikecount.session.video_recorder import find_paired_videos


def parse_set(items: list[str]) -> dict:
    pairs = {}
    for item in items:
        key, _, value = item.partition("=")
        pairs[key.strip()] = parse_override_value(value)
    return overrides_from_pairs(pairs)


def main() -> int:
    p = argparse.ArgumentParser(description="Replay a recorded session with different thresholds")
    p.add_argument("recording", nargs="?", help="keypoints_*.npz (default: newest in data/logs)")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                   help="override a strikes threshold, e.g. min_reach=0.35 (repeatable)")
    p.add_argument("--config", help="extra YAML config file")
    p.add_argument("--mode", choices=["auto", "shadow", "bag"], default="auto",
                   help="detector mode to replay with (default: auto from recording markers)")
    p.add_argument("--events", action="store_true", help="list every punch decision")
    p.add_argument("--expect", help='true counts per block as "L/R L/R ...", to score the result')
    args = p.parse_args()

    if args.recording:
        path = Path(args.recording)
    else:
        found = sorted((DATA_DIR / "logs").glob("keypoints_*.npz"))
        if not found:
            print("No recordings in data/logs yet. Run the app, box a little, then close it.")
            return 1
        path = found[-1]
    cfg = load_config(args.config, parse_set(args.set) if args.set else None)
    rec = load_recording(path)
    blocks = replay(rec, cfg, mode=None if args.mode == "auto" else args.mode)

    expect = [tuple(int(x) for x in pair.split("/")) for pair in args.expect.split()] if args.expect else []
    if not expect and any(b.expected or b.unsure for b in blocks):
        # A guided workout: the true counts are already in the recording.
        expect = [b.expected for b in blocks]
    cam = recording_camera_position(rec)
    videos = find_paired_videos(path)
    header = path.name
    if cam is not None:
        header += f"   [camera: {cam.short_label()}]"
    if videos:
        header += f"   [video: {', '.join(v.name for v in videos)}]"
    if args.set:
        header += f"   (with {', '.join(args.set)})"
    print(header)
    print(f"{'Block':>5}  {'Time':>6}  {'App':>9}  {'Replay':>9}" + ("  Expected  Error" if expect else ""))
    total_err = 0
    for i, b in enumerate(blocks):
        line = f"{i + 1:>5}  {b.duration:5.0f}s  {b.app_count:>9}  {'L' + str(b.left) + ' R' + str(b.right):>9}"
        if i < len(expect) and expect[i] is not None:
            el, er = expect[i]
            err = b.error((el, er))
            total_err += err
            line += f"  {'L' + str(el) + ' R' + str(er):>8}  {err:5d}"
        elif i < len(expect):
            line += "  (no true count)"
        if b.label:
            line += f"  {b.label}"
        if b.b_left or b.b_right or any(e.fighter == "B" for e, _ in b.events):
            line += f"   sparring: A = L{b.left} R{b.right}, B = L{b.b_left} R{b.b_right}"
        print(line)
        if args.events:
            for e, running in b.events:
                elbow = "-" if math.isnan(e.elbow_deg) else f"{e.elbow_deg:.0f}"
                flag = "COUNT" if e.counted and running else ("paused" if e.counted else "  -  ")
                who = f"{e.fighter} " if e.fighter else ""
                print(f"         {who}{e.side:5s} {flag:6s} {e.reason:36s} reach {e.reach:.2f} travel {e.travel:.2f}"
                      f" speed {e.peak_speed:5.1f} elbow {elbow:>3}")
    if expect:
        print(f"Total error (punches over or under, all blocks): {total_err}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

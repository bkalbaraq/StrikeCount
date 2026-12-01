"""Measure how fast each pose model runs on this machine, on GPU (DirectML) and CPU.

Usage:
    python scripts/download_models.py --benchmark   # once, to get all candidates
    python scripts/benchmark.py                     # every downloaded model, GPU and CPU
    python scripts/benchmark.py --camera 1          # use a real frame from the camera
    python scripts/benchmark.py --models rtmpose-m yolox-tiny --runs 300

The timings include pre- and post-processing (cropping, normalising,
decoding), i.e. exactly what the live app pays per frame. Results are printed
as a table and saved to data/benchmarks/ so you can compare the desktop and
the laptop, and paste the table into the README.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import platform
import socket
import statistics
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np

import _bootstrap  # noqa: F401  (adds ./src to the import path)
from strikecount.config import DATA_DIR, CameraConfig
from strikecount.pose.detector import PersonDetector
from strikecount.pose.models import CATALOGUE, ModelSpec
from strikecount.pose.rtmo import RTMOEstimator
from strikecount.pose.rtmpose import RTMPoseEstimator
from strikecount.pose.runtime import diagnose_directml, gpu_names


@dataclass
class Row:
    model: str
    kind: str
    device: str
    mean_ms: float
    p95_ms: float

    @property
    def fps(self) -> float:
        return 1000.0 / self.mean_ms if self.mean_ms > 0 else 0.0


def test_frame(camera: int | None, width: int, height: int) -> np.ndarray:
    if camera is not None:
        from strikecount.camera.capture import open_capture

        cap = open_capture(camera, CameraConfig(index=camera, width=width, height=height))
        if cap is None:
            sys.exit(f"Could not open camera {camera}")
        for _ in range(10):  # let auto-exposure settle
            ok, frame = cap.read()
        cap.release()
        if ok:
            return frame
    # Synthetic frame: timing of these models doesn't depend on the content
    # (fixed input sizes), only the detector's NMS step varies a little.
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    cv2.rectangle(frame, (width // 3, height // 8), (2 * width // 3, 7 * height // 8), (90, 120, 160), -1)
    return frame


def time_calls(fn, runs: int, warmup: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return statistics.fmean(samples), samples[int(0.95 * (len(samples) - 1))]


def bench_model(spec: ModelSpec, provider: str, frame: np.ndarray, runs: int, warmup: int) -> Row | None:
    h, w = frame.shape[:2]
    box = np.array([w * 0.3, h * 0.1, w * 0.7, h * 0.95], dtype=np.float32)
    if spec.kind == "pose":
        model = RTMPoseEstimator(spec, provider)
        fn = lambda: model(frame, box[None])  # noqa: E731
    elif spec.kind == "detector":
        model = PersonDetector(spec, provider)
        fn = lambda: model(frame)  # noqa: E731
    else:
        model = RTMOEstimator(spec, provider)
        fn = lambda: model(frame)  # noqa: E731
    info = model.runtime_info
    if provider == "directml" and info.provider != "DirectML":
        print(f"  {spec.name}: DirectML not usable ({info.reason}); skipped")
        return None
    mean, p95 = time_calls(fn, runs, warmup)
    return Row(spec.name, spec.kind, info.label, mean, p95)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="*", help="model names (default: every downloaded model)")
    p.add_argument("--providers", nargs="*", choices=["directml", "cpu"], default=["directml", "cpu"])
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--camera", type=int, help="grab a real frame from this camera")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    args = p.parse_args()

    names = args.models or [n for n, s in CATALOGUE.items() if s.path.exists()]
    specs = [CATALOGUE[n] for n in names if n in CATALOGUE and CATALOGUE[n].path.exists()]
    if not specs:
        print("No models downloaded yet. Run: python scripts/download_models.py --benchmark")
        return 1

    import onnxruntime as ort

    print(f"Machine: {socket.gethostname()} · {platform.processor() or platform.machine()}")
    print(f"GPU(s): {', '.join(gpu_names()) or 'unknown'}")
    print(f"onnxruntime {ort.__version__} · providers {ort.get_available_providers()}")
    dml_problem = diagnose_directml()
    if dml_problem and "directml" in args.providers:
        print(f"Note: DirectML unavailable: {dml_problem}")
    frame = test_frame(args.camera, args.width, args.height)
    print(f"Frame {frame.shape[1]}x{frame.shape[0]} · {args.runs} timed runs after {args.warmup} warm-up runs\n")

    rows: list[Row] = []
    for spec in specs:
        for provider in args.providers:
            print(f"… {spec.name} on {provider}", flush=True)
            row = bench_model(spec, provider, frame, args.runs, args.warmup)
            if row:
                rows.append(row)

    header = "| Model | Type | Device | Mean ms | p95 ms | Max FPS |\n|---|---|---|---:|---:|---:|"
    lines = [header] + [
        f"| {r.model} | {r.kind} | {r.device} | {r.mean_ms:.1f} | {r.p95_ms:.1f} | {r.fps:.0f} |" for r in rows
    ]
    table = "\n".join(lines)
    print("\n" + table)

    # Rough per-frame cost of the live single-person pipeline:
    # pose every frame + detector every `detect_every` frames (default 15).
    print("\nEstimated live cost per frame (pose + detector/15):")
    for dev in sorted({r.device for r in rows}):
        poses = [r for r in rows if r.device == dev and r.kind == "pose"]
        dets = [r for r in rows if r.device == dev and r.kind == "detector"]
        for pr in poses:
            for dr in dets:
                cost = pr.mean_ms + dr.mean_ms / 15
                print(f"  {dev}: {pr.model} + {dr.model}: {cost:.1f} ms → up to {1000 / cost:.0f} FPS")

    out_dir = DATA_DIR / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M")
    base = out_dir / f"benchmark_{socket.gethostname()}_{stamp}"
    base.with_suffix(".md").write_text(table + "\n", encoding="utf-8")
    with open(base.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["model", "kind", "device", "mean_ms", "p95_ms", "fps"])
        for r in rows:
            writer.writerow([r.model, r.kind, r.device, f"{r.mean_ms:.2f}", f"{r.p95_ms:.2f}", f"{r.fps:.1f}"])
    print(f"\nSaved {base.with_suffix('.md')} and .csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())

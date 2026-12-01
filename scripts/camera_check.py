"""Camera troubleshooting: try every way of opening a camera and report which ones work.

Usage (from the project folder, with the venv active):

    python scripts/camera_check.py            # tests camera 0
    python scripts/camera_check.py --camera 1

For each combination of capture backend (DirectShow / Media Foundation),
pixel format (MJPG / driver default) and resolution, it opens the camera,
reads a few frames and prints:

  - whether frames arrived at all
  - the size the camera really delivered
  - the average brightness (about 0 = black picture, a common DroidCam
    symptom when the phone isn't actually streaming)
  - how fast frames arrive

It also saves one snapshot per working combination to data/camera_check/,
so you can open the pictures and see what the app would see.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

BACKENDS = {"DirectShow": cv2.CAP_DSHOW, "MediaFoundation": cv2.CAP_MSMF}
FOURCCS = ["MJPG", None]
SIZES = [(1280, 720), (640, 480), None]  # None = don't ask, use the driver's default


def try_one(index: int, backend_name: str, fourcc: str | None, size: tuple[int, int] | None,
            out_dir: Path) -> str:
    t_open = time.perf_counter()
    cap = cv2.VideoCapture(index, BACKENDS[backend_name])
    if not cap.isOpened():
        cap.release()
        return "could not open"
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    if size:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        cap.set(cv2.CAP_PROP_FPS, 30)
    open_ms = (time.perf_counter() - t_open) * 1000

    good, frame = 0, None
    t0 = time.perf_counter()
    for _ in range(30):
        ok, img = cap.read()
        if ok and img is not None:
            good += 1
            frame = img
    dt = time.perf_counter() - t0
    cap.release()

    if frame is None:
        return f"opened ({open_ms:.0f} ms) but NO frames arrived"
    h, w = frame.shape[:2]
    brightness = float(frame.mean())
    fps = good / dt if dt > 0 else 0
    tag = f"{backend_name}_{fourcc or 'default'}_{'x'.join(map(str, size)) if size else 'default'}"
    cv2.imwrite(str(out_dir / f"{tag}.jpg"), frame)
    note = "  <-- BLACK picture" if brightness < 5 else ""
    return (f"OK  {good}/30 frames, {w}x{h}, ~{fps:.0f} FPS, brightness {brightness:.0f}{note}")


def try_url(url: str, out_dir: Path) -> str:
    """Open a stream URL (e.g. the DroidCam phone app's http://...:4747/video)."""
    t_open = time.perf_counter()
    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        cap.release()
        return "could not open (is the DroidCam client closed and the phone app open?)"
    open_ms = (time.perf_counter() - t_open) * 1000
    good, frame = 0, None
    t0 = time.perf_counter()
    for _ in range(60):
        ok, img = cap.read()
        if ok and img is not None:
            good += 1
            frame = img
    dt = time.perf_counter() - t0
    cap.release()
    if frame is None:
        return f"opened ({open_ms:.0f} ms) but NO frames arrived"
    h, w = frame.shape[:2]
    cv2.imwrite(str(out_dir / "stream.jpg"), frame)
    return (f"OK  {good}/60 frames, {w}x{h}, ~{good / dt:.0f} FPS, "
            f"brightness {float(frame.mean()):.0f}, opened in {open_ms:.0f} ms")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--source", help="test a stream URL instead of a camera index")
    args = p.parse_args()

    out_dir = Path(__file__).resolve().parents[1] / "data" / "camera_check"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.source:
        print(f"OpenCV {cv2.__version__}, testing stream {args.source}")
        print(f"-> {try_url(args.source, out_dir)}")
        return

    print(f"OpenCV {cv2.__version__}, testing camera {args.camera}")
    print("Close the app (and anything else using the camera) before running this.\n")
    for backend in BACKENDS:
        for fourcc in FOURCCS:
            for size in SIZES:
                label = (f"{backend:<16} fourcc={fourcc or 'default':<8} "
                         f"size={'x'.join(map(str, size)) if size else 'default':<9}")
                try:
                    result = try_one(args.camera, backend, fourcc, size, out_dir)
                except Exception as exc:  # noqa: BLE001 - we want to see every failure
                    result = f"ERROR {exc}"
                print(f"{label} -> {result}", flush=True)
    print(f"\nSnapshots saved in {out_dir}")
    print("The app's default is: DirectShow, fourcc=MJPG, size=1280x720 (the first line).")


if __name__ == "__main__":
    main()

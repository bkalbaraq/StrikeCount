"""Command-line entry point: ``python -m strikecount`` (or just ``strikecount``)."""

from __future__ import annotations

import argparse
import logging
import sys

from .config import ConfigError, load_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="strikecount", description="Real-time boxing strike counter")
    p.add_argument("--camera", type=int, help="camera index (see --list-cameras)")
    p.add_argument("--source", help="stream URL or video file instead of a camera index")
    p.add_argument("--provider", choices=["auto", "directml", "cpu"], help="where to run the models")
    p.add_argument("--model", help="pose model name, e.g. rtmpose-m (see scripts/download_models.py --list)")
    p.add_argument("--detector", help="person detector name, e.g. yolox-tiny")
    p.add_argument("--config", help="extra YAML config file merged on top of the defaults")
    p.add_argument("--mirror", action="store_true", help="show the picture mirrored")
    p.add_argument("--list-cameras", action="store_true", help="print the cameras Windows can see and exit")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def args_to_overrides(args: argparse.Namespace) -> dict:
    overrides: dict = {"camera": {}, "runtime": {}, "pose": {}}
    if args.camera is not None:
        overrides["camera"]["index"] = args.camera
        overrides["camera"]["source"] = None
    if args.source:
        overrides["camera"]["source"] = args.source
    if args.mirror:
        overrides["camera"]["mirror"] = True
    if args.provider:
        overrides["runtime"]["provider"] = args.provider
    if args.model:
        overrides["pose"]["model"] = args.model
    if args.detector:
        overrides["pose"]["detector"] = args.detector
    return {k: v for k, v in overrides.items() if v}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")

    if args.list_cameras:
        from .camera.devices import list_cameras

        cams = list_cameras()
        if not cams:
            print("No cameras found. Is DroidCam running and connected? (see README, 'Phone camera setup')")
        for cam in cams:
            print(cam)
        return 0

    try:
        cfg = load_config(args.config, args_to_overrides(args))
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    # Imported here so `--list-cameras` and `--help` don't need Qt.
    from PySide6.QtWidgets import QApplication

    from .ui.main_window import MainWindow

    app = QApplication(sys.argv[:1])
    app.setApplicationName("StrikeCount")
    window = MainWindow(cfg)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import pytest

from strikecount.app import args_to_overrides, build_parser
from strikecount.config import CONFIG_DIR, AppConfig, ConfigError, _build, deep_merge, load_config, load_yaml
from strikecount.session.clock import SessionClock


def test_default_yaml_matches_dataclass_defaults():
    # default.yaml documents the defaults; it must stay in sync with the code.
    assert _build(AppConfig, load_yaml(CONFIG_DIR / "default.yaml"), "config") == AppConfig()


def test_default_yaml_loads_every_section(tmp_path, monkeypatch):
    # Only default.yaml: a personal config/local.yaml must not change this test.
    from strikecount import config

    (tmp_path / "default.yaml").write_text((CONFIG_DIR / "default.yaml").read_text(encoding="utf-8"),
                                           encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    cfg = load_config()
    assert cfg.camera.width == 1280 and cfg.camera.fps == 30
    assert cfg.runtime.provider == "auto"
    assert cfg.pose.model == "auto" and cfg.pose.detector == "auto"


def test_overrides_and_extra_file(tmp_path):
    extra = tmp_path / "extra.yaml"
    extra.write_text("camera:\n  index: 3\npose:\n  keypoint_threshold: 0.5\n", encoding="utf-8")
    cfg = load_config(extra, {"runtime": {"provider": "cpu"}})
    assert cfg.camera.index == 3
    assert cfg.camera.width == 1280  # untouched keys keep their defaults
    assert cfg.pose.keypoint_threshold == 0.5
    assert cfg.runtime.provider == "cpu"


def test_unknown_key_is_rejected_with_a_helpful_message():
    with pytest.raises(ConfigError, match="camra"):
        load_config(overrides={"camra": {"index": 1}})
    with pytest.raises(ConfigError, match="widht"):
        load_config(overrides={"camera": {"widht": 640}})


def test_wrong_types_are_rejected():
    with pytest.raises(ConfigError):
        load_config(overrides={"camera": {"width": "wide"}})
    with pytest.raises(ConfigError):
        load_config(overrides={"ui": {"show_skeleton": "yes"}})
    # ints are fine where floats are expected
    assert load_config(overrides={"pose": {"keypoint_threshold": 1}}).pose.keypoint_threshold == 1.0


def test_deep_merge():
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}


def test_cli_overrides():
    args = build_parser().parse_args(["--camera", "2", "--provider", "cpu", "--mirror"])
    ov = args_to_overrides(args)
    assert ov["camera"] == {"index": 2, "source": None, "mirror": True}
    assert ov["runtime"] == {"provider": "cpu"}
    assert "pose" not in ov


def test_clock_start_pause_reset():
    t = [100.0]
    clock = SessionClock(now=lambda: t[0])
    assert clock.elapsed == 0 and not clock.running
    clock.start()
    t[0] = 110.0
    assert clock.elapsed == pytest.approx(10)
    clock.pause()
    t[0] = 200.0
    assert clock.elapsed == pytest.approx(10)  # paused time doesn't count
    assert clock.toggle() is True
    t[0] = 205.0
    assert clock.elapsed == pytest.approx(15)
    clock.reset()
    assert clock.elapsed == 0 and not clock.running


def test_clock_format():
    assert SessionClock.format(0) == "00:00"
    assert SessionClock.format(75.9) == "01:15"
    assert SessionClock.format(3725) == "1:02:05"

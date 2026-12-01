"""Configuration loading.

All tunable numbers live in ``config/default.yaml``. This module turns that
YAML into typed dataclasses so the rest of the code gets autocompletion and a
clear error if a key is misspelled.

Loading order (later wins):
1. ``config/default.yaml`` (committed, documented defaults)
2. ``config/local.yaml`` (optional, git-ignored, your personal overrides)
3. an explicit ``--config`` file passed on the command line
4. individual command-line flags such as ``--camera 1``
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# src/strikecount/config.py -> parents[2] is the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"


@dataclass
class CameraConfig:
    index: int = 0
    source: str | None = None
    backend: str = "auto"
    width: int = 1280
    height: int = 720
    fps: int = 30
    fourcc: str | None = "MJPG"
    mirror: bool = False


@dataclass
class RuntimeConfig:
    provider: str = "auto"  # auto | directml | cpu
    device_id: int = 0
    cpu_threads: int = 0


@dataclass
class PoseConfig:
    model: str = "auto"
    detector: str = "auto"
    detect_every: int = 15
    det_score_threshold: float = 0.5
    keypoint_threshold: float = 0.3
    track_lost_threshold: float = 0.35
    track_margin: float = 0.10
    track_margin_horizontal: float = 0.15


@dataclass
class StrikeConfig:
    # Distances are in torso lengths (mid-shoulder to mid-hip), speeds in torso
    # lengths per second, times in seconds. See config/default.yaml for what
    # each one does and which way to turn it.
    start_speed: float = 1.5
    min_event_travel: float = 0.15
    min_travel: float = 0.35
    min_reach: float = 0.40
    min_peak_speed: float = 2.0
    max_extend_time: float = 0.6
    max_downward: float = 0.5
    max_peak_y: float = 0.70
    max_arm_length: float = 1.5
    max_return: float = 0.5
    return_checks_upward: bool = True
    max_backward: float = 0.4
    facing_min_punches: int = 3
    uppercut_upward: float = 0.4
    raise_start_y: float = 0.8
    raise_max_reach: float = 0.45
    uppercut_min_reach: float = 0.3
    folded_upward_elbow_deg: float = 34.0
    bent_min_travel: float = 0.5
    min_open_elbow_deg: float = 100.0
    bent_arm_min_speed: float = 4.0
    reversal_drop: float = 0.06
    max_turn_deg: float = 100.0
    peak_hold: float = 0.12
    settle_speed: float = 0.6
    guard_max_elbow_deg: float = 120.0
    cooldown: float = 0.15
    both_hands_window: float = 0.1
    both_hands_hold: float = 0.15
    max_gap: float = 0.2
    anchor_time: float = 0.4
    straight_elbow_deg: float = 145.0
    filter_min_cutoff: float = 2.0
    filter_beta: float = 1.5


@dataclass
class BagConfig:
    # Heavy-bag mode (key 2): occlusion bridging, elbow backup, and impact-stop
    # evidence. See the "bag:" section of config/default.yaml for details.
    max_gap: float = 0.35
    use_elbow_backup: bool = True
    elbow_start_speed: float = 1.5
    elbow_min_travel: float = 0.35
    elbow_min_reach: float = 0.35
    elbow_min_speed: float = 2.8
    use_impact_stop: bool = True
    impact_min_speed: float = 3.3
    impact_min_decel: float = 40.0
    impact_stop_ratio: float = 0.45
    impact_min_travel: float = 0.22
    impact_min_reach: float = 0.26
    bent_min_travel: float = 0.5


@dataclass
class SparringConfig:
    # See the "sparring:" section of config/default.yaml for what each one does.
    detect_every: int = 5
    search_every: int = 3
    min_person_height: float = 0.5
    max_people: int = 4
    same_skeleton: float = 0.25
    separated_iou: float = 0.1
    colour_min_samples: int = 15
    colour_learn_rate: float = 0.05
    colour_margin: float = 0.12
    new_person_distance: float = 0.5
    confirm_frames: int = 3
    facing_timeout: float = 1.0


@dataclass
class RecordingConfig:
    keypoints: bool = True
    video_codec: str = "MJPG"
    video_queue_size: int = 4


@dataclass
class UIConfig:
    show_skeleton: bool = True
    show_boxes: bool = False
    show_perf: bool = True
    show_debug: bool = False


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    strikes: StrikeConfig = field(default_factory=StrikeConfig)
    bag: BagConfig = field(default_factory=BagConfig)
    sparring: SparringConfig = field(default_factory=SparringConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    ui: UIConfig = field(default_factory=UIConfig)


class ConfigError(ValueError):
    """Raised for unknown keys or values of the wrong type."""


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict where ``override`` is merged into ``base`` recursively."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _build(cls: type, data: dict[str, Any], path: str) -> Any:
    """Build dataclass ``cls`` from ``data``, rejecting unknown keys."""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"'{path}' should be a section (mapping), got {data!r}")
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ConfigError(
            f"Unknown config key(s) in '{path}': {sorted(unknown)}. "
            f"Valid keys: {sorted(known)}"
        )
    kwargs: dict[str, Any] = {}
    for name, f in known.items():
        if name not in data:
            continue
        value = data[name]
        default = f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default
        if dataclasses.is_dataclass(default):
            kwargs[name] = _build(type(default), value, f"{path}.{name}")
        else:
            kwargs[name] = _coerce(value, default, f"{path}.{name}")
    return cls(**kwargs)


def _coerce(value: Any, default: Any, path: str) -> Any:
    """Light type checking: ints may be given where floats are expected, etc."""
    if value is None or default is None:
        return value
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ConfigError(f"'{path}' must be true/false, got {value!r}")
        return value
    if isinstance(default, float) and isinstance(value, (int, float)):
        return float(value)
    if isinstance(default, int) and isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(default, str) and isinstance(value, str):
        return value
    raise ConfigError(f"'{path}' has the wrong type: expected {type(default).__name__}, got {value!r}")


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return data


def parse_override_value(text: str) -> Any:
    """Parse a CLI override value such as '0.35', '3', 'false', or 'cpu'."""
    raw = text.strip()
    low = raw.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    try:
        if "." not in raw and "e" not in low:
            return int(raw)
        return float(raw)
    except ValueError:
        return raw


def overrides_from_pairs(pairs: dict[str, Any], default_section: str = "strikes") -> dict[str, dict[str, Any]]:
    """Turn flat keys ('min_reach', 'sparring.facing_timeout') into nested config override dicts."""
    out: dict[str, dict[str, Any]] = {}
    for key, value in pairs.items():
        if "." in key:
            section, _, name = key.partition(".")
        else:
            section, name = default_section, key
        out.setdefault(section.strip(), {})[name.strip()] = value
    return out


def load_config(extra_file: str | Path | None = None, overrides: dict[str, Any] | None = None) -> AppConfig:
    """Load default.yaml, then local.yaml, then ``extra_file``, then ``overrides``."""
    merged: dict[str, Any] = {}
    for candidate in (CONFIG_DIR / "default.yaml", CONFIG_DIR / "local.yaml"):
        if candidate.exists():
            merged = deep_merge(merged, load_yaml(candidate))
    if extra_file is not None:
        merged = deep_merge(merged, load_yaml(Path(extra_file)))
    if overrides:
        merged = deep_merge(merged, overrides)
    return _build(AppConfig, merged, "config")

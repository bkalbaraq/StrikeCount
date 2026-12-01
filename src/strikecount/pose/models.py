"""Catalogue of the pretrained ONNX models StrikeCount can use.

All of these were trained in PyTorch by OpenMMLab (MMPose / MMDetection) and
exported to ONNX by them with MMDeploy. We download those official exports
instead of re-exporting them ourselves, because re-exporting needs the
mmcv/mmdeploy toolchain, which is fragile on Windows with current PyTorch.

Licence: Apache-2.0 (see THIRD_PARTY_LICENSES.md).

``input_size`` is (width, height) of the network input.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..config import MODELS_DIR

OPENMMLAB_PREFIX = "https://download.openmmlab.com/mmpose/v1/projects/"
# Hugging Face mirror of the same files, maintained by the rtmlib author.
# Used automatically if the OpenMMLab server is unreachable.
HF_MIRROR_PREFIX = "https://huggingface.co/Tau-J/RTMPose/resolve/main/"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: str  # "pose" (top-down, needs boxes), "detector", or "multipose" (one-stage)
    url: str
    input_size: tuple[int, int]  # (width, height)
    description: str

    @property
    def filename(self) -> str:
        return f"{self.name}.onnx"

    @property
    def path(self) -> Path:
        return MODELS_DIR / self.filename

    @property
    def mirror_url(self) -> str | None:
        if self.url.startswith(OPENMMLAB_PREFIX):
            return HF_MIRROR_PREFIX + self.url[len(OPENMMLAB_PREFIX):]
        return None


_SDK = OPENMMLAB_PREFIX + "rtmposev1/onnx_sdk/"

CATALOGUE: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in [
        # --- Top-down pose models (17 COCO keypoints, trained on 7 public
        #     body datasets, which makes them more robust to unusual poses) ---
        ModelSpec(
            "rtmpose-s", "pose",
            _SDK + "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
            (192, 256), "RTMPose-s 256x192: fastest, least precise",
        ),
        ModelSpec(
            "rtmpose-m", "pose",
            _SDK + "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
            (192, 256), "RTMPose-m 256x192: default, good balance",
        ),
        ModelSpec(
            "rtmpose-l", "pose",
            _SDK + "rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18fc_20230504.zip",
            (192, 256), "RTMPose-l 256x192: more accurate, ~2x the compute of m",
        ),
        ModelSpec(
            "rtmpose-m-384", "pose",
            _SDK + "rtmpose-m_simcc-body7_pt-body7_420e-384x288-65e718c4_20230504.zip",
            (288, 384), "RTMPose-m 384x288: higher resolution crop, finer wrists",
        ),
        # --- Person detectors (YOLOX, trained on COCO + Human-Art) ---
        ModelSpec(
            "yolox-tiny", "detector",
            _SDK + "yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
            (416, 416), "YOLOX-tiny 416: light person detector",
        ),
        ModelSpec(
            "yolox-m", "detector",
            _SDK + "yolox_m_8xb8-300e_humanart-c2c7a14a.zip",
            (640, 640), "YOLOX-m 640: stronger detector, better with occlusion",
        ),
        # --- One-stage multi-person pose (measured as an option for sparring) ---
        ModelSpec(
            "rtmo-s", "multipose",
            OPENMMLAB_PREFIX + "rtmo/onnx_sdk/rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.zip",
            (640, 640), "RTMO-s 640: all people in one pass",
        ),
        ModelSpec(
            "rtmo-m", "multipose",
            OPENMMLAB_PREFIX + "rtmo/onnx_sdk/rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.zip",
            (640, 640), "RTMO-m 640: all people in one pass, more accurate",
        ),
    ]
}

# "auto" model choice, picked from benchmark results on the RX 6700 desktop
# (scripts/benchmark.py):
#   GPU: rtmpose-l + yolox-m    = 4.9 ms/frame  (lots of headroom at 30 FPS)
#   CPU: rtmpose-l + yolox-m    = 41.7 ms/frame (too slow for 30 FPS)
#        rtmpose-m + yolox-tiny = 15.9 ms/frame (fine)
# So: the bigger, more accurate models on the GPU, the smaller ones on the CPU.
AUTO_CHOICES = {
    "pose": {"gpu": "rtmpose-l", "cpu": "rtmpose-m"},
    "detector": {"gpu": "yolox-m", "cpu": "yolox-tiny"},
}

# What `scripts/download_models.py` fetches when run without arguments:
# everything "auto" may pick.
DEFAULT_DOWNLOADS = ["rtmpose-l", "rtmpose-m", "yolox-m", "yolox-tiny"]


def get_spec(name: str, kind: str | None = None) -> ModelSpec:
    try:
        spec = CATALOGUE[name]
    except KeyError:
        raise KeyError(f"Unknown model '{name}'. Known models: {sorted(CATALOGUE)}") from None
    if kind is not None and spec.kind != kind:
        raise ValueError(f"Model '{name}' is a {spec.kind} model, but a {kind} model was expected")
    return spec


def resolve_model(name: str, kind: str, on_gpu: bool) -> str:
    """Turn "auto" into a concrete model name for the device we will run on.

    If the preferred model hasn't been downloaded but the other "auto" choice
    has, use that one instead of failing.
    """
    if name != "auto":
        return name
    choices = AUTO_CHOICES[kind]
    preferred = choices["gpu" if on_gpu else "cpu"]
    other = choices["cpu" if on_gpu else "gpu"]
    if not CATALOGUE[preferred].path.exists() and CATALOGUE[other].path.exists():
        return other
    return preferred


def require_model_file(spec: ModelSpec) -> Path:
    """Return the local path of a model, or raise a friendly error if missing."""
    if not spec.path.exists():
        raise FileNotFoundError(
            f"Model file not found: {spec.path}\n"
            f"Download it with:  python scripts/download_models.py {spec.name}"
        )
    return spec.path

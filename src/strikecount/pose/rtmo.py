"""RTMO one-stage multi-person pose model (ONNX).

Unlike RTMPose, RTMO needs no separate person detector: the whole frame goes
in and boxes + keypoints for everyone come out in one pass. It was measured as
an option for sparring mode; currently only the benchmark uses it.

Input: BGR 0-255, letter-boxed to 640x640 with grey (114) padding, NCHW
float32. Outputs: ``dets (1, N, 5)`` and ``keypoints (1, N, 17, 3)`` where
the last axis is (x, y, score) in network-input pixels.
"""

from __future__ import annotations

import numpy as np

from .detector import letterbox, nms
from .models import ModelSpec, get_spec, require_model_file
from .runtime import RuntimeInfo, Timer, create_session


class RTMOEstimator:
    def __init__(self, spec: ModelSpec | str, provider: str = "auto", device_id: int = 0,
                 cpu_threads: int = 0, score_threshold: float = 0.5, nms_threshold: float = 0.45):
        self.spec = get_spec(spec, "multipose") if isinstance(spec, str) else spec
        self.input_wh = self.spec.input_size
        self.session, self.runtime = create_session(
            require_model_file(self.spec), provider, device_id, cpu_threads,
            input_hw=(self.input_wh[1], self.input_wh[0]),
        )
        self.input_name = self.session.get_inputs()[0].name
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold

    @property
    def runtime_info(self) -> RuntimeInfo:
        return self.runtime

    def __call__(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Returns boxes (N, 4), keypoints (N, 17, 2), keypoint scores (N, 17), ms."""
        with Timer() as t:
            img, ratio = letterbox(frame_bgr, self.input_wh)
            blob = np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32)
            dets, kpts = self.session.run(None, {self.input_name: blob})[:2]
            boxes, box_scores = dets[0, :, :4] / ratio, dets[0, :, 4]
            keep = box_scores >= self.score_threshold
            idx = np.flatnonzero(keep)
            order = nms(boxes[idx], box_scores[idx], self.nms_threshold)
            idx = idx[order]
            points = kpts[0, idx, :, :2] / ratio
            scores = kpts[0, idx, :, 2]
        return boxes[idx].astype(np.float32), points.astype(np.float32), scores.astype(np.float32), t.ms

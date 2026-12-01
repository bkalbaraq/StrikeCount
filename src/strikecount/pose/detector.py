"""YOLOX person detector (ONNX).

RTMPose is a *top-down* model: it estimates the keypoints of one person
inside a box you give it. This detector supplies those boxes.

Input expected by the OpenMMLab YOLOX export: a BGR image, values 0-255 (no
mean/std normalisation), letter-boxed into the network size with grey (114)
padding on the right/bottom, NCHW float32.

Pre/post-processing follows rtmlib and MMDetection (Apache-2.0); see
THIRD_PARTY_LICENSES.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .models import ModelSpec, get_spec, require_model_file
from .runtime import RuntimeInfo, Timer, create_session


@dataclass
class Detections:
    boxes: np.ndarray  # (N, 4) float32, x1 y1 x2 y2 in image pixels
    scores: np.ndarray  # (N,) float32
    ms: float = 0.0  # inference time incl. pre/post-processing


def letterbox(img: np.ndarray, size_wh: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Resize keeping aspect ratio and pad to ``size_wh``. Returns (image, ratio)."""
    w, h = size_wh
    ratio = min(w / img.shape[1], h / img.shape[0])
    new_w, new_h = int(round(img.shape[1] * ratio)), int(round(img.shape[0] * ratio))
    padded = np.full((h, w, 3), 114, dtype=np.uint8)
    padded[:new_h, :new_w] = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return padded, ratio


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Plain non-maximum suppression; returns indices to keep, best first."""
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def decode_raw_yolox(raw: np.ndarray, input_wh: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Decode a YOLOX head exported *without* NMS: (1, A, 5 + classes) -> boxes, person scores."""
    w, h = input_wh
    grids, strides = [], []
    for stride in (8, 16, 32):
        xv, yv = np.meshgrid(np.arange(w // stride), np.arange(h // stride))
        grid = np.stack((xv, yv), 2).reshape(-1, 2)
        grids.append(grid)
        strides.append(np.full((grid.shape[0], 1), stride))
    grid = np.concatenate(grids)
    stride = np.concatenate(strides)
    pred = raw[0]
    xy = (pred[:, :2] + grid) * stride
    wh = np.exp(pred[:, 2:4]) * stride
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], axis=1)
    scores = pred[:, 4] * pred[:, 5]  # objectness * "person" class score
    return boxes, scores


class PersonDetector:
    def __init__(self, spec: ModelSpec | str, provider: str = "auto", device_id: int = 0,
                 cpu_threads: int = 0, score_threshold: float = 0.5, nms_threshold: float = 0.45):
        self.spec = get_spec(spec, "detector") if isinstance(spec, str) else spec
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

    def __call__(self, frame_bgr: np.ndarray) -> Detections:
        with Timer() as t:
            img, ratio = letterbox(frame_bgr, self.input_wh)
            blob = np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32)
            outputs = self.session.run(None, {self.input_name: blob})
            boxes, scores = self._postprocess(outputs, ratio, frame_bgr.shape)
        return Detections(boxes, scores, t.ms)

    def _postprocess(self, outputs: list[np.ndarray], ratio: float,
                     shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        first = outputs[0]
        if first.ndim == 3 and first.shape[-1] == 5:
            # MMDeploy "end2end" export: NMS is inside the model.
            # outputs = [dets (1, N, 5) = x1 y1 x2 y2 score, labels (1, N)]
            boxes, scores = first[0, :, :4], first[0, :, 4]
            if len(outputs) > 1:
                labels = outputs[1].reshape(-1)
                person = labels == 0
                boxes, scores = boxes[person], scores[person]
            keep = scores >= self.score_threshold
            boxes, scores = boxes[keep], scores[keep]
        else:
            boxes, scores = decode_raw_yolox(first, self.input_wh)
            keep = scores >= self.score_threshold
            boxes, scores = boxes[keep], scores[keep]
            idx = nms(boxes, scores, self.nms_threshold)
            boxes, scores = boxes[idx], scores[idx]
        boxes = boxes / ratio
        h, w = shape[:2]
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h - 1)
        valid = (boxes[:, 2] - boxes[:, 0] > 4) & (boxes[:, 3] - boxes[:, 1] > 4)
        order = np.argsort(-scores[valid])
        return boxes[valid][order].astype(np.float32), scores[valid][order].astype(np.float32)

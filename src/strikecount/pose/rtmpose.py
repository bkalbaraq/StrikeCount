"""RTMPose top-down pose estimator (ONNX).

Pipeline for each person box:

1. Enlarge the box by 25 % and widen/heighten it to the network's aspect
   ratio (192:256), so the crop isn't squashed.
2. Cut that region out of the frame and resize it to 192x256 with one affine
   warp, convert BGR -> RGB and normalise with the ImageNet mean/std (this is
   how the model was trained).
3. The network outputs "SimCC" vectors: for every keypoint, one 1-D score
   vector along x (384 bins = 2 bins per input pixel) and one along y.
   The keypoint is at the arg-max of each vector; the peak height is the
   confidence.
4. Map the crop coordinates back to the original frame.

Pre/post-processing follows rtmlib and MMPose (Apache-2.0); see
THIRD_PARTY_LICENSES.md.
"""

from __future__ import annotations

import cv2
import numpy as np

from .models import ModelSpec, get_spec, require_model_file
from .runtime import RuntimeInfo, Timer, create_session

MEAN_RGB = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD_RGB = np.array([58.395, 57.12, 57.375], dtype=np.float32)
BOX_PADDING = 1.25  # same padding RTMPose was trained with


def box_to_center_scale(box: np.ndarray, aspect_wh: float,
                        padding: float = BOX_PADDING) -> tuple[np.ndarray, np.ndarray]:
    """xyxy box -> (center (x, y), size (w, h)) padded and fixed to ``aspect_wh`` = w / h."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)
    w, h = (x2 - x1) * padding, (y2 - y1) * padding
    if w > h * aspect_wh:
        h = w / aspect_wh
    else:
        w = h * aspect_wh
    return center, np.array([w, h], dtype=np.float32)


def crop_matrix(center: np.ndarray, scale: np.ndarray, out_wh: tuple[int, int]) -> np.ndarray:
    """2x3 affine matrix mapping the (center, scale) region to an ``out_wh`` image."""
    sx = out_wh[0] / scale[0]
    sy = out_wh[1] / scale[1]
    return np.array([
        [sx, 0.0, -(center[0] - scale[0] / 2) * sx],
        [0.0, sy, -(center[1] - scale[1] / 2) * sy],
    ], dtype=np.float32)


def decode_simcc(simcc_x: np.ndarray, simcc_y: np.ndarray, split_ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """SimCC vectors (N, K, Wx), (N, K, Wy) -> locations (N, K, 2) in input pixels, scores (N, K)."""
    x_locs = simcc_x.argmax(axis=-1).astype(np.float32)
    y_locs = simcc_y.argmax(axis=-1).astype(np.float32)
    # MMPose takes the smaller of the two peak heights as the confidence:
    # a keypoint is only as certain as its least certain axis.
    scores = np.minimum(simcc_x.max(axis=-1), simcc_y.max(axis=-1))
    locs = np.stack([x_locs, y_locs], axis=-1) / split_ratio
    return locs, scores.astype(np.float32)


class RTMPoseEstimator:
    def __init__(self, spec: ModelSpec | str, provider: str = "auto", device_id: int = 0, cpu_threads: int = 0):
        self.spec = get_spec(spec, "pose") if isinstance(spec, str) else spec
        self.input_wh = self.spec.input_size
        self.session, self.runtime = create_session(
            require_model_file(self.spec), provider, device_id, cpu_threads,
            input_hw=(self.input_wh[1], self.input_wh[0]),
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        # Trust the file over the catalogue if the model declares a fixed size.
        if isinstance(inp.shape[2], int) and isinstance(inp.shape[3], int):
            self.input_wh = (inp.shape[3], inp.shape[2])
        self.aspect = self.input_wh[0] / self.input_wh[1]

    @property
    def runtime_info(self) -> RuntimeInfo:
        return self.runtime

    def preprocess(self, frame_bgr: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        center, scale = box_to_center_scale(box, self.aspect)
        mat = crop_matrix(center, scale, self.input_wh)
        crop = cv2.warpAffine(frame_bgr, mat, self.input_wh, flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        rgb = crop[:, :, ::-1].astype(np.float32)
        blob = ((rgb - MEAN_RGB) / STD_RGB).transpose(2, 0, 1)[None]
        return np.ascontiguousarray(blob, dtype=np.float32), center, scale

    def postprocess(self, outputs: list[np.ndarray], center: np.ndarray,
                    scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        simcc_x, simcc_y = outputs[0], outputs[1]
        split_ratio = simcc_x.shape[-1] / self.input_wh[0]
        locs, scores = decode_simcc(simcc_x, simcc_y, split_ratio)
        # Crop pixels -> frame pixels (inverse of crop_matrix).
        kpts = locs[0] / np.array(self.input_wh, dtype=np.float32) * scale + center - scale / 2
        return kpts.astype(np.float32), scores[0]

    def __call__(self, frame_bgr: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Estimate keypoints for each box.

        Returns ``keypoints (N, 17, 2)``, ``scores (N, 17)`` and the total time in ms.
        """
        all_kpts, all_scores = [], []
        with Timer() as t:
            for box in boxes:
                blob, center, scale = self.preprocess(frame_bgr, box)
                outputs = self.session.run(None, {self.input_name: blob})
                kpts, scores = self.postprocess(outputs, center, scale)
                all_kpts.append(kpts)
                all_scores.append(scores)
        if not all_kpts:
            return np.zeros((0, 17, 2), np.float32), np.zeros((0, 17), np.float32), t.ms
        return np.stack(all_kpts), np.stack(all_scores), t.ms

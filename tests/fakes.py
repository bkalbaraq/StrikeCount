"""Tiny fake ONNX models with the same inputs/outputs as the real ones.

The real RTMPose/YOLOX files are ~10-100 MB downloads, so the unit tests use
these stand-ins instead. They let us test everything around the networks:
pre-processing, coordinate maths, ONNX Runtime plumbing and the pipelines.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# A plausible orthodox guard pose inside a 192x256 crop (x, y), COCO order.
GUARD_POSE_CROP = np.array([
    [96, 60], [100, 55], [92, 55], [104, 58], [88, 58],      # face
    [118, 95], [74, 95],                                      # shoulders (L, R)
    [128, 120], [64, 122],                                    # elbows
    [110, 70], [84, 72],                                      # wrists (gloves up)
    [110, 160], [82, 160],                                    # hips
    [116, 200], [78, 200],                                    # knees
    [118, 240], [76, 240],                                    # ankles
], dtype=np.float32)


def _save(graph: onnx.GraphProto, path: Path) -> Path:
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _zero_from_input(name: str, out: str, nodes: list) -> None:
    """out = 0 * mean(input): a scalar that depends on the input, so ORT can't fold the graph away."""
    nodes.append(helper.make_node("ReduceMean", [name], [f"{out}_m"], keepdims=0))
    nodes.append(helper.make_node("Mul", [f"{out}_m", "zero"], [out]))


def make_fake_rtmpose(path: Path, keypoints_crop: np.ndarray = GUARD_POSE_CROP, score: float = 0.9,
                      input_wh: tuple[int, int] = (192, 256), batch_dim: str = "batch") -> Path:
    """Fake RTMPose: ignores the image and always 'finds' ``keypoints_crop`` (crop pixels)."""
    w, h = input_wh
    sx = np.full((1, 17, w * 2), 0.01, np.float32)
    sy = np.full((1, 17, h * 2), 0.01, np.float32)
    for k, (x, y) in enumerate(keypoints_crop):
        sx[0, k, int(round(x * 2))] = score
        sy[0, k, int(round(y * 2))] = score
    nodes: list = []
    _zero_from_input("input", "z", nodes)
    nodes += [helper.make_node("Add", ["sx_const", "z"], ["simcc_x"]),
              helper.make_node("Add", ["sy_const", "z"], ["simcc_y"])]
    graph = helper.make_graph(
        nodes, "fake_rtmpose",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch_dim, 3, h, w])],
        [helper.make_tensor_value_info("simcc_x", TensorProto.FLOAT, [1, 17, w * 2]),
         helper.make_tensor_value_info("simcc_y", TensorProto.FLOAT, [1, 17, h * 2])],
        initializer=[numpy_helper.from_array(sx, "sx_const"), numpy_helper.from_array(sy, "sy_const"),
                     numpy_helper.from_array(np.array(0.0, np.float32), "zero")],
    )
    return _save(graph, path)


def make_fake_yolox(path: Path, dets_input_px: np.ndarray, input_wh: tuple[int, int] = (416, 416)) -> Path:
    """Fake YOLOX 'end2end' export: always returns ``dets_input_px`` (N, 5) in network-input pixels."""
    w, h = input_wh
    dets = dets_input_px.astype(np.float32)[None]
    labels = np.zeros((1, dets.shape[1]), np.int64)
    nodes: list = []
    _zero_from_input("input", "z", nodes)
    nodes += [helper.make_node("Add", ["dets_const", "z"], ["dets"]),
              helper.make_node("Identity", ["labels_const"], ["labels"])]
    graph = helper.make_graph(
        nodes, "fake_yolox",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, h, w])],
        [helper.make_tensor_value_info("dets", TensorProto.FLOAT, list(dets.shape)),
         helper.make_tensor_value_info("labels", TensorProto.INT64, list(labels.shape))],
        initializer=[numpy_helper.from_array(dets, "dets_const"), numpy_helper.from_array(labels, "labels_const"),
                     numpy_helper.from_array(np.array(0.0, np.float32), "zero")],
    )
    return _save(graph, path)


def make_fake_rtmo(path: Path, dets_input_px: np.ndarray, kpts_input_px: np.ndarray) -> Path:
    """Fake RTMO: dets (1, N, 5) and keypoints (1, N, 17, 3) in network-input pixels."""
    dets = dets_input_px.astype(np.float32)[None]
    kpts = kpts_input_px.astype(np.float32)[None]
    nodes: list = []
    _zero_from_input("input", "z", nodes)
    nodes += [helper.make_node("Add", ["dets_const", "z"], ["dets"]),
              helper.make_node("Add", ["kpts_const", "z"], ["keypoints"])]
    graph = helper.make_graph(
        nodes, "fake_rtmo",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 640, 640])],
        [helper.make_tensor_value_info("dets", TensorProto.FLOAT, list(dets.shape)),
         helper.make_tensor_value_info("keypoints", TensorProto.FLOAT, list(kpts.shape))],
        initializer=[numpy_helper.from_array(dets, "dets_const"), numpy_helper.from_array(kpts, "kpts_const"),
                     numpy_helper.from_array(np.array(0.0, np.float32), "zero")],
    )
    return _save(graph, path)

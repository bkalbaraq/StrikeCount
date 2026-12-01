from __future__ import annotations

import numpy as np
import pytest

from fakes import GUARD_POSE_CROP, make_fake_rtmo, make_fake_rtmpose
from strikecount.config import PoseConfig, RuntimeConfig
from strikecount.pose import runtime
from strikecount.pose.cropping import box_from_keypoints, iou, pick_person
from strikecount.pose.detector import PersonDetector, letterbox, nms
from strikecount.pose.keypoints import FLIP_INDEX, KP, NUM_KEYPOINTS, SKELETON
from strikecount.pose.models import AUTO_CHOICES, CATALOGUE, get_spec, resolve_model
from strikecount.pose.pipeline import SinglePersonPipeline
from strikecount.pose.rtmo import RTMOEstimator
from strikecount.pose.rtmpose import RTMPoseEstimator, box_to_center_scale, crop_matrix, decode_simcc

FRAME = np.zeros((720, 1280, 3), np.uint8)


# ---------------------------------------------------------------- keypoints / catalogue
def test_flip_index_swaps_left_and_right():
    assert len(FLIP_INDEX) == NUM_KEYPOINTS
    assert FLIP_INDEX[KP.LEFT_WRIST] == KP.RIGHT_WRIST
    assert FLIP_INDEX[KP.NOSE] == KP.NOSE
    assert sorted(FLIP_INDEX) == list(range(NUM_KEYPOINTS))
    assert all(0 <= a < 17 and 0 <= b < 17 for a, b in SKELETON)


def test_catalogue_specs_are_consistent():
    for name, spec in CATALOGUE.items():
        assert spec.name == name
        assert spec.kind in {"pose", "detector", "multipose"}
        assert spec.url.endswith(".zip")
        assert spec.mirror_url and spec.mirror_url.startswith("https://huggingface.co/")
    with pytest.raises(ValueError):
        get_spec("yolox-tiny", "pose")
    with pytest.raises(KeyError):
        get_spec("movenet")


# ---------------------------------------------------------------- RTMPose maths
def test_center_scale_keeps_model_aspect_ratio():
    center, scale = box_to_center_scale(np.array([100, 50, 300, 450]), aspect_wh=192 / 256)
    np.testing.assert_allclose(center, [200, 250])
    assert scale[0] / scale[1] == pytest.approx(192 / 256)
    assert scale[1] == pytest.approx(400 * 1.25)  # tall box: height padded by 25 %


def test_crop_matrix_maps_box_corners_to_crop_corners():
    center, scale = np.array([200.0, 250.0]), np.array([375.0, 500.0])
    m = crop_matrix(center, scale, (192, 256))
    top_left = m @ np.array([center[0] - scale[0] / 2, center[1] - scale[1] / 2, 1.0])
    bottom_right = m @ np.array([center[0] + scale[0] / 2, center[1] + scale[1] / 2, 1.0])
    np.testing.assert_allclose(top_left, [0, 0], atol=1e-4)
    np.testing.assert_allclose(bottom_right, [192, 256], atol=1e-3)


def test_decode_simcc_finds_peaks_and_uses_lower_axis_score():
    sx = np.zeros((1, 2, 384), np.float32)
    sy = np.zeros((1, 2, 512), np.float32)
    sx[0, 0, 100], sy[0, 0, 300] = 0.9, 0.6
    sx[0, 1, 383], sy[0, 1, 0] = 0.8, 0.8
    locs, scores = decode_simcc(sx, sy, split_ratio=2.0)
    np.testing.assert_allclose(locs[0, 0], [50, 150])
    np.testing.assert_allclose(locs[0, 1], [191.5, 0])
    np.testing.assert_allclose(scores[0], [0.6, 0.8])


def test_rtmpose_maps_crop_keypoints_back_to_the_frame(fake_models):
    est = RTMPoseEstimator("rtmpose-m", provider="cpu")
    assert est.input_wh == (192, 256)

    box = np.array([480, 80, 800, 680], np.float32)
    kpts, scores, ms = est(FRAME, box[None])
    assert kpts.shape == (1, 17, 2) and scores.shape == (1, 17)
    assert ms > 0
    # Expected: crop px / input size * scale + center - scale / 2
    center, scale = box_to_center_scale(box, 192 / 256)
    expected = GUARD_POSE_CROP / np.array([192, 256]) * scale + center - scale / 2
    np.testing.assert_allclose(kpts[0], expected, atol=scale[0] / 192)  # within half a SimCC bin
    np.testing.assert_allclose(scores[0], 0.9, atol=1e-5)
    # Sanity: the left shoulder is to the right of the right shoulder in the picture
    # (the boxer faces the camera), and wrists are above elbows (guard up).
    assert kpts[0, KP.LEFT_SHOULDER, 0] > kpts[0, KP.RIGHT_SHOULDER, 0]
    assert kpts[0, KP.LEFT_WRIST, 1] < kpts[0, KP.LEFT_ELBOW, 1]


def test_rtmpose_without_boxes_returns_empty(fake_models):
    est = RTMPoseEstimator("rtmpose-m", provider="cpu")
    kpts, scores, _ = est(FRAME, np.zeros((0, 4), np.float32))
    assert kpts.shape == (0, 17, 2) and scores.shape == (0, 17)


# ---------------------------------------------------------------- detector
def test_letterbox_pads_bottom_right():
    img = np.full((720, 1280, 3), 200, np.uint8)
    out, ratio = letterbox(img, (416, 416))
    assert out.shape == (416, 416, 3)
    assert ratio == pytest.approx(0.325)
    assert out[0, 0, 0] == 200 and out[-1, -1, 0] == 114


def test_nms_removes_overlapping_boxes():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105], [200, 200, 300, 300]], np.float32)
    scores = np.array([0.9, 0.8, 0.7], np.float32)
    assert nms(boxes, scores, 0.45) == [0, 2]


def test_detector_scales_boxes_back_to_frame(fake_models):
    det = PersonDetector("yolox-tiny", provider="cpu")
    out = det(FRAME)
    assert out.boxes.shape == (1, 4)
    np.testing.assert_allclose(out.boxes[0], [480, 80, 800, 680], atol=1.0)
    assert out.scores[0] == pytest.approx(0.92)


def test_detector_score_threshold(fake_models):
    det = PersonDetector("yolox-tiny", provider="cpu", score_threshold=0.95)
    assert len(det(FRAME).boxes) == 0


# ---------------------------------------------------------------- RTMO
def test_rtmo_scales_boxes_and_keypoints(tmp_path, monkeypatch):
    from strikecount.pose import models

    monkeypatch.setattr(models, "MODELS_DIR", tmp_path)
    kpts = np.zeros((2, 17, 3), np.float32)
    kpts[0, :, :2], kpts[0, :, 2] = [100, 100], 0.9
    kpts[1, :, :2], kpts[1, :, 2] = [300, 200], 0.8
    dets = np.array([[50, 50, 150, 300, 0.9], [250, 60, 350, 320, 0.8]], np.float32)
    make_fake_rtmo(tmp_path / "rtmo-s.onnx", dets, kpts)
    est = RTMOEstimator("rtmo-s", provider="cpu")
    boxes, points, scores, _ = est(FRAME)  # ratio 640/1280 = 0.5
    assert boxes.shape == (2, 4)
    np.testing.assert_allclose(boxes[0], [100, 100, 300, 600])
    np.testing.assert_allclose(points[1, 0], [600, 400])
    np.testing.assert_allclose(scores[1], 0.8)


# ---------------------------------------------------------------- cropping
def test_iou():
    a = np.array([0, 0, 10, 10], np.float32)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, np.array([20, 20, 30, 30])) == 0.0
    assert iou(a, np.array([5, 0, 15, 10])) == pytest.approx(50 / 150)


def test_box_from_keypoints_adds_margins_and_needs_enough_points():
    kpts = np.array([[100, 100], [200, 300]] * 9, np.float32)[:17]
    scores = np.full(17, 0.9, np.float32)
    box = box_from_keypoints(kpts, scores, 0.3, 0.1, 0.2, (720, 1280))
    size = 200  # the larger side of the tight box
    np.testing.assert_allclose(box, [100 - 0.3 * size, 100 - 0.1 * size, 200 + 0.3 * size, 300 + 0.1 * size])
    scores[:14] = 0.0
    assert box_from_keypoints(kpts, scores, 0.3, 0.1, 0.2, (720, 1280)) is None


def test_box_from_keypoints_clips_to_frame():
    kpts = np.tile([[5.0, 5.0], [1270.0, 710.0]], (9, 1))[:17]
    box = box_from_keypoints(kpts, np.ones(17), 0.3, 0.5, 0.5, (720, 1280))
    np.testing.assert_allclose(box, [0, 0, 1279, 719])


def test_pick_person_prefers_previous_then_central_big_box():
    boxes = np.array([[0, 0, 100, 300], [500, 100, 780, 700], [1100, 0, 1200, 200]], np.float32)
    scores = np.array([0.95, 0.9, 0.95], np.float32)
    assert pick_person(boxes, scores, (720, 1280)) == 1
    assert pick_person(boxes, scores, (720, 1280), previous=np.array([1090, 0, 1210, 210])) == 2
    assert pick_person(np.zeros((0, 4)), np.zeros(0), (720, 1280)) is None


# ---------------------------------------------------------------- pipeline
def test_pipeline_detects_once_then_follows_keypoints(fake_models):
    cfg = PoseConfig(detect_every=5)
    pipe = SinglePersonPipeline(cfg, RuntimeConfig(provider="cpu"))
    first = pipe(FRAME)
    assert first.detector_ran and len(first.people) == 1
    np.testing.assert_allclose(first.people[0].box, [480, 80, 800, 680], atol=1.0)
    ran = [pipe(FRAME).detector_ran for _ in range(9)]
    # detect_every=5: the detector runs on frames 1, 6, 11, ...; frames in
    # between follow the keypoints. These are frames 2-10:
    assert ran == [False, False, False, False, True, False, False, False, False]
    assert pipe.box is not None


def test_pipeline_with_nobody_in_frame(tmp_path, monkeypatch):
    from fakes import make_fake_yolox
    from strikecount.pose import models

    monkeypatch.setattr(models, "MODELS_DIR", tmp_path)
    make_fake_rtmpose(tmp_path / "rtmpose-m.onnx")
    make_fake_yolox(tmp_path / "yolox-tiny.onnx", np.array([[10, 10, 50, 50, 0.2]]))  # below threshold
    pipe = SinglePersonPipeline(PoseConfig(), RuntimeConfig(provider="cpu"))
    result = pipe(FRAME)
    assert result.detector_ran and result.people == []
    assert pipe(FRAME).detector_ran  # keeps looking every frame while nobody is found


def test_pipeline_redetects_when_tracking_is_lost(tmp_path, monkeypatch):
    from fakes import make_fake_yolox
    from strikecount.pose import models

    monkeypatch.setattr(models, "MODELS_DIR", tmp_path)
    make_fake_rtmpose(tmp_path / "rtmpose-m.onnx", score=0.2)  # every keypoint low confidence
    make_fake_yolox(tmp_path / "yolox-tiny.onnx", np.array([[156.0, 26.0, 260.0, 221.0, 0.92]]))
    pipe = SinglePersonPipeline(PoseConfig(detect_every=100), RuntimeConfig(provider="cpu"))
    for _ in range(3):
        assert pipe(FRAME).detector_ran  # lost every time -> detector every frame
    assert pipe.box is None


# ---------------------------------------------------------------- runtime
def test_runtime_cpu_session_and_free_dims(tmp_path):
    path = make_fake_rtmpose(tmp_path / "pose.onnx", batch_dim="batch")
    dims = runtime.symbolic_input_dims(path)
    assert dims == {"batch": 0}
    assert runtime.free_dim_values({"batch": 0, "h": 2, "w": 3}, (256, 192)) == {"batch": 1, "h": 256, "w": 192}
    session, info = runtime.create_session(path, "cpu")
    assert info.provider == "CPU" and not info.fell_back
    assert session.get_providers() == ["CPUExecutionProvider"]


def test_runtime_auto_falls_back_to_cpu_without_directml(tmp_path):
    path = make_fake_rtmpose(tmp_path / "pose.onnx")
    _, info = runtime.create_session(path, "auto")
    if "DmlExecutionProvider" in __import__("onnxruntime").get_available_providers():
        pytest.skip("this machine really has DirectML")
    assert info.provider == "CPU" and info.fell_back and info.reason
    assert "CPU" in info.label


def test_runtime_rejects_unknown_provider(tmp_path):
    path = make_fake_rtmpose(tmp_path / "pose.onnx")
    with pytest.raises(ValueError):
        runtime.create_session(path, "cuda")


def test_missing_model_gives_download_hint(tmp_path, monkeypatch):
    from strikecount.pose import models

    monkeypatch.setattr(models, "MODELS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="download_models.py rtmpose-m"):
        RTMPoseEstimator("rtmpose-m", provider="cpu")


def test_periodic_detection_keeps_a_good_crop_and_fixes_a_drifted_one(fake_models):
    pipe = SinglePersonPipeline(PoseConfig(detect_every=3), RuntimeConfig(provider="cpu"))
    runs = [pipe(FRAME).detector_ran for _ in range(4)]
    assert runs == [True, False, False, True]  # frame 4: periodic check
    # The crop agreed with the detection, so the keypoint-based crop was kept
    # (it is wider than the detector box because of the side margins).
    assert pipe.box[2] - pipe.box[0] > 800 - 480
    # Simulate a crop that drifted onto the wrong part of the frame.
    pipe.box = np.array([0, 0, 200, 200], np.float32)
    assert not pipe(FRAME).detector_ran  # frame 5
    assert not pipe(FRAME).detector_ran  # frame 6
    r = pipe(FRAME)  # frame 7: periodic check disagrees with the drifted crop -> switch
    assert r.detector_ran
    np.testing.assert_allclose(r.people[0].box, [480, 80, 800, 680], atol=1.0)


# ---------------------------------------------------------------- auto model choice
def test_auto_choices_exist_in_catalogue():
    for kind, choices in AUTO_CHOICES.items():
        for name in choices.values():
            assert CATALOGUE[name].kind == kind


def test_resolve_model_by_device_and_availability(tmp_path, monkeypatch):
    from strikecount.pose import models

    monkeypatch.setattr(models, "MODELS_DIR", tmp_path)
    assert resolve_model("rtmpose-s", "pose", on_gpu=True) == "rtmpose-s"  # explicit names pass through
    # Nothing downloaded: report the preferred model (the error message will say what to download)
    assert resolve_model("auto", "pose", on_gpu=True) == "rtmpose-l"
    assert resolve_model("auto", "pose", on_gpu=False) == "rtmpose-m"
    # Only the CPU choice downloaded: the GPU uses it rather than failing
    (tmp_path / "rtmpose-m.onnx").write_bytes(b"x")
    assert resolve_model("auto", "pose", on_gpu=True) == "rtmpose-m"
    assert resolve_model("auto", "detector", on_gpu=False) == "yolox-tiny"


def test_pipeline_auto_on_cpu_uses_the_small_models(fake_models):
    pipe = SinglePersonPipeline(PoseConfig(model="auto", detector="auto"), RuntimeConfig(provider="cpu"))
    assert pipe.model_names == ("rtmpose-m", "yolox-tiny")

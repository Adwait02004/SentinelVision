"""Unit tests for letterbox preprocessing, YOLO postprocessing, and synthetic detector."""

import numpy as np

from sentinel_vision.inference.base import (
    letterbox,
    nms_boxes,
    postprocess_yolo_output,
    preprocess_bgr,
)
from sentinel_vision.inference.mock_engine import SyntheticSceneDetector
from sentinel_vision.pipeline import _draw_synthetic_frame


def test_letterbox_preserves_aspect_and_target_shape():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    padded, scale, pad = letterbox(img, new_shape=640)
    assert padded.shape == (640, 640, 3)
    assert abs(scale - 0.5) < 1e-6
    assert pad == (0.0, 140.0)


def test_preprocess_tensor_shape_and_range():
    img = np.full((360, 640, 3), 255, dtype=np.uint8)
    tensor, _, _ = preprocess_bgr(img, input_size=640)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0


def test_nms_and_postprocess_yolo_raw_tensor():
    # Synthetic raw YOLO output shape (1, 84, 3) in 640x640 letterboxed space
    raw = np.zeros((1, 84, 3), dtype=np.float32)
    # Two overlapping car detections (class 2) and one person (class 0)
    raw[0, :4, 0] = [320.0, 320.0, 100.0, 80.0]
    raw[0, 4 + 2, 0] = 0.92
    raw[0, :4, 1] = [324.0, 322.0, 100.0, 80.0]
    raw[0, 4 + 2, 1] = 0.75
    raw[0, :4, 2] = [120.0, 200.0, 40.0, 90.0]
    raw[0, 4 + 0, 2] = 0.85

    dets = postprocess_yolo_output(
        raw,
        orig_shape=(640, 640),
        scale=1.0,
        pad=(0.0, 0.0),
        conf_threshold=0.4,
        iou_threshold=0.45,
    )
    assert len(dets) == 2
    classes = {d.class_name for d in dets}
    assert classes == {"car", "person"}

    kept = nms_boxes(
        np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32),
        np.array([0.9, 0.7], dtype=np.float32),
        iou_threshold=0.5,
    )
    assert kept == [0]


def test_synthetic_scene_detector_finds_objects():
    frame = _draw_synthetic_frame(frame_idx=40)
    det = SyntheticSceneDetector()
    res = det.predict(frame)
    assert len(res.detections) >= 3
    names = {d.class_name for d in res.detections}
    assert "car" in names

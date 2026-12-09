"""Inference engine abstractions and shared pre/post-processing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from sentinel_vision.schemas import Detection, EngineBackend

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


@dataclass(slots=True)
class InferenceResult:
    detections: list[Detection]
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float


class InferenceEngine(Protocol):
    """Unified interface for PyTorch, ONNX Runtime, and synthetic detectors."""

    backend: EngineBackend
    class_names: tuple[str, ...]

    def predict(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> InferenceResult: ...


def letterbox(
    image: np.ndarray,
    new_shape: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad image while preserving aspect ratio (stride-aligned letterbox).

    Returns:
        padded_image: BGR image of shape (new_shape, new_shape, 3)
        scale: uniform scale factor applied to input dimensions
        pad: (pad_x, pad_y) top-left padding offsets in pixels
    """
    h, w = image.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    unpad_w = int(round(w * scale))
    unpad_h = int(round(h * scale))

    dw = (new_shape - unpad_w) / 2.0
    dh = (new_shape - unpad_h) / 2.0

    if (w, h) != (unpad_w, unpad_h):
        resized = cv2.resize(image, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    if padded.shape[0] != new_shape or padded.shape[1] != new_shape:
        padded = cv2.resize(padded, (new_shape, new_shape), interpolation=cv2.INTER_LINEAR)
    return padded, scale, (float(left), float(top))


def preprocess_bgr(
    frame_bgr: np.ndarray,
    input_size: int = 640,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Convert BGR uint8 frame to NCHW float32 tensor in [0, 1] with letterbox metadata."""
    padded, scale, pad = letterbox(frame_bgr, new_shape=input_size)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return tensor[None, ...], scale, pad


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Pure NumPy greedy Non-Maximum Suppression on [x1, y1, x2, y2] boxes."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[idx], x1[rest])
        yy1 = np.maximum(y1[idx], y1[rest])
        xx2 = np.minimum(x2[idx], x2[rest])
        yy2 = np.minimum(y2[idx], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[idx] + areas[rest] - inter + 1e-6
        iou = inter / union
        order = rest[iou <= iou_threshold]
    return keep


def postprocess_yolo_output(
    raw_output: np.ndarray,
    orig_shape: tuple[int, int],
    scale: float,
    pad: tuple[float, float],
    conf_threshold: float,
    iou_threshold: float,
    class_names: tuple[str, ...] = COCO_CLASSES,
) -> list[Detection]:
    """Decode YOLOv8/YOLO11 ONNX output tensor into pixel-space Detection objects.

    Supports both raw anchor-head outputs `(1, 4+C, N)` / `(1, N, 4+C)` and
    already-NMS'd `(1, N, 6)` outputs.
    """
    orig_h, orig_w = orig_shape
    pad_x, pad_y = pad
    pred = np.squeeze(raw_output, axis=0) if raw_output.ndim == 3 else raw_output
    if pred.size == 0:
        return []

    # Handle end-to-end NMS output (N, 6): [x1, y1, x2, y2, conf, cls]
    if pred.ndim == 2 and pred.shape[1] == 6:
        mask = pred[:, 4] >= conf_threshold
        pred = pred[mask]
        detections: list[Detection] = []
        for x1, y1, x2, y2, conf, cls_id in pred:
            cid = int(cls_id)
            bx1 = float(np.clip((x1 - pad_x) / scale, 0.0, orig_w))
            by1 = float(np.clip((y1 - pad_y) / scale, 0.0, orig_h))
            bx2 = float(np.clip((x2 - pad_x) / scale, 0.0, orig_w))
            by2 = float(np.clip((y2 - pad_y) / scale, 0.0, orig_h))
            if bx2 > bx1 and by2 > by1:
                cname = class_names[cid] if cid < len(class_names) else f"class_{cid}"
                detections.append(
                    Detection(
                        bbox=(bx1, by1, bx2, by2),
                        confidence=float(conf),
                        class_id=cid,
                        class_name=cname,
                    )
                )
        return detections

    # Standard YOLOv8/11 layout: (4+C, N) -> transpose to (N, 4+C)
    expected_cols = 4 + len(class_names)
    if (pred.shape[0] == expected_cols and pred.shape[1] != expected_cols) or (
        pred.shape[0] < pred.shape[1] and pred.shape[0] <= expected_cols + 4
    ):
        pred = pred.T

    if pred.shape[1] <= 4:
        return []

    boxes_xywh = pred[:, :4]
    class_scores = pred[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(len(class_scores)), class_ids]

    mask = confidences >= conf_threshold
    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    confidences = confidences[mask]
    class_ids = class_ids[mask]

    # Convert cx, cy, w, h -> x1, y1, x2, y2 in letterbox coords
    cx, cy, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    boxes_xyxy = np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=1)

    # Class-aware NMS via coordinate offset trick (avoids cross-class suppression)
    max_coord = float(np.max(boxes_xyxy) + 1.0) if len(boxes_xyxy) else 1000.0
    offsets = class_ids.astype(np.float32)[:, None] * max_coord
    keep = nms_boxes(boxes_xyxy + offsets, confidences, iou_threshold)

    detections = []
    for idx in keep:
        x1, y1, x2, y2 = boxes_xyxy[idx]
        bx1 = float(np.clip((x1 - pad_x) / scale, 0.0, orig_w))
        by1 = float(np.clip((y1 - pad_y) / scale, 0.0, orig_h))
        bx2 = float(np.clip((x2 - pad_x) / scale, 0.0, orig_w))
        by2 = float(np.clip((y2 - pad_y) / scale, 0.0, orig_h))
        if bx2 <= bx1 + 1.0 or by2 <= by1 + 1.0:
            continue
        cid = int(class_ids[idx])
        cname = class_names[cid] if cid < len(class_names) else f"class_{cid}"
        detections.append(
            Detection(
                bbox=(bx1, by1, bx2, by2),
                confidence=float(confidences[idx]),
                class_id=cid,
                class_name=cname,
            )
        )
    return detections

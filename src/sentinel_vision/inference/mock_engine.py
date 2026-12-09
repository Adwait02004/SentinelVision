"""Synthetic / HSV-guided fallback detector for CI tests and zero-weight demos."""

from __future__ import annotations

import time

import cv2
import numpy as np

from sentinel_vision.inference.base import COCO_CLASSES, InferenceResult
from sentinel_vision.schemas import Detection, EngineBackend


class SyntheticSceneDetector:
    """Fast deterministic detector tuned for the procedural traffic simulation & unit tests.

    Uses HSV color + foreground contour segmentation so CI and offline environments can
    exercise the full tracking, zone-intrusion, and FastAPI streaming pipeline without weights.
    """

    backend = EngineBackend.SYNTHETIC
    class_names = COCO_CLASSES

    def predict(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> InferenceResult:
        t0 = time.perf_counter()
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        detections: list[Detection] = []

        # Color bands used by our synthetic traffic & pedestrian generator:
        # Cars (blue/teal/silver-bright), Trucks (orange/amber), Pedestrians (lime/yellow-green)
        specs = [
            ("car", 2, (92, 90, 90), (132, 255, 255), 900, 0.91),
            ("truck", 7, (8, 120, 120), (24, 255, 255), 1400, 0.88),
            ("person", 0, (35, 100, 100), (80, 255, 255), 220, 0.86),
        ]

        for cname, cid, low, high, min_area, base_conf in specs:
            if base_conf < conf_threshold:
                continue
            mask = cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                detections.append(
                    Detection(
                        bbox=(float(x), float(y), float(x + w), float(y + h)),
                        confidence=base_conf,
                        class_id=cid,
                        class_name=cname,
                    )
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return InferenceResult(
            detections=detections,
            preprocess_ms=elapsed_ms * 0.25,
            inference_ms=elapsed_ms * 0.60,
            postprocess_ms=elapsed_ms * 0.15,
        )

"""Ultralytics PyTorch inference engine wrapper for baseline comparison."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from sentinel_vision.inference.base import COCO_CLASSES, InferenceResult
from sentinel_vision.schemas import Detection, EngineBackend


class PyTorchYOLOEngine:
    """PyTorch / Ultralytics detector used as reference baseline and trainer."""

    backend = EngineBackend.PYTORCH

    def __init__(
        self,
        model_path: Path | str,
        input_size: int = 640,
        device: str | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.model = YOLO(str(self.model_path))
        self.device = device
        names_map = getattr(self.model, "names", None)
        if isinstance(names_map, dict) and names_map:
            self.class_names = tuple(names_map[i] for i in sorted(names_map))
        else:
            self.class_names = COCO_CLASSES

        # Warmup pass
        dummy = np.zeros((input_size, input_size, 3), dtype=np.uint8)
        self.model.predict(dummy, imgsz=self.input_size, verbose=False, device=self.device)

    def predict(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> InferenceResult:
        t0 = time.perf_counter()
        results = self.model.predict(
            frame_bgr,
            imgsz=self.input_size,
            conf=conf_threshold,
            iou=iou_threshold,
            verbose=False,
            device=self.device,
        )
        t1 = time.perf_counter()

        detections: list[Detection] = []
        if results:
            r0 = results[0]
            speed = getattr(r0, "speed", {}) or {}
            boxes = r0.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                for box, conf, cid in zip(xyxy, confs, clss, strict=True):
                    cname = self.class_names[cid] if cid < len(self.class_names) else f"class_{cid}"
                    detections.append(
                        Detection(
                            bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                            confidence=float(conf),
                            class_id=int(cid),
                            class_name=cname,
                        )
                    )
            pre_ms = float(speed.get("preprocess", 0.0))
            inf_ms = float(speed.get("inference", (t1 - t0) * 1000.0))
            post_ms = float(speed.get("postprocess", 0.0))
        else:
            pre_ms, inf_ms, post_ms = 0.0, (t1 - t0) * 1000.0, 0.0

        return InferenceResult(
            detections=detections,
            preprocess_ms=pre_ms,
            inference_ms=inf_ms,
            postprocess_ms=post_ms,
        )

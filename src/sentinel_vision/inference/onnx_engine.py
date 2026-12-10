"""Pure ONNX Runtime inference engine with FP32 and INT8 support."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from sentinel_vision.inference.base import (
    COCO_CLASSES,
    InferenceResult,
    postprocess_yolo_output,
    preprocess_bgr,
)
from sentinel_vision.schemas import EngineBackend


class ONNXYOLOEngine:
    """High-throughput ONNX Runtime detector using explicit letterbox & NumPy NMS."""

    def __init__(
        self,
        model_path: Path | str,
        backend: EngineBackend = EngineBackend.ONNX_FP32,
        input_size: int = 640,
        class_names: tuple[str, ...] = COCO_CLASSES,
        num_threads: int | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {self.model_path}")
        self.backend = backend
        self.input_size = input_size
        self.class_names = class_names

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if num_threads is not None:
            sess_opts.intra_op_num_threads = num_threads

        available = ort.get_available_providers()
        providers = [
            p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
            if p in available
        ] or ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=providers,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.active_provider = self.session.get_providers()[0]

        # Warmup once to eliminate first-frame JIT/graph allocation spike
        dummy = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
        self.session.run(self.output_names, {self.input_name: dummy})

    def predict(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> InferenceResult:
        t0 = time.perf_counter()
        tensor, scale, pad = preprocess_bgr(frame_bgr, input_size=self.input_size)
        t1 = time.perf_counter()

        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        t2 = time.perf_counter()

        detections = postprocess_yolo_output(
            outputs[0],
            orig_shape=frame_bgr.shape[:2],
            scale=scale,
            pad=pad,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            class_names=self.class_names,
        )
        t3 = time.perf_counter()

        return InferenceResult(
            detections=detections,
            preprocess_ms=(t1 - t0) * 1000.0,
            inference_ms=(t2 - t1) * 1000.0,
            postprocess_ms=(t3 - t2) * 1000.0,
        )

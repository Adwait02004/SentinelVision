"""Inference package exports and factory."""

from __future__ import annotations

from sentinel_vision.config import Settings
from sentinel_vision.inference.base import COCO_CLASSES, InferenceEngine, InferenceResult
from sentinel_vision.inference.mock_engine import SyntheticSceneDetector
from sentinel_vision.inference.onnx_engine import ONNXYOLOEngine
from sentinel_vision.schemas import EngineBackend


def create_engine(backend: EngineBackend, settings: Settings) -> InferenceEngine:
    """Instantiate the requested inference backend with graceful fallback."""
    if backend == EngineBackend.SYNTHETIC:
        return SyntheticSceneDetector()
    if backend == EngineBackend.ONNX_FP32:
        return ONNXYOLOEngine(settings.onnx_fp32_path, backend=EngineBackend.ONNX_FP32, input_size=settings.input_size)
    if backend == EngineBackend.ONNX_INT8:
        return ONNXYOLOEngine(settings.onnx_int8_path, backend=EngineBackend.ONNX_INT8, input_size=settings.input_size)
    if backend == EngineBackend.PYTORCH:
        from sentinel_vision.inference.pt_engine import PyTorchYOLOEngine

        return PyTorchYOLOEngine(settings.pt_model_path, input_size=settings.pt_input_size)
    raise ValueError(f"Unsupported backend: {backend}")


__all__ = [
    "COCO_CLASSES",
    "InferenceEngine",
    "InferenceResult",
    "ONNXYOLOEngine",
    "SyntheticSceneDetector",
    "create_engine",
]

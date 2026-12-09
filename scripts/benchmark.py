"""Benchmark PyTorch vs ONNX FP32 vs ONNX INT8 latency, throughput, and output agreement."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from sentinel_vision.config import Settings
from sentinel_vision.inference import create_engine
from sentinel_vision.schemas import BenchmarkEntry, Detection, EngineBackend
from sentinel_vision.storage import SQLiteEventStore
from sentinel_vision.tracking.bytetrack import compute_iou_matrix


def _load_sample_frames(video_path: Path, count: int = 40) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    if video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        while len(frames) < count:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
    while len(frames) < count:
        # Realistic textured frames so NMS & postprocessing work matches real imagery
        rng = np.random.default_rng(len(frames) + 42)
        frame = rng.integers(30, 220, size=(720, 1280, 3), dtype=np.uint8)
        frames.append(frame)
    return frames


def _mean_iou_agreement(ref_dets: list[Detection], cand_dets: list[Detection]) -> float:
    if not ref_dets and not cand_dets:
        return 1.0
    if not ref_dets or not cand_dets:
        return 0.0
    ref_boxes = np.array([d.bbox for d in ref_dets], dtype=np.float64)
    cand_boxes = np.array([d.bbox for d in cand_dets], dtype=np.float64)
    iou_mat = compute_iou_matrix(ref_boxes, cand_boxes)
    return float(np.mean(np.max(iou_mat, axis=1)))


def run_benchmark(settings: Settings, num_frames: int = 30) -> list[BenchmarkEntry]:
    frames = _load_sample_frames(settings.default_video_path, count=num_frames)
    candidates: list[tuple[EngineBackend, Path]] = [
        (EngineBackend.PYTORCH, settings.pt_model_path),
        (EngineBackend.ONNX_FP32, settings.onnx_fp32_path),
        (EngineBackend.ONNX_INT8, settings.onnx_int8_path),
    ]

    entries: list[BenchmarkEntry] = []
    baseline_dets: list[list[Detection]] | None = None

    for backend, model_path in candidates:
        if not model_path.exists():
            print(f"[SKIP] {backend.value}: {model_path} not found")
            continue

        engine = create_engine(backend, settings)
        latencies_ms: list[float] = []
        all_dets: list[list[Detection]] = []

        for frame in frames:
            t0 = time.perf_counter()
            res = engine.predict(frame, conf_threshold=settings.conf_threshold, iou_threshold=settings.iou_threshold)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            all_dets.append(res.detections)

        if backend == EngineBackend.PYTORCH:
            baseline_dets = all_dets
            agreement = None
        elif baseline_dets is not None:
            scores = [_mean_iou_agreement(r, c) for r, c in zip(baseline_dets, all_dets, strict=True)]
            agreement = round(float(np.mean(scores)), 4)
        else:
            agreement = None

        arr = np.asarray(latencies_ms, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        entry = BenchmarkEntry(
            backend=backend.value,
            model_path=str(model_path),
            file_size_mb=round(model_path.stat().st_size / 1e6, 2),
            mean_latency_ms=round(mean_ms, 2),
            p50_latency_ms=round(float(np.percentile(arr, 50)), 2),
            p95_latency_ms=round(float(np.percentile(arr, 95)), 2),
            p99_latency_ms=round(float(np.percentile(arr, 99)), 2),
            throughput_fps=round(1000.0 / max(mean_ms, 0.01), 2),
            mean_detections=round(float(np.mean([len(d) for d in all_dets])), 2),
            iou_agreement_vs_pt=agreement,
        )
        entries.append(entry)

    if entries:
        store = SQLiteEventStore(settings.db_path)
        store.save_benchmarks(entries)

        print("\n| Backend | Size (MB) | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | FPS | IoU vs PT |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for e in entries:
            agr = f"{e.iou_agreement_vs_pt * 100:.1f}%" if e.iou_agreement_vs_pt is not None else "baseline"
            print(
                f"| {e.backend} | {e.file_size_mb:.2f} | {e.mean_latency_ms:.2f} | "
                f"{e.p50_latency_ms:.2f} | {e.p95_latency_ms:.2f} | {e.p99_latency_ms:.2f} | "
                f"{e.throughput_fps:.2f} | {agr} |"
            )
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX FP32 vs INT8.")
    parser.add_argument("--frames", type=int, default=30)
    args = parser.parse_args()
    run_benchmark(Settings(), num_frames=args.frames)


if __name__ == "__main__":
    main()

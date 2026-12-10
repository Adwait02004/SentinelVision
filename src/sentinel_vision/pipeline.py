"""Real-time video ingestion, inference, tracking, and spatial analytics pipeline."""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from sentinel_vision.analytics import SpatialAnalyticsEngine, render_annotated_frame
from sentinel_vision.config import Settings, load_rules, save_rules
from sentinel_vision.inference import InferenceEngine, SyntheticSceneDetector, create_engine
from sentinel_vision.schemas import (
    AlertEvent,
    AnalyticsRulesConfig,
    EngineBackend,
    FrameTelemetry,
    LatencyBreakdown,
)
from sentinel_vision.storage import SQLiteEventStore
from sentinel_vision.tracking import ByteTracker


def _draw_synthetic_frame(frame_idx: int, width: int = 1280, height: int = 720) -> np.ndarray:
    """Generate a live procedural road & crosswalk frame when no video file is loaded."""
    img = np.full((height, width, 3), (30, 34, 42), dtype=np.uint8)
    # Road surface & lanes
    cv2.rectangle(img, (0, 260), (width, height), (46, 51, 61), -1)
    cv2.line(img, (0, 260), (width, 260), (140, 148, 160), 3)
    for x in range(0, width, 120):
        cv2.rectangle(img, (x + 20, 480), (x + 85, 490), (200, 210, 220), -1)
    # Crosswalk stripes on right side
    for y in range(340, 620, 44):
        cv2.rectangle(img, (760, y), (940, y + 22), (185, 195, 205), -1)

    t = frame_idx / 30.0
    # Moving cars (blue-ish BGR so SyntheticSceneDetector & YOLO both detect cleanly)
    car1_x = int((frame_idx * 7) % (width + 180)) - 140
    cv2.rectangle(img, (car1_x, 310), (car1_x + 125, 375), (220, 130, 40), -1)
    cv2.rectangle(img, (car1_x + 20, 318), (car1_x + 95, 342), (240, 220, 180), -1)

    car2_x = int(width - ((frame_idx * 5 + 320) % (width + 200)))
    cv2.rectangle(img, (car2_x, 530), (car2_x + 135, 600), (210, 150, 35), -1)

    # Moving truck (orange BGR)
    truck_x = int((frame_idx * 4 + 480) % (width + 260)) - 220
    cv2.rectangle(img, (truck_x, 405), (truck_x + 185, 485), (30, 130, 245), -1)

    # Pedestrian crossing into restricted zone (lime-green BGR)
    ped_x = int(850 + 180 * np.sin(t * 0.7))
    ped_y = int(280 + ((frame_idx * 3) % 340))
    cv2.rectangle(img, (ped_x, ped_y), (ped_x + 34, ped_y + 74), (60, 220, 90), -1)
    cv2.circle(img, (ped_x + 17, ped_y - 10), 12, (80, 235, 110), -1)
    return img


class VisionPipeline:
    """Thread-safe real-time CV pipeline powering REST, MJPEG, and WebSocket streams."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.rules: AnalyticsRulesConfig = load_rules(self.settings.rules_path)
        self.store = SQLiteEventStore(self.settings.db_path)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self.engine: InferenceEngine = self._init_best_engine(self.settings.backend)
        self.tracker = ByteTracker(
            track_high_thresh=self.settings.track_high_thresh,
            track_low_thresh=self.settings.track_low_thresh,
            new_track_thresh=self.settings.new_track_thresh,
            track_buffer=self.settings.track_buffer,
            match_thresh=self.settings.match_thresh,
            fps=self.settings.target_fps,
        )
        self.analytics = SpatialAnalyticsEngine(self.rules)

        self.source_spec: str = self._resolve_initial_source()
        self.show_boxes: bool = True
        self.show_trails: bool = self.settings.enable_trails
        self.show_heatmap: bool = self.settings.enable_heatmap
        self.show_zones: bool = True

        self._latest_jpeg: bytes | None = None
        self._latest_telemetry: FrameTelemetry = FrameTelemetry(
            frame_index=0,
            backend=self.engine.backend,
            source_name=self.source_spec,
            fps=0.0,
            active_tracks=0,
            detections_count=0,
        )
        self._recent_alerts: deque[AlertEvent] = deque(maxlen=40)
        self._fps_window: deque[float] = deque(maxlen=30)
        self._frame_index = 0
        self._paused = False
        self._active_capture_source: str | None = None

    def _init_best_engine(self, preferred: EngineBackend) -> InferenceEngine:
        order = [preferred, EngineBackend.ONNX_FP32, EngineBackend.PYTORCH, EngineBackend.SYNTHETIC]
        for candidate in order:
            try:
                return create_engine(candidate, self.settings)
            except Exception:
                continue
        return SyntheticSceneDetector()

    def _resolve_initial_source(self) -> str:
        if self.settings.default_video_path.exists():
            return str(self.settings.default_video_path)
        return "synthetic://traffic-sim"

    def available_backends(self) -> list[dict[str, object]]:
        return [
            {
                "backend": EngineBackend.ONNX_FP32.value,
                "available": self.settings.onnx_fp32_path.exists(),
                "path": str(self.settings.onnx_fp32_path),
            },
            {
                "backend": EngineBackend.ONNX_INT8.value,
                "available": self.settings.onnx_int8_path.exists(),
                "path": str(self.settings.onnx_int8_path),
            },
            {
                "backend": EngineBackend.PYTORCH.value,
                "available": self.settings.pt_model_path.exists(),
                "path": str(self.settings.pt_model_path),
            },
            {
                "backend": EngineBackend.SYNTHETIC.value,
                "available": True,
                "path": "built-in",
            },
        ]

    def switch_backend(self, backend: EngineBackend) -> EngineBackend:
        with self._lock:
            self.engine = create_engine(backend, self.settings)
            return self.engine.backend

    def set_source(self, source: str) -> None:
        with self._lock:
            self.source_spec = source
            self._frame_index = 0
            self.tracker.reset()
            self.analytics.reset()

    def default_source(self) -> str:
        return self._resolve_initial_source()

    def remove_uploaded_file(
        self,
        upload_dir: Path,
        filename: str | None = None,
    ) -> dict[str, str]:
        """Switch away from and delete an uploaded video file safely on Windows."""
        upload_root = upload_dir.resolve()
        if filename:
            target = (upload_root / Path(filename).name).resolve()
        else:
            current_path = Path(self.source_spec).resolve()
            if current_path.parent != upload_root:
                raise FileNotFoundError("No uploaded video is currently active.")
            target = current_path

        if target.parent != upload_root or not target.exists():
            raise FileNotFoundError(f"Uploaded video not found: {target.name}")

        if Path(self.source_spec).resolve() == target:
            self.set_source(self.default_source())
            deadline = time.monotonic() + 2.0
            while self._active_capture_source == str(target) and time.monotonic() < deadline:
                time.sleep(0.05)

        for _ in range(10):
            try:
                target.unlink(missing_ok=True)
                break
            except PermissionError:
                time.sleep(0.08)
        else:
            target.unlink(missing_ok=True)

        return {"removed": target.name, "source": self.source_spec}

    def update_rules(self, rules: AnalyticsRulesConfig, persist: bool = True) -> AnalyticsRulesConfig:
        with self._lock:
            self.rules = rules
            self.analytics.update_rules(rules)
            if persist:
                save_rules(self.settings.rules_path, rules)
            return self.rules

    def set_overlays(
        self,
        *,
        show_boxes: bool | None = None,
        show_trails: bool | None = None,
        show_heatmap: bool | None = None,
        show_zones: bool | None = None,
    ) -> dict[str, bool]:
        with self._lock:
            if show_boxes is not None:
                self.show_boxes = show_boxes
            if show_trails is not None:
                self.show_trails = show_trails
            if show_heatmap is not None:
                self.show_heatmap = show_heatmap
            if show_zones is not None:
                self.show_zones = show_zones
            return {
                "show_boxes": self.show_boxes,
                "show_trails": self.show_trails,
                "show_heatmap": self.show_heatmap,
                "show_zones": self.show_zones,
            }

    def process_single_frame(self, frame_bgr: np.ndarray, fps_hint: float = 30.0) -> tuple[np.ndarray, FrameTelemetry]:
        """Run one full Detect -> Track -> Spatial Analytics -> Render pass."""
        with self._lock:
            t_start = time.perf_counter()
            self._frame_index += 1

            inf_res = self.engine.predict(
                frame_bgr,
                conf_threshold=self.settings.conf_threshold,
                iou_threshold=self.settings.iou_threshold,
            )

            t_trk0 = time.perf_counter()
            tracks = self.tracker.update(inf_res.detections, fps=fps_hint)
            t_trk1 = time.perf_counter()

            t_ana0 = time.perf_counter()
            ana = self.analytics.process(
                tracks=tracks,
                frame_shape=frame_bgr.shape[:2],
                frame_index=self._frame_index,
                fps=fps_hint,
                enable_heatmap=self.show_heatmap,
            )
            t_ana1 = time.perf_counter()

            if ana.new_alerts:
                self.store.add_alerts(ana.new_alerts)
                for alert in ana.new_alerts:
                    self._recent_alerts.appendleft(alert)

            t_ren0 = time.perf_counter()
            annotated = render_annotated_frame(
                frame_bgr,
                tracks=ana.tracks,
                rules=self.rules,
                zone_stats=ana.zone_stats,
                tripwire_stats=ana.tripwire_stats,
                near_miss_links=ana.near_miss_links,
                heatmap_uint8=ana.heatmap_uint8,
                show_boxes=self.show_boxes,
                show_trails=self.show_trails,
                show_heatmap=self.show_heatmap,
                show_zones=self.show_zones,
            )
            t_ren1 = time.perf_counter()

            total_ms = (t_ren1 - t_start) * 1000.0
            self._fps_window.append(1000.0 / max(total_ms, 0.1))
            avg_fps = float(sum(self._fps_window) / len(self._fps_window))

            class_counts = dict(Counter(t.class_name for t in ana.tracks))
            telemetry = FrameTelemetry(
                frame_index=self._frame_index,
                backend=self.engine.backend,
                source_name=Path(self.source_spec).name if not self.source_spec.startswith("synthetic://") else "traffic-sim",
                fps=round(avg_fps, 1),
                active_tracks=len(ana.tracks),
                detections_count=len(inf_res.detections),
                class_counts=class_counts,
                zones=ana.zone_stats,
                tripwires=ana.tripwire_stats,
                behavior=ana.behavior_stats,
                latency=LatencyBreakdown(
                    preprocess_ms=round(inf_res.preprocess_ms, 2),
                    inference_ms=round(inf_res.inference_ms, 2),
                    postprocess_ms=round(inf_res.postprocess_ms, 2),
                    tracking_ms=round((t_trk1 - t_trk0) * 1000.0, 2),
                    analytics_ms=round((t_ana1 - t_ana0) * 1000.0, 2),
                    render_ms=round((t_ren1 - t_ren0) * 1000.0, 2),
                    total_ms=round(total_ms, 2),
                ),
                recent_alerts=list(self._recent_alerts)[:12],
            )
            self._latest_telemetry = telemetry
            ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                self._latest_jpeg = encoded.tobytes()
            return annotated, telemetry

    def start(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._run_loop, daemon=True, name="sentinel-worker")
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=3.0)

    def get_latest_jpeg(self) -> bytes | None:
        return self._latest_jpeg

    def get_latest_telemetry(self) -> FrameTelemetry:
        return self._latest_telemetry

    def _run_loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        active_source: str | None = None
        synth_counter = 0
        last_proc_sec = 0.0

        while not self._stop_event.is_set():
            if self._paused:
                time.sleep(0.05)
                continue

            current_source = self.source_spec
            if current_source != active_source:
                if cap is not None:
                    cap.release()
                    cap = None
                active_source = current_source
                self._active_capture_source = active_source
                last_proc_sec = 0.0
                if not active_source.startswith("synthetic://"):
                    src_val: int | str = int(active_source) if active_source.isdigit() else active_source
                    cap = cv2.VideoCapture(src_val)

            t_frame0 = time.perf_counter()
            if active_source.startswith("synthetic://") or cap is None or not cap.isOpened():
                synth_counter += 1
                frame = _draw_synthetic_frame(synth_counter)
                effective_fps = self.settings.target_fps
            else:
                fps_hint = float(cap.get(cv2.CAP_PROP_FPS) or self.settings.target_fps)
                if fps_hint <= 1.0 or fps_hint > 120.0:
                    fps_hint = self.settings.target_fps

                # Keep real-time playback pace on CPU by skipping intermediate frames when behind
                frame_period = 1.0 / max(fps_hint, 1.0)
                skip_count = 0
                if last_proc_sec > frame_period * 1.4 and not active_source.isdigit():
                    skip_count = min(3, int(last_proc_sec / frame_period))
                    for _ in range(skip_count):
                        if not cap.grab():
                            break

                ok, frame = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    with self._lock:
                        self.tracker.reset()
                        self.analytics.reset()
                    last_proc_sec = 0.0
                    continue

                # Downscale oversized 1080p/4K uploads so heatmap, HUD render, and MJPEG stay snappy
                h, w = frame.shape[:2]
                if w > 960:
                    scale = 960.0 / w
                    frame = cv2.resize(frame, (960, int(h * scale)), interpolation=cv2.INTER_LINEAR)

                effective_fps = fps_hint / float(1 + skip_count)

            self.process_single_frame(frame, fps_hint=effective_fps)
            last_proc_sec = time.perf_counter() - t_frame0

            # Pace playback smoothly up to target FPS
            target_period = 1.0 / max(self.settings.target_fps, 1.0)
            if last_proc_sec < target_period:
                time.sleep(min(0.03, target_period - last_proc_sec))

        if cap is not None:
            cap.release()

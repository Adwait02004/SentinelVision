"""FastAPI server exposing REST, MJPEG stream, WebSocket telemetry, and Prometheus metrics."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from sentinel_vision.config import Settings, load_rules
from sentinel_vision.pipeline import VisionPipeline
from sentinel_vision.schemas import AnalyticsRulesConfig, EngineBackend

STATIC_DIR = Path(__file__).resolve().parent / "static"


class OverlayUpdate(BaseModel):
    show_boxes: bool | None = None
    show_trails: bool | None = None
    show_heatmap: bool | None = None
    show_zones: bool | None = None


class SourceSelect(BaseModel):
    source: str


def create_app(
    settings: Settings | None = None,
    *,
    start_worker: bool = True,
) -> FastAPI:
    cfg = settings or Settings()
    pipeline = VisionPipeline(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if start_worker:
            pipeline.start()
        try:
            yield
        finally:
            pipeline.stop()

    app = FastAPI(
        title="SentinelVision API",
        version="0.1.0",
        description="Real-time Computer Vision Spatial Analytics & ONNX Serving Platform",
        lifespan=lifespan,
    )
    app.state.pipeline = pipeline

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            return HTMLResponse("<h1>SentinelVision API Running</h1>")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/health")
    async def health() -> dict[str, object]:
        tel = pipeline.get_latest_telemetry()
        return {
            "status": "ok",
            "backend": pipeline.engine.backend.value,
            "source": pipeline.source_spec,
            "fps": tel.fps,
            "active_tracks": tel.active_tracks,
        }

    @app.get("/api/telemetry")
    async def get_telemetry():
        return pipeline.get_latest_telemetry()

    @app.get("/api/backends")
    async def list_backends() -> dict[str, object]:
        return {
            "active": pipeline.engine.backend.value,
            "backends": pipeline.available_backends(),
        }

    @app.post("/api/backends/{backend}")
    async def select_backend(backend: EngineBackend) -> dict[str, str]:
        try:
            active = pipeline.switch_backend(backend)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"active": active.value}

    @app.get("/api/rules", response_model=AnalyticsRulesConfig)
    async def get_rules() -> AnalyticsRulesConfig:
        return pipeline.rules

    @app.put("/api/rules", response_model=AnalyticsRulesConfig)
    async def update_rules(rules: AnalyticsRulesConfig) -> AnalyticsRulesConfig:
        return pipeline.update_rules(rules, persist=True)

    @app.post("/api/rules/reset", response_model=AnalyticsRulesConfig)
    async def reset_rules() -> AnalyticsRulesConfig:
        default_rules = load_rules(cfg.rules_path)
        return pipeline.update_rules(default_rules, persist=False)

    @app.post("/api/overlays")
    async def update_overlays(body: OverlayUpdate) -> dict[str, bool]:
        return pipeline.set_overlays(
            show_boxes=body.show_boxes,
            show_trails=body.show_trails,
            show_heatmap=body.show_heatmap,
            show_zones=body.show_zones,
        )

    @app.get("/api/events")
    async def list_events(
        limit: int = Query(default=40, ge=1, le=500),
        severity: str | None = Query(default=None),
    ):
        return pipeline.store.list_alerts(limit=limit, severity=severity)

    @app.get("/api/benchmarks")
    async def get_benchmarks():
        return pipeline.store.get_latest_benchmarks()

    @app.get("/api/sources")
    async def get_sources() -> dict[str, object]:
        upload_dir = cfg.upload_dir.resolve()
        uploaded_files = (
            sorted(p.name for p in upload_dir.iterdir() if p.is_file())
            if upload_dir.exists()
            else []
        )
        src_path = Path(pipeline.source_spec)
        is_uploaded = False
        try:
            is_uploaded = src_path.resolve().parent == upload_dir
        except OSError:
            is_uploaded = False
        return {
            "source": pipeline.source_spec,
            "is_uploaded": is_uploaded,
            "active_filename": src_path.name if is_uploaded else None,
            "uploaded_files": uploaded_files,
        }

    @app.post("/api/sources/select")
    async def select_source(body: SourceSelect) -> dict[str, str]:
        pipeline.set_source(body.source)
        return {"source": pipeline.source_spec}

    @app.post("/api/sources/upload")
    async def upload_video(file: Annotated[UploadFile, File(...)]) -> dict[str, str]:
        cfg.upload_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(file.filename or "uploaded_video.mp4").name
        dest = cfg.upload_dir / safe_name
        content = await file.read()
        dest.write_bytes(content)
        pipeline.set_source(str(dest))
        return {"source": str(dest), "filename": safe_name}

    @app.delete("/api/sources/uploaded")
    async def remove_uploaded_video(filename: str | None = Query(default=None)) -> dict[str, str]:
        try:
            return pipeline.remove_uploaded_file(cfg.upload_dir, filename=filename)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/infer")
    async def infer_image(
        file: Annotated[UploadFile, File(...)],
        return_image: bool = Query(default=False),
    ) -> dict[str, object]:
        raw = await file.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        res = pipeline.engine.predict(
            frame,
            conf_threshold=cfg.conf_threshold,
            iou_threshold=cfg.iou_threshold,
        )
        payload: dict[str, object] = {
            "backend": pipeline.engine.backend.value,
            "image_shape": [int(frame.shape[0]), int(frame.shape[1])],
            "detections": [d.model_dump() for d in res.detections],
            "latency_ms": {
                "preprocess": round(res.preprocess_ms, 2),
                "inference": round(res.inference_ms, 2),
                "postprocess": round(res.postprocess_ms, 2),
                "total": round(res.preprocess_ms + res.inference_ms + res.postprocess_ms, 2),
            },
        }
        if return_image:
            vis = frame.copy()
            for det in res.detections:
                x1, y1, x2, y2 = [int(v) for v in det.bbox]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (56, 189, 248), 2)
                cv2.putText(
                    vis,
                    f"{det.class_name} {det.confidence:.2f}",
                    (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (56, 189, 248),
                    1,
                )
            ok, jpg = cv2.imencode(".jpg", vis)
            if ok:
                payload["annotated_image_b64"] = base64.b64encode(jpg.tobytes()).decode("ascii")
        return payload

    @app.get("/api/stream/mjpeg")
    async def mjpeg_stream() -> StreamingResponse:
        async def frame_generator() -> AsyncIterator[bytes]:
            while True:
                jpg = pipeline.get_latest_jpeg()
                if jpg is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    )
                await asyncio.sleep(0.033)

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                tel = pipeline.get_latest_telemetry()
                await websocket.send_text(tel.model_dump_json())
                await asyncio.sleep(0.1)
        except WebSocketDisconnect:
            return

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics() -> str:
        tel = pipeline.get_latest_telemetry()
        lines = [
            "# HELP sentinel_pipeline_fps Current smoothed pipeline throughput in FPS",
            "# TYPE sentinel_pipeline_fps gauge",
            f"sentinel_pipeline_fps {tel.fps}",
            "# HELP sentinel_active_tracks Number of active tracked objects",
            "# TYPE sentinel_active_tracks gauge",
            f"sentinel_active_tracks {tel.active_tracks}",
            "# HELP sentinel_inference_latency_ms Model inference latency in milliseconds",
            "# TYPE sentinel_inference_latency_ms gauge",
            f"sentinel_inference_latency_ms {tel.latency.inference_ms}",
            "# HELP sentinel_total_latency_ms End-to-end per-frame latency in milliseconds",
            "# TYPE sentinel_total_latency_ms gauge",
            f"sentinel_total_latency_ms {tel.latency.total_ms}",
        ]
        for z in tel.zones:
            lines.append(
                f'sentinel_zone_occupants{{zone_id="{z.id}",zone_name="{z.name}"}} {z.active_occupants}'
            )
        for t in tel.tripwires:
            lines.append(
                f'sentinel_tripwire_crossings_total{{line_id="{t.id}",direction="in"}} {t.in_count}'
            )
            lines.append(
                f'sentinel_tripwire_crossings_total{{line_id="{t.id}",direction="out"}} {t.out_count}'
            )
        return "\n".join(lines) + "\n"

    return app


def __getattr__(name: str) -> FastAPI:
    """Lazy module-level `app` so importing `create_app` in tests has zero startup overhead."""
    if name == "app":
        return create_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

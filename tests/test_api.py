"""End-to-end API tests using FastAPI TestClient."""

import cv2
import numpy as np
from fastapi.testclient import TestClient

from sentinel_vision.api.app import create_app
from sentinel_vision.config import Settings
from sentinel_vision.pipeline import _draw_synthetic_frame
from sentinel_vision.schemas import EngineBackend


def test_api_endpoints_and_inference(tmp_path):
    settings = Settings(
        backend=EngineBackend.SYNTHETIC,
        db_path=tmp_path / "test.db",
        rules_path=tmp_path / "rules.yaml",
    )
    app = create_app(settings=settings, start_worker=False)
    pipeline = app.state.pipeline

    # Process one synthetic frame directly so telemetry & alerts are populated
    frame = _draw_synthetic_frame(frame_idx=35)
    _, telemetry = pipeline.process_single_frame(frame)
    assert telemetry.detections_count >= 2

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_tel = client.get("/api/telemetry")
        assert r_tel.status_code == 200
        assert r_tel.json()["frame_index"] == 1

        r_rules = client.get("/api/rules")
        assert r_rules.status_code == 200

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        assert "sentinel_pipeline_fps" in r_metrics.text

        ok, jpg = cv2.imencode(".jpg", frame)
        assert ok
        r_infer = client.post(
            "/api/infer?return_image=true",
            files={"file": ("frame.jpg", jpg.tobytes(), "image/jpeg")},
        )
        assert r_infer.status_code == 200
        payload = r_infer.json()
        assert len(payload["detections"]) >= 2
        assert "annotated_image_b64" in payload
        assert isinstance(np.frombuffer(jpg.tobytes(), dtype=np.uint8), np.ndarray)

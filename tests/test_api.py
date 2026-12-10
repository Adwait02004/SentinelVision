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


def test_upload_and_remove_video_source(tmp_path):
    settings = Settings(
        backend=EngineBackend.SYNTHETIC,
        db_path=tmp_path / "test.db",
        rules_path=tmp_path / "rules.yaml",
        upload_dir=tmp_path / "uploads",
    )
    app = create_app(settings=settings, start_worker=False)

    with TestClient(app) as client:
        r_up = client.post(
            "/api/sources/upload",
            files={"file": ("clip.mp4", b"fake-mp4-bytes", "video/mp4")},
        )
        assert r_up.status_code == 200
        assert (tmp_path / "uploads" / "clip.mp4").exists()

        r_src = client.get("/api/sources")
        assert r_src.status_code == 200
        src_data = r_src.json()
        assert src_data["is_uploaded"] is True
        assert src_data["active_filename"] == "clip.mp4"
        assert src_data["uploaded_files"] == ["clip.mp4"]

        r_del = client.delete("/api/sources/uploaded")
        assert r_del.status_code == 200
        assert r_del.json()["removed"] == "clip.mp4"
        assert not (tmp_path / "uploads" / "clip.mp4").exists()

        r_src_after = client.get("/api/sources")
        assert r_src_after.json()["is_uploaded"] is False
        assert r_src_after.json()["uploaded_files"] == []

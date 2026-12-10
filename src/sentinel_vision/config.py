"""Application configuration and YAML spatial rules loader."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from sentinel_vision.schemas import AnalyticsRulesConfig, EngineBackend

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SENTINEL_",
        env_file=".env",
        extra="ignore",
    )

    app_name: str = "SentinelVision"
    host: str = "127.0.0.1"
    port: int = 8080

    # Model & Inference settings
    backend: EngineBackend = EngineBackend.ONNX_FP32
    pt_model_path: Path = Field(default=PROJECT_ROOT / "models" / "yolo11n.pt")
    onnx_fp32_path: Path = Field(default=PROJECT_ROOT / "models" / "yolo11n.onnx")
    onnx_int8_path: Path = Field(default=PROJECT_ROOT / "models" / "yolo11n_int8.onnx")
    input_size: int = 640
    pt_input_size: int = 416
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45

    # ByteTrack settings
    track_high_thresh: float = 0.45
    track_low_thresh: float = 0.10
    new_track_thresh: float = 0.50
    track_buffer: int = 30
    match_thresh: float = 0.80

    # Video & Storage settings
    default_video_path: Path = Field(default=PROJECT_ROOT / "data" / "demo_traffic.mp4")
    upload_dir: Path = Field(default=PROJECT_ROOT / "data" / "uploads")
    rules_path: Path = Field(default=PROJECT_ROOT / "configs" / "default_rules.yaml")
    db_path: Path = Field(default=PROJECT_ROOT / "data" / "sentinel_events.db")
    target_fps: float = 30.0
    enable_heatmap: bool = True
    enable_trails: bool = True


def load_rules(path: Path) -> AnalyticsRulesConfig:
    """Load spatial zones, tripwires, and calibration from YAML."""
    if not path.exists():
        return AnalyticsRulesConfig()
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return AnalyticsRulesConfig.model_validate(raw)


def save_rules(path: Path, rules: AnalyticsRulesConfig) -> None:
    """Persist updated spatial rules back to YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(rules.model_dump(mode="json"), fh, sort_keys=False)

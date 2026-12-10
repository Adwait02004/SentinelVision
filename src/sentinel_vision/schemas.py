"""Typed data models for detections, tracks, spatial rules, alerts, and telemetry."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class EngineBackend(StrEnum):
    PYTORCH = "pytorch"
    ONNX_FP32 = "onnx_fp32"
    ONNX_INT8 = "onnx_int8"
    SYNTHETIC = "synthetic"


class AlertSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Detection(BaseModel):
    """Single object detection in pixel coordinates [x1, y1, x2, y2]."""

    bbox: tuple[float, float, float, float]
    confidence: float = Field(ge=0.0, le=1.0)
    class_id: int = Field(ge=0)
    class_name: str


class Track(BaseModel):
    """Tracked object state produced by ByteTrack."""

    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    velocity_px_s: tuple[float, float] = (0.0, 0.0)
    speed_kmh: float | None = None
    trail: list[tuple[float, float]] = Field(default_factory=list)
    behavior_flags: list[str] = Field(default_factory=list)


class Point2D(BaseModel):
    x: float
    y: float


class PolygonZone(BaseModel):
    """Polygonal Region of Interest (ROI) in normalized [0..1] or pixel coordinates."""

    id: str
    name: str
    points: list[tuple[float, float]] = Field(min_length=3)
    normalized: bool = True
    target_classes: list[str] = Field(default_factory=lambda: ["person", "car", "truck", "bus", "motorcycle", "bicycle"])
    dwell_threshold_sec: float = 2.0
    cooldown_sec: float = 8.0
    severity: AlertSeverity = AlertSeverity.WARNING
    color_hex: str = "#f59e0b"


class TripwireLine(BaseModel):
    """Directional counting line defined by start -> end segment."""

    id: str
    name: str
    start: tuple[float, float]
    end: tuple[float, float]
    normalized: bool = True
    target_classes: list[str] = Field(default_factory=lambda: ["person", "car", "truck", "bus", "motorcycle", "bicycle"])
    color_hex: str = "#38bdf8"


class HomographyCalibration(BaseModel):
    """Optional 4-point perspective calibration mapping image pixels to meters."""

    enabled: bool = False
    image_points: list[tuple[float, float]] = Field(default_factory=list)
    world_points_meters: list[tuple[float, float]] = Field(default_factory=list)


class LaneDirectionRule(BaseModel):
    """Directional corridor used to detect wrong-way driving."""

    id: str
    name: str
    points: list[tuple[float, float]] = Field(min_length=3)
    normalized: bool = True
    expected_vector: tuple[float, float] = (1.0, 0.0)
    target_classes: list[str] = Field(default_factory=lambda: ["car", "truck", "bus", "motorcycle"])
    min_displacement_px: float = 18.0
    cooldown_sec: float = 8.0


class BehaviorSafetyConfig(BaseModel):
    """Thresholds for pedestrian-vehicle near-miss, wrong-way, and stalled vehicle detection."""

    enable_near_miss: bool = True
    near_miss_ttc_sec: float = 2.2
    near_miss_distance_m: float = 3.8
    enable_stalled_vehicle: bool = True
    stalled_speed_kmh: float = 2.5
    stalled_displacement_px: float = 10.0
    stalled_duration_sec: float = 3.5
    exempt_zone_ids: list[str] = Field(default_factory=lambda: ["loading_bay"])
    cooldown_sec: float = 8.0


class AnalyticsRulesConfig(BaseModel):
    zones: list[PolygonZone] = Field(default_factory=list)
    tripwires: list[TripwireLine] = Field(default_factory=list)
    lanes: list[LaneDirectionRule] = Field(default_factory=list)
    behavior: BehaviorSafetyConfig = Field(default_factory=BehaviorSafetyConfig)
    calibration: HomographyCalibration = Field(default_factory=HomographyCalibration)


class AlertEvent(BaseModel):
    id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    event_type: Literal[
        "zone_intrusion",
        "zone_dwell",
        "line_cross_in",
        "line_cross_out",
        "near_miss",
        "wrong_way",
        "stalled_vehicle",
    ]
    severity: AlertSeverity
    rule_id: str
    rule_name: str
    track_id: int
    class_name: str
    message: str
    dwell_sec: float | None = None
    speed_kmh: float | None = None


class TripwireStats(BaseModel):
    id: str
    name: str
    in_count: int = 0
    out_count: int = 0
    total_count: int = 0


class ZoneStats(BaseModel):
    id: str
    name: str
    active_occupants: int = 0
    total_entries: int = 0
    max_dwell_sec: float = 0.0


class LatencyBreakdown(BaseModel):
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    tracking_ms: float = 0.0
    analytics_ms: float = 0.0
    render_ms: float = 0.0
    total_ms: float = 0.0


class BehaviorStats(BaseModel):
    near_miss_active: int = 0
    near_miss_total: int = 0
    wrong_way_total: int = 0
    stalled_active: int = 0
    stalled_total: int = 0


class NearMissLink(BaseModel):
    person_track_id: int
    vehicle_track_id: int
    person_pt: tuple[float, float]
    vehicle_pt: tuple[float, float]
    ttc_sec: float
    distance_m: float


class FrameTelemetry(BaseModel):
    frame_index: int
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    backend: EngineBackend
    source_name: str
    fps: float
    active_tracks: int
    detections_count: int
    class_counts: dict[str, int] = Field(default_factory=dict)
    zones: list[ZoneStats] = Field(default_factory=list)
    tripwires: list[TripwireStats] = Field(default_factory=list)
    behavior: BehaviorStats = Field(default_factory=BehaviorStats)
    latency: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
    recent_alerts: list[AlertEvent] = Field(default_factory=list)


class BenchmarkEntry(BaseModel):
    backend: str
    model_path: str
    file_size_mb: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    throughput_fps: float
    mean_detections: float
    iou_agreement_vs_pt: float | None = None

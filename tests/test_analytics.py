"""Integration tests for spatial zones, dwell alerts, and directional tripwires."""

from sentinel_vision.analytics import SpatialAnalyticsEngine
from sentinel_vision.schemas import (
    AlertSeverity,
    AnalyticsRulesConfig,
    PolygonZone,
    Track,
    TripwireLine,
)


def test_zone_intrusion_dwell_and_tripwire_counts():
    rules = AnalyticsRulesConfig(
        zones=[
            PolygonZone(
                id="z1",
                name="Danger Zone",
                points=[(0.4, 0.4), (0.8, 0.4), (0.8, 0.8), (0.4, 0.8)],
                normalized=True,
                target_classes=["person"],
                dwell_threshold_sec=0.5,
                cooldown_sec=10.0,
                severity=AlertSeverity.CRITICAL,
            )
        ],
        tripwires=[
            TripwireLine(
                id="l1",
                name="Gate",
                start=(0.0, 0.5),
                end=(1.0, 0.5),
                normalized=True,
                target_classes=["person"],
            )
        ],
    )
    engine = SpatialAnalyticsEngine(rules)

    all_alerts = []
    # Track 1 moves downward across y=0.5 (500px on 1000px frame) and stays inside zone z1
    for idx in range(15):
        cy = 440.0 + idx * 15.0 if idx < 6 else 540.0
        trk = Track(
            track_id=1,
            bbox=(550.0, cy - 60.0, 590.0, cy),
            confidence=0.9,
            class_id=0,
            class_name="person",
            trail=[(570.0, cy)],
        )
        out = engine.process([trk], frame_shape=(1000, 1000), frame_index=idx + 1, fps=10.0)
        all_alerts.extend(out.new_alerts)

    event_types = [a.event_type for a in all_alerts]
    assert "zone_intrusion" in event_types
    assert "zone_dwell" in event_types
    assert any(t in event_types for t in ("line_cross_in", "line_cross_out"))
    assert out.tripwire_stats[0].total_count == 1
    assert out.zone_stats[0].total_entries == 1

"""Unit tests for near-miss TTC, wrong-way driving, and stalled vehicle detection."""

from sentinel_vision.analytics import SpatialAnalyticsEngine
from sentinel_vision.schemas import (
    AnalyticsRulesConfig,
    BehaviorSafetyConfig,
    LaneDirectionRule,
    PolygonZone,
    Track,
)


def test_pedestrian_vehicle_near_miss_detection():
    rules = AnalyticsRulesConfig(
        behavior=BehaviorSafetyConfig(
            enable_near_miss=True,
            near_miss_distance_m=5.0,
            near_miss_ttc_sec=2.5,
            enable_stalled_vehicle=False,
        )
    )
    engine = SpatialAnalyticsEngine(rules)

    alerts = []
    # Car moving right toward pedestrian, pedestrian standing/moving slightly left
    car_trail = []
    ped_trail = []
    for f in range(6):
        cx = 300.0 + f * 22.0
        px = 480.0 - f * 4.0
        car_trail.append((cx, 400.0))
        ped_trail.append((px, 400.0))
        tracks = [
            Track(
                track_id=1,
                bbox=(cx - 50, 350, cx + 50, 400),
                confidence=0.9,
                class_id=2,
                class_name="car",
                trail=list(car_trail),
            ),
            Track(
                track_id=2,
                bbox=(px - 15, 340, px + 15, 400),
                confidence=0.9,
                class_id=0,
                class_name="person",
                trail=list(ped_trail),
            ),
        ]
        out = engine.process(tracks, frame_shape=(720, 1280), frame_index=f + 1, fps=10.0, enable_heatmap=False)
        alerts.extend(out.new_alerts)

    assert any(a.event_type == "near_miss" for a in alerts)
    assert out.behavior_stats.near_miss_total >= 1


def test_wrong_way_vehicle_detection():
    rules = AnalyticsRulesConfig(
        lanes=[
            LaneDirectionRule(
                id="lane_east",
                name="Eastbound Lane",
                points=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
                expected_vector=(1.0, 0.0),
                min_displacement_px=15.0,
            )
        ],
        behavior=BehaviorSafetyConfig(enable_near_miss=False, enable_stalled_vehicle=False),
    )
    engine = SpatialAnalyticsEngine(rules)

    alerts = []
    trail = []
    # Vehicle moves WEST (-x), opposite expected EAST (+x)
    for f in range(6):
        cx = 700.0 - f * 12.0
        trail.append((cx, 350.0))
        trk = Track(
            track_id=10,
            bbox=(cx - 40, 300, cx + 40, 350),
            confidence=0.9,
            class_id=2,
            class_name="car",
            trail=list(trail),
        )
        out = engine.process([trk], frame_shape=(720, 1280), frame_index=f + 1, fps=10.0, enable_heatmap=False)
        alerts.extend(out.new_alerts)

    assert any(a.event_type == "wrong_way" for a in alerts)
    assert out.behavior_stats.wrong_way_total == 1
    assert "WRONG WAY" in out.tracks[0].behavior_flags


def test_stalled_vehicle_outside_vs_inside_exempt_bay():
    rules = AnalyticsRulesConfig(
        zones=[
            PolygonZone(
                id="loading_bay",
                name="Loading Bay",
                points=[(0.0, 0.0), (0.3, 0.0), (0.3, 1.0), (0.0, 1.0)],
                normalized=True,
                target_classes=["car"],
            )
        ],
        behavior=BehaviorSafetyConfig(
            enable_near_miss=False,
            enable_stalled_vehicle=True,
            stalled_duration_sec=1.0,
            stalled_displacement_px=10.0,
            exempt_zone_ids=["loading_bay"],
        ),
    )
    engine = SpatialAnalyticsEngine(rules)

    alerts = []
    # Track 1 parked inside loading_bay (x=100); Track 2 stopped in active lane (x=700)
    for f in range(15):
        tracks = [
            Track(
                track_id=1,
                bbox=(60, 300, 140, 360),
                confidence=0.9,
                class_id=2,
                class_name="car",
                trail=[(100, 360)],
            ),
            Track(
                track_id=2,
                bbox=(660, 300, 740, 360),
                confidence=0.9,
                class_id=2,
                class_name="car",
                trail=[(700, 360)],
            ),
        ]
        out = engine.process(tracks, frame_shape=(720, 1280), frame_index=f + 1, fps=10.0, enable_heatmap=False)
        alerts.extend(out.new_alerts)

    stalled_alerts = [a for a in alerts if a.event_type == "stalled_vehicle"]
    assert len(stalled_alerts) == 1
    assert stalled_alerts[0].track_id == 2
    assert out.behavior_stats.stalled_active == 1

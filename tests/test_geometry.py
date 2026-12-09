"""Unit tests for polygon containment, directional tripwires, and homography."""

from sentinel_vision.analytics.geometry import (
    HomographyEstimator,
    oriented_line_crossing,
    point_in_polygon,
    segments_intersect,
)
from sentinel_vision.schemas import HomographyCalibration


def test_point_in_polygon():
    square = [(10.0, 10.0), (100.0, 10.0), (100.0, 100.0), (10.0, 100.0)]
    assert point_in_polygon((50.0, 50.0), square) is True
    assert point_in_polygon((5.0, 50.0), square) is False
    assert point_in_polygon((150.0, 150.0), square) is False


def test_segments_intersect_and_oriented_crossing():
    # Horizontal line from left to right at y=50
    line_start = (0.0, 50.0)
    line_end = (100.0, 50.0)

    assert segments_intersect((50.0, 40.0), (50.0, 60.0), line_start, line_end) is True
    assert segments_intersect((50.0, 10.0), (50.0, 30.0), line_start, line_end) is False

    # Downward vs upward crossings must report opposite directions
    d_down = oriented_line_crossing((50.0, 40.0), (50.0, 60.0), line_start, line_end)
    d_up = oriented_line_crossing((50.0, 60.0), (50.0, 40.0), line_start, line_end)
    assert d_down in {"in", "out"}
    assert d_up in {"in", "out"}
    assert d_down != d_up


def test_homography_speed_estimation():
    calib = HomographyCalibration(
        enabled=True,
        image_points=[(0, 0), (100, 0), (100, 100), (0, 100)],
        world_points_meters=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
    )
    est = HomographyEstimator(calib)
    # 10 pixels = 1 meter; moving 10 px/frame at 10 FPS = 10 m/s = 36.0 km/h
    trail = [(0.0, 50.0), (10.0, 50.0), (20.0, 50.0), (30.0, 50.0)]
    speed = est.estimate_speed_kmh(trail, fps=10.0, window=4)
    assert speed is not None
    assert 35.0 <= speed <= 37.0

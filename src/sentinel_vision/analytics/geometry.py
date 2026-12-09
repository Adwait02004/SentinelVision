"""Computational geometry helpers for zones, tripwires, and homography speed."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from sentinel_vision.schemas import HomographyCalibration


def to_pixel_points(
    points: list[tuple[float, float]],
    normalized: bool,
    width: int,
    height: int,
) -> list[tuple[float, float]]:
    """Convert normalized [0..1] coordinates to frame pixel coordinates."""
    if not normalized:
        return [(float(x), float(y)) for x, y in points]
    return [(float(x * width), float(y * height)) for x, y in points]


def point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test (returns True if inside or on boundary)."""
    if len(polygon) < 3:
        return False
    px, py = point
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) if (yj - yi) != 0 else 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


def _ccw(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    """Check whether closed segment p1-p2 intersects segment q1-q2."""
    d1 = _ccw(q1, q2, p1)
    d2 = _ccw(q1, q2, p2)
    d3 = _ccw(p1, p2, q1)
    d4 = _ccw(p1, p2, q2)

    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    )


def oriented_line_crossing(
    prev_pt: tuple[float, float],
    curr_pt: tuple[float, float],
    line_start: tuple[float, float],
    line_end: tuple[float, float],
) -> Literal["in", "out"] | None:
    """Determine if motion prev_pt -> curr_pt crossed line_start -> line_end and its direction.

    Cross product sign between line vector (S->E) and motion vector (prev->curr)
    consistently separates left-to-right ("in") vs right-to-left ("out") crossings.
    """
    if prev_pt == curr_pt:
        return None
    if not segments_intersect(prev_pt, curr_pt, line_start, line_end):
        return None

    lx = line_end[0] - line_start[0]
    ly = line_end[1] - line_start[1]
    mx = curr_pt[0] - prev_pt[0]
    my = curr_pt[1] - prev_pt[1]
    cross = lx * my - ly * mx
    if abs(cross) < 1e-6:
        return None
    return "in" if cross > 0 else "out"


class HomographyEstimator:
    """Perspective projection from image plane pixels to ground-plane meters."""

    def __init__(self, calibration: HomographyCalibration) -> None:
        self.enabled = (
            calibration.enabled
            and len(calibration.image_points) == 4
            and len(calibration.world_points_meters) == 4
        )
        self._matrix: np.ndarray | None = None
        if self.enabled:
            src = np.asarray(calibration.image_points, dtype=np.float32)
            dst = np.asarray(calibration.world_points_meters, dtype=np.float32)
            self._matrix = cv2.getPerspectiveTransform(src, dst)

    def pixel_to_world(self, point: tuple[float, float]) -> tuple[float, float] | None:
        if not self.enabled or self._matrix is None:
            return None
        pts = np.array([[[point[0], point[1]]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pts, self._matrix)
        return float(transformed[0, 0, 0]), float(transformed[0, 0, 1])

    def estimate_speed_kmh(
        self,
        trail: list[tuple[float, float]],
        fps: float,
        window: int = 8,
    ) -> float | None:
        """Estimate smoothed ground speed in km/h over the last `window` trail points."""
        if not self.enabled or len(trail) < 3 or fps <= 0:
            return None
        recent = trail[-window:]
        p_start = self.pixel_to_world(recent[0])
        p_end = self.pixel_to_world(recent[-1])
        if p_start is None or p_end is None:
            return None
        dist_m = float(np.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1]))
        dt_sec = (len(recent) - 1) / fps
        if dt_sec <= 0:
            return None
        speed_kmh = (dist_m / dt_sec) * 3.6
        # Clamp physically implausible spikes from bounding-box jitter
        if speed_kmh > 180.0:
            return None
        return round(speed_kmh, 1)

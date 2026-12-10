"""OpenCV HUD renderer for bounding boxes, trails, zones, tripwires, and heatmaps."""

from __future__ import annotations

import cv2
import numpy as np

from sentinel_vision.analytics.geometry import to_pixel_points
from sentinel_vision.schemas import (
    AnalyticsRulesConfig,
    NearMissLink,
    Track,
    TripwireStats,
    ZoneStats,
)

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "person": (110, 231, 183),     # Mint green (BGR)
    "car": (248, 189, 56),         # Sky blue (BGR)
    "truck": (60, 146, 251),       # Amber/Orange
    "bus": (168, 85, 247),         # Purple
    "motorcycle": (94, 234, 212),  # Teal
    "bicycle": (244, 114, 182),    # Pink
}


def _hex_to_bgr(hex_color: str, fallback: tuple[int, int, int] = (56, 189, 248)) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    if len(cleaned) != 6:
        return fallback
    r = int(cleaned[0:2], 16)
    g = int(cleaned[2:4], 16)
    b = int(cleaned[4:6], 16)
    return (b, g, r)


def render_annotated_frame(
    frame_bgr: np.ndarray,
    tracks: list[Track],
    rules: AnalyticsRulesConfig,
    zone_stats: list[ZoneStats],
    tripwire_stats: list[TripwireStats],
    near_miss_links: list[NearMissLink] | None = None,
    heatmap_uint8: np.ndarray | None = None,
    show_boxes: bool = True,
    show_trails: bool = True,
    show_heatmap: bool = False,
    show_zones: bool = True,
) -> np.ndarray:
    """Draw detections, tracking trails, spatial zones, tripwires, and heatmap."""
    canvas = frame_bgr.copy()
    height, width = canvas.shape[:2]

    # 1. Optional occupancy heatmap overlay
    if show_heatmap and heatmap_uint8 is not None and np.any(heatmap_uint8 > 10):
        heat_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        mask = heatmap_uint8 > 12
        blended = cv2.addWeighted(canvas, 0.68, heat_color, 0.32, 0.0)
        canvas[mask] = blended[mask]

    # 2. Polygon Zones
    if show_zones and rules.zones:
        zone_map = {z.id: z for z in zone_stats}
        overlay = canvas.copy()
        for zone in rules.zones:
            pts = np.array(
                to_pixel_points(zone.points, zone.normalized, width, height),
                dtype=np.int32,
            )
            color = _hex_to_bgr(zone.color_hex, (0, 165, 255))
            cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0.0, canvas)

        for zone in rules.zones:
            pts = np.array(
                to_pixel_points(zone.points, zone.normalized, width, height),
                dtype=np.int32,
            )
            color = _hex_to_bgr(zone.color_hex, (0, 165, 255))
            cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
            stat = zone_map.get(zone.id)
            occ = stat.active_occupants if stat else 0
            label = f"{zone.name} | Occ: {occ}"
            tx, ty = int(pts[0][0]), max(22, int(pts[0][1]) - 8)
            cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    # 3. Directional Tripwires
    if show_zones and rules.tripwires:
        line_map = {t.id: t for t in tripwire_stats}
        for line in rules.tripwires:
            p1, p2 = to_pixel_points([line.start, line.end], line.normalized, width, height)
            ip1 = (int(p1[0]), int(p1[1]))
            ip2 = (int(p2[0]), int(p2[1]))
            color = _hex_to_bgr(line.color_hex, (248, 189, 56))
            cv2.line(canvas, ip1, ip2, color, 2, cv2.LINE_AA)
            cv2.circle(canvas, ip1, 5, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, ip2, 5, color, -1, cv2.LINE_AA)

            stat = line_map.get(line.id)
            in_c = stat.in_count if stat else 0
            out_c = stat.out_count if stat else 0
            mid = ((ip1[0] + ip2[0]) // 2 - 70, max(24, (ip1[1] + ip2[1]) // 2 - 10))
            cv2.putText(
                canvas,
                f"{line.name}: IN {in_c} / OUT {out_c}",
                mid,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

    # 4. Near-Miss Hazard Vectors
    if near_miss_links:
        for link in near_miss_links:
            p1 = (int(link.person_pt[0]), int(link.person_pt[1]))
            p2 = (int(link.vehicle_pt[0]), int(link.vehicle_pt[1]))
            cv2.line(canvas, p1, p2, (68, 68, 239), 2, cv2.LINE_AA)
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2 - 8)
            cv2.putText(
                canvas,
                f"NEAR MISS TTC {link.ttc_sec:.1f}s",
                mid,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (68, 68, 239),
                2,
                cv2.LINE_AA,
            )

    # 5. Motion Trails & Tracked Bounding Boxes
    for trk in tracks:
        color = CLASS_COLORS.get(trk.class_name, (226, 232, 240))
        if trk.behavior_flags:
            color = (68, 68, 239) if any(f in ("NEAR MISS", "WRONG WAY") for f in trk.behavior_flags) else (11, 158, 245)
        if show_trails and len(trk.trail) >= 2:
            pts = np.array(trk.trail, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

        if show_boxes:
            x1, y1, x2, y2 = [int(v) for v in trk.bbox]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            speed_txt = f" {trk.speed_kmh:.0f}km/h" if trk.speed_kmh is not None else ""
            flag_txt = f" [{', '.join(trk.behavior_flags)}]" if trk.behavior_flags else ""
            label = f"#{trk.track_id} {trk.class_name} {trk.confidence:.2f}{speed_txt}{flag_txt}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ly1 = max(0, y1 - th - 8)
            cv2.rectangle(canvas, (x1, ly1), (x1 + tw + 8, ly1 + th + 8), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, ly1 + th + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (15, 23, 42),
                1,
                cv2.LINE_AA,
            )

    return canvas

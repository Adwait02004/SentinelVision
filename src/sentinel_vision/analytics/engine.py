"""Stateful spatial & temporal analytics engine (zones, dwell, tripwires, heatmaps)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import cv2
import numpy as np

from sentinel_vision.analytics.geometry import (
    HomographyEstimator,
    oriented_line_crossing,
    point_in_polygon,
    to_pixel_points,
)
from sentinel_vision.schemas import (
    AlertEvent,
    AlertSeverity,
    AnalyticsRulesConfig,
    Track,
    TripwireStats,
    ZoneStats,
)


@dataclass
class _ZoneRuntime:
    enter_frame: dict[int, int] = field(default_factory=dict)
    counted_entries: set[int] = field(default_factory=set)
    last_intrusion_alert: dict[int, float] = field(default_factory=dict)
    last_dwell_alert: dict[int, float] = field(default_factory=dict)
    total_entries: int = 0
    max_dwell_sec: float = 0.0


@dataclass
class _TripwireRuntime:
    in_count: int = 0
    out_count: int = 0
    crossed_frames: dict[int, int] = field(default_factory=dict)


@dataclass
class AnalyticsOutput:
    tracks: list[Track]
    new_alerts: list[AlertEvent]
    zone_stats: list[ZoneStats]
    tripwire_stats: list[TripwireStats]
    heatmap_uint8: np.ndarray | None


class SpatialAnalyticsEngine:
    """Evaluates tracked objects against polygons, tripwires, and ground homography."""

    def __init__(self, rules: AnalyticsRulesConfig) -> None:
        self.rules = rules
        self.homography = HomographyEstimator(rules.calibration)
        self._zone_state: dict[str, _ZoneRuntime] = {}
        self._tripwire_state: dict[str, _TripwireRuntime] = {}
        self._prev_footprints: dict[int, tuple[float, float]] = {}
        self._heatmap: np.ndarray | None = None
        self._sync_rule_states()

    def update_rules(self, rules: AnalyticsRulesConfig) -> None:
        self.rules = rules
        self.homography = HomographyEstimator(rules.calibration)
        self._sync_rule_states()

    def reset(self) -> None:
        self._zone_state.clear()
        self._tripwire_state.clear()
        self._prev_footprints.clear()
        self._heatmap = None
        self._sync_rule_states()

    def _sync_rule_states(self) -> None:
        zone_ids = {z.id for z in self.rules.zones}
        for zid in list(self._zone_state):
            if zid not in zone_ids:
                del self._zone_state[zid]
        for z in self.rules.zones:
            self._zone_state.setdefault(z.id, _ZoneRuntime())

        line_ids = {t.id for t in self.rules.tripwires}
        for lid in list(self._tripwire_state):
            if lid not in line_ids:
                del self._tripwire_state[lid]
        for t in self.rules.tripwires:
            self._tripwire_state.setdefault(t.id, _TripwireRuntime())

    def process(
        self,
        tracks: list[Track],
        frame_shape: tuple[int, int],
        frame_index: int,
        fps: float,
        enable_heatmap: bool = True,
    ) -> AnalyticsOutput:
        height, width = frame_shape
        now_sec = frame_index / max(fps, 1.0)
        new_alerts: list[AlertEvent] = []

        # 1. Update spatial occupancy heatmap
        heatmap_u8: np.ndarray | None = None
        if enable_heatmap:
            if self._heatmap is None or self._heatmap.shape != (height, width):
                self._heatmap = np.zeros((height, width), dtype=np.float32)
            self._heatmap *= 0.96
            for trk in tracks:
                x1, y1, x2, y2 = trk.bbox
                cx = int(np.clip((x1 + x2) * 0.5, 0, width - 1))
                cy = int(np.clip(y2, 0, height - 1))
                cv2.circle(self._heatmap, (cx, cy), 18, 1.2, -1)
            clipped = np.clip(self._heatmap * 28.0, 0, 255).astype(np.uint8)
            heatmap_u8 = clipped

        # 2. Estimate real-world speed for each track via homography
        enriched_tracks: list[Track] = []
        active_ids: set[int] = set()
        footprints: dict[int, tuple[float, float]] = {}

        for trk in tracks:
            active_ids.add(trk.track_id)
            x1, y1, x2, y2 = trk.bbox
            footprint = ((x1 + x2) * 0.5, y2)
            footprints[trk.track_id] = footprint
            speed = self.homography.estimate_speed_kmh(trk.trail, fps=fps)
            enriched_tracks.append(trk.model_copy(update={"speed_kmh": speed}))

        # 3. Evaluate Polygon Zones (intrusion + dwell time)
        zone_stats: list[ZoneStats] = []
        for zone in self.rules.zones:
            state = self._zone_state[zone.id]
            poly_px = to_pixel_points(zone.points, zone.normalized, width, height)
            current_occupants = 0

            for trk in enriched_tracks:
                if zone.target_classes and trk.class_name not in zone.target_classes:
                    continue
                fp = footprints[trk.track_id]
                inside = point_in_polygon(fp, poly_px)

                if inside:
                    current_occupants += 1
                    if trk.track_id not in state.enter_frame:
                        state.enter_frame[trk.track_id] = frame_index
                        if trk.track_id not in state.counted_entries:
                            state.counted_entries.add(trk.track_id)
                            state.total_entries += 1
                        last_at = state.last_intrusion_alert.get(trk.track_id, -1e9)
                        if now_sec - last_at >= zone.cooldown_sec:
                            state.last_intrusion_alert[trk.track_id] = now_sec
                            new_alerts.append(
                                AlertEvent(
                                    id=str(uuid.uuid4())[:8],
                                    event_type="zone_intrusion",
                                    severity=zone.severity,
                                    rule_id=zone.id,
                                    rule_name=zone.name,
                                    track_id=trk.track_id,
                                    class_name=trk.class_name,
                                    message=f"{trk.class_name} #{trk.track_id} entered {zone.name}",
                                    speed_kmh=trk.speed_kmh,
                                )
                            )
                    else:
                        dwell_sec = (frame_index - state.enter_frame[trk.track_id]) / max(fps, 1.0)
                        state.max_dwell_sec = max(state.max_dwell_sec, dwell_sec)
                        if dwell_sec >= zone.dwell_threshold_sec:
                            last_at = state.last_dwell_alert.get(trk.track_id, -1e9)
                            if now_sec - last_at >= zone.cooldown_sec:
                                state.last_dwell_alert[trk.track_id] = now_sec
                                new_alerts.append(
                                    AlertEvent(
                                        id=str(uuid.uuid4())[:8],
                                        event_type="zone_dwell",
                                        severity=zone.severity,
                                        rule_id=zone.id,
                                        rule_name=zone.name,
                                        track_id=trk.track_id,
                                        class_name=trk.class_name,
                                        dwell_sec=round(dwell_sec, 1),
                                        speed_kmh=trk.speed_kmh,
                                        message=(
                                            f"{trk.class_name} #{trk.track_id} dwelling in "
                                            f"{zone.name} ({dwell_sec:.1f}s)"
                                        ),
                                    )
                                )
                else:
                    state.enter_frame.pop(trk.track_id, None)

            # Cleanup vanished tracks from active enter_frame
            for tid in list(state.enter_frame):
                if tid not in active_ids:
                    del state.enter_frame[tid]

            zone_stats.append(
                ZoneStats(
                    id=zone.id,
                    name=zone.name,
                    active_occupants=current_occupants,
                    total_entries=state.total_entries,
                    max_dwell_sec=round(state.max_dwell_sec, 1),
                )
            )

        # 4. Evaluate Directional Tripwires
        tripwire_stats: list[TripwireStats] = []
        for line in self.rules.tripwires:
            lstate = self._tripwire_state[line.id]
            pts_px = to_pixel_points([line.start, line.end], line.normalized, width, height)
            p_start, p_end = pts_px[0], pts_px[1]

            for trk in enriched_tracks:
                if line.target_classes and trk.class_name not in line.target_classes:
                    continue
                prev_fp = self._prev_footprints.get(trk.track_id)
                curr_fp = footprints[trk.track_id]
                if prev_fp is None:
                    continue

                # If current footprint lies collinearly on the infinite line, hold prev_fp
                # until the object steps clearly onto the far side (prevents boundary misses).
                line_cross = (p_end[0] - p_start[0]) * (curr_fp[1] - p_start[1]) - (
                    p_end[1] - p_start[1]
                ) * (curr_fp[0] - p_start[0])
                if abs(line_cross) < 1e-6:
                    footprints[trk.track_id] = prev_fp
                    continue

                # Debounce same track re-crossing within 12 frames due to jitter
                last_cross = lstate.crossed_frames.get(trk.track_id, -999)
                if frame_index - last_cross < 12:
                    continue

                direction = oriented_line_crossing(prev_fp, curr_fp, p_start, p_end)
                if direction == "in":
                    lstate.in_count += 1
                    lstate.crossed_frames[trk.track_id] = frame_index
                    new_alerts.append(
                        AlertEvent(
                            id=str(uuid.uuid4())[:8],
                            event_type="line_cross_in",
                            severity=AlertSeverity.INFO,
                            rule_id=line.id,
                            rule_name=line.name,
                            track_id=trk.track_id,
                            class_name=trk.class_name,
                            speed_kmh=trk.speed_kmh,
                            message=f"{trk.class_name} #{trk.track_id} crossed {line.name} (IN)",
                        )
                    )
                elif direction == "out":
                    lstate.out_count += 1
                    lstate.crossed_frames[trk.track_id] = frame_index
                    new_alerts.append(
                        AlertEvent(
                            id=str(uuid.uuid4())[:8],
                            event_type="line_cross_out",
                            severity=AlertSeverity.INFO,
                            rule_id=line.id,
                            rule_name=line.name,
                            track_id=trk.track_id,
                            class_name=trk.class_name,
                            speed_kmh=trk.speed_kmh,
                            message=f"{trk.class_name} #{trk.track_id} crossed {line.name} (OUT)",
                        )
                    )

            tripwire_stats.append(
                TripwireStats(
                    id=line.id,
                    name=line.name,
                    in_count=lstate.in_count,
                    out_count=lstate.out_count,
                    total_count=lstate.in_count + lstate.out_count,
                )
            )

        # Update previous footprints for active tracks
        for tid in list(self._prev_footprints):
            if tid not in active_ids:
                del self._prev_footprints[tid]
        self._prev_footprints.update(footprints)

        return AnalyticsOutput(
            tracks=enriched_tracks,
            new_alerts=new_alerts,
            zone_stats=zone_stats,
            tripwire_stats=tripwire_stats,
            heatmap_uint8=heatmap_u8,
        )

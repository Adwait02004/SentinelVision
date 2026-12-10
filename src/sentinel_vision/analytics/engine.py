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
    BehaviorStats,
    NearMissLink,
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
    behavior_stats: BehaviorStats
    near_miss_links: list[NearMissLink]
    heatmap_uint8: np.ndarray | None


VEHICLE_CLASSES: frozenset[str] = frozenset({"car", "truck", "bus", "motorcycle"})


class SpatialAnalyticsEngine:
    """Evaluates tracked objects against polygons, tripwires, and ground homography."""

    def __init__(self, rules: AnalyticsRulesConfig) -> None:
        self.rules = rules
        self.homography = HomographyEstimator(rules.calibration)
        self._zone_state: dict[str, _ZoneRuntime] = {}
        self._tripwire_state: dict[str, _TripwireRuntime] = {}
        self._prev_footprints: dict[int, tuple[float, float]] = {}
        self._stalled_since_frame: dict[int, int] = {}
        self._stalled_anchor: dict[int, tuple[float, float]] = {}
        self._last_stalled_alert: dict[int, float] = {}
        self._last_wrong_way_alert: dict[tuple[str, int], float] = {}
        self._last_near_miss_alert: dict[tuple[int, int], float] = {}
        self._near_miss_total = 0
        self._wrong_way_total = 0
        self._stalled_total = 0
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
        self._stalled_since_frame.clear()
        self._stalled_anchor.clear()
        self._last_stalled_alert.clear()
        self._last_wrong_way_alert.clear()
        self._last_near_miss_alert.clear()
        self._near_miss_total = 0
        self._wrong_way_total = 0
        self._stalled_total = 0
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

        # 5. Behavioral Safety Intelligence (Near-Miss, Wrong-Way, Stalled Vehicle)
        track_flags: dict[int, list[str]] = {t.track_id: [] for t in enriched_tracks}
        near_miss_links = self._evaluate_near_misses(
            enriched_tracks, footprints, width, height, fps, now_sec, track_flags, new_alerts
        )
        self._evaluate_wrong_way(
            enriched_tracks, footprints, width, height, now_sec, track_flags, new_alerts
        )
        stalled_active = self._evaluate_stalled_vehicles(
            enriched_tracks, footprints, width, height, frame_index, fps, now_sec, track_flags, new_alerts
        )
        final_tracks = [
            t.model_copy(update={"behavior_flags": track_flags[t.track_id]})
            if track_flags[t.track_id]
            else t
            for t in enriched_tracks
        ]

        # Update previous footprints for active tracks
        for tid in list(self._prev_footprints):
            if tid not in active_ids:
                del self._prev_footprints[tid]
                self._stalled_since_frame.pop(tid, None)
                self._stalled_anchor.pop(tid, None)
        self._prev_footprints.update(footprints)

        return AnalyticsOutput(
            tracks=final_tracks,
            new_alerts=new_alerts,
            zone_stats=zone_stats,
            tripwire_stats=tripwire_stats,
            behavior_stats=BehaviorStats(
                near_miss_active=len(near_miss_links),
                near_miss_total=self._near_miss_total,
                wrong_way_total=self._wrong_way_total,
                stalled_active=stalled_active,
                stalled_total=self._stalled_total,
            ),
            near_miss_links=near_miss_links,
            heatmap_uint8=heatmap_u8,
        )

    def _footprint_world_and_vel(
        self,
        trk: Track,
        footprint: tuple[float, float],
        width: int,
        height: int,
        fps: float,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Map footprint & recent velocity to meters/sec (or scaled 20m-plane fallback)."""
        trail = trk.trail[-6:] if len(trk.trail) >= 2 else [footprint, footprint]
        p0, p1 = trail[0], trail[-1]
        dt = max((len(trail) - 1) / max(fps, 1.0), 1e-3)

        if self.homography.enabled:
            w_curr = self.homography.pixel_to_world(footprint)
            w0 = self.homography.pixel_to_world(p0)
            w1 = self.homography.pixel_to_world(p1)
            if w_curr is not None and w0 is not None and w1 is not None:
                return w_curr, ((w1[0] - w0[0]) / dt, (w1[1] - w0[1]) / dt)

        # Fallback: map frame normalized coords onto an approximate 24m x 16m ground span
        sx, sy = 24.0 / max(width, 1), 16.0 / max(height, 1)
        pos = (footprint[0] * sx, footprint[1] * sy)
        vel = (((p1[0] - p0[0]) * sx) / dt, ((p1[1] - p0[1]) * sy) / dt)
        return pos, vel

    def _evaluate_near_misses(
        self,
        tracks: list[Track],
        footprints: dict[int, tuple[float, float]],
        width: int,
        height: int,
        fps: float,
        now_sec: float,
        track_flags: dict[int, list[str]],
        new_alerts: list[AlertEvent],
    ) -> list[NearMissLink]:
        cfg = self.rules.behavior
        if not cfg.enable_near_miss:
            return []

        persons = [t for t in tracks if t.class_name == "person"]
        vehicles = [t for t in tracks if t.class_name in VEHICLE_CLASSES]
        if not persons or not vehicles:
            return []

        links: list[NearMissLink] = []
        for p in persons:
            p_fp = footprints[p.track_id]
            p_pos, p_vel = self._footprint_world_and_vel(p, p_fp, width, height, fps)
            for v in vehicles:
                v_fp = footprints[v.track_id]
                v_pos, v_vel = self._footprint_world_and_vel(v, v_fp, width, height, fps)

                rx, ry = p_pos[0] - v_pos[0], p_pos[1] - v_pos[1]
                dist_m = float(np.hypot(rx, ry))
                if dist_m > cfg.near_miss_distance_m or dist_m < 1e-4:
                    continue

                # Closing speed along vector from vehicle -> person
                rvx, rvy = p_vel[0] - v_vel[0], p_vel[1] - v_vel[1]
                closing_mps = -(rx * rvx + ry * rvy) / dist_m
                if closing_mps <= 0.6:
                    continue

                ttc = dist_m / closing_mps
                if 0.0 < ttc <= cfg.near_miss_ttc_sec:
                    links.append(
                        NearMissLink(
                            person_track_id=p.track_id,
                            vehicle_track_id=v.track_id,
                            person_pt=p_fp,
                            vehicle_pt=v_fp,
                            ttc_sec=round(ttc, 2),
                            distance_m=round(dist_m, 2),
                        )
                    )
                    if "NEAR MISS" not in track_flags[p.track_id]:
                        track_flags[p.track_id].append("NEAR MISS")
                    if "NEAR MISS" not in track_flags[v.track_id]:
                        track_flags[v.track_id].append("NEAR MISS")

                    pair_key = (p.track_id, v.track_id)
                    if now_sec - self._last_near_miss_alert.get(pair_key, -1e9) >= cfg.cooldown_sec:
                        self._last_near_miss_alert[pair_key] = now_sec
                        self._near_miss_total += 1
                        new_alerts.append(
                            AlertEvent(
                                id=str(uuid.uuid4())[:8],
                                event_type="near_miss",
                                severity=AlertSeverity.CRITICAL,
                                rule_id="near_miss_ttc",
                                rule_name="Pedestrian Near-Miss Risk",
                                track_id=v.track_id,
                                class_name=v.class_name,
                                speed_kmh=v.speed_kmh,
                                message=(
                                    f"Near-miss risk: {v.class_name} #{v.track_id} & person "
                                    f"#{p.track_id} (dist {dist_m:.1f}m, TTC {ttc:.1f}s)"
                                ),
                            )
                        )
        return links

    def _evaluate_wrong_way(
        self,
        tracks: list[Track],
        footprints: dict[int, tuple[float, float]],
        width: int,
        height: int,
        now_sec: float,
        track_flags: dict[int, list[str]],
        new_alerts: list[AlertEvent],
    ) -> None:
        for lane in self.rules.lanes:
            poly_px = to_pixel_points(lane.points, lane.normalized, width, height)
            ex, ey = lane.expected_vector
            exp_norm = float(np.hypot(ex, ey))
            if exp_norm < 1e-6:
                continue
            ux, uy = ex / exp_norm, ey / exp_norm

            for trk in tracks:
                if lane.target_classes and trk.class_name not in lane.target_classes:
                    continue
                if len(trk.trail) < 4:
                    continue
                fp = footprints[trk.track_id]
                if not point_in_polygon(fp, poly_px):
                    continue

                p0, p1 = trk.trail[-min(len(trk.trail), 8)], trk.trail[-1]
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                disp = float(np.hypot(dx, dy))
                if disp < lane.min_displacement_px:
                    continue

                cos_sim = (dx * ux + dy * uy) / disp
                if cos_sim <= -0.45:
                    if "WRONG WAY" not in track_flags[trk.track_id]:
                        track_flags[trk.track_id].append("WRONG WAY")
                    key = (lane.id, trk.track_id)
                    if now_sec - self._last_wrong_way_alert.get(key, -1e9) >= lane.cooldown_sec:
                        self._last_wrong_way_alert[key] = now_sec
                        self._wrong_way_total += 1
                        new_alerts.append(
                            AlertEvent(
                                id=str(uuid.uuid4())[:8],
                                event_type="wrong_way",
                                severity=AlertSeverity.CRITICAL,
                                rule_id=lane.id,
                                rule_name=lane.name,
                                track_id=trk.track_id,
                                class_name=trk.class_name,
                                speed_kmh=trk.speed_kmh,
                                message=f"Wrong-way {trk.class_name} #{trk.track_id} in {lane.name}",
                            )
                        )

    def _evaluate_stalled_vehicles(
        self,
        tracks: list[Track],
        footprints: dict[int, tuple[float, float]],
        width: int,
        height: int,
        frame_index: int,
        fps: float,
        now_sec: float,
        track_flags: dict[int, list[str]],
        new_alerts: list[AlertEvent],
    ) -> int:
        cfg = self.rules.behavior
        if not cfg.enable_stalled_vehicle:
            return 0

        exempt_polys = [
            to_pixel_points(z.points, z.normalized, width, height)
            for z in self.rules.zones
            if z.id in cfg.exempt_zone_ids
        ]

        stalled_active = 0
        for trk in tracks:
            if trk.class_name not in VEHICLE_CLASSES:
                continue
            fp = footprints[trk.track_id]
            if any(point_in_polygon(fp, poly) for poly in exempt_polys):
                self._stalled_since_frame.pop(trk.track_id, None)
                self._stalled_anchor.pop(trk.track_id, None)
                continue

            anchor = self._stalled_anchor.get(trk.track_id)
            if anchor is None:
                self._stalled_anchor[trk.track_id] = fp
                self._stalled_since_frame[trk.track_id] = frame_index
                continue

            drift_px = float(np.hypot(fp[0] - anchor[0], fp[1] - anchor[1]))
            is_slow = trk.speed_kmh is None or trk.speed_kmh <= cfg.stalled_speed_kmh
            if drift_px <= cfg.stalled_displacement_px and is_slow:
                stalled_sec = (frame_index - self._stalled_since_frame[trk.track_id]) / max(fps, 1.0)
                if stalled_sec >= cfg.stalled_duration_sec:
                    stalled_active += 1
                    if "STALLED" not in track_flags[trk.track_id]:
                        track_flags[trk.track_id].append("STALLED")
                    if now_sec - self._last_stalled_alert.get(trk.track_id, -1e9) >= cfg.cooldown_sec:
                        self._last_stalled_alert[trk.track_id] = now_sec
                        self._stalled_total += 1
                        new_alerts.append(
                            AlertEvent(
                                id=str(uuid.uuid4())[:8],
                                event_type="stalled_vehicle",
                                severity=AlertSeverity.WARNING,
                                rule_id="stalled_vehicle",
                                rule_name="Stalled / Stopped Vehicle",
                                track_id=trk.track_id,
                                class_name=trk.class_name,
                                dwell_sec=round(stalled_sec, 1),
                                speed_kmh=trk.speed_kmh,
                                message=(
                                    f"Stopped {trk.class_name} #{trk.track_id} outside bay "
                                    f"({stalled_sec:.1f}s)"
                                ),
                            )
                        )
            else:
                self._stalled_anchor[trk.track_id] = fp
                self._stalled_since_frame[trk.track_id] = frame_index

        return stalled_active

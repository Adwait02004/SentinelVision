"""Pure Python/SciPy ByteTrack Multi-Object Tracker with two-stage association."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from scipy.optimize import linear_sum_assignment

from sentinel_vision.schemas import Detection, Track
from sentinel_vision.tracking.kalman import KalmanBoxTracker, xyah_to_xyxy, xyxy_to_xyah


class TrackState(IntEnum):
    NEW = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (len(boxes_a), len(boxes_b))."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    xx1 = np.maximum(ax1, bx1)
    yy1 = np.maximum(ay1, by1)
    xx2 = np.minimum(ax2, bx2)
    yy2 = np.minimum(ay2, by2)

    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-6
    return inter / union


def linear_assignment_iou(
    tracks: list[_STrack],
    detections: list[Detection],
    cost_threshold: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Solve optimal bipartite matching on (1 - IoU) cost matrix."""
    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))

    t_boxes = np.asarray([t.bbox for t in tracks], dtype=np.float64)
    d_boxes = np.asarray([d.bbox for d in detections], dtype=np.float64)
    iou = compute_iou_matrix(t_boxes, d_boxes)
    cost = 1.0 - iou

    # Prevent matching completely different object classes when cost is ambiguous
    for ti, trk in enumerate(tracks):
        for di, det in enumerate(detections):
            if trk.class_id != det.class_id:
                cost[ti, di] += 0.35

    row_idx, col_idx = linear_sum_assignment(cost)
    matches: list[tuple[int, int]] = []
    matched_t: set[int] = set()
    matched_d: set[int] = set()

    for r, c in zip(row_idx, col_idx, strict=True):
        if cost[r, c] <= cost_threshold:
            matches.append((int(r), int(c)))
            matched_t.add(int(r))
            matched_d.add(int(c))

    unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
    unmatched_d = [i for i in range(len(detections)) if i not in matched_d]
    return matches, unmatched_t, unmatched_d


@dataclass
class _STrack:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    mean: np.ndarray
    covariance: np.ndarray
    state: TrackState = TrackState.NEW
    is_activated: bool = False
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    trail: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=32))

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return xyah_to_xyxy(self.mean[:4])

    @property
    def bottom_center(self) -> tuple[float, float]:
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, y2)


class ByteTracker:
    """Two-stage ByteTrack multi-object tracker using Kalman motion prediction."""

    def __init__(
        self,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.50,
        track_buffer: int = 30,
        match_thresh: float = 0.80,
        fps: float = 30.0,
    ) -> None:
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.new_track_thresh = new_track_thresh
        self.max_time_lost = track_buffer
        self.match_thresh = match_thresh
        self.fps = fps

        self.kalman = KalmanBoxTracker()
        self._next_id = 1
        self._tracked: list[_STrack] = []
        self._lost: list[_STrack] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracked.clear()
        self._lost.clear()

    def _allocate_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

    def update(self, detections: list[Detection], fps: float | None = None) -> list[Track]:
        """Advance tracker by one frame and return currently active confirmed tracks."""
        effective_fps = fps if fps and fps > 0 else self.fps

        high_dets: list[Detection] = []
        low_dets: list[Detection] = []
        for det in detections:
            if det.confidence >= self.track_high_thresh:
                high_dets.append(det)
            elif det.confidence >= self.track_low_thresh:
                low_dets.append(det)

        unconfirmed: list[_STrack] = []
        tracked_pool: list[_STrack] = []
        for t in self._tracked:
            if t.is_activated:
                tracked_pool.append(t)
            else:
                unconfirmed.append(t)

        # Predict Kalman states for active + lost tracks
        strack_pool = tracked_pool + self._lost
        for t in strack_pool:
            t.mean, t.covariance = self.kalman.predict(t.mean, t.covariance)
            t.age += 1
            t.time_since_update += 1

        # Stage 1: Associate confirmed + lost tracks with high-confidence detections
        matches1, u_track_idx, u_det_idx = linear_assignment_iou(
            strack_pool, high_dets, cost_threshold=self.match_thresh
        )
        activated: list[_STrack] = []
        refind: list[_STrack] = []

        for ti, di in matches1:
            trk = strack_pool[ti]
            det = high_dets[di]
            self._update_track(trk, det)
            if trk.state == TrackState.TRACKED:
                activated.append(trk)
            else:
                trk.state = TrackState.TRACKED
                trk.is_activated = True
                refind.append(trk)

        # Stage 2: Associate remaining *currently tracked* objects with low-confidence detections
        remaining_tracked = [
            strack_pool[i] for i in u_track_idx if strack_pool[i].state == TrackState.TRACKED
        ]
        matches2, u_rem_tracked_idx, _ = linear_assignment_iou(
            remaining_tracked, low_dets, cost_threshold=min(0.65, self.match_thresh)
        )
        for ti, di in matches2:
            trk = remaining_tracked[ti]
            det = low_dets[di]
            self._update_track(trk, det)
            activated.append(trk)

        lost_now: list[_STrack] = []
        for idx in u_rem_tracked_idx:
            trk = remaining_tracked[idx]
            if trk.state != TrackState.LOST:
                trk.state = TrackState.LOST
                lost_now.append(trk)

        # Stage 3: Associate remaining high-confidence detections with unconfirmed tracks
        rem_high_dets = [high_dets[i] for i in u_det_idx]
        matches3, u_unconf_idx, u_rem_det_idx = linear_assignment_iou(
            unconfirmed, rem_high_dets, cost_threshold=0.75
        )
        for ti, di in matches3:
            trk = unconfirmed[ti]
            det = rem_high_dets[di]
            self._update_track(trk, det)
            trk.is_activated = True
            trk.state = TrackState.TRACKED
            activated.append(trk)

        # Initialize new tracks for unmatched high-confidence detections
        new_tracks: list[_STrack] = []
        for di in u_rem_det_idx:
            det = rem_high_dets[di]
            if det.confidence < self.new_track_thresh:
                continue
            mean, cov = self.kalman.initiate(xyxy_to_xyah(det.bbox))
            trk = _STrack(
                track_id=self._allocate_id(),
                class_id=det.class_id,
                class_name=det.class_name,
                confidence=det.confidence,
                mean=mean,
                covariance=cov,
                state=TrackState.TRACKED,
                is_activated=True,
            )
            trk.trail.append(trk.bottom_center)
            new_tracks.append(trk)

        # Prune expired lost tracks
        surviving_lost: list[_STrack] = []
        matched_lost_ids = {t.track_id for t in refind}
        for t in self._lost:
            if t.track_id in matched_lost_ids:
                continue
            if t.time_since_update <= self.max_time_lost:
                surviving_lost.append(t)

        # Also discard unmatched unconfirmed tracks after 2 missed frames
        surviving_unconfirmed = [
            unconfirmed[i] for i in u_unconf_idx if unconfirmed[i].time_since_update <= 2
        ]

        self._tracked = activated + refind + new_tracks + surviving_unconfirmed
        self._lost = surviving_lost + lost_now

        output: list[Track] = []
        for t in self._tracked:
            if not t.is_activated:
                continue
            vx = float(t.mean[4]) * effective_fps
            vy = float(t.mean[5]) * effective_fps
            output.append(
                Track(
                    track_id=t.track_id,
                    bbox=t.bbox,
                    confidence=t.confidence,
                    class_id=t.class_id,
                    class_name=t.class_name,
                    age=t.age,
                    hits=t.hits,
                    time_since_update=t.time_since_update,
                    velocity_px_s=(vx, vy),
                    trail=list(t.trail),
                )
            )
        return output

    def _update_track(self, trk: _STrack, det: Detection) -> None:
        trk.mean, trk.covariance = self.kalman.update(
            trk.mean, trk.covariance, xyxy_to_xyah(det.bbox)
        )
        trk.confidence = det.confidence
        trk.class_id = det.class_id
        trk.class_name = det.class_name
        trk.hits += 1
        trk.time_since_update = 0
        trk.state = TrackState.TRACKED
        trk.trail.append(trk.bottom_center)

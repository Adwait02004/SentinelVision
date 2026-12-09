"""Quantitative evaluation of ByteTrack + Spatial Analytics under occlusion & jitter."""

from __future__ import annotations

import numpy as np

from sentinel_vision.analytics import SpatialAnalyticsEngine
from sentinel_vision.schemas import (
    AnalyticsRulesConfig,
    Detection,
    TripwireLine,
)
from sentinel_vision.tracking import ByteTracker
from sentinel_vision.tracking.bytetrack import compute_iou_matrix


def evaluate_tracker_and_counting(num_frames: int = 120) -> dict[str, float]:
    """Simulate 4 crossing objects with brief low-confidence occlusions and evaluate MOTA & counts."""
    tracker = ByteTracker(
        track_high_thresh=0.45,
        track_low_thresh=0.10,
        new_track_thresh=0.50,
        track_buffer=20,
        match_thresh=0.80,
        fps=30.0,
    )
    rules = AnalyticsRulesConfig(
        tripwires=[
            TripwireLine(
                id="eval_line",
                name="Eval Line",
                start=(0.5, 0.0),
                end=(0.5, 1.0),
                normalized=True,
                target_classes=["car", "person"],
            )
        ]
    )
    analytics = SpatialAnalyticsEngine(rules)

    total_gt = 0
    total_fp = 0
    total_fn = 0
    id_switches = 0
    prev_gt_to_trk: dict[int, int] = {}
    ious: list[float] = []

    for f in range(num_frames):
        # 4 synthetic ground-truth trajectories moving horizontally across x=640 (normalized 0.5)
        gt_objects = [
            (1, "car", (80.0 + f * 9.0, 220.0, 180.0 + f * 9.0, 280.0)),
            (2, "car", (1100.0 - f * 8.5, 360.0, 1200.0 - f * 8.5, 420.0)),
            (3, "person", (120.0 + f * 6.0, 500.0, 155.0 + f * 6.0, 580.0)),
            (4, "car", (1050.0 - f * 7.0, 600.0, 1150.0 - f * 7.0, 660.0)),
        ]
        dets: list[Detection] = []
        for gid, cname, box in gt_objects:
            # Simulate confidence drop (occlusion) between frames 45..52 for object 1
            conf = 0.22 if (gid == 1 and 45 <= f <= 52) else 0.88
            dets.append(
                Detection(bbox=box, confidence=conf, class_id=2 if cname == "car" else 0, class_name=cname)
            )

        tracks = tracker.update(dets, fps=30.0)
        ana = analytics.process(tracks, frame_shape=(720, 1280), frame_index=f + 1, fps=30.0, enable_heatmap=False)

        total_gt += len(gt_objects)
        if tracks:
            gt_arr = np.array([g[2] for g in gt_objects], dtype=np.float64)
            trk_arr = np.array([t.bbox for t in tracks], dtype=np.float64)
            iou_mat = compute_iou_matrix(gt_arr, trk_arr)
            matched_trk = set()
            matched_gt = 0
            for gi, (gid, _, _) in enumerate(gt_objects):
                best_ti = int(np.argmax(iou_mat[gi]))
                best_iou = float(iou_mat[gi, best_ti])
                if best_iou >= 0.5 and best_ti not in matched_trk:
                    matched_trk.add(best_ti)
                    matched_gt += 1
                    ious.append(best_iou)
                    tid = tracks[best_ti].track_id
                    if gid in prev_gt_to_trk and prev_gt_to_trk[gid] != tid:
                        id_switches += 1
                    prev_gt_to_trk[gid] = tid
            total_fn += len(gt_objects) - matched_gt
            total_fp += len(tracks) - matched_gt
        else:
            total_fn += len(gt_objects)

    mota = 1.0 - (total_fn + total_fp + id_switches) / max(total_gt, 1)
    mean_iou = float(np.mean(ious)) if ious else 0.0
    crossings = ana.tripwire_stats[0]
    metrics = {
        "mota": round(mota, 4),
        "mean_iou": round(mean_iou, 4),
        "id_switches": float(id_switches),
        "tripwire_in": float(crossings.in_count),
        "tripwire_out": float(crossings.out_count),
        "tripwire_total": float(crossings.total_count),
        "expected_crossings": 4.0,
    }
    print("Evaluation Summary:", metrics)
    return metrics


if __name__ == "__main__":
    evaluate_tracker_and_counting()

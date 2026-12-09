"""Unit tests for ByteTrack Kalman filter & two-stage association."""

from sentinel_vision.schemas import Detection
from sentinel_vision.tracking import ByteTracker


def test_bytetrack_preserves_id_across_low_confidence_dip():
    tracker = ByteTracker(
        track_high_thresh=0.5,
        track_low_thresh=0.1,
        new_track_thresh=0.5,
        track_buffer=15,
        match_thresh=0.8,
        fps=30.0,
    )

    seen_ids: list[int] = []
    for frame in range(15):
        x1 = 100.0 + frame * 8.0
        # Simulate occlusion confidence drop on frames 6..9
        conf = 0.20 if 6 <= frame <= 9 else 0.90
        det = Detection(bbox=(x1, 200.0, x1 + 80.0, 260.0), confidence=conf, class_id=2, class_name="car")
        tracks = tracker.update([det])
        assert len(tracks) == 1
        seen_ids.append(tracks[0].track_id)

    assert len(set(seen_ids)) == 1, f"Expected persistent track ID, got {seen_ids}"


def test_bytetrack_tracks_multiple_objects_without_id_swap():
    tracker = ByteTracker(track_high_thresh=0.45, track_low_thresh=0.1, new_track_thresh=0.5)
    for frame in range(10):
        d1 = Detection(bbox=(50.0 + frame * 5.0, 50.0, 110.0 + frame * 5.0, 100.0), confidence=0.9, class_id=2, class_name="car")
        d2 = Detection(bbox=(500.0 - frame * 5.0, 300.0, 560.0 - frame * 5.0, 360.0), confidence=0.85, class_id=0, class_name="person")
        tracks = tracker.update([d1, d2])
        assert len(tracks) == 2
        ids = sorted(t.track_id for t in tracks)
        assert ids == [1, 2]

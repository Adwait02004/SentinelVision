# Architecture & Engineering Design Notes

## 1. System Overview

SentinelVision separates **model execution**, **temporal data association**, **spatial business rules**, and **real-time serving** behind typed interfaces (`pydantic` schemas + `InferenceEngine` protocol):

```
Video / Webcam / Upload
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ InferenceEngine (PyTorch | ONNX FP32 | ONNX INT8)        │
│ - Stride-aligned letterbox resize + NCHW float32 norm    │
│ - Explicit tensor decoding & class-aware NumPy NMS       │
└───────────────────────────┬──────────────────────────────┘
                            │ list[Detection]
                            ▼
┌──────────────────────────────────────────────────────────┐
│ ByteTracker (8-State Kalman + Two-Stage Hungarian IoU)   │
│ - Stage 1: High-conf detections <-> Active + Lost tracks │
│ - Stage 2: Low-conf detections  <-> Remaining tracked    │
│ - Stage 3: Unconfirmed recovery & new track init         │
└───────────────────────────┬──────────────────────────────┘
                            │ list[Track] + motion trails
                            ▼
┌──────────────────────────────────────────────────────────┐
│ SpatialAnalyticsEngine                                   │
│ - Ray-casting polygon intrusion & dwell timers           │
│ - Oriented segment-intersection tripwires (IN vs OUT)    │
│ - 4-point Homography perspective transform -> km/h speed │
│ - Exponential-decay spatial occupancy heatmap            │
└───────────────┬──────────────────────────┬───────────────┘
                │                          │
                ▼                          ▼
        SQLiteEventStore          FastAPI Mission Control
     (Alerts & Benchmarks)   (MJPEG, WebSocket, REST, /metrics)
```

## 2. Key Technical Decisions (Interview Talking Points)

1. **Why implement ByteTrack from scratch instead of `model.track(..., persist=True)`?**
   - Decouples tracking from Ultralytics so **ONNX Runtime** (FP32 and INT8) runs identically to PyTorch without extra runtime overhead.
   - Stage-2 association recovers partially occluded objects whose confidence drops between `track_low_thresh` (0.10) and `track_high_thresh` (0.45), eliminating ID switches without needing heavy Re-ID embeddings on CPU.
   - Class-mismatch penalty (`+0.35` on `1 - IoU` cost) prevents a person passing near a car from stealing the vehicle's track ID.

2. **Why explicit ONNX pre/post-processing?**
   - Many demos rely on `ultralytics` at inference time. Implementing `letterbox()`, inverse coordinate mapping, and class-aware offset NMS in NumPy demonstrates full mastery of YOLO tensor geometry `(1, 4+C, N)` and removes PyTorch as a production serving dependency.

3. **Oriented Tripwire Geometry & Jitter Debouncing**
   - Uses 2D vector cross-product `(line_vec × motion_vec)` on the track's bottom-center footprint (`(cx, y2)`) combined with a 12-frame per-track cooldown to prevent double-counting when bounding boxes jitter near the line.

4. **Perspective Homography for Ground-Plane Speed**
   - Pixel velocity is non-linear under perspective projection. A 4-point `cv2.getPerspectiveTransform` maps image footprints into real-world meters before computing smoothed velocity over a sliding window (`N=8` frames).

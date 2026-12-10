# SentinelVision — Real-Time Computer Vision Spatial & Traffic Analytics Engine

A production-oriented Computer Vision engineering project built for **Applied ML / Computer Vision Engineer** roles. SentinelVision combines **YOLO object detection**, **from-scratch ByteTrack multi-object tracking**, **computational geometry spatial analytics**, **PyTorch vs. ONNX Runtime (FP32 & INT8) benchmarking**, and a **FastAPI Mission Control dashboard** with live interactive ROI drawing.

## Key Engineering Highlights

- **Decoupled Multi-Backend Inference Engine** (`src/sentinel_vision/inference/`):
  - Supports **PyTorch (`.pt`)**, **ONNX Runtime FP32 (`.onnx`)**, **ONNX Runtime Dynamic INT8 (`_int8.onnx`)**, and a deterministic **Synthetic Scene Detector** for offline CI.
  - Explicit stride-aligned **letterbox preprocessing**, `(1, 4+C, N)` / `(1, N, 6)` tensor decoding, inverse coordinate mapping, and **class-aware NumPy NMS** with zero Ultralytics dependency at ONNX runtime.
- **From-Scratch Two-Stage ByteTrack Tracker** (`src/sentinel_vision/tracking/`):
  - 8-state Constant-Velocity **Kalman Filter** (`[cx, cy, a, h, vx, vy, va, vh]`).
  - Two-stage Hungarian bipartite matching (`scipy.optimize.linear_sum_assignment`): Stage 1 associates active/lost tracks with high-confidence detections; Stage 2 recovers occluded objects using low-confidence detections (`0.10 <= conf < 0.45`).
- **Spatial & Behavioral Safety Analytics Engine** (`src/sentinel_vision/analytics/`):
  - **Pedestrian–Vehicle Near-Miss Risk**: Computes pairwise ground-plane closing speed and Time-to-Collision (`TTC`) between pedestrians and vehicles.
  - **Wrong-Way Driving & Stalled Vehicle Detection**: Flags vehicles moving opposite lane direction vectors or stalled outside designated loading bays.
  - **Polygon Zone Intrusion & Dwell-Time Alerts**: Ray-casting point-in-polygon with per-track dwell timers and alert cooldowns persisted to **SQLite**.
  - **Directional Tripwire Counting**: Oriented segment-intersection using 2D vector cross-product (`IN` vs `OUT`) with jitter debouncing.
  - **Homography Ground-Plane Speed Estimation**: 4-point perspective transform (`cv2.getPerspectiveTransform`) projecting pixel footprints into meters for smoothed `km/h` velocity estimation.
  - **Spatial Occupancy Heatmap**: Exponentially decayed density map overlay.
- **Production Serving & Interactive Dashboard** (`src/sentinel_vision/api/`):
  - **FastAPI** server with MJPEG live stream (`/api/stream/mjpeg`), WebSocket telemetry (`/ws/telemetry`), single-image inference (`/api/infer`), hot-swappable inference backends (`/api/backends/{backend}`), live rule CRUD (`/api/rules`), and Prometheus `/metrics`.
  - **Mission Control Web UI** (`/`): Live stream, real-time stage latency breakdown, FPS sparkline, interactive canvas to draw custom polygon zones & tripwires directly on video, and benchmark comparison table.
- **Quantitative Evaluation & Model Optimization** (`scripts/`):
  - `scripts/export_onnx.py`: Exports YOLO to FP32 ONNX and Dynamic INT8 ONNX.
  - `scripts/benchmark.py`: Profiles PyTorch vs ONNX FP32 vs ONNX INT8 (mean / p50 / p95 / p99 latency, FPS, model size MB, IoU agreement).
  - `scripts/evaluate.py`: Measures tracking MOTA, ID switches, mean IoU, and tripwire counting accuracy under simulated occlusion.

## Project Structure

```text
├── configs/default_rules.yaml          # Default zones, tripwires, and homography points
├── docs/ARCHITECTURE.md                # System diagram and interview design notes
├── scripts/
│   ├── export_onnx.py                  # Export .pt -> ONNX FP32 + INT8
│   ├── train.py                        # Fine-tune YOLO + val mAP50 + ONNX export
│   ├── generate_demo_video.py          # Procedural multi-lane traffic simulation video
│   ├── benchmark.py                    # PyTorch vs ONNX FP32 vs INT8 latency/IoU benchmark
│   └── evaluate.py                     # MOTA, ID-switch, and tripwire counting evaluation
├── src/sentinel_vision/
│   ├── inference/                      # Base pre/post-proc, ONNX, PyTorch, Synthetic engines
│   ├── tracking/                       # Kalman Filter + two-stage ByteTrack
│   ├── analytics/                      # Geometry, zone/tripwire engine, OpenCV HUD renderer
│   ├── storage/                        # Thread-safe SQLite alert & benchmark store
│   ├── pipeline.py                     # Real-time threaded video pipeline
│   └── api/                            # FastAPI routes, MJPEG/WS, Mission Control UI
├── tests/                              # Unit & FastAPI integration tests
├── Dockerfile
└── .github/workflows/ci.yml
```

## Quickstart (Windows / Linux / macOS)

### 1. Install dependencies (Python 3.11 or 3.12)

If you have an NVIDIA GPU, omit `--torch-backend cpu`. On CPU-only laptops:

```powershell
.venv\Scripts\activate
uv pip install --torch-backend cpu -e ".[dev]"
```

### 2. Generate demo video & export ONNX models (FP32 + INT8)

```powershell
python scripts/generate_demo_video.py
python scripts/export_onnx.py --model yolo11n.pt
```

### 3. Run quantitative evaluation, benchmarks, and tests

```powershell
pytest
python scripts/evaluate.py
python scripts/benchmark.py --frames 40
```

### 4. Optional: Fine-tune YOLO on a custom dataset

```powershell
# Train on your own YOLO data.yaml (or pass --create-sample-dataset for a quick CPU smoke test)
python scripts/train.py --create-sample-dataset --epochs 10 --device cpu
```

### 5. Launch the live Mission Control Dashboard

```powershell
.\start
# or, with .venv activated:
sentinel
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080) in your browser.

## Measured Results (Local CPU Baseline)

### Inference Runtime Comparison (`yolo11n`, 640×640, 25 frames)

| Backend | Model Size | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (FPS) | IoU Agreement vs PT |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pytorch` | 5.61 MB | 183.65 | 151.81 | 329.98 | 479.72 | 5.45 | baseline |
| `onnx_fp32` | 10.74 MB | 268.50 | 244.35 | 417.79 | 477.51 | 3.72 | 100.0% |
| `onnx_int8` | 3.05 MB | 284.70 | 272.95 | 391.48 | 406.49 | 3.51 | 100.0% |

*Key takeaway*: Dynamic `QUInt8` quantization cuts ONNX model size by **71.6%** (`10.74 MB → 3.05 MB`) and tightens P99 tail latency (`477.5 ms → 406.5 ms`), while PyTorch's native CPU kernels lead mean throughput on this host—highlighting why profiling P50/P95/P99 and deployment footprint together is essential before choosing an edge runtime.

### ByteTrack & Tripwire Evaluation (`scripts/evaluate.py`, 120 frames w/ simulated occlusion)
- **MOTA**: `1.0000`
- **Mean Box IoU**: `0.9979`
- **ID Switches**: `0` (maintained across an 8-frame confidence drop to `0.20`)
- **Tripwire Crossings**: `4 / 4` (`2 IN`, `2 OUT`)

## API & Observability Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Interactive Mission Control Dashboard |
| `GET` | `/api/stream/mjpeg` | Live annotated MJPEG video feed |
| `WS` | `/ws/telemetry` | 10 Hz JSON stream (FPS, latency breakdown, tracks, alerts) |
| `POST` | `/api/infer?return_image=true` | Single-image detection JSON + optional annotated base64 image |
| `POST` | `/api/backends/{backend}` | Hot-swap between `onnx_fp32`, `onnx_int8`, `pytorch`, `synthetic` |
| `GET/PUT` | `/api/rules` | Inspect or dynamically update polygon zones & tripwires |
| `GET` | `/api/benchmarks` | Latest PyTorch vs ONNX FP32 vs INT8 benchmark results |
| `GET` | `/metrics` | Prometheus metrics (`sentinel_pipeline_fps`, `sentinel_zone_occupants`, etc.) |

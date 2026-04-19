# PerceptX — Autonomous Driving Mini Perception Stack

PerceptX is a modular perception stack for autonomous driving experiments. It combines classical lane detection, YOLOv8 object detection, MiDaS monocular depth estimation, centroid tracking, trajectory forecasting, SQLite logging, a Flask API, and a Streamlit dashboard in one Python-first project.

## Features

- Real-time preprocessing with resize, normalization, and optional camera undistortion
- Lane detection with bird's-eye projection, HLS + Sobel thresholding, sliding windows, and polynomial fitting
- Object detection with YOLOv8 through the Ultralytics API
- Monocular depth estimation with Intel MiDaS
- Object tracking with centroid association
- Future path forecasting with a PyTorch LSTM scaffold and a velocity fallback until trained weights are available
- SQLite logging through SQLAlchemy
- Flask REST API for processing frames, querying history, and streaming processed video
- Streamlit dashboard for local playback or backend monitoring

## Pipeline

```mermaid
flowchart TD
    A["Camera / Video Source"] --> B["Preprocessing"]
    B --> C["Lane Detection"]
    C --> D["YOLOv8 Object Detection"]
    D --> E["MiDaS Depth Estimation"]
    E --> F["Tracking + Trajectory Prediction"]
    F --> G["SQLite Logging"]
    G --> H["Flask API"]
    G --> I["Streamlit Dashboard"]
```

## Project Structure

```text
PerceptX/
├── app/
├── data/
│   ├── calibration/
│   └── sample_videos/
├── database/
├── models/
├── notebooks/
├── pipeline/
├── tests/
├── utils/
├── weights/
├── config.yaml
├── main.py
├── README.md
└── requirements.txt
```

## Installation

1. Create and activate a Python 3.10+ environment.
2. Install the dependencies:

```bash
pip install -r requirements.txt
```

The first run downloads YOLOv8 and MiDaS weights automatically, so an internet connection is required the first time those models are used.

## Running PerceptX

```bash
python main.py --mode both
```

Other launch modes:

```bash
python main.py --mode api
python main.py --mode dashboard
```

## Flask API

Default URL: `http://127.0.0.1:5000`

Available endpoints:

- `POST /process_frame`
- `GET /latest_results`
- `GET /history?n=50`
- `GET /video_feed`
- `GET /health`

## Streamlit Dashboard

The dashboard supports:

- Local webcam or uploaded-video processing
- Backend monitoring through the Flask API
- Live metrics for object count, curvature, offset, depth, and FPS
- Time-series charts for object counts and depth
- Sidebar controls for confidence threshold, MiDaS variant, and module toggles

## Training the Trajectory Model

The runtime predictor uses velocity extrapolation until trained weights are provided.

```bash
python -m models.train_lstm --dataset path/to/trajectory_data.npz --output weights/trajectory_lstm.pt
```

Supported dataset formats:

- `.npz` with `inputs` and `targets`
- `.json` or `.jsonl` with `history` and `future`

## Testing

```bash
pytest tests/test_pipeline.py
```

## Notes

- The depth module reports relative depth, not calibrated metric distance.
- The stack runs on CPU and switches to CUDA automatically when available.
- Empty frames, no detections, and short track histories are handled gracefully.

## Future Improvements

- Replace the lane heuristic with a learned segmentation model such as UNet
- Train the LSTM on dataset-specific trajectories
- Add drivable-space and semantic segmentation
- Add PostgreSQL deployment settings for larger deployments
- Add camera extrinsic calibration for metric distance estimation


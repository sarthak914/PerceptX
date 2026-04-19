"""Unit tests for the PerceptX pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from models.depth_estimation import DepthEstimator
from models.trajectory_lstm import TrajectoryPredictor
from pipeline.perception_pipeline import PerceptionPipeline
from utils.preprocessing import FramePreprocessor
from utils.tracker import CentroidTracker


def _synthetic_frame(width: int = 640, height: int = 640) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.line(frame, (220, height), (290, 0), (255, 255, 255), 12)
    cv2.line(frame, (420, height), (350, 0), (255, 255, 255), 12)
    cv2.rectangle(frame, (280, 320), (360, 420), (0, 255, 255), -1)
    return frame


def test_preprocessor_resizes_and_normalizes():
    preprocessor = FramePreprocessor(width=640, height=640)
    result = preprocessor.process(_synthetic_frame(1280, 720))

    assert result["frame"].shape == (640, 640, 3)
    assert result["normalized_frame"].shape == (640, 640, 3)
    assert result["normalized_frame"].dtype == np.float32


def test_tracker_assigns_consistent_ids():
    tracker = CentroidTracker(max_distance=100.0)
    detections = [{"class_name": "car", "confidence": 0.9, "bbox": [10, 10, 50, 50]}]
    first = tracker.update(detections)
    second = tracker.update([{"class_name": "car", "confidence": 0.95, "bbox": [15, 12, 55, 52]}])

    assert first[0]["object_id"] == second[0]["object_id"]


def test_get_object_depths_averages_center_region():
    estimator = DepthEstimator()
    depth_map = np.arange(100, dtype=np.uint8).reshape(10, 10)
    bounding_boxes = [[2, 2, 6, 6]]

    depth_values = estimator.get_object_depths(depth_map, bounding_boxes)

    expected_region = depth_map[2:7, 2:7]
    assert len(depth_values) == 1
    assert depth_values[0]["depth_value"] == float(expected_region.mean())
    assert depth_values[0]["center_x"] == 4
    assert depth_values[0]["center_y"] == 4


def test_trajectory_predictor_returns_future_positions_after_enough_history():
    predictor = TrajectoryPredictor(sequence_length=10, prediction_steps=5, weights_path=None, device="cpu")

    predictions = {}
    for index in range(10):
        tracked = [{"object_id": 7, "bbox": [100 + index * 5, 120, 140 + index * 5, 180]}]
        predictions = predictor.predict(tracked, active_object_ids=[7])

    assert "7" in predictions
    assert len(predictions["7"]) == 5
    assert all("x" in point and "y" in point for point in predictions["7"])


def test_pipeline_runs_with_optional_modules_disabled(tmp_path: Path):
    db_path = tmp_path / "perceptx_test.db"
    config = {
        "project": {"name": "PerceptX", "version": "1.0.0"},
        "frame_width": 640,
        "frame_height": 640,
        "calibration_dir": "data/calibration",
        "calibration_file": "data/calibration/calibrationdata.p",
        "db_path": str(db_path),
        "confidence_threshold": 0.4,
        "lstm_sequence_length": 10,
        "lstm_prediction_steps": 5,
        "trajectory_weights": str(tmp_path / "trajectory.pt"),
        "enable_lane_detection": True,
        "enable_object_detection": False,
        "enable_depth_estimation": False,
        "enable_trajectory_prediction": False,
        "enable_database_logging": True,
    }

    pipeline = PerceptionPipeline(config)
    result = pipeline.process_frame(_synthetic_frame())

    assert result["project"] == "PerceptX"
    assert result["processed_frame"].shape == (640, 640, 3)
    assert "lane" in result
    assert result["frame_id"] == 1
    assert db_path.exists()

"""PerceptX master perception pipeline."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional

import cv2
import yaml

try:
    import torch
except Exception:
    torch = None

from database.db_handler import DatabaseHandler
from models.depth_estimation import DepthEstimator
from models.lane_detection import LaneDetector
from models.object_detection import ObjectDetector
from models.trajectory_lstm import TrajectoryPredictor
from utils.preprocessing import FramePreprocessor
from utils.tracker import CentroidTracker
from utils.visualization import draw_detections, draw_lane_stats, draw_pipeline_stats


def load_config(config_or_path: Any = "config.yaml") -> Dict[str, Any]:
    """Load configuration from a mapping or YAML file."""
    if isinstance(config_or_path, dict):
        return config_or_path

    with open(config_or_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


class PerceptionPipeline:
    """Chain together the perception modules for frame-by-frame processing."""

    def __init__(self, config_or_path: Any = "config.yaml") -> None:
        self.config = load_config(config_or_path)
        self.project_name = self.config.get("project", {}).get("name", "PerceptX")
        self.version = self.config.get("project", {}).get("version", "1.0.0")
        self.device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
        self.frame_id = 0
        self.lock = threading.Lock()

        self.preprocessor = FramePreprocessor(
            width=int(self.config.get("frame_width", 640)),
            height=int(self.config.get("frame_height", 640)),
            calibration_dir=self.config.get("calibration_dir", "data/calibration"),
            calibration_file=self.config.get("calibration_file", "data/calibration/calibrationdata.p"),
        )
        self.lane_detector = LaneDetector(
            frame_width=int(self.config.get("frame_width", 640)),
            frame_height=int(self.config.get("frame_height", 640)),
            source_points=self.config.get("lane_source_points") or None,
            destination_points=self.config.get("lane_destination_points") or None,
        )
        self.object_detector = ObjectDetector(
            model_name=self.config.get("yolo_model", "yolov8n.pt"),
            confidence_threshold=float(self.config.get("confidence_threshold", 0.4)),
            device=self.device,
        )
        self.depth_estimator = DepthEstimator(
            model_type=self.config.get("midas_model", "MiDaS_small"),
            device=self.device,
        )
        self.tracker = CentroidTracker()
        self.trajectory_predictor = TrajectoryPredictor(
            sequence_length=int(self.config.get("lstm_sequence_length", 10)),
            prediction_steps=int(self.config.get("lstm_prediction_steps", 5)),
            weights_path=self.config.get("trajectory_weights", "weights/trajectory_lstm.pt"),
            device=self.device,
        )
        self.db_handler = DatabaseHandler(self.config.get("db_path", "database/perceptx.db"))

    def _is_enabled(self, runtime_options: Dict[str, Any], key: str) -> bool:
        return bool(runtime_options.get(key, self.config.get(key, True)))

    def _runtime_threshold(self, runtime_options: Dict[str, Any]) -> float:
        return float(runtime_options.get("confidence_threshold", self.config.get("confidence_threshold", 0.4)))

    def _apply_runtime_options(self, runtime_options: Dict[str, Any]) -> None:
        self.object_detector.confidence_threshold = self._runtime_threshold(runtime_options)
        midas_model = runtime_options.get("midas_model")
        if midas_model and midas_model != self.depth_estimator.model_type:
            self.depth_estimator = DepthEstimator(model_type=midas_model, device=self.device)

    def process_frame(self, frame, runtime_options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run the full perception stack on a single frame."""
        runtime_options = runtime_options or {}
        with self.lock:
            return self._process_frame(frame, runtime_options)

    def _process_frame(self, frame, runtime_options: Dict[str, Any]) -> Dict[str, Any]:
        if frame is None or frame.size == 0:
            raise ValueError("PerceptX received an empty frame.")

        self._apply_runtime_options(runtime_options)
        self.frame_id += 1
        frame_id = self.frame_id
        timestamp = datetime.now(timezone.utc).isoformat()
        start_time = time.perf_counter()

        prep = self.preprocessor.process(frame)
        working_frame = prep["frame"]

        lane_result = {
            "lane_frame": working_frame.copy(),
            "curvature_radius": None,
            "center_offset": None,
            "detected": False,
        }
        if self._is_enabled(runtime_options, "enable_lane_detection"):
            lane_result = self.lane_detector.process(working_frame)

        detections = []
        if self._is_enabled(runtime_options, "enable_object_detection"):
            _, detections = self.object_detector.detect(working_frame)

        tracked_detections = self.tracker.update(detections)
        predicted_paths = {}
        if self._is_enabled(runtime_options, "enable_trajectory_prediction"):
            predicted_paths = self.trajectory_predictor.predict(
                tracked_detections,
                active_object_ids=self.tracker.objects.keys(),
            )

        depth_map = None
        if self._is_enabled(runtime_options, "enable_depth_estimation"):
            depth_map, depth_values, _ = self.depth_estimator.estimate(working_frame, tracked_detections)
            for detection, depth_value in zip(tracked_detections, depth_values):
                detection["depth_value"] = depth_value["depth_value"]
        else:
            for detection in tracked_detections:
                detection["depth_value"] = None

        output_frame = lane_result["lane_frame"].copy()
        output_frame = draw_detections(output_frame, tracked_detections)
        if self._is_enabled(runtime_options, "enable_trajectory_prediction"):
            output_frame = self.trajectory_predictor.draw_predictions(output_frame, predicted_paths)

        elapsed = max(time.perf_counter() - start_time, 1e-6)
        fps = 1.0 / elapsed
        output_frame = draw_lane_stats(output_frame, lane_result.get("curvature_radius"), lane_result.get("center_offset"))
        output_frame = draw_pipeline_stats(output_frame, fps=fps, object_count=len(tracked_detections))

        for detection in tracked_detections:
            object_id = detection.get("object_id")
            detection["trajectory_prediction"] = predicted_paths.get(str(object_id), [])

        if self._is_enabled(runtime_options, "enable_database_logging"):
            self.db_handler.log_frame(
                frame_id=frame_id,
                timestamp=timestamp,
                detections=tracked_detections,
                lane_data={
                    "curvature_radius": lane_result.get("curvature_radius"),
                    "center_offset": lane_result.get("center_offset"),
                    "fps": fps,
                },
            )

        valid_depths = [item["depth_value"] for item in tracked_detections if item.get("depth_value") is not None]
        avg_depth = float(sum(valid_depths) / len(valid_depths)) if valid_depths else 0.0

        return {
            "project": self.project_name,
            "version": self.version,
            "frame_id": frame_id,
            "timestamp": timestamp,
            "processed_frame": output_frame,
            "depth_map": depth_map,
            "detections": tracked_detections,
            "lane": {
                "curvature_radius": lane_result.get("curvature_radius"),
                "center_offset": lane_result.get("center_offset"),
                "detected": lane_result.get("detected", False),
            },
            "predicted_paths": predicted_paths,
            "stats": {
                "fps": fps,
                "avg_depth": avg_depth,
            },
        }

    def process_video(self, source: Any, runtime_options: Optional[Dict[str, Any]] = None) -> Iterable[Dict[str, Any]]:
        """Yield processed results for each frame in a capture source."""
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open source: {source}")

        try:
            while capture.isOpened():
                ok, frame = capture.read()
                if not ok:
                    break
                yield self.process_frame(frame, runtime_options=runtime_options)
        finally:
            capture.release()

    def to_api_payload(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Convert runtime results into a JSON-serializable payload."""
        return {
            "frame_id": result["frame_id"],
            "timestamp": result["timestamp"],
            "detections": result["detections"],
            "lane": result["lane"],
            "predicted_paths": result["predicted_paths"],
            "stats": result["stats"],
        }

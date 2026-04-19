"""PerceptX object detection powered by YOLOv8."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import cv2

LOGGER = logging.getLogger(__name__)

TARGET_CLASSES = {
    "car",
    "truck",
    "bus",
    "motorcycle",
    "person",
    "bicycle",
    "traffic light",
    "stop sign",
}


class ObjectDetector:
    """Wrapper around Ultralytics YOLO for frame inference."""

    def __init__(self, model_name: str = "yolov8n.pt", confidence_threshold: float = 0.4, device: str = "cpu") -> None:
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.device = device
        self.model = None
        self.last_error = None
        self.initialization_attempted = False

    def _ensure_model(self) -> bool:
        if self.model is not None:
            return True
        if self.initialization_attempted:
            return False

        try:
            self.initialization_attempted = True
            from ultralytics import YOLO

            self.model = YOLO(self.model_name)
            return True
        except Exception as exc:
            self.last_error = str(exc)
            LOGGER.warning("Unable to initialize YOLO model '%s': %s", self.model_name, exc)
            self.model = None
            return False

    def detect(self, frame) -> Tuple[Any, List[Dict[str, Any]]]:
        """Run object detection on the provided frame."""
        annotated_frame = frame.copy()
        if not self._ensure_model():
            return annotated_frame, []

        detections: List[Dict[str, Any]] = []
        try:
            results = self.model.predict(
                source=frame,
                conf=self.confidence_threshold,
                device=self.device,
                verbose=False,
            )
            if not results:
                return annotated_frame, detections

            result = results[0]
            names = result.names
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                label = names.get(class_id, str(class_id))
                if label not in TARGET_CLASSES or confidence < self.confidence_threshold:
                    continue

                x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": label,
                        "confidence": confidence,
                        "bbox": [x1, y1, x2, y2],
                    }
                )

                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(
                    annotated_frame,
                    f"{label} {confidence:.2f}",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 165, 255),
                    2,
                )
        except Exception as exc:
            LOGGER.warning("YOLO inference failed: %s", exc)
            self.last_error = str(exc)
            return annotated_frame, []

        return annotated_frame, detections

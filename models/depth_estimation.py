"""PerceptX monocular depth estimation using MiDaS."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

try:
    import torch
    import torch.nn.functional as F
except Exception:
    torch = None
    F = None

LOGGER = logging.getLogger(__name__)


class DepthEstimator:
    """Estimate relative depth maps and per-object depth values."""

    def __init__(self, model_type: str = "MiDaS_small", device: str = "cpu") -> None:
        self.model_type = model_type
        self.device = device
        self.model = None
        self.transform = None
        self.last_error = None
        self.initialization_attempted = False

    def _ensure_model(self) -> bool:
        if self.model is not None and self.transform is not None:
            return True
        if self.initialization_attempted:
            return False

        if torch is None:
            self.last_error = "PyTorch is not available."
            LOGGER.warning(self.last_error)
            self.initialization_attempted = True
            return False

        try:
            self.initialization_attempted = True
            self.model = torch.hub.load("intel-isl/MiDaS", self.model_type)
            self.model.to(self.device)
            self.model.eval()

            transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
            self.transform = transforms.small_transform if self.model_type == "MiDaS_small" else transforms.dpt_transform
            return True
        except Exception as exc:
            self.last_error = str(exc)
            LOGGER.warning("Unable to initialize MiDaS model '%s': %s", self.model_type, exc)
            self.model = None
            self.transform = None
            return False

    def get_object_depths(
        self,
        depth_map: np.ndarray,
        bounding_boxes: List[Sequence[int]],
        region_size: int = 5,
    ) -> List[Dict[str, float]]:
        """Average a small region at each box center to estimate object depth.

        Args:
            depth_map: A single-channel normalized depth map.
            bounding_boxes: Bounding boxes shaped like ``[x1, y1, x2, y2]``.
            region_size: Width and height of the sampling window.

        Returns:
            A list of depth summaries aligned with ``bounding_boxes``.
        """
        if depth_map.ndim != 2:
            raise ValueError("Depth map must be a single-channel array.")

        height, width = depth_map.shape[:2]
        half_window = max(region_size // 2, 0)
        depth_values: List[Dict[str, float]] = []

        for bbox in bounding_boxes:
            x1, y1, x2, y2 = [int(value) for value in bbox]
            center_x = int(np.clip(round((x1 + x2) / 2.0), 0, width - 1))
            center_y = int(np.clip(round((y1 + y2) / 2.0), 0, height - 1))

            x_start = max(center_x - half_window, 0)
            x_end = min(center_x + half_window + 1, width)
            y_start = max(center_y - half_window, 0)
            y_end = min(center_y + half_window + 1, height)

            region = depth_map[y_start:y_end, x_start:x_end]
            average_depth = float(region.mean()) if region.size > 0 else 0.0
            depth_values.append(
                {
                    "depth_value": average_depth,
                    "center_x": center_x,
                    "center_y": center_y,
                }
            )

        return depth_values

    def estimate(
        self, frame: np.ndarray, detections: List[Dict[str, Any]]
    ) -> Tuple[np.ndarray, List[Dict[str, float]], np.ndarray]:
        """Generate a depth map and sample depth values for each detection."""
        height, width = frame.shape[:2]
        default_depth = np.zeros((height, width), dtype=np.uint8)
        default_colorized = cv2.applyColorMap(default_depth, cv2.COLORMAP_INFERNO)

        if not self._ensure_model():
            return default_colorized, [], default_depth

        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            input_batch = self.transform(rgb_frame).to(self.device)
            with torch.no_grad():
                prediction = self.model(input_batch)
                prediction = F.interpolate(
                    prediction.unsqueeze(1),
                    size=rgb_frame.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()

            depth_map = prediction.cpu().numpy()
            normalized_depth = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            colorized = cv2.applyColorMap(normalized_depth, cv2.COLORMAP_INFERNO)
        except Exception as exc:
            LOGGER.warning("MiDaS inference failed: %s", exc)
            self.last_error = str(exc)
            return default_colorized, [], default_depth

        bounding_boxes = [detection["bbox"] for detection in detections]
        depth_values = self.get_object_depths(normalized_depth, bounding_boxes)
        for detection, depth_info in zip(detections, depth_values):
            depth_info["object_id"] = detection.get("object_id")
            detection["depth_value"] = depth_info["depth_value"]

        return colorized, depth_values, normalized_depth

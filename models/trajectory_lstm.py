"""PerceptX trajectory prediction using a PyTorch LSTM model."""

from __future__ import annotations

import logging
import os
from collections import defaultdict, deque
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None
    nn = None

LOGGER = logging.getLogger(__name__)

Point = Tuple[float, float]
SerializedPoint = Dict[str, int]


if nn is not None:
    class TrajectoryLSTM(nn.Module):
        """Forecast future 2D object positions from a history of centers."""

        def __init__(
            self,
            input_size: int = 2,
            hidden_size: int = 64,
            num_layers: int = 2,
            prediction_steps: int = 5,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.prediction_steps = prediction_steps
            lstm_dropout = dropout if num_layers > 1 else 0.0
            self.encoder = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=lstm_dropout,
                batch_first=True,
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, prediction_steps * input_size),
            )

            # Start with stable near-zero offsets so untrained inference does not explode.
            final_layer = self.head[-1]
            nn.init.zeros_(final_layer.weight)
            nn.init.zeros_(final_layer.bias)

        def forward(self, sequence: torch.Tensor) -> torch.Tensor:
            """Predict absolute future positions for each input sequence."""
            encoded_sequence, _ = self.encoder(sequence)
            last_encoded = encoded_sequence[:, -1, :]
            offsets = self.head(last_encoded).view(-1, self.prediction_steps, 2)

            # Offsets are modeled as per-step deltas from the last observed position.
            last_position = sequence[:, -1:, :]
            cumulative_offsets = torch.cumsum(offsets, dim=1)
            return last_position + cumulative_offsets


class TrajectoryPredictor:
    """Maintain track histories and predict future positions per object."""

    def __init__(
        self,
        sequence_length: int = 10,
        prediction_steps: int = 5,
        hidden_size: int = 64,
        num_layers: int = 2,
        weights_path: Optional[str] = None,
        device: str = "cpu",
    ) -> None:
        self.sequence_length = sequence_length
        self.prediction_steps = prediction_steps
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.weights_path = weights_path
        self.device = device
        self.position_history: Dict[int, Deque[Point]] = defaultdict(lambda: deque(maxlen=self.sequence_length))
        self.weights_loaded = False

        if torch is not None and nn is not None:
            self.model = TrajectoryLSTM(
                hidden_size=self.hidden_size,
                num_layers=self.num_layers,
                prediction_steps=self.prediction_steps,
            ).to(self.device)
            self._load_weights()
            self.model.eval()
        else:
            self.model = None

    def _load_weights(self) -> None:
        if self.model is None or not self.weights_path or not os.path.exists(self.weights_path):
            return

        try:
            state_dict = torch.load(self.weights_path, map_location=self.device)
            if isinstance(state_dict, dict) and "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            self.model.load_state_dict(state_dict)
            self.weights_loaded = True
            LOGGER.info("Loaded trajectory predictor weights from %s", self.weights_path)
        except Exception as exc:
            LOGGER.warning("Unable to load trajectory weights from %s: %s", self.weights_path, exc)

    @staticmethod
    def _center_from_bbox(bbox: Sequence[float]) -> Point:
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def _prune_histories(self, active_object_ids: Optional[Iterable[int]]) -> None:
        if active_object_ids is None:
            return

        active_ids = {int(object_id) for object_id in active_object_ids}
        stale_ids = [object_id for object_id in self.position_history if object_id not in active_ids]
        for object_id in stale_ids:
            self.position_history.pop(object_id, None)

    def update_histories(self, tracked_detections: Iterable[Dict[str, object]]) -> None:
        """Append the latest observed center to each tracked object's history."""
        for detection in tracked_detections:
            object_id = detection.get("object_id")
            bbox = detection.get("bbox")
            if object_id is None or bbox is None:
                continue
            self.position_history[int(object_id)].append(self._center_from_bbox(bbox))

    def _history_to_tensor(self, history: Deque[Point]) -> torch.Tensor:
        sequence = np.asarray(history, dtype=np.float32)
        return torch.from_numpy(sequence).unsqueeze(0).to(self.device)

    def _predict_with_lstm(self, history: Deque[Point]) -> List[Point]:
        if self.model is None or torch is None:
            return self._predict_linearly(history)

        try:
            sequence = self._history_to_tensor(history)
            with torch.no_grad():
                prediction = self.model(sequence).squeeze(0).cpu().numpy()
            return [(float(point[0]), float(point[1])) for point in prediction]
        except Exception as exc:
            LOGGER.warning("Trajectory LSTM inference failed, falling back to linear extrapolation: %s", exc)
            return self._predict_linearly(history)

    def _predict_linearly(self, history: Deque[Point]) -> List[Point]:
        if len(history) < 2:
            return []

        last = np.asarray(history[-1], dtype=np.float32)
        previous = np.asarray(history[-2], dtype=np.float32)
        velocity = last - previous

        predictions: List[Point] = []
        for step in range(1, self.prediction_steps + 1):
            next_position = last + (velocity * step)
            predictions.append((float(next_position[0]), float(next_position[1])))
        return predictions

    def predict(
        self,
        tracked_detections: List[Dict[str, object]],
        active_object_ids: Optional[Iterable[int]] = None,
    ) -> Dict[str, List[SerializedPoint]]:
        """Return future positions for tracked objects with enough history."""
        self._prune_histories(active_object_ids)
        self.update_histories(tracked_detections)

        predictions: Dict[str, List[SerializedPoint]] = {}
        for detection in tracked_detections:
            object_id = detection.get("object_id")
            if object_id is None:
                continue

            history = self.position_history[int(object_id)]
            if len(history) < self.sequence_length:
                continue

            future_positions = self._predict_with_lstm(history)
            predictions[str(object_id)] = [
                {"x": int(round(x)), "y": int(round(y))}
                for x, y in future_positions
            ]

        return predictions

    def draw_predictions(
        self,
        frame: np.ndarray,
        predictions: Dict[str, List[SerializedPoint]],
        color: Tuple[int, int, int] = (255, 255, 0),
    ) -> np.ndarray:
        """Draw predicted future positions onto a frame."""
        annotated = frame.copy()

        for path in predictions.values():
            if not path:
                continue

            points = [(point["x"], point["y"]) for point in path]
            for index, point in enumerate(points):
                cv2.circle(annotated, point, 4, color, -1)
                if index > 0:
                    cv2.line(annotated, points[index - 1], point, color, 1, lineType=cv2.LINE_AA)

        return annotated

    def reset(self) -> None:
        """Clear all stored trajectory histories."""
        self.position_history.clear()

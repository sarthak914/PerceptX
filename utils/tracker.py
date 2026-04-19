"""Centroid-based object tracking for PerceptX."""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Iterable, List, MutableMapping, Sequence

import numpy as np

BBox = Sequence[float]
TrackInput = Sequence[object]


class CentroidTracker:
    """Track objects across frames using Euclidean centroid matching.

    The tracker accepts either:

    - a list of bounding boxes shaped like ``[x1, y1, x2, y2]``
    - a list of detection dictionaries containing a ``bbox`` key

    It returns the detections in the same order they were provided, with a
    persistent ``object_id`` assigned to each item. Tracks are removed after
    10 missed frames by default.
    """

    def __init__(self, max_disappeared: int = 10, max_distance: float = 75.0) -> None:
        self.next_object_id = 0
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

        self.objects: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self.bounding_boxes: "OrderedDict[int, List[int]]" = OrderedDict()
        self.disappeared: "OrderedDict[int, int]" = OrderedDict()

    def _register(self, bbox: List[int], centroid: np.ndarray) -> int:
        object_id = self.next_object_id
        self.objects[object_id] = centroid
        self.bounding_boxes[object_id] = bbox
        self.disappeared[object_id] = 0
        self.next_object_id += 1
        return object_id

    def _deregister(self, object_id: int) -> None:
        self.objects.pop(object_id, None)
        self.bounding_boxes.pop(object_id, None)
        self.disappeared.pop(object_id, None)

    @staticmethod
    def _normalize_bbox(bbox: BBox) -> List[int]:
        if len(bbox) != 4:
            raise ValueError("Each bounding box must contain exactly four values: [x1, y1, x2, y2].")
        x1, y1, x2, y2 = bbox
        return [int(x1), int(y1), int(x2), int(y2)]

    @classmethod
    def _extract_bbox(cls, item: object) -> List[int]:
        if isinstance(item, MutableMapping):
            if "bbox" not in item:
                raise ValueError("Detection dictionaries must include a 'bbox' key.")
            return cls._normalize_bbox(item["bbox"])
        if isinstance(item, (list, tuple, np.ndarray)):
            return cls._normalize_bbox(item)
        raise TypeError("Detections must be bounding boxes or dictionaries containing a 'bbox' key.")

    @staticmethod
    def _compute_centroid(bbox: BBox) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)

    def _mark_disappeared(self) -> None:
        for object_id in list(self.disappeared.keys()):
            self.disappeared[object_id] += 1
            if self.disappeared[object_id] > self.max_disappeared:
                self._deregister(object_id)

    def _match_detections(self, centroids: np.ndarray) -> Dict[int, int]:
        if not self.objects:
            return {}

        object_ids = list(self.objects.keys())
        tracked_centroids = np.array(list(self.objects.values()), dtype=np.float32)
        distance_matrix = np.linalg.norm(tracked_centroids[:, None, :] - centroids[None, :, :], axis=2)

        rows = distance_matrix.min(axis=1).argsort()
        cols = distance_matrix.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()
        matches: Dict[int, int] = {}

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if distance_matrix[row, col] > self.max_distance:
                continue

            object_id = object_ids[row]
            self.objects[object_id] = centroids[col]
            self.disappeared[object_id] = 0
            used_rows.add(row)
            used_cols.add(col)
            matches[col] = object_id

        unmatched_rows = set(range(distance_matrix.shape[0])) - used_rows
        unmatched_cols = set(range(distance_matrix.shape[1])) - used_cols

        for row in unmatched_rows:
            object_id = object_ids[row]
            self.disappeared[object_id] += 1
            if self.disappeared[object_id] > self.max_disappeared:
                self._deregister(object_id)

        for col in unmatched_cols:
            pass

        return matches

    def _format_output(self, inputs: TrackInput, bboxes: List[List[int]], object_ids: List[int]) -> List[Dict[str, object]]:
        tracked_items: List[Dict[str, object]] = []
        for raw_item, bbox, object_id in zip(inputs, bboxes, object_ids):
            if isinstance(raw_item, MutableMapping):
                tracked_item = dict(raw_item)
            else:
                tracked_item = {"bbox": bbox}

            tracked_item["bbox"] = bbox
            tracked_item["object_id"] = int(object_id)
            tracked_items.append(tracked_item)
        return tracked_items

    def update(self, detections: Iterable[object]) -> List[Dict[str, object]]:
        """Assign persistent IDs to the current frame's detections.

        Args:
            detections: Iterable of bounding boxes or detection dictionaries.

        Returns:
            A list of detection dictionaries in the input order, each including
            ``bbox`` and ``object_id``.
        """

        inputs = list(detections)
        if not inputs:
            self._mark_disappeared()
            return []

        bboxes = [self._extract_bbox(item) for item in inputs]
        centroids = np.array([self._compute_centroid(bbox) for bbox in bboxes], dtype=np.float32)

        if not self.objects:
            object_ids = [self._register(bbox, centroid) for bbox, centroid in zip(bboxes, centroids)]
            return self._format_output(inputs, bboxes, object_ids)

        matches = self._match_detections(centroids)
        object_ids: List[int] = []

        for index, (bbox, centroid) in enumerate(zip(bboxes, centroids)):
            if index in matches:
                object_id = matches[index]
                self.bounding_boxes[object_id] = bbox
            else:
                object_id = self._register(bbox, centroid)
            object_ids.append(object_id)

        return self._format_output(inputs, bboxes, object_ids)

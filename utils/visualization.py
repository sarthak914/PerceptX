"""Visualization helpers for PerceptX overlays."""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import cv2


def _class_color(label: str):
    palette = {
        "car": (0, 165, 255),
        "truck": (0, 140, 255),
        "bus": (0, 110, 255),
        "motorcycle": (255, 215, 0),
        "person": (255, 0, 0),
        "bicycle": (0, 255, 255),
        "traffic light": (0, 255, 0),
        "stop sign": (0, 0, 255),
    }
    return palette.get(label, (255, 255, 255))


def draw_detections(frame, detections: Iterable[Dict[str, object]]):
    annotated = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        label = str(detection.get("class_name", "object"))
        confidence = float(detection.get("confidence", 0.0))
        object_id = detection.get("object_id")
        depth_value = detection.get("depth_value")
        color = _class_color(label)

        text = f"{label} {confidence:.2f}"
        if object_id is not None:
            text = f"ID {object_id} | {text}"
        if depth_value is not None:
            text = f"{text} | depth {float(depth_value):.1f}"

        cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(
            annotated,
            text,
            (int(x1), max(20, int(y1) - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )
        if depth_value is not None:
            depth_text = f"D:{float(depth_value):.1f}"
            depth_anchor_y = min(int(y2) - 8, annotated.shape[0] - 10)
            depth_anchor_y = max(depth_anchor_y, int(y1) + 18)
            cv2.putText(
                annotated,
                depth_text,
                (int(x1) + 4, depth_anchor_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )
    return annotated


def draw_lane_stats(frame, curvature_radius: Optional[float], center_offset: Optional[float]):
    annotated = frame.copy()
    curvature_text = f"Curvature: {curvature_radius:.2f} m" if curvature_radius is not None else "Curvature: N/A"
    offset_text = f"Center offset: {center_offset:.3f} m" if center_offset is not None else "Center offset: N/A"
    cv2.putText(annotated, curvature_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(annotated, offset_text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return annotated


def draw_pipeline_stats(frame, fps: float, object_count: int):
    annotated = frame.copy()
    cv2.putText(annotated, f"FPS: {fps:.2f}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(
        annotated,
        f"Objects: {object_count}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    return annotated

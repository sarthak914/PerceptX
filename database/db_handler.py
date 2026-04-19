"""Database logging helpers for PerceptX."""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import create_engine, desc, select
from sqlalchemy.orm import scoped_session, sessionmaker

from database.models import Base, DetectionLog, LaneData


class DatabaseHandler:
    """Read and write PerceptX frame logs."""

    def __init__(self, db_path: str = "database/perceptx.db") -> None:
        self.db_path = db_path
        db_directory = os.path.dirname(db_path)
        if db_directory:
            os.makedirs(db_directory, exist_ok=True)
        self.engine = create_engine(
            f"sqlite:///{db_path}",
            connect_args={"check_same_thread": False},
            future=True,
        )
        self.Session = scoped_session(sessionmaker(bind=self.engine, expire_on_commit=False, autoflush=False))
        Base.metadata.create_all(self.engine)

    @staticmethod
    def _parse_timestamp(timestamp: Any) -> datetime:
        if isinstance(timestamp, datetime):
            return timestamp
        return datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))

    def insert_detection(self, frame_id: int, timestamp: Any, detection: Dict[str, Any]) -> None:
        session = self.Session()
        try:
            x1, y1, x2, y2 = detection["bbox"]
            session.add(
                DetectionLog(
                    frame_id=frame_id,
                    timestamp=self._parse_timestamp(timestamp),
                    object_id=detection.get("object_id"),
                    object_class=detection.get("class_name", "unknown"),
                    confidence=float(detection.get("confidence", 0.0)),
                    bbox_x1=int(x1),
                    bbox_y1=int(y1),
                    bbox_x2=int(x2),
                    bbox_y2=int(y2),
                    depth_value=detection.get("depth_value"),
                    traj_pred_json=json.dumps(detection.get("trajectory_prediction", [])),
                )
            )
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def insert_lane_data(self, frame_id: int, timestamp: Any, lane_data: Dict[str, Any]) -> None:
        session = self.Session()
        try:
            session.add(
                LaneData(
                    frame_id=frame_id,
                    timestamp=self._parse_timestamp(timestamp),
                    curvature_radius=lane_data.get("curvature_radius"),
                    center_offset=lane_data.get("center_offset"),
                    fps=lane_data.get("fps"),
                )
            )
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def log_frame(
        self,
        frame_id: int,
        timestamp: Any,
        detections: List[Dict[str, Any]],
        lane_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        lane_data = lane_data or {}
        self.insert_lane_data(frame_id, timestamp, lane_data)
        for detection in detections:
            self.insert_detection(frame_id, timestamp, detection)

    def get_latest_frame(self) -> Dict[str, Any]:
        session = self.Session()
        try:
            latest_lane = session.execute(select(LaneData).order_by(desc(LaneData.frame_id), desc(LaneData.id))).scalars().first()
            if latest_lane is None:
                return {"frame_id": None, "lane": {}, "detections": [], "fps": 0.0}

            detections = session.execute(
                select(DetectionLog).where(DetectionLog.frame_id == latest_lane.frame_id).order_by(DetectionLog.id)
            ).scalars().all()
            return {
                "frame_id": latest_lane.frame_id,
                "timestamp": latest_lane.timestamp.isoformat(),
                "lane": {
                    "curvature_radius": latest_lane.curvature_radius,
                    "center_offset": latest_lane.center_offset,
                },
                "fps": latest_lane.fps or 0.0,
                "detections": [
                    {
                        "object_id": item.object_id,
                        "class_name": item.object_class,
                        "confidence": item.confidence,
                        "bbox": [item.bbox_x1, item.bbox_y1, item.bbox_x2, item.bbox_y2],
                        "depth_value": item.depth_value,
                        "trajectory_prediction": json.loads(item.traj_pred_json or "[]"),
                    }
                    for item in detections
                ],
            }
        finally:
            session.close()

    def get_history(self, n_frames: int = 50) -> List[Dict[str, Any]]:
        session = self.Session()
        try:
            latest_lane_rows = session.execute(
                select(LaneData).order_by(desc(LaneData.frame_id), desc(LaneData.id)).limit(n_frames)
            ).scalars().all()

            history: List[Dict[str, Any]] = []
            for lane_row in reversed(latest_lane_rows):
                detections = session.execute(
                    select(DetectionLog).where(DetectionLog.frame_id == lane_row.frame_id)
                ).scalars().all()
                depth_values = [item.depth_value for item in detections if item.depth_value is not None]
                history.append(
                    {
                        "frame_id": lane_row.frame_id,
                        "timestamp": lane_row.timestamp.isoformat(),
                        "curvature_radius": lane_row.curvature_radius,
                        "center_offset": lane_row.center_offset,
                        "fps": lane_row.fps or 0.0,
                        "object_count": len(detections),
                        "avg_depth": float(sum(depth_values) / len(depth_values)) if depth_values else 0.0,
                    }
                )
            return history
        finally:
            session.close()

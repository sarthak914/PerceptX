"""SQLAlchemy table definitions for PerceptX logging."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base declarative model for PerceptX tables."""


class DetectionLog(Base):
    """Detection record for a single object in a frame."""

    __tablename__ = "perceptx_detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    frame_id: Mapped[int] = mapped_column(Integer, index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, index=True)
    object_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    object_class: Mapped[str] = mapped_column(String(64))
    confidence: Mapped[float] = mapped_column(Float)
    bbox_x1: Mapped[int] = mapped_column(Integer)
    bbox_y1: Mapped[int] = mapped_column(Integer)
    bbox_x2: Mapped[int] = mapped_column(Integer)
    bbox_y2: Mapped[int] = mapped_column(Integer)
    depth_value: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    traj_pred_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class LaneData(Base):
    """Lane geometry record for a single frame."""

    __tablename__ = "perceptx_lane_data"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    frame_id: Mapped[int] = mapped_column(Integer, index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, index=True)
    curvature_radius: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    center_offset: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    fps: Mapped[Optional[float]] = mapped_column(Float, nullable=True)


"""Preprocessing helpers for PerceptX."""

from __future__ import annotations

import base64
import glob
import logging
import os
import pickle
from typing import Any, Dict, Optional

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)


class CameraCalibrator:
    """Load or compute camera calibration parameters from chessboard images."""

    def __init__(self, calibration_dir: str, calibration_file: str) -> None:
        self.calibration_dir = calibration_dir
        self.calibration_file = calibration_file
        self.mtx = np.eye(3, dtype=np.float32)
        self.dist = np.zeros((1, 5), dtype=np.float32)
        self.img_size = None
        self._load_or_create()

    def _load_or_create(self) -> None:
        if os.path.isfile(self.calibration_file):
            try:
                with open(self.calibration_file, "rb") as handle:
                    data = pickle.load(handle)
                self.img_size = data.get("img_size")
                self.mtx = data.get("mtx", self.mtx)
                self.dist = data.get("dist", self.dist)
                LOGGER.info("Loaded camera calibration from %s", self.calibration_file)
                return
            except Exception as exc:
                LOGGER.warning("Unable to load existing calibration file %s: %s", self.calibration_file, exc)

        self._calibrate_from_images()

    def _calibrate_from_images(self) -> None:
        objpoints = []
        imgpoints = []
        chessboard_shapes = [(9, 6), (8, 6), (9, 5), (9, 4), (7, 6), (5, 6)]
        object_point_lookup = {}
        for cols, rows in chessboard_shapes:
            objp = np.zeros((rows * cols, 3), np.float32)
            objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
            object_point_lookup[(cols, rows)] = objp

        image_paths = glob.glob(os.path.join(self.calibration_dir, "calibration*.jpg"))
        for image_path in image_paths:
            image = cv2.imread(image_path)
            if image is None:
                continue

            self.img_size = (image.shape[1], image.shape[0])
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            for shape in chessboard_shapes:
                found, corners = cv2.findChessboardCorners(gray, shape, None)
                if found:
                    objpoints.append(object_point_lookup[shape])
                    imgpoints.append(corners)
                    break

        if objpoints and imgpoints and self.img_size:
            _, self.mtx, self.dist, _, _ = cv2.calibrateCamera(objpoints, imgpoints, self.img_size, None, None)
            os.makedirs(os.path.dirname(self.calibration_file), exist_ok=True)
            with open(self.calibration_file, "wb") as handle:
                pickle.dump({"img_size": self.img_size, "mtx": self.mtx, "dist": self.dist}, handle)
            LOGGER.info("Saved refreshed camera calibration to %s", self.calibration_file)
        else:
            LOGGER.warning("Calibration images were unavailable or invalid. Identity calibration will be used.")

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.size == 0:
            return frame
        return cv2.undistort(frame, self.mtx, self.dist, None, self.mtx)


class FramePreprocessor:
    """Resize, normalize, and undistort frames before inference."""

    def __init__(
        self,
        width: int = 640,
        height: int = 640,
        calibration_dir: Optional[str] = None,
        calibration_file: Optional[str] = None,
    ) -> None:
        self.width = width
        self.height = height
        self.calibrator = None
        if calibration_dir and calibration_file:
            self.calibrator = CameraCalibrator(calibration_dir, calibration_file)

    def process(self, frame: np.ndarray) -> Dict[str, Any]:
        if frame is None or frame.size == 0:
            raise ValueError("PerceptX preprocessing received an empty frame.")

        resized = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        undistorted = self.calibrator.undistort(resized) if self.calibrator else resized
        normalized = undistorted.astype(np.float32) / 255.0
        return {
            "frame": undistorted,
            "normalized_frame": normalized,
            "shape": undistorted.shape,
        }


def decode_base64_image(encoded_image: str) -> Optional[np.ndarray]:
    """Decode a base64 image payload into an OpenCV frame."""
    if "," in encoded_image:
        encoded_image = encoded_image.split(",", 1)[1]

    try:
        image_bytes = base64.b64decode(encoded_image)
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        return cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    except Exception as exc:
        LOGGER.warning("Unable to decode base64 image: %s", exc)
        return None


def encode_frame_to_jpeg(frame: np.ndarray) -> bytes:
    """Encode a frame as JPEG bytes."""
    success, encoded = cv2.imencode(".jpg", frame)
    if not success:
        raise ValueError("Unable to encode frame to JPEG.")
    return encoded.tobytes()


"""PerceptX lane detection using bird's-eye projection and polynomial fitting."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)


class LaneDetector:
    """Detect lane boundaries and estimate road geometry."""

    def __init__(
        self,
        frame_width: int = 640,
        frame_height: int = 640,
        source_points: Optional[List[List[float]]] = None,
        destination_points: Optional[List[List[float]]] = None,
    ) -> None:
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.source_points = np.float32(source_points) if source_points else self._default_source_points()
        self.destination_points = (
            np.float32(destination_points) if destination_points else self._default_destination_points()
        )

    def _default_source_points(self) -> np.ndarray:
        width = float(self.frame_width)
        height = float(self.frame_height)
        return np.float32(
            [
                [0.44 * width, 0.63 * height],
                [0.56 * width, 0.63 * height],
                [0.92 * width, height],
                [0.12 * width, height],
            ]
        )

    def _default_destination_points(self) -> np.ndarray:
        width = float(self.frame_width)
        height = float(self.frame_height)
        return np.float32(
            [
                [0.25 * width, 0.0],
                [0.75 * width, 0.0],
                [0.75 * width, height],
                [0.25 * width, height],
            ]
        )

    def warp_perspective(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        matrix = cv2.getPerspectiveTransform(self.source_points, self.destination_points)
        inverse_matrix = cv2.getPerspectiveTransform(self.destination_points, self.source_points)
        warped = cv2.warpPerspective(image, matrix, (self.frame_width, self.frame_height), flags=cv2.INTER_LINEAR)
        return warped, matrix, inverse_matrix

    def _threshold_binary(self, frame: np.ndarray) -> np.ndarray:
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        s_channel = hls[:, :, 2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        abs_sobel = np.absolute(sobelx)
        scaled_sobel = np.zeros_like(abs_sobel, dtype=np.uint8)
        if abs_sobel.max() > 0:
            scaled_sobel = np.uint8(255 * abs_sobel / abs_sobel.max())

        s_binary = (s_channel >= 120) & (s_channel <= 255)
        grad_binary = (scaled_sobel >= 20) & (scaled_sobel <= 120)

        combined = np.zeros_like(gray, dtype=np.uint8)
        combined[s_binary | grad_binary] = 1
        return combined

    def _sliding_window_fit(self, binary_warped: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        histogram = np.sum(binary_warped[binary_warped.shape[0] // 2 :, :], axis=0)
        midpoint = histogram.shape[0] // 2
        leftx_base = int(np.argmax(histogram[:midpoint]))
        rightx_base = int(np.argmax(histogram[midpoint:]) + midpoint)

        nwindows = 9
        margin = 80
        minpix = 40
        window_height = binary_warped.shape[0] // nwindows

        nonzero = binary_warped.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])

        leftx_current = leftx_base
        rightx_current = rightx_base
        left_lane_inds = []
        right_lane_inds = []

        for window in range(nwindows):
            win_y_low = binary_warped.shape[0] - (window + 1) * window_height
            win_y_high = binary_warped.shape[0] - window * window_height
            win_xleft_low = leftx_current - margin
            win_xleft_high = leftx_current + margin
            win_xright_low = rightx_current - margin
            win_xright_high = rightx_current + margin

            good_left_inds = (
                (nonzeroy >= win_y_low)
                & (nonzeroy < win_y_high)
                & (nonzerox >= win_xleft_low)
                & (nonzerox < win_xleft_high)
            ).nonzero()[0]
            good_right_inds = (
                (nonzeroy >= win_y_low)
                & (nonzeroy < win_y_high)
                & (nonzerox >= win_xright_low)
                & (nonzerox < win_xright_high)
            ).nonzero()[0]

            left_lane_inds.append(good_left_inds)
            right_lane_inds.append(good_right_inds)

            if len(good_left_inds) > minpix:
                leftx_current = int(np.mean(nonzerox[good_left_inds]))
            if len(good_right_inds) > minpix:
                rightx_current = int(np.mean(nonzerox[good_right_inds]))

        left_lane_inds = np.concatenate(left_lane_inds) if left_lane_inds else np.array([], dtype=np.int64)
        right_lane_inds = np.concatenate(right_lane_inds) if right_lane_inds else np.array([], dtype=np.int64)

        if len(left_lane_inds) < 100 or len(right_lane_inds) < 100:
            return None, None

        leftx = nonzerox[left_lane_inds]
        lefty = nonzeroy[left_lane_inds]
        rightx = nonzerox[right_lane_inds]
        righty = nonzeroy[right_lane_inds]

        left_fit = np.polyfit(lefty, leftx, 2)
        right_fit = np.polyfit(righty, rightx, 2)
        return left_fit, right_fit

    def _measure_lane_geometry(
        self, left_fit: np.ndarray, right_fit: np.ndarray, ploty: np.ndarray
    ) -> Tuple[float, float]:
        ym_per_pix = 30 / 720
        xm_per_pix = 3.7 / 700
        y_eval = np.max(ploty)

        left_fitx = left_fit[0] * ploty**2 + left_fit[1] * ploty + left_fit[2]
        right_fitx = right_fit[0] * ploty**2 + right_fit[1] * ploty + right_fit[2]

        left_fit_cr = np.polyfit(ploty * ym_per_pix, left_fitx * xm_per_pix, 2)
        right_fit_cr = np.polyfit(ploty * ym_per_pix, right_fitx * xm_per_pix, 2)

        left_curverad = ((1 + (2 * left_fit_cr[0] * y_eval * ym_per_pix + left_fit_cr[1]) ** 2) ** 1.5) / max(
            np.abs(2 * left_fit_cr[0]), 1e-6
        )
        right_curverad = ((1 + (2 * right_fit_cr[0] * y_eval * ym_per_pix + right_fit_cr[1]) ** 2) ** 1.5) / max(
            np.abs(2 * right_fit_cr[0]), 1e-6
        )

        lane_center = (left_fitx[-1] + right_fitx[-1]) / 2.0
        vehicle_center = self.frame_width / 2.0
        center_offset = (vehicle_center - lane_center) * xm_per_pix
        curvature = float((left_curverad + right_curverad) / 2.0)
        return curvature, float(center_offset)

    def process(self, frame: np.ndarray) -> Dict[str, Optional[float]]:
        """Run the lane detection pipeline on a frame."""
        if frame is None or frame.size == 0:
            LOGGER.warning("Lane detector received an empty frame.")
            return {
                "lane_frame": frame,
                "curvature_radius": None,
                "center_offset": None,
                "binary_warped": None,
                "detected": False,
            }

        binary = self._threshold_binary(frame)
        warped_binary, _, inverse_matrix = self.warp_perspective(binary)
        left_fit, right_fit = self._sliding_window_fit(warped_binary)

        lane_frame = frame.copy()
        if left_fit is None or right_fit is None:
            return {
                "lane_frame": lane_frame,
                "curvature_radius": None,
                "center_offset": None,
                "binary_warped": warped_binary,
                "detected": False,
            }

        ploty = np.linspace(0, warped_binary.shape[0] - 1, warped_binary.shape[0])
        left_fitx = left_fit[0] * ploty**2 + left_fit[1] * ploty + left_fit[2]
        right_fitx = right_fit[0] * ploty**2 + right_fit[1] * ploty + right_fit[2]
        curvature_radius, center_offset = self._measure_lane_geometry(left_fit, right_fit, ploty)

        color_warp = np.zeros_like(frame, dtype=np.uint8)
        pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
        pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
        pts = np.hstack((pts_left, pts_right)).astype(np.int32)
        cv2.fillPoly(color_warp, pts, (0, 180, 0))

        unwarped = cv2.warpPerspective(
            color_warp, inverse_matrix, (frame.shape[1], frame.shape[0]), flags=cv2.INTER_LINEAR
        )
        lane_frame = cv2.addWeighted(frame, 1.0, unwarped, 0.35, 0.0)

        return {
            "lane_frame": lane_frame,
            "curvature_radius": curvature_radius,
            "center_offset": center_offset,
            "binary_warped": warped_binary,
            "detected": True,
        }


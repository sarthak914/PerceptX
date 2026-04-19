"""PerceptX Streamlit dashboard for local and backend perception views."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import cv2
import pandas as pd
import requests
import streamlit as st

from pipeline.perception_pipeline import PerceptionPipeline, load_config


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--api-url", default=None)
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args


def _get_pipeline(config: Dict[str, Any]) -> PerceptionPipeline:
    if "_perceptx_pipeline" not in st.session_state:
        st.session_state["_perceptx_pipeline"] = PerceptionPipeline(config)
    return st.session_state["_perceptx_pipeline"]


def _video_source_from_sidebar(default_source: Any) -> Tuple[Any, str]:
    source_mode = st.sidebar.radio("Source mode", ["Webcam", "Uploaded video"], index=0)
    if source_mode == "Webcam":
        webcam_index = st.sidebar.number_input(
            "Webcam index",
            min_value=0,
            value=int(default_source) if isinstance(default_source, int) else 0,
        )
        return int(webcam_index), "webcam"

    uploaded_file = st.sidebar.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"])
    if uploaded_file is None:
        return None, "upload"

    suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.read())
        return temp_file.name, "upload"


def _render_metrics(result: Dict[str, Any], history_records: List[Dict[str, Any]]) -> None:
    detections = result.get("detections", [])
    lane = result.get("lane", {})
    stats = result.get("stats", {})

    depths = [item.get("depth_value") for item in detections if item.get("depth_value") is not None]
    nearest_depth = max(depths) if depths else None

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Objects", len(detections))
    col2.metric("Curvature", f"{lane.get('curvature_radius', 0.0):.2f}" if lane.get("curvature_radius") else "N/A")
    col3.metric("Offset", f"{lane.get('center_offset', 0.0):.3f} m" if lane.get("center_offset") is not None else "N/A")
    col4.metric("FPS", f"{stats.get('fps', 0.0):.2f}")

    stat_col1, stat_col2 = st.columns(2)
    stat_col1.metric("Nearest relative depth", f"{nearest_depth:.1f}" if nearest_depth is not None else "N/A")
    stat_col2.metric("Tracked objects", sum(1 for item in detections if item.get("object_id") is not None))

    if history_records:
        history_df = pd.DataFrame(history_records)
        chart_col1, chart_col2 = st.columns(2)
        if "object_count" in history_df:
            chart_col1.line_chart(history_df.set_index("frame_id")[["object_count"]], height=220)
        if "avg_depth" in history_df:
            chart_col2.line_chart(history_df.set_index("frame_id")[["avg_depth"]], height=220)


def _run_local_dashboard(config: Dict[str, Any], runtime_options: Dict[str, Any], source: Any) -> None:
    if source is None:
        st.info("Choose a webcam or upload a video to begin processing.")
        return

    pipeline = _get_pipeline(config)
    frames_to_process = st.sidebar.number_input(
        "Frames to process",
        min_value=1,
        max_value=5000,
        value=300,
        step=25,
    )
    start_button = st.sidebar.button("Start local run")
    if not start_button:
        st.info("Press 'Start local run' to begin the local perception loop.")
        return

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        st.error(f"Unable to open source: {source}")
        return

    frame_placeholder = st.empty()
    depth_placeholder = st.empty()
    metrics_placeholder = st.empty()
    history_records: List[Dict[str, Any]] = []

    try:
        processed_count = 0
        while capture.isOpened() and processed_count < frames_to_process:
            ok, frame = capture.read()
            if not ok:
                break

            result = pipeline.process_frame(frame, runtime_options=runtime_options)
            frame_placeholder.image(
                cv2.cvtColor(result["processed_frame"], cv2.COLOR_BGR2RGB),
                caption="Processed PerceptX frame",
                use_container_width=True,
            )

            depth_map = result.get("depth_map")
            if depth_map is not None:
                depth_placeholder.image(
                    cv2.cvtColor(depth_map, cv2.COLOR_BGR2RGB),
                    caption="MiDaS relative depth",
                    use_container_width=True,
                )

            history_records.append(
                {
                    "frame_id": result["frame_id"],
                    "object_count": len(result.get("detections", [])),
                    "avg_depth": result["stats"].get("avg_depth", 0.0),
                    "fps": result["stats"].get("fps", 0.0),
                }
            )

            with metrics_placeholder.container():
                _render_metrics(result, history_records)

            processed_count += 1
            time.sleep(0.03)
    finally:
        capture.release()
        if isinstance(source, str) and os.path.exists(source):
            try:
                os.remove(source)
            except OSError:
                pass


def _fetch_json(url: str) -> Dict[str, Any]:
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return response.json()


def _run_api_dashboard(api_url: str) -> None:
    st.subheader("Backend video stream")
    st.markdown(
        f"<img src='{api_url}/video_feed' style='width:100%; border-radius:12px;' />",
        unsafe_allow_html=True,
    )

    refresh_seconds = st.sidebar.slider("API refresh interval (s)", min_value=1, max_value=10, value=2)
    refresh_loops = st.sidebar.slider("Refresh cycles", min_value=1, max_value=120, value=20)
    placeholder = st.empty()

    for _ in range(refresh_loops):
        try:
            latest = _fetch_json(f"{api_url}/latest_results").get("latest_results", {})
            history = _fetch_json(f"{api_url}/history?n=50").get("history", [])
            fake_result = {
                "detections": latest.get("detections", []),
                "lane": latest.get("lane", {}),
                "stats": {
                    "fps": latest.get("fps", 0.0),
                },
            }
            with placeholder.container():
                _render_metrics(fake_result, history)
        except Exception as exc:
            placeholder.error(f"Unable to reach API backend: {exc}")
            break
        time.sleep(refresh_seconds)


def main() -> None:
    args = _parse_args()
    config = load_config(args.config)
    default_api_url = args.api_url or config.get("dashboard", {}).get("api_url", "http://127.0.0.1:5000")

    st.set_page_config(page_title="PerceptX", layout="wide")
    st.title("PerceptX — Autonomous Driving Perception Stack")
    st.sidebar.header("PerceptX Controls")

    dashboard_mode = st.sidebar.radio("Dashboard mode", ["Local pipeline", "Flask API"], index=0)
    confidence_threshold = st.sidebar.slider(
        "YOLO confidence threshold",
        min_value=0.1,
        max_value=0.95,
        value=float(config.get("confidence_threshold", 0.4)),
        step=0.05,
    )
    midas_model = st.sidebar.selectbox(
        "MiDaS model",
        ["MiDaS_small", "DPT_Large"],
        index=0 if config.get("midas_model") == "MiDaS_small" else 1,
    )
    enable_lane = st.sidebar.checkbox("Enable lane detection", value=bool(config.get("enable_lane_detection", True)))
    enable_detection = st.sidebar.checkbox("Enable object detection", value=bool(config.get("enable_object_detection", True)))
    enable_depth = st.sidebar.checkbox("Enable depth estimation", value=bool(config.get("enable_depth_estimation", True)))
    enable_trajectory = st.sidebar.checkbox(
        "Enable trajectory prediction",
        value=bool(config.get("enable_trajectory_prediction", True)),
    )

    runtime_options = {
        "confidence_threshold": confidence_threshold,
        "midas_model": midas_model,
        "enable_lane_detection": enable_lane,
        "enable_object_detection": enable_detection,
        "enable_depth_estimation": enable_depth,
        "enable_trajectory_prediction": enable_trajectory,
    }

    if dashboard_mode == "Local pipeline":
        source, _ = _video_source_from_sidebar(config.get("video_source", 0))
        _run_local_dashboard(config, runtime_options, source)
    else:
        api_url = st.sidebar.text_input("API URL", value=default_api_url)
        _run_api_dashboard(api_url.rstrip("/"))


if __name__ == "__main__":
    main()

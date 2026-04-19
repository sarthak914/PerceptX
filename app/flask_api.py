"""PerceptX Flask API for real-time perception services."""

from __future__ import annotations

from typing import Any, Dict, Optional

import cv2
from flask import Flask, Response, jsonify, request
from flask_cors import CORS

from pipeline.perception_pipeline import PerceptionPipeline, load_config
from utils.preprocessing import decode_base64_image, encode_frame_to_jpeg


def _parse_source(source: Any) -> Any:
    if isinstance(source, str) and source.isdigit():
        return int(source)
    return source


def _json_response(project: str, version: str, payload: Dict[str, Any], status: int = 200):
    response = {"project": project, "version": version}
    response.update(payload)
    return jsonify(response), status


def create_app(config_path: str = "config.yaml", pipeline: Optional[PerceptionPipeline] = None) -> Flask:
    """Create the Flask application."""
    config = load_config(config_path)
    perception_pipeline = pipeline or PerceptionPipeline(config)
    project_name = config.get("project", {}).get("name", "PerceptX")
    version = config.get("project", {}).get("version", "1.0.0")

    app = Flask(__name__)
    app.config["PERCEPTX_PIPELINE"] = perception_pipeline
    app.config["PERCEPTX_CONFIG"] = config
    CORS(app)

    @app.get("/health")
    def health():
        return _json_response(
            project_name,
            version,
            {
                "status": "ok",
                "device": perception_pipeline.device,
            },
        )

    @app.post("/process_frame")
    def process_frame_endpoint():
        payload = request.get_json(silent=True) or {}
        encoded_image = payload.get("image")
        runtime_options = payload.get("options") or {}
        if not encoded_image:
            return _json_response(project_name, version, {"error": "Missing base64 image payload."}, 400)

        frame = decode_base64_image(encoded_image)
        if frame is None:
            return _json_response(project_name, version, {"error": "Unable to decode input image."}, 400)

        result = perception_pipeline.process_frame(frame, runtime_options=runtime_options)
        return _json_response(project_name, version, perception_pipeline.to_api_payload(result))

    @app.get("/latest_results")
    def latest_results():
        latest = perception_pipeline.db_handler.get_latest_frame()
        return _json_response(project_name, version, {"latest_results": latest})

    @app.get("/history")
    def history():
        n_frames = request.args.get("n", default=50, type=int)
        history_payload = perception_pipeline.db_handler.get_history(n_frames=n_frames)
        return _json_response(project_name, version, {"history": history_payload})

    @app.get("/video_feed")
    def video_feed():
        requested_source = request.args.get("source")
        source = _parse_source(requested_source) if requested_source is not None else config.get("video_source", 0)

        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            return _json_response(project_name, version, {"error": f"Unable to open video source: {source}"}, 500)

        def generate():
            try:
                while capture.isOpened():
                    ok, frame = capture.read()
                    if not ok:
                        if isinstance(source, str):
                            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        break
                    result = perception_pipeline.process_frame(frame)
                    frame_bytes = encode_frame_to_jpeg(result["processed_frame"])
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                    )
            finally:
                capture.release()

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


def run_flask_server(
    config_path: str = "config.yaml",
    host: Optional[str] = None,
    port: Optional[int] = None,
    pipeline: Optional[PerceptionPipeline] = None,
) -> Flask:
    """Run the PerceptX API server."""
    config = load_config(config_path)
    app = create_app(config_path=config_path, pipeline=pipeline)
    api_config = config.get("api", {})
    app.run(
        host=host or api_config.get("host", "127.0.0.1"),
        port=port or api_config.get("port", 5000),
        debug=False,
        threaded=True,
        use_reloader=False,
    )
    return app

"""Main launcher for the PerceptX perception stack."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from app.flask_api import run_flask_server
from pipeline.perception_pipeline import load_config


def configure_logging(config):
    log_config = config.get("logging", {})
    logging.basicConfig(
        level=getattr(logging, log_config.get("level", "INFO").upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(log_config.get("file", "perceptx.log")),
            logging.StreamHandler(sys.stdout),
        ],
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Launch PerceptX services.")
    parser.add_argument("--config", default="config.yaml", help="Path to the PerceptX YAML configuration file.")
    parser.add_argument("--mode", choices=["api", "dashboard", "both"], default="both", help="Service launch mode.")
    return parser.parse_args()


def launch_dashboard_process(config_path: str, api_url: str) -> subprocess.Popen:
    """Launch the Streamlit dashboard as a child process on port 8501."""
    dashboard_script = Path(__file__).resolve().parent / "app" / "streamlit_dashboard.py"
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(dashboard_script),
        "--server.port",
        "8501",
        "--",
        "--config",
        config_path,
        "--api-url",
        api_url,
    ]
    return subprocess.Popen(command)


def stop_dashboard_process(process: subprocess.Popen | None) -> None:
    """Terminate the dashboard process gracefully, then force it if needed."""
    if process is None or process.poll() is not None:
        return

    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def main():
    args = parse_args()
    config = load_config(args.config)
    configure_logging(config)

    api_config = config.get("api", {})
    api_host = api_config.get("host", "127.0.0.1")
    api_port = api_config.get("port", 5000)
    api_url = f"http://{api_host}:{api_port}"
    dashboard_process: subprocess.Popen | None = None

    try:
        if args.mode == "dashboard":
            dashboard_process = launch_dashboard_process(args.config, api_url)
            raise SystemExit(dashboard_process.wait())

        if args.mode == "both":
            dashboard_process = launch_dashboard_process(args.config, api_url)

        run_flask_server(config_path=args.config, host=api_host, port=api_port)
    except KeyboardInterrupt:
        logging.getLogger(__name__).info("Keyboard interrupt received. Shutting down PerceptX services.")
    finally:
        stop_dashboard_process(dashboard_process)


if __name__ == "__main__":
    main()

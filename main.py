"""
Main entry point for the GTSRB Traffic Sign CNN Web Application.
Starts the local web server, loads the trained CNN checkpoint, and opens
the interactive Classifier + Logs dashboard in your default browser.

Usage:
    python main.py
    python main.py --port 5000 --no-browser
"""

import argparse
import socket
import sys
import threading
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CHECKPOINT_DIR
from src.web_app import create_app


def _find_available_port(host: str, preferred_port: int) -> int:
    """Return preferred_port if free, otherwise pick an open local port."""
    for port in range(preferred_port, preferred_port + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred_port


def main():
    parser = argparse.ArgumentParser(description="Run GTSRB Traffic Sign CNN Web UI")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="Preferred port (default: 5000)")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(CHECKPOINT_DIR / "best_traffic_sign_cnn.pt"),
        help="Path to trained model checkpoint",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    port = _find_available_port(args.host, args.port)
    app = create_app(checkpoint_path=Path(args.checkpoint))

    url = f"http://{args.host}:{port}"
    print("\n==========================================================")
    print("  GTSRB Traffic Sign CNN - Local Web Console")
    print("==========================================================")
    print(f"  Project Folder : {PROJECT_ROOT}")
    print(f"  Classifier UI  : {url}/")
    print(f"  Logs Page      : {url}/logs")
    print("  Press Ctrl+C to stop the server.")
    print("==========================================================\n")

    if not args.no_browser:
        threading.Timer(0.9, lambda: webbrowser.open(url)).start()

    app.run(host=args.host, port=port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()

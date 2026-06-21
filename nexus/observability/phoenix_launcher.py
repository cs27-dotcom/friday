"""
FRIDAY — Phoenix Server Launcher (v14 compatible)
==================================================
Starts a local Phoenix observability server on port 6006.

Usage:
    python -m nexus.observability.phoenix_launcher         # standalone
    from nexus.observability.phoenix_launcher import ensure_phoenix
    ensure_phoenix()                                          # from launcher
"""

import os
import sys
import time
import logging
import subprocess
import threading
from typing import Optional

logger = logging.getLogger("FRIDAY.Observability.Phoenix")

PHOENIX_PORT = int(os.getenv("PHOENIX_PORT", "6006"))
PHOENIX_HOST = os.getenv("PHOENIX_HOST", "0.0.0.0")


def launch_phoenix_server(port: int = PHOENIX_PORT, host: str = PHOENIX_HOST) -> Optional[str]:
    """
    Start Phoenix server as subprocess.
    Returns the URL where Phoenix is accessible.
    """
    url = f"http://localhost:{port}"

    if _is_phoenix_running(port):
        logger.info(f"Phoenix already running at {url}")
        return url

    logger.info(f"Launching Phoenix observability server at {url} ...")

    try:
        import socket

        proc = subprocess.Popen(
            [sys.executable, "-m", "phoenix.server.main", "serve",
             "--host", host, "--port", str(port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0,
        )

        for i in range(45):
            if _is_phoenix_running(port):
                logger.info(f"Phoenix ready at {url}")
                return url
            time.sleep(0.5)

        logger.warning("Phoenix server may not have started in time")
        return url

    except Exception as e:
        logger.warning(f"Phoenix server launch failed: {e}")
        logger.info("OTel traces will still be captured but won't have Phoenix UI")
        return None


def _is_phoenix_running(port: int = PHOENIX_PORT) -> bool:
    """Check if Phoenix is already listening on the port."""
    try:
        import socket
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except (ConnectionRefusedError, OSError):
        return False


def ensure_phoenix() -> Optional[str]:
    """Ensure Phoenix is running, called from launcher boot."""
    return launch_phoenix_server()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    url = launch_phoenix_server()
    if url:
        print(f"\n  FRIDAY Phoenix Dashboard: {url}")
        print(f"  View traces at: {url}/traces")
        print("  Press Ctrl+C to stop.\n")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n  Phoenix stopped.")
    else:
        print("  Failed to start Phoenix server")
        sys.exit(1)

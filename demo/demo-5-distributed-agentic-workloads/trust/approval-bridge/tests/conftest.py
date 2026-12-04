"""Shared test helpers: in-thread uvicorn servers (offline tests, no network)."""

from __future__ import annotations

import socket
import threading
import time

import pytest
import uvicorn


def _serve(app, port: int, timeout: float = 20.0) -> None:
    """Serve an ASGI app on 127.0.0.1:<port> in a daemon thread; block until ready."""
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    threading.Thread(target=server.run, daemon=True).start()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.05)
    raise RuntimeError(f"server on {port} did not start")


@pytest.fixture(scope="session")
def serve():
    """Expose the in-thread server starter to tests."""
    return _serve

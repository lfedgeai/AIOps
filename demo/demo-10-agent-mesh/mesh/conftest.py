"""Shared pytest configuration for the mesh control-plane tests.

Imports of the service app modules happen at collection time; those modules build
their module-level stores from SUPERBP_DATA_DIR at import. Pointing that variable
at a session temp directory (unless the caller already set one) guarantees the test
suite never writes into the repository's ./data directory.
"""

from __future__ import annotations

import os
import tempfile


def _session_data_dir() -> str:
    return tempfile.mkdtemp(prefix="superbp-mesh-tests-")


os.environ.setdefault("SUPERBP_DATA_DIR", _session_data_dir())

"""Atomic, private file writes shared by the JSON-persisted services.

A fixed ``<name>.tmp`` path is not safe when two process instances (or a restart
overlapping an in-flight write) share a data directory. Every write gets a
unique temp file in the target directory, then ``os.replace`` swaps it in.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def atomic_write_text(path: str | Path, text: str, mode: int = 0o600) -> None:
    """Write text atomically with a unique temp file; default mode is 0600."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

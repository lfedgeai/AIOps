"""Persistent state documents and the hash-chained audit for mesh-state.

Layout under SUPERBP_DATA_DIR:

    state/<safe-key>.json    one StateDoc per key (atomic writes)
    state-audit.jsonl        hash-chained audit of every state transition
                             (save/reset/delete/ownership transfer) via
                             superbp_common.audit.HashChainAudit
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from superbp_common.audit import HashChainAudit
from superbp_common.schemas import StateDoc
from superbp_common.storage import atomic_write_text

KEY_PATTERN = re.compile(r"^[A-Za-z0-9:_-]+$")


def valid_key(key: str) -> bool:
    """State keys must match [A-Za-z0-9:_-]+ (also makes safe filenames)."""
    return bool(KEY_PATTERN.match(key))


def _atomic_write(path: Path, text: str) -> None:
    atomic_write_text(path, text)


class StateStore:
    """One JSON file per state key plus a shared hash-chained audit log."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.state_dir = self.data_dir / "state"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.audit = HashChainAudit(self.data_dir / "state-audit.jsonl")
        self.lock = threading.RLock()

    def _path(self, key: str) -> Path:
        return self.state_dir / f"{key}.json"

    def load(self, key: str) -> StateDoc | None:
        path = self._path(key)
        if not path.exists():
            return None
        return StateDoc.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def save(self, doc: StateDoc) -> None:
        _atomic_write(self._path(doc.key), json.dumps(doc.model_dump(), indent=2))

    def delete(self, key: str) -> bool:
        path = self._path(key)
        if path.exists():
            path.unlink()
            return True
        return False

    def keys(self, prefix: str | None = None) -> list[str]:
        """All stored keys (sorted), optionally filtered by prefix."""
        result = []
        for path in sorted(self.state_dir.glob("*.json")):
            key = path.stem
            if prefix is None or key.startswith(prefix):
                result.append(key)
        return result

"""Persistent state for mesh-hitl: the intent board and its H-#### counter.

Layout under SUPERBP_DATA_DIR:

    hitl.json    {"counter": int, "intents": [HitlIntent, ...]}  (atomic writes)
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from superbp_common.schemas import HitlIntent
from superbp_common.storage import atomic_write_text

DEFAULT_DATA_FILE = "hitl.json"


def _atomic_write(path: Path, text: str) -> None:
    atomic_write_text(path, text)


class HitlStore:
    """Thread-safe intent board persisted to a single JSON file."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / DEFAULT_DATA_FILE
        self.lock = threading.RLock()
        self.counter = 0
        self.intents: dict[str, HitlIntent] = {}  # insertion order == creation order
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.counter = int(raw.get("counter", 0))
        self.intents = {i["id"]: HitlIntent.model_validate(i) for i in raw.get("intents", [])}

    def persist(self) -> None:
        payload = {
            "counter": self.counter,
            "intents": [intent.model_dump() for intent in self.intents.values()],
        }
        _atomic_write(self.path, json.dumps(payload, indent=2))

    def create(self, intent: HitlIntent) -> None:
        """Store a new intent; the id (H-####) must have been taken via next_id()."""
        with self.lock:
            self.intents[intent.id] = intent
            self.persist()

    def next_id(self) -> str:
        """Reserve the next board id: 'H-' + 4-digit counter (persists with state)."""
        with self.lock:
            self.counter += 1
            return f"H-{self.counter:04d}"

    def get(self, intent_id: str) -> HitlIntent | None:
        with self.lock:
            return self.intents.get(intent_id)

    def list(self) -> list[HitlIntent]:
        """All intents in creation order (oldest first, newest last)."""
        with self.lock:
            return list(self.intents.values())

    def persist_mutation(self) -> None:
        with self.lock:
            self.persist()

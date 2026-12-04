"""In-memory bus state: epoch keys, per-agent inboxes, message-id dedup, counters.

Nothing here is persisted. Epoch keys are regenerated at startup (persisting them
was optional and is not done — documented in the service README); inboxes and the
dedup set are transient by design.
"""

from __future__ import annotations

import threading
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from superbp_common.config import env_int
from superbp_common.crypto import generate_epoch_key
from superbp_common.schemas import MeshMessage, utcnow

MAX_INBOX_SIZE = 1000
DEDUP_MAX_SIZE = 4096
DEFAULT_KEY_TTL_SECONDS = 900


class LRUSet:
    """Bounded set that evicts the least-recently-used item (message-id dedup)."""

    def __init__(self, maxsize: int) -> None:
        self._items: OrderedDict[str, None] = OrderedDict()
        self._maxsize = maxsize

    def add(self, item: str) -> bool:
        """Add an item; return True if it was not already present."""
        if item in self._items:
            self._items.move_to_end(item)
            return False
        self._items[item] = None
        if len(self._items) > self._maxsize:
            self._items.popitem(last=False)
        return True

    def __len__(self) -> int:
        return len(self._items)


@dataclass
class EpochKey:
    """One epoch of the broadcast group key (SecretBox key, base64)."""

    epoch: int
    key_b64: str
    created_at: str
    expires_at: str


@dataclass
class BusStats:
    sent: int = 0
    delivered: int = 0
    duplicates_dropped: int = 0
    invalid_signature: int = 0


class BusState:
    """All mutable bus state, guarded by one re-entrant lock.

    Epochs are zero-indexed: the first key generated at startup is epoch 0 and
    every rotation increments by one. Messages whose sealed payload was sealed
    under an epoch older than ``current - 1`` are rejected as stale; the previous
    key therefore stays valid for exactly one more epoch.
    """

    def __init__(self, key_ttl_seconds: int | None = None) -> None:
        self.key_ttl_seconds = (
            key_ttl_seconds
            if key_ttl_seconds is not None
            else env_int("KEY_TTL_SECONDS", DEFAULT_KEY_TTL_SECONDS)
        )
        self.lock = threading.RLock()
        self.stats = BusStats()
        self.inboxes: dict[str, deque[MeshMessage]] = {}
        self.dedup = LRUSet(DEDUP_MAX_SIZE)
        self.previous_key: EpochKey | None = None
        self.current_key = self._new_key(epoch=0)

    def _new_key(self, epoch: int) -> EpochKey:
        expires_at = datetime.now(UTC) + timedelta(seconds=self.key_ttl_seconds)
        return EpochKey(
            epoch=epoch,
            key_b64=generate_epoch_key(),
            created_at=utcnow(),
            expires_at=expires_at.isoformat(),
        )

    @property
    def epoch(self) -> int:
        return self.current_key.epoch

    def maybe_rotate(self) -> None:
        """Rotate the epoch key if the current one expired (lazy TTL check)."""
        with self.lock:
            expires_at = datetime.fromisoformat(self.current_key.expires_at)
            if datetime.now(UTC) >= expires_at:
                self.rotate()

    def rotate(self) -> EpochKey:
        """Increment the epoch; the previous key stays valid for one more epoch."""
        with self.lock:
            self.previous_key = self.current_key
            self.current_key = self._new_key(self.current_key.epoch + 1)
            return self.current_key

    def enqueue(self, agent_id: str, msg: MeshMessage) -> None:
        """Append to an agent's inbox (bounded, drops the oldest when full)."""
        queue = self.inboxes.setdefault(agent_id, deque(maxlen=MAX_INBOX_SIZE))
        queue.append(msg)

    def pending(self) -> int:
        with self.lock:
            return sum(len(queue) for queue in self.inboxes.values())

    def stats_snapshot(self) -> dict[str, int]:
        with self.lock:
            return {
                "sent": self.stats.sent,
                "delivered": self.stats.delivered,
                "duplicates_dropped": self.stats.duplicates_dropped,
                "invalid_signature": self.stats.invalid_signature,
                "epoch": self.current_key.epoch,
                "messages_pending": sum(len(q) for q in self.inboxes.values()),
            }

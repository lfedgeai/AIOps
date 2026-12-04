"""Hash-chained, append-only audit log (JSONL).

Used by the broker (decisions, grants) and mesh-state (ownership transitions).
hash = sha256(prev_hash + canonical(record-without-hash)); tampering with any line
breaks the chain and is reported by verify().
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

from .crypto import GENESIS_HASH, canonical_json, sha256_hex
from .schemas import AuditRecord, utcnow

logger = logging.getLogger("superbp_common.audit")


class HashChainAudit:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                self.path.chmod(0o600)
            except OSError:
                pass
        self._lock = threading.Lock()
        self._records: list[AuditRecord] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        lines = self.path.read_text(encoding="utf-8").splitlines()
        valid_lines: list[str] = []
        for index, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = AuditRecord.model_validate(json.loads(stripped))
            except Exception as exc:  # noqa: BLE001 — classify the corruption
                if index == len(lines) - 1:
                    # A crash during the final append can leave a partial tail.
                    # Quarantine it (truncate) rather than bricking the service.
                    logger.warning(
                        "truncating corrupt audit tail in %s: %s", self.path, exc
                    )
                    self.path.write_text(
                        "\n".join(valid_lines) + ("\n" if valid_lines else ""),
                        encoding="utf-8",
                    )
                    break
                raise ValueError(
                    f"corrupt audit line {index + 1} in {self.path}: {exc}"
                ) from exc
            self._records.append(record)
            valid_lines.append(stripped)

    def append(
        self, actor: str, action: str, decision: str, details: dict | None = None
    ) -> AuditRecord:
        with self._lock:
            prev = self._records[-1].hash if self._records else GENESIS_HASH
            rec = AuditRecord(
                seq=len(self._records) + 1,
                ts=utcnow(),
                actor=actor,
                action=action,
                decision=decision,
                details=details or {},
                prev_hash=prev,
                hash="",
            )
            rec.hash = sha256_hex(canonical_json(rec.model_dump(exclude={"hash"})))
            self._records.append(rec)
            if not self.path.exists():
                # create the audit file private; append mode preserves the mode
                fd = os.open(
                    self.path,
                    os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                    0o600,
                )
                os.close(fd)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec.model_dump(), separators=(",", ":")) + "\n")
            return rec

    def records(self, limit: int | None = None) -> list[AuditRecord]:
        with self._lock:
            recs = list(self._records)
        return recs[-limit:] if limit else recs

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    def verify(self) -> dict:
        """Recompute the chain. Returns {valid, length, first_bad_seq?}."""
        prev = GENESIS_HASH
        with self._lock:
            recs = list(self._records)
        for rec in recs:
            expected_prev = prev
            if rec.prev_hash != expected_prev:
                return {"valid": False, "length": len(recs), "first_bad_seq": rec.seq}
            expected_hash = sha256_hex(canonical_json(rec.model_dump(exclude={"hash"})))
            if rec.hash != expected_hash:
                return {"valid": False, "length": len(recs), "first_bad_seq": rec.seq}
            prev = rec.hash
        return {"valid": True, "length": len(recs), "first_bad_seq": None}

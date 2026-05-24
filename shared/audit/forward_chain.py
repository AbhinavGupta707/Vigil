"""Forward hash chain — Lumen's audit primitive.

Per LUMEN_SPEC.md §11 / §14 #14 and FINAL_DECISIONS.md §1.5:

* Each row chains via ``this_hash = SHA256(prev_hash || canonical_json(payload))``.
* Canonical JSON = ``json.dumps(..., sort_keys=True, separators=(',', ':'))``.
* JSONL on disk; atomic update via temp-file + ``os.replace``.

Safety semantics:

* ``verify()`` RETURNS ``(False, idx)`` on tamper. It RAISES
  ``ChainIntegrityError`` only on filesystem-level failure (e.g. the JSONL is
  unparseable). Tamper is a normal, well-defined result; an unreadable chain
  is a different incident.
* ``append()`` raises if the previous entry is unreadable.

This module is a verification primitive — it is NOT subject to the
"audit logger swallows" rule. The swallowing logger lives in
``shared.audit.logger``.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shared.types import AuditEntry


class ChainIntegrityError(RuntimeError):
    """Raised when the chain file cannot be read or parsed.

    NOT raised for tamper — tamper is signalled by ``verify() -> (False, idx)``.
    """


_GENESIS_PREV = "0" * 64


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _hash(prev_hash: str, payload: dict[str, Any]) -> str:
    return hashlib.sha256((prev_hash + _canonical(payload)).encode()).hexdigest()


class ForwardHashChain:
    """Append-only forward-hash JSONL chain.

    Disk layout: one ``AuditEntry`` per line, written via temp-file +
    ``os.replace`` so a crash mid-write leaves the previous state intact.
    """

    def __init__(self, store_path: Path) -> None:
        self.path = store_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.touch()

    # ----------------------------------------------------------------- read
    def _iter_entries(self) -> list[AuditEntry]:
        try:
            text = self.path.read_text()
        except OSError as exc:  # pragma: no cover — defensive
            raise ChainIntegrityError(f"cannot read {self.path}: {exc}") from exc
        if not text:
            return []
        out: list[AuditEntry] = []
        for i, line in enumerate(text.splitlines()):
            if not line.strip():
                continue
            try:
                out.append(AuditEntry.model_validate_json(line))
            except ValueError as exc:
                raise ChainIntegrityError(
                    f"chain entry {i} is not a valid AuditEntry JSON: {exc}"
                ) from exc
        return out

    def _last(self) -> AuditEntry | None:
        entries = self._iter_entries()
        return entries[-1] if entries else None

    # --------------------------------------------------------------- mutate
    def append(self, payload: dict[str, Any]) -> AuditEntry:
        prev = self._last()
        prev_hash = prev.this_hash if prev else _GENESIS_PREV
        this_hash = _hash(prev_hash, payload)

        entry = AuditEntry(
            index=(prev.index + 1) if prev else 0,
            prev_hash=prev_hash,
            this_hash=this_hash,
            signature="",
            timestamp=datetime.now(timezone.utc),
            payload=payload,
        )

        # Atomic write: temp-file in the same directory, then os.replace.
        existing = self.path.read_bytes()
        new_line = (entry.model_dump_json() + "\n").encode()

        fd, tmp = tempfile.mkstemp(prefix=".chain-", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(existing)
                f.write(new_line)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            # Clean up the temp file on any failure; preserve the live chain.
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise

        return entry

    # --------------------------------------------------------------- verify
    def verify(self) -> tuple[bool, int]:
        """Walk the chain. Returns ``(True, -1)`` if intact, else
        ``(False, first_bad_index)``.

        Raises ``ChainIntegrityError`` if the file cannot be parsed at all.
        """
        prev_hash = _GENESIS_PREV
        entries = self._iter_entries()
        for i, entry in enumerate(entries):
            if entry.prev_hash != prev_hash:
                return False, i
            if entry.this_hash != _hash(prev_hash, entry.payload):
                return False, i
            if entry.index != i:
                return False, i
            prev_hash = entry.this_hash
        return True, -1

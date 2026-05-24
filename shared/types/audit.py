"""Audit-chain entry contract — forward hash chain (NOT RFC 6962 Merkle).

Each entry chains via SHA-256 over `prev_hash + canonical(payload)`. ed25519
signatures live in `signature`. The chain primitive (`shared/audit/`,
CODE-005) MUST raise on tamper; the separate audit *logger* MUST swallow.
See FINAL_DECISIONS.md §1.5 for the rationale.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AuditEntry(BaseModel):
    """One row of the forward hash chain, JSONL-serialised on disk.

    `signature` is base64-encoded ed25519 over the canonical entry JSON; an
    empty string indicates the entry was written before signing (genesis or
    pre-key-rotation entries) and the verifier will surface that explicitly.
    """

    model_config = ConfigDict(frozen=True)

    index: int = Field(
        ...,
        ge=0,
        description="Monotonic 0-based index; genesis entry has index=0.",
    )
    prev_hash: str = Field(
        ...,
        min_length=64,
        max_length=64,
        description="SHA-256 hex of the previous entry's this_hash; '0'*64 at genesis.",
    )
    this_hash: str = Field(
        ...,
        min_length=64,
        max_length=64,
        description="SHA-256 hex over (prev_hash || canonical_json(payload)).",
    )
    signature: str = Field(
        ...,
        description=(
            "Base64-encoded ed25519 signature over the canonical entry JSON; "
            "empty string if not yet signed."
        ),
    )
    timestamp: datetime = Field(
        ...,
        description="UTC timestamp of entry creation; serialised as ISO 8601.",
    )
    payload: dict[str, Any] = Field(
        ...,
        description="Application payload (e.g. the signed LumenBrief snapshot).",
    )

"""CODE-005 acceptance — AuditLogger swallowing semantics.

The logger combines a ``ForwardHashChain`` and a ``Signer`` and is the ONLY
piece of audit machinery that swallows exceptions
(FINAL_DECISIONS.md §1.5). A failing logger must never crash a clinical
tool call. Swallowed failures are surfaced via structlog so dev can see
what was lost.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from shared.audit import AuditLogger, ForwardHashChain, Signer, gen_keypair


@pytest.fixture()
def logger(tmp_path: Path) -> AuditLogger:
    chain = ForwardHashChain(tmp_path / "chain.jsonl")
    priv_path, _ = gen_keypair(tmp_path)
    signer = Signer(priv_path)
    return AuditLogger(chain=chain, signer=signer)


def test_emit_event_appends_one_entry(logger: AuditLogger, tmp_path: Path) -> None:
    logger.emit_event("verify.completed", {"patient": "p1", "verdict": "PROVEN_SAFE"})
    lines = (tmp_path / "chain.jsonl").read_text().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["payload"]["event_type"] == "verify.completed"
    assert row["payload"]["data"] == {"patient": "p1", "verdict": "PROVEN_SAFE"}
    assert row["signature"]  # populated by signer


def test_emit_event_swallows_chain_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """If ForwardHashChain.append() raises, emit_event MUST return None and not
    propagate the exception. The swallow path logs via structlog so the dev
    sees what was lost.
    """
    chain = ForwardHashChain(tmp_path / "chain.jsonl")
    priv_path, _ = gen_keypair(tmp_path)
    signer = Signer(priv_path)
    log = AuditLogger(chain=chain, signer=signer)

    def boom(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("simulated chain failure")

    monkeypatch.setattr(chain, "append", boom)

    # Must not raise.
    result = log.emit_event("foo.bar", {"k": "v"})
    assert result is None


def test_emit_event_swallows_signer_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chain = ForwardHashChain(tmp_path / "chain.jsonl")
    priv_path, _ = gen_keypair(tmp_path)
    signer = Signer(priv_path)
    log = AuditLogger(chain=chain, signer=signer)

    def boom(_msg: bytes) -> str:
        raise RuntimeError("simulated signer failure")

    monkeypatch.setattr(signer, "sign", boom)
    result = log.emit_event("foo.bar", {"k": "v"})
    assert result is None


def test_emit_event_does_not_raise_on_corrupt_chain(
    tmp_path: Path,
) -> None:
    """End-to-end: a chain file that's been corrupted on disk should not crash
    the next emit_event call. ChainIntegrityError percolating out is the worst
    outcome — the logger must catch it.
    """
    chain_path = tmp_path / "chain.jsonl"
    chain = ForwardHashChain(chain_path)
    priv_path, _ = gen_keypair(tmp_path)
    signer = Signer(priv_path)
    log = AuditLogger(chain=chain, signer=signer)
    log.emit_event("first", {"a": 1})

    # Corrupt the JSONL.
    chain_path.write_text("not json at all\n")

    # Must not raise.
    log.emit_event("second", {"b": 2})


def test_emit_event_returns_entry_on_success(logger: AuditLogger) -> None:
    entry = logger.emit_event("audit.ok", {"ok": True})
    assert entry is not None
    assert entry.payload["event_type"] == "audit.ok"
    assert entry.signature != ""

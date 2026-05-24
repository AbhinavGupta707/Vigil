"""CODE-005 acceptance — ForwardHashChain primitive.

Tests pin the safety invariants from FINAL_DECISIONS.md §1.5: tamper is
detected (returned, not raised), but filesystem integrity failures raise
``ChainIntegrityError``. The chain primitive is NOT subject to the
"audit logger swallows" rule.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from shared.audit import ChainIntegrityError, ForwardHashChain
from shared.types import AuditEntry


def test_genesis_chain_verifies(tmp_path: Path) -> None:
    chain = ForwardHashChain(tmp_path / "chain.jsonl")
    ok, idx = chain.verify()
    assert ok is True
    assert idx == -1


def test_append_assigns_monotonic_index_and_prev_hash(tmp_path: Path) -> None:
    chain = ForwardHashChain(tmp_path / "chain.jsonl")
    e0 = chain.append({"a": 1})
    e1 = chain.append({"b": 2})

    assert e0.index == 0
    assert e0.prev_hash == "0" * 64
    assert e1.index == 1
    assert e1.prev_hash == e0.this_hash


def test_append_one_hundred_entries_verifies(tmp_path: Path) -> None:
    chain = ForwardHashChain(tmp_path / "chain.jsonl")
    for i in range(100):
        chain.append({"event": "tick", "i": i})

    ok, idx = chain.verify()
    assert ok is True
    assert idx == -1


def test_tamper_at_index_42_is_detected(tmp_path: Path) -> None:
    chain_path = tmp_path / "chain.jsonl"
    chain = ForwardHashChain(chain_path)
    for i in range(60):
        chain.append({"i": i})

    lines = chain_path.read_text().splitlines()
    tampered = json.loads(lines[42])
    tampered["payload"] = {"i": 999}
    lines[42] = json.dumps(tampered)
    chain_path.write_text("\n".join(lines) + "\n")

    ok, bad_idx = chain.verify()
    assert ok is False
    assert bad_idx == 42


def test_tamper_returns_false_does_not_raise(tmp_path: Path) -> None:
    """verify() RETURNS False on tamper; it must NOT raise ChainIntegrityError.

    ChainIntegrityError is reserved for filesystem-level failure (a chain we
    cannot inspect). Tamper is a normal, well-defined result.
    """
    chain_path = tmp_path / "chain.jsonl"
    chain = ForwardHashChain(chain_path)
    chain.append({"a": 1})

    chain_path.write_text(chain_path.read_text().replace('"a":1', '"a":99'))

    ok, _ = chain.verify()
    assert ok is False


def test_append_persists_atomically_on_temp_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the temp-file write fails mid-flight, the chain on disk is unchanged
    and the next verify() still returns True.
    """
    import os

    chain_path = tmp_path / "chain.jsonl"
    chain = ForwardHashChain(chain_path)
    for i in range(5):
        chain.append({"i": i})

    snapshot = chain_path.read_bytes()
    real_replace = os.replace

    def boom(*_a: object, **_kw: object) -> None:
        raise OSError("simulated atomic-write failure")

    monkeypatch.setattr("shared.audit.forward_chain.os.replace", boom)
    with pytest.raises(OSError):
        chain.append({"i": 5})
    monkeypatch.setattr("shared.audit.forward_chain.os.replace", real_replace)

    assert chain_path.read_bytes() == snapshot
    ok, idx = chain.verify()
    assert ok is True
    assert idx == -1


def test_append_returns_audit_entry(tmp_path: Path) -> None:
    chain = ForwardHashChain(tmp_path / "chain.jsonl")
    entry = chain.append({"k": "v"})
    assert isinstance(entry, AuditEntry)
    assert len(entry.this_hash) == 64
    assert len(entry.prev_hash) == 64
    assert entry.signature == ""


def test_corrupt_jsonl_raises_chain_integrity_error(tmp_path: Path) -> None:
    """A non-parseable line is a filesystem-level integrity failure → raise."""
    chain_path = tmp_path / "chain.jsonl"
    chain = ForwardHashChain(chain_path)
    chain.append({"a": 1})
    chain_path.write_text("this is not json\n")

    with pytest.raises(ChainIntegrityError):
        chain.verify()


def test_canonical_json_hash_is_key_order_independent(tmp_path: Path) -> None:
    """Hashing must use canonical JSON (sorted keys) — same dict in different
    insertion orders must produce the same this_hash."""
    chain_a = ForwardHashChain(tmp_path / "a.jsonl")
    chain_b = ForwardHashChain(tmp_path / "b.jsonl")

    e_a = chain_a.append({"alpha": 1, "beta": 2})
    e_b = chain_b.append({"beta": 2, "alpha": 1})
    assert e_a.this_hash == e_b.this_hash

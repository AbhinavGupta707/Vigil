"""V-CODE-403 — Tests for ``vigil/vigil_core/write/audit.py``.

TDD spec for the Vigil-side audit-logging wrappers. The load-bearing
contract — codified in FINAL_DECISIONS.md §1.5 and surfaced verbatim by the
orchestrator — is that the *logger* swallows but the *chain + signer* pair
propagates. These tests exercise both paths.

  - ``log_scan_run`` with a failing logger does NOT raise (swallow path).
  - ``seal_scan_run`` with a tampered chain DOES raise (propagate path).
  - ``seal_scan_run`` round-trips through ``chain.verify()`` for the
    appended entry (integrity preserved end-to-end).
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from shared.audit import AuditLogger, ForwardHashChain, Signer, gen_keypair
from shared.audit.forward_chain import ChainIntegrityError
from vigil.vigil_core.types import CohortSummary, WorkspaceSignalReport
from vigil.vigil_core.write.audit import log_scan_run, seal_scan_run

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _ts() -> datetime:
    return datetime(2026, 5, 10, 14, 23, 0, tzinfo=timezone.utc)


def _report() -> WorkspaceSignalReport:
    return WorkspaceSignalReport(
        report_id=uuid.uuid4(),
        workspace_id="ws-alpha",
        cohort_summary=CohortSummary(
            cohort_id=uuid.uuid4(),
            n_patients=30,
            snapshot_timestamp=_ts(),
        ),
        signals=[],
        n_strata_scanned=120,
        n_strata_flagged=0,
        provenance_resource_id=str(uuid.uuid4()),
        audit_chain_index=0,
        submission_timestamp=_ts(),
        assumptions_summary={"z_threshold": "3.0"},
    )


@pytest.fixture
def signer(tmp_path: Path) -> Signer:
    private_path, _ = gen_keypair(tmp_path / "keys")
    return Signer(private_path)


@pytest.fixture
def chain(tmp_path: Path) -> ForwardHashChain:
    return ForwardHashChain(tmp_path / "chain.jsonl")


@pytest.fixture
def logger(signer: Signer, chain: ForwardHashChain) -> AuditLogger:
    return AuditLogger(chain=chain, signer=signer)


# --------------------------------------------------------------------------- #
# log_scan_run — SWALLOW path
# --------------------------------------------------------------------------- #


class TestLogScanRunSwallows:
    def test_happy_path_returns_none(self, logger: AuditLogger) -> None:
        result = log_scan_run(_report(), logger=logger)
        assert result is None

    def test_logger_failure_does_not_raise(
        self, signer: Signer, chain: ForwardHashChain
    ) -> None:
        """A signer that raises must not blow up log_scan_run.

        The AuditLogger swallow path is what protects clinical tool calls
        from a misconfigured key; verify it kicks in here.
        """
        broken_signer = signer
        with patch.object(broken_signer, "sign", side_effect=RuntimeError("boom")):
            broken_logger = AuditLogger(chain=chain, signer=broken_signer)
            # Must NOT raise even though signer is broken.
            log_scan_run(_report(), logger=broken_logger)

    def test_chain_corruption_in_logger_path_does_not_raise(
        self, signer: Signer, tmp_path: Path
    ) -> None:
        """Even a corrupt chain JSONL must not crash the logger path."""
        chain_path = tmp_path / "corrupt-chain.jsonl"
        chain = ForwardHashChain(chain_path)
        chain_path.write_text("not-a-valid-jsonl-entry\n")
        logger = AuditLogger(chain=chain, signer=signer)
        # Logger swallows the underlying ChainIntegrityError.
        log_scan_run(_report(), logger=logger)

    def test_log_event_persists_when_chain_clean(
        self, logger: AuditLogger, chain: ForwardHashChain
    ) -> None:
        """Happy-path verification: the telemetry event reaches disk."""
        log_scan_run(_report(), logger=logger)
        assert chain.path.exists()
        lines = [line for line in chain.path.read_text().splitlines() if line.strip()]
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["payload"]["event_type"] == "vigil.scan_run.telemetry"


# --------------------------------------------------------------------------- #
# seal_scan_run — PROPAGATE path
# --------------------------------------------------------------------------- #


class TestSealScanRunPropagates:
    def test_happy_path_returns_signed_entry(
        self, signer: Signer, chain: ForwardHashChain
    ) -> None:
        entry = seal_scan_run(_report(), signer=signer, chain=chain)
        assert entry.signature != ""
        # The returned entry's chain index is the row we just appended.
        assert entry.index == 0

    def test_round_trip_through_chain_verify(
        self, signer: Signer, chain: ForwardHashChain
    ) -> None:
        """After seal, chain.verify() reports the appended entry intact.

        The signature lives on the *signed* JSONL row; the chain hash is
        over the payload only, so the signature patch must not break
        verify.
        """
        seal_scan_run(_report(), signer=signer, chain=chain)
        intact, idx = chain.verify()
        assert intact, f"chain corrupt at index {idx}"

    def test_multiple_seals_advance_chain_index(
        self, signer: Signer, chain: ForwardHashChain
    ) -> None:
        e1 = seal_scan_run(_report(), signer=signer, chain=chain)
        e2 = seal_scan_run(_report(), signer=signer, chain=chain)
        e3 = seal_scan_run(_report(), signer=signer, chain=chain)
        assert (e1.index, e2.index, e3.index) == (0, 1, 2)
        intact, _ = chain.verify()
        assert intact

    def test_chain_corruption_propagates(
        self, signer: Signer, tmp_path: Path
    ) -> None:
        """A tampered chain causes seal to RAISE — not swallow."""
        chain_path = tmp_path / "corrupt-chain.jsonl"
        chain = ForwardHashChain(chain_path)
        chain_path.write_text("not-a-valid-jsonl-entry\n")
        with pytest.raises(ChainIntegrityError):
            seal_scan_run(_report(), signer=signer, chain=chain)

    def test_signer_failure_propagates(
        self, signer: Signer, chain: ForwardHashChain
    ) -> None:
        """A failing signer causes seal to RAISE — not swallow."""
        with patch.object(signer, "sign", side_effect=RuntimeError("crypto-fail")):
            with pytest.raises(RuntimeError, match="crypto-fail"):
                seal_scan_run(_report(), signer=signer, chain=chain)

    def test_seal_payload_includes_event_type_marker(
        self, signer: Signer, chain: ForwardHashChain
    ) -> None:
        seal_scan_run(_report(), signer=signer, chain=chain)
        lines = [line for line in chain.path.read_text().splitlines() if line.strip()]
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["payload"]["event_type"] == "vigil.scan_run.seal"

    def test_seal_payload_carries_report_metadata(
        self, signer: Signer, chain: ForwardHashChain
    ) -> None:
        report = _report()
        seal_scan_run(report, signer=signer, chain=chain)
        entry = json.loads(chain.path.read_text().splitlines()[0])
        payload = entry["payload"]
        assert payload["report_id"] == str(report.report_id)
        assert payload["workspace_id"] == report.workspace_id
        assert payload["n_strata_scanned"] == report.n_strata_scanned
        assert payload["n_strata_flagged"] == report.n_strata_flagged

    def test_empty_chain_signature_rewrite_is_noop(
        self, signer: Signer, tmp_path: Path
    ) -> None:
        """Defensive: ``_rewrite_last_signature`` on an empty file is a no-op.

        We invoke this indirectly by stubbing chain.append to return a
        synthetic entry without writing — exercising the empty-lines branch
        in the signature-rewrite helper.
        """
        from shared.types import AuditEntry
        from vigil.vigil_core.write.audit import _rewrite_last_signature

        chain = ForwardHashChain(tmp_path / "empty-chain.jsonl")
        synthetic = AuditEntry(
            index=0,
            prev_hash="0" * 64,
            this_hash="a" * 64,
            signature="sig",
            timestamp=_ts(),
            payload={"event_type": "synthetic"},
        )
        # File is empty — splitlines() returns [], the early-return branch.
        _rewrite_last_signature(chain, synthetic)
        assert chain.path.read_text() == ""


# --------------------------------------------------------------------------- #
# Cross-path orthogonality — log + seal can coexist on one chain
# --------------------------------------------------------------------------- #


class TestLogAndSealCoexist:
    def test_log_then_seal_preserves_integrity(
        self,
        signer: Signer,
        chain: ForwardHashChain,
        logger: AuditLogger,
    ) -> None:
        log_scan_run(_report(), logger=logger)
        seal_entry = seal_scan_run(_report(), signer=signer, chain=chain)
        intact, _ = chain.verify()
        assert intact
        # Two rows on disk: one telemetry + one seal.
        lines = [line for line in chain.path.read_text().splitlines() if line.strip()]
        assert len(lines) == 2
        assert seal_entry.index == 1

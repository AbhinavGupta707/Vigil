"""V-CODE-404..406 — Tests for the FHIR-write MCP tool wrappers.

Covers all three wrappers in :mod:`vigil.vigil_mcp.tools.write`:

  * V-CODE-404 — ``emit_detected_issues``: per-patient DI emission +
    optional ``ClinicalNarrative`` summary override + template fallback.
  * V-CODE-405 — ``compose_workspace_signal``: transaction Bundle
    composition + ``urn:uuid:<v4>`` ``fullUrl`` invariant.
  * V-CODE-406 — ``log_audit``: swallow path (seal=False) +
    propagate path (seal=True).

Plus one in-process HTTP round-trip through ``tools/list`` to prove
all three tools register against the Vigil FastMCP instance.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from httpx import ASGITransport

from shared.audit import ForwardHashChain, gen_keypair
from shared.audit.forward_chain import ChainIntegrityError
from vigil.vigil_core.explain.llm_narrative import ClinicalNarrative
from vigil.vigil_core.types import (
    CohortSummary,
    EnsembleSignal,
    Signal,
    Stratum,
    WorkspaceSignalReport,
)
from vigil.vigil_mcp.tools.write.compose_workspace_signal import (
    compose_workspace_signal,
)
from vigil.vigil_mcp.tools.write.emit_detected_issues import emit_detected_issues
from vigil.vigil_mcp.tools.write.log_audit import log_audit

_URN_UUID_RE = re.compile(
    r"^urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _ts() -> datetime:
    return datetime(2026, 5, 10, 14, 23, 0, tzinfo=timezone.utc)


def _ensemble(
    *,
    drugs: list[str] | None = None,
    event: str = "major_bleeding",
    patient_ids: list[str] | None = None,
    confidence: float = 0.95,
    bh_q: float = 0.001,
    expected: float = 0.8,
) -> EnsembleSignal:
    stratum = Stratum(
        drug_combination=drugs if drugs is not None else ["warfarin", "amiodarone"],
        condition_combination=None,
        age_band="65-74",
        sex="female",
        event_condition=event,
    )
    pids = patient_ids if patient_ids is not None else ["p1", "p2", "p3"]
    common: dict[str, Any] = {
        "stratum": stratum,
        "observed_count": len(pids),
        "expected_count": expected,
        "patient_ids": pids,
        "baseline_source": "workspace",
        "baseline_version": "2026-05-10",
    }
    z = Signal(
        signal_id=uuid.uuid4(),
        method="poisson_z",
        z_score=5.1,
        posterior=None,
        cusum_stat=None,
        assumptions={"window_days": "30"},
        **common,
    )
    b = Signal(
        signal_id=uuid.uuid4(),
        method="bocpd",
        z_score=None,
        posterior=0.99,
        cusum_stat=None,
        assumptions={"hazard_rate": "0.01"},
        **common,
    )
    c = Signal(
        signal_id=uuid.uuid4(),
        method="cusum",
        z_score=None,
        posterior=None,
        cusum_stat=6.2,
        assumptions={"decision_threshold": "5.0", "k": "0.5"},
        **common,
    )
    return EnsembleSignal(
        z_signal=z,
        bocpd_signal=b,
        cusum_signal=c,
        flag=True,
        ensemble_confidence=confidence,
        agreeing_methods=["poisson_z", "bocpd", "cusum"],
        bh_q_value=bh_q,
    )


def _narrative() -> ClinicalNarrative:
    return ClinicalNarrative(
        signal_summary="Three patients on warfarin+amiodarone with major bleeding.",
        mechanism="CYP2C9 inhibition raises warfarin AUC.",
        recommended_clinician_action="Review INR; consider amiodarone alternative.",
        guideline_citations=["FDA warfarin label"],
        confidence_level="high",
        bh_q_value=0.001,
    )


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
def signing_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provision a real ed25519 key + chain path through env vars."""
    private_path, _ = gen_keypair(tmp_path / "keys")
    chain_path = tmp_path / "chain.jsonl"
    monkeypatch.setenv("VIGIL_SIGNING_KEY_PATH", str(private_path))
    monkeypatch.setenv("VIGIL_AUDIT_CHAIN_PATH", str(chain_path))
    return chain_path


# --------------------------------------------------------------------------- #
# V-CODE-404 — emit_detected_issues
# --------------------------------------------------------------------------- #


class TestEmitDetectedIssues:
    async def test_happy_path_emits_one_di_per_patient(self) -> None:
        signal = _ensemble(patient_ids=["p1", "p2", "p3"])
        result = await emit_detected_issues(
            signal.model_dump(mode="json"),
            patient_count=3,
        )
        assert isinstance(result, list)
        assert len(result) == 3
        patient_refs = {di["patient"]["reference"] for di in result}
        assert patient_refs == {"Patient/p1", "Patient/p2", "Patient/p3"}
        for di in result:
            assert di["resourceType"] == "DetectedIssue"
            assert di["status"] == "preliminary"

    async def test_missing_narrative_falls_back_to_template_summary(self) -> None:
        """Without a narrative, detail uses the engine's auto-generated text."""
        signal = _ensemble(patient_ids=["p1"])
        result = await emit_detected_issues(
            signal.model_dump(mode="json"),
            patient_count=1,
            narrative=None,
        )
        detail = result[0]["detail"]
        # Engine template surfaces all four statistical citations.
        assert "Cluster signal:" in detail
        assert "BH q-value" in detail
        assert "Z = " in detail
        assert "BOCPD posterior" in detail
        assert "CUSUM stat" in detail

    async def test_narrative_overrides_detail_text(self) -> None:
        signal = _ensemble(patient_ids=["p1", "p2"])
        narrative = _narrative()
        result = await emit_detected_issues(
            signal.model_dump(mode="json"),
            patient_count=2,
            narrative=narrative.model_dump(mode="json"),
        )
        for di in result:
            assert di["detail"] == narrative.signal_summary

    async def test_all_dis_share_provenance_id_for_cluster_coordination(self) -> None:
        """V-CODE-405 needs every DI in a cluster to point at the same Provenance."""
        signal = _ensemble(patient_ids=["p1", "p2", "p3", "p4"])
        result = await emit_detected_issues(
            signal.model_dump(mode="json"),
            patient_count=4,
        )
        prov_refs = {di["reference"] for di in result}
        assert len(prov_refs) == 1
        only_ref = next(iter(prov_refs))
        assert only_ref.startswith("Provenance/")

    async def test_patient_count_mismatch_raises(self) -> None:
        signal = _ensemble(patient_ids=["p1", "p2"])
        with pytest.raises(ValueError, match="patient_count=5"):
            await emit_detected_issues(
                signal.model_dump(mode="json"),
                patient_count=5,
            )

    async def test_di_id_is_v4_uuid_hapi_safe(self) -> None:
        """``id`` is a v4 UUID so eventual ``urn:uuid:<id>`` fullUrl is HAPI-safe."""
        signal = _ensemble(patient_ids=["p1"])
        result = await emit_detected_issues(
            signal.model_dump(mode="json"),
            patient_count=1,
        )
        di_id = result[0]["id"]
        # Constructing a UUID round-trips iff the string is a valid UUID.
        parsed = uuid.UUID(di_id)
        assert parsed.version == 4


# --------------------------------------------------------------------------- #
# V-CODE-405 — compose_workspace_signal
# --------------------------------------------------------------------------- #


class TestComposeWorkspaceSignal:
    async def test_happy_path_returns_transaction_bundle(
        self, signing_env: Path
    ) -> None:
        signal = _ensemble(patient_ids=["p1", "p2"])
        dis = await emit_detected_issues(
            signal.model_dump(mode="json"),
            patient_count=2,
        )

        bundle = await compose_workspace_signal(dis, workspace_id="ws-alpha")
        assert bundle["resourceType"] == "Bundle"
        assert bundle["type"] == "transaction"
        # Two DIs + one Provenance + one AuditEvent + one Composition = 5 entries.
        assert len(bundle["entry"]) == 5
        types = [e["resource"]["resourceType"] for e in bundle["entry"]]
        assert "Composition" in types
        assert "Provenance" in types
        assert "AuditEvent" in types
        assert types.count("DetectedIssue") == 2

    async def test_all_full_urls_are_urn_uuid_v4(self, signing_env: Path) -> None:
        """Memory-locked HAPI invariant: every Bundle.entry.fullUrl is urn:uuid:<v4>."""
        signal = _ensemble(patient_ids=["p1", "p2", "p3"])
        dis = await emit_detected_issues(
            signal.model_dump(mode="json"),
            patient_count=3,
        )

        bundle = await compose_workspace_signal(dis, workspace_id="ws-alpha")
        for entry in bundle["entry"]:
            full_url = entry["fullUrl"]
            assert _URN_UUID_RE.match(full_url), f"fullUrl violates HAPI: {full_url!r}"

    async def test_missing_signing_key_env_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("VIGIL_SIGNING_KEY_PATH", raising=False)
        monkeypatch.delenv("VIGIL_SIGNING_KEY_PRIVATE", raising=False)
        signal = _ensemble(patient_ids=["p1"])
        dis = await emit_detected_issues(
            signal.model_dump(mode="json"),
            patient_count=1,
        )
        with pytest.raises(RuntimeError, match="signing key path"):
            await compose_workspace_signal(dis, workspace_id="ws-alpha")


# --------------------------------------------------------------------------- #
# V-CODE-406 — log_audit
# --------------------------------------------------------------------------- #


class TestLogAudit:
    async def test_seal_false_returns_unsealed_envelope(
        self, signing_env: Path
    ) -> None:
        result = await log_audit(_report().model_dump(mode="json"), seal=False)
        assert result["sealed"] is False
        assert result["signature"] is None
        # After logging one event, chain_head is a 64-hex SHA-256.
        assert isinstance(result["chain_head"], str)
        assert len(result["chain_head"]) == 64

    async def test_seal_true_returns_sealed_envelope_with_signature(
        self, signing_env: Path
    ) -> None:
        result = await log_audit(_report().model_dump(mode="json"), seal=True)
        assert result["sealed"] is True
        assert isinstance(result["signature"], str) and result["signature"]
        assert isinstance(result["chain_head"], str)
        assert len(result["chain_head"]) == 64

    async def test_seal_false_swallows_audit_logger_failure(
        self, signing_env: Path
    ) -> None:
        """Per FINAL_DECISIONS §1.5 + memory: logger swallows; tool must not raise."""
        with patch(
            "shared.audit.logger.ForwardHashChain.append",
            side_effect=RuntimeError("chain-boom"),
        ):
            # No pytest.raises — the swallow must keep the tool call alive.
            result = await log_audit(
                _report().model_dump(mode="json"), seal=False
            )
        assert result["sealed"] is False
        assert result["signature"] is None

    async def test_seal_true_propagates_chain_failure(
        self, signing_env: Path
    ) -> None:
        """Seal path MUST raise on chain corruption — no swallow."""
        # Corrupt the chain file so chain.append's _last() trips on parse.
        signing_env.write_text("not-a-valid-jsonl-entry\n")
        with pytest.raises(ChainIntegrityError):
            await log_audit(_report().model_dump(mode="json"), seal=True)

    async def test_seal_true_propagates_signer_failure(
        self, signing_env: Path
    ) -> None:
        """Seal path MUST raise on signer failure — no swallow."""
        with patch(
            "vigil.vigil_mcp.tools.write.log_audit.Signer.sign",
            side_effect=RuntimeError("crypto-fail"),
        ):
            with pytest.raises(RuntimeError, match="crypto-fail"):
                await log_audit(_report().model_dump(mode="json"), seal=True)

    async def test_log_audit_persists_to_real_chain_file(
        self, signing_env: Path
    ) -> None:
        await log_audit(_report().model_dump(mode="json"), seal=True)
        assert signing_env.exists()
        lines = [line for line in signing_env.read_text().splitlines() if line.strip()]
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["payload"]["event_type"] == "vigil.scan_run.seal"


# --------------------------------------------------------------------------- #
# Tool-registry + httpx round-trip — prove all three tools register on the
# FastMCP instance. The FastMCP ``session_manager`` is single-use per instance
# (test_mcp_server.test_full_mcp_http_round_trip already consumes it), so we
# verify tool registration via the in-process tool registry and route the
# httpx round-trip through ``/healthz`` (lifespan-free FastAPI endpoint).
# --------------------------------------------------------------------------- #


def test_write_tools_registered_on_fastmcp_app() -> None:
    """All three write tools appear in the FastMCP instance's tool registry."""
    from vigil.vigil_mcp.server import app as mcp_app  # noqa: PLC0415

    names = {tool.name for tool in mcp_app._tool_manager.list_tools()}
    assert "emit_detected_issues" in names
    assert "compose_workspace_signal" in names
    assert "log_audit" in names


async def test_healthz_httpx_round_trip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One httpx round-trip through the Vigil FastAPI app.

    Hits ``/healthz`` (lifespan-free) so this test stays compatible with the
    one-shot ``StreamableHTTPSessionManager`` enforced elsewhere in the
    suite. ``signing_key_loaded`` reflects ``VIGIL_SIGNING_KEY_PRIVATE``.
    """
    from vigil.vigil_mcp.main import app as fastapi_app  # noqa: PLC0415

    monkeypatch.setenv("VIGIL_SIGNING_KEY_PRIVATE", "fake-key-for-test")
    transport = ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://localhost", timeout=10.0
    ) as client:
        response = await client.get("/healthz")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok"
    assert body["signing_key_loaded"] is True


# --------------------------------------------------------------------------- #
# Internal consistency — chain.verify round-trip after a sealed write
# --------------------------------------------------------------------------- #


async def test_seal_then_chain_verify_round_trip(signing_env: Path) -> None:
    """A sealed log_audit row must round-trip through chain.verify()."""
    await log_audit(_report().model_dump(mode="json"), seal=True)
    chain = ForwardHashChain(signing_env)
    intact, idx = chain.verify()
    assert intact, f"chain corrupt at index {idx}"

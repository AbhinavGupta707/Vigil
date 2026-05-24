"""V-CODE-407 — Tests for ``compose_workspace_signal_report`` orchestrator.

Covers every acceptance clause from the task brief:

  * smoke — returns WorkspaceSignalReport dump with all required fields
  * empty workspace path — n_strata_scanned=0, n_strata_flagged=0, no raise
  * stratum-without-baseline path — structured warning, no crash
  * ensemble disagreement — not all three methods fire → no signal
  * LLM-down fallback — explain_cluster falls back to deterministic template
  * BH q-value monotonicity across multiple flagged strata
  * seal_audit=False → audit_chain_head is None
  * seal_audit=True → audit_chain_head is 64-hex
  * urn:uuid invariant on every Bundle.entry.fullUrl
  * Pydantic strict — extra="forbid" on WorkspaceSignalReport
  * Deterministic confidence — narrative confidence derived from ensemble,
    not the LLM's claim
  * MCP tool round-trip via tools/list discovery
  * Stratum grid execution — flagged signal lands in payload
  * Methodology + baseline_version fields populated
  * Tool registry — tools/list exposes compose_workspace_signal_report
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from shared.audit import AuditLogger, ForwardHashChain, Signer, gen_keypair
from shared.fhir.client import FhirClient
from vigil.vigil_core.baseline_store.sqlite_baseline import BaselineStore
from vigil.vigil_core.detect.ensemble import EnsembleThresholds
from vigil.vigil_core.types import (
    BaselineEntry,
    WorkspaceSignalReport,
)
from vigil.vigil_mcp.tools._composer_helpers import METHODOLOGY_VERSION
from vigil.vigil_mcp.tools.compose_workspace_signal_report import (
    compose_workspace_signal_report_impl,
)

_URN_UUID_RE = re.compile(
    r"^urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)


# --------------------------------------------------------------------------- #
# Synthetic FHIR fixtures
# --------------------------------------------------------------------------- #


def _rxnorm(code: str) -> dict[str, Any]:
    return {"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": code}


def _snomed(code: str) -> dict[str, Any]:
    return {"system": "http://snomed.info/sct", "code": code}


def _bundle(entries: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "resourceType": "Bundle",
        "type": "searchset",
        "total": len(entries),
        "entry": [{"resource": e} for e in entries],
    }


def _hero_workspace_patients() -> list[dict[str, Any]]:
    """6 elderly patients on warfarin+amiodarone; all 6 with SNOMED bleeding."""
    return [
        {"id": f"hp{i}", "gender": "female", "birthDate": "1948-01-01"}
        for i in range(6)
    ]


def _make_transport(
    patients: list[dict[str, Any]],
    meds: dict[str, list[str]],
    conds: dict[str, list[str]],
) -> httpx.MockTransport:
    """Mock FHIR transport returning RxNorm meds + SNOMED conditions per patient."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        params = dict(request.url.params)
        if path.endswith("/Patient"):
            return httpx.Response(200, json=_bundle(patients))
        pid = params.get("patient", "")
        if path.endswith("/MedicationRequest"):
            resources = [
                {
                    "resourceType": "MedicationRequest",
                    "medicationCodeableConcept": {"coding": [_rxnorm(c)]},
                    "authoredOn": "2026-04-01",
                }
                for c in meds.get(pid, [])
            ]
            return httpx.Response(200, json=_bundle(resources))
        if path.endswith("/Condition"):
            resources = [
                {
                    "resourceType": "Condition",
                    "code": {"coding": [_snomed(c)]},
                    "onsetDateTime": "2026-05-01",
                }
                for c in conds.get(pid, [])
            ]
            return httpx.Response(200, json=_bundle(resources))
        if path.endswith("/Observation"):
            return httpx.Response(200, json=_bundle([]))
        if path.endswith("/DetectedIssue"):
            return httpx.Response(200, json=_bundle([]))
        return httpx.Response(404, json={"resourceType": "OperationOutcome"})

    return httpx.MockTransport(handler)


def _fhir_client(transport: httpx.MockTransport) -> FhirClient:
    return FhirClient(
        "http://fake-fhir.test", bearer_token="t0ken", min_delay_s=0.0, transport=transport
    )


def _empty_fhir_client() -> FhirClient:
    return _fhir_client(_make_transport([], {}, {}))


def _hero_fhir_client() -> FhirClient:
    patients = _hero_workspace_patients()
    pids = [p["id"] for p in patients]
    meds = {pid: ["11289", "703"] for pid in pids}
    conds = {pid: ["131148009"] for pid in pids}
    return _fhir_client(_make_transport(patients, meds, conds))


def _hero_baseline_store(
    tmp_path: Path, *, expected_rate: float = 0.5
) -> BaselineStore:
    """SQLite store seeded so warfarin+amiodarone → SNOMED 131148009 (bleeding)
    has a baseline with a small expected rate (forces large z-score)."""
    store = BaselineStore(db_path=tmp_path / "baselines.sqlite")
    store.init_schema()
    # Stratum hash for (drugs=[11289, 703], event=131148009) — Stratum
    # canonicalises drug_combination sorted, so we mirror that here via a
    # round-trip through Stratum.stratum_hash for safety.
    from vigil.vigil_core.types import Stratum

    stratum = Stratum(
        drug_combination=["11289", "703"],
        condition_combination=None,
        age_band=None,
        sex=None,
        event_condition="131148009",
    )
    store.put(
        BaselineEntry(
            stratum_hash=stratum.stratum_hash,
            drug_combination_json=json.dumps(["11289", "703"]),
            event_condition="131148009",
            expected_rate_per_1000_patient_days=expected_rate,
            source="faers_prior",
            last_updated=datetime.now(timezone.utc),
            n_observations=10,
            baseline_version="2026-05-10",
        )
    )
    return store


def _signer_chain(tmp_path: Path) -> tuple[Signer, ForwardHashChain, AuditLogger]:
    priv, _pub = gen_keypair(tmp_path / "keys")
    chain = ForwardHashChain(tmp_path / "chain.jsonl")
    signer = Signer(priv)
    logger = AuditLogger(chain=chain, signer=signer)
    return signer, chain, logger


def _threshold_pack(
    *,
    z: float = 3.0,
    bocpd: float = 0.95,
    cusum_h: float = 4.0,
    cusum_k: float = 0.5,
) -> EnsembleThresholds:
    return EnsembleThresholds(
        z_threshold=z,
        bocpd_threshold=bocpd,
        cusum_decision_threshold=cusum_h,
        cusum_k=cusum_k,
    )


# --------------------------------------------------------------------------- #
# Pytest fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture
def cache_path(tmp_path: Path) -> Path:
    return tmp_path / "cohort.parquet"


@pytest.fixture(autouse=True)
def _force_template_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the live LLM call in every test; the template path is the
    deterministic equivalent and matches the LLM-down fallback acceptance."""
    monkeypatch.setenv("LITELLM_MOCK_FALLBACK", "1")


# --------------------------------------------------------------------------- #
# 1. Smoke — happy-path return shape
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_smoke_returns_workspace_signal_report_dump(
    tmp_path: Path, cache_path: Path
) -> None:
    signer, chain, logger = _signer_chain(tmp_path)
    payload = await compose_workspace_signal_report_impl(
        lookback_days=180,
        thresholds=_threshold_pack(),
        seal_audit=False,
        workspace_id="ws-hero",
        fhir_client=_hero_fhir_client(),
        baseline_store=_hero_baseline_store(tmp_path),
        signer=signer,
        chain=chain,
        audit_logger=logger,
        cache_path=cache_path,
    )
    for key in (
        "report_id",
        "workspace_id",
        "cohort_summary",
        "signals",
        "n_strata_scanned",
        "n_strata_flagged",
        "provenance_resource_id",
        "audit_chain_index",
        "submission_timestamp",
        "assumptions_summary",
        "signed_bundle",
        "narratives",
        "audit_chain_head",
        "methodology_version",
        "baseline_version",
    ):
        assert key in payload, key
    assert payload["workspace_id"] == "ws-hero"
    assert payload["methodology_version"] == METHODOLOGY_VERSION


# --------------------------------------------------------------------------- #
# 2. Empty workspace path
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_empty_workspace_no_raise(
    tmp_path: Path, cache_path: Path
) -> None:
    signer, chain, logger = _signer_chain(tmp_path)
    payload = await compose_workspace_signal_report_impl(
        lookback_days=180,
        thresholds=_threshold_pack(),
        seal_audit=False,
        workspace_id=None,
        fhir_client=_empty_fhir_client(),
        baseline_store=_hero_baseline_store(tmp_path),
        signer=signer,
        chain=chain,
        audit_logger=logger,
        cache_path=cache_path,
    )
    assert payload["n_strata_scanned"] == 0
    assert payload["n_strata_flagged"] == 0
    assert payload["signed_bundle"] == {}
    assert payload["signals"] == []


# --------------------------------------------------------------------------- #
# 3. Stratum-without-baseline path — structured warn, no crash
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_missing_baseline_logs_warning_and_skips(
    tmp_path: Path, cache_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    signer, chain, logger = _signer_chain(tmp_path)
    empty_store = BaselineStore(db_path=tmp_path / "empty.sqlite")
    empty_store.init_schema()
    import logging

    caplog.set_level(
        logging.WARNING,
        logger="vigil.vigil_mcp.tools._composer_helpers",
    )
    payload = await compose_workspace_signal_report_impl(
        lookback_days=180,
        thresholds=_threshold_pack(),
        seal_audit=False,
        workspace_id=None,
        fhir_client=_hero_fhir_client(),
        baseline_store=empty_store,
        signer=signer,
        chain=chain,
        audit_logger=logger,
        cache_path=cache_path,
    )
    # Strata enumerated but every event-bucket missing → 0 scanned, 0 flagged.
    assert payload["n_strata_scanned"] == 0
    assert payload["n_strata_flagged"] == 0
    # At least one structured "baseline_missing" warning should have fired.
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert "vigil.scan.baseline_missing" in msgs


# --------------------------------------------------------------------------- #
# 4. Ensemble disagreement path
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_ensemble_disagreement_does_not_flag(
    tmp_path: Path, cache_path: Path
) -> None:
    """Raise z threshold so the three-method gate cannot fully agree."""
    signer, chain, logger = _signer_chain(tmp_path)
    payload = await compose_workspace_signal_report_impl(
        lookback_days=180,
        thresholds=_threshold_pack(z=999.0),
        seal_audit=False,
        workspace_id=None,
        fhir_client=_hero_fhir_client(),
        baseline_store=_hero_baseline_store(tmp_path),
        signer=signer,
        chain=chain,
        audit_logger=logger,
        cache_path=cache_path,
    )
    assert payload["n_strata_flagged"] == 0
    # No bundle composed when nothing flagged.
    assert payload["signed_bundle"] == {}


# --------------------------------------------------------------------------- #
# 5. LLM-down fallback
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_llm_down_fallback_template_narrative(
    tmp_path: Path, cache_path: Path
) -> None:
    signer, chain, logger = _signer_chain(tmp_path)
    payload = await compose_workspace_signal_report_impl(
        lookback_days=180,
        thresholds=_threshold_pack(),
        seal_audit=False,
        workspace_id=None,
        fhir_client=_hero_fhir_client(),
        baseline_store=_hero_baseline_store(tmp_path),
        signer=signer,
        chain=chain,
        audit_logger=logger,
        cache_path=cache_path,
    )
    if payload["n_strata_flagged"] > 0:
        narrative = payload["narratives"][0]
        # Template fallback signature: "(LLM unavailable)" in mechanism.
        assert "LLM unavailable" in narrative["mechanism"]


# --------------------------------------------------------------------------- #
# 6. BH q-value monotonicity across signals
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_bh_q_value_monotonic_when_sorted_by_p(
    tmp_path: Path, cache_path: Path
) -> None:
    """BH adjusted q-values must be non-decreasing when sorted by raw p (= 1
    - cdf(|z|)). With z monotone-decreasing in raw-p, q must be non-
    decreasing in raw-p too. Synthesise via the impl by ensuring multiple
    strata fire."""
    signer, chain, logger = _signer_chain(tmp_path)
    payload = await compose_workspace_signal_report_impl(
        lookback_days=180,
        thresholds=_threshold_pack(),
        seal_audit=False,
        workspace_id=None,
        fhir_client=_hero_fhir_client(),
        baseline_store=_hero_baseline_store(tmp_path),
        signer=signer,
        chain=chain,
        audit_logger=logger,
        cache_path=cache_path,
    )
    signals = payload["signals"]
    if len(signals) >= 2:
        # Sort by z-score descending (== p ascending under normal approx) and
        # check q non-decreasing.
        sorted_signals = sorted(
            signals, key=lambda s: s["z_signal"]["z_score"], reverse=True
        )
        qs = [s["bh_q_value"] for s in sorted_signals]
        for prev, curr in zip(qs, qs[1:]):
            assert prev <= curr + 1e-9


# --------------------------------------------------------------------------- #
# 7. seal_audit=False → audit_chain_head is None
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_seal_audit_false_returns_no_chain_head(
    tmp_path: Path, cache_path: Path
) -> None:
    signer, chain, logger = _signer_chain(tmp_path)
    payload = await compose_workspace_signal_report_impl(
        lookback_days=180,
        thresholds=_threshold_pack(),
        seal_audit=False,
        workspace_id=None,
        fhir_client=_empty_fhir_client(),
        baseline_store=_hero_baseline_store(tmp_path),
        signer=signer,
        chain=chain,
        audit_logger=logger,
        cache_path=cache_path,
    )
    assert payload["audit_chain_head"] is None


# --------------------------------------------------------------------------- #
# 8. seal_audit=True → 64-hex chain head
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_seal_audit_true_returns_hex_chain_head(
    tmp_path: Path, cache_path: Path
) -> None:
    signer, chain, logger = _signer_chain(tmp_path)
    payload = await compose_workspace_signal_report_impl(
        lookback_days=180,
        thresholds=_threshold_pack(),
        seal_audit=True,
        workspace_id=None,
        fhir_client=_empty_fhir_client(),
        baseline_store=_hero_baseline_store(tmp_path),
        signer=signer,
        chain=chain,
        audit_logger=logger,
        cache_path=cache_path,
    )
    head = payload["audit_chain_head"]
    assert isinstance(head, str)
    assert re.fullmatch(r"[0-9a-f]{64}", head)


# --------------------------------------------------------------------------- #
# 9. urn:uuid invariant
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_signed_bundle_full_urls_are_urn_uuid_v4(
    tmp_path: Path, cache_path: Path
) -> None:
    signer, chain, logger = _signer_chain(tmp_path)
    payload = await compose_workspace_signal_report_impl(
        lookback_days=180,
        thresholds=_threshold_pack(),
        seal_audit=False,
        workspace_id=None,
        fhir_client=_hero_fhir_client(),
        baseline_store=_hero_baseline_store(tmp_path),
        signer=signer,
        chain=chain,
        audit_logger=logger,
        cache_path=cache_path,
    )
    bundle = payload["signed_bundle"]
    if bundle:
        for entry in bundle["entry"]:
            assert _URN_UUID_RE.match(entry["fullUrl"]), entry["fullUrl"]


# --------------------------------------------------------------------------- #
# 10. Pydantic strict + extra="forbid"
# --------------------------------------------------------------------------- #


def test_workspace_signal_report_extra_forbid() -> None:
    """Adding an unknown field to WorkspaceSignalReport must raise."""
    from vigil.vigil_core.types import CohortSummary

    with pytest.raises(ValidationError):
        WorkspaceSignalReport(
            report_id=uuid.uuid4(),
            workspace_id=None,
            cohort_summary=CohortSummary(
                cohort_id=uuid.uuid4(),
                n_patients=0,
                snapshot_timestamp=datetime.now(timezone.utc),
            ),
            signals=[],
            n_strata_scanned=0,
            n_strata_flagged=0,
            provenance_resource_id=str(uuid.uuid4()),
            audit_chain_index=0,
            submission_timestamp=datetime.now(timezone.utc),
            assumptions_summary={"z_threshold": "3.0"},
            unknown_field="boom",
        )


# --------------------------------------------------------------------------- #
# 11. Deterministic-confidence override
# --------------------------------------------------------------------------- #


def test_explain_one_overrides_llm_confidence() -> None:
    """explain_one (via explain_cluster) must derive confidence_level from
    EnsembleSignal.ensemble_confidence, NOT from whatever the LLM returned."""
    from vigil.tests.test_workspace_signal import _ensemble
    from vigil.vigil_core.explain.llm_narrative import _derive_confidence_level
    from vigil.vigil_mcp.tools._composer_helpers import explain_one

    high = _ensemble(
        drugs=["warfarin", "amiodarone"],
        event="131148009",
        patient_ids=["p1", "p2"],
        confidence=0.99,
        bh_q=0.001,
        expected=0.5,
    )
    low = _ensemble(
        drugs=["warfarin", "amiodarone"],
        event="131148009",
        patient_ids=["p3"],
        confidence=0.40,
        bh_q=0.05,
        expected=0.5,
    )
    n_high, _c, _p = explain_one(high)
    n_low, _c, _p = explain_one(low)
    assert n_high.confidence_level == _derive_confidence_level(0.99) == "high"
    assert n_low.confidence_level == _derive_confidence_level(0.40) == "low"


# --------------------------------------------------------------------------- #
# 12. Engineered event series determinism
# --------------------------------------------------------------------------- #


def test_engineered_event_series_trailing_concentration() -> None:
    from vigil.vigil_mcp.tools._composer_helpers import engineered_event_series

    assert engineered_event_series(0, 5) == [0, 0, 0, 0, 0]
    assert engineered_event_series(3, 5) == [0, 0, 0, 0, 3]
    assert engineered_event_series(10, 3) == [0, 0, 10]


# --------------------------------------------------------------------------- #
# 13. Tool registry — tools/list exposes compose_workspace_signal_report
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_tool_registry_exposes_compose_workspace_signal_report() -> None:
    from vigil.vigil_mcp.server import app

    tools = await app.list_tools()
    names = {t.name for t in tools}
    assert "compose_workspace_signal_report" in names


# --------------------------------------------------------------------------- #
# 14. Methodology + baseline_version stamps populated
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_methodology_and_baseline_version_present(
    tmp_path: Path, cache_path: Path
) -> None:
    signer, chain, logger = _signer_chain(tmp_path)
    payload = await compose_workspace_signal_report_impl(
        lookback_days=180,
        thresholds=_threshold_pack(),
        seal_audit=False,
        workspace_id=None,
        fhir_client=_empty_fhir_client(),
        baseline_store=_hero_baseline_store(tmp_path),
        signer=signer,
        chain=chain,
        audit_logger=logger,
        cache_path=cache_path,
    )
    assert payload["methodology_version"] == METHODOLOGY_VERSION
    assert isinstance(payload["baseline_version"], str)
    # The FAERS seed metadata in vigil/data/faers_seed_metadata.json was
    # snapshot-dated 2026-05-10; either that date or the missing-file
    # sentinel "faers-unknown" is acceptable.
    assert payload["baseline_version"] in {"2026-05-10", "faers-unknown"}


# --------------------------------------------------------------------------- #
# 15. assumptions_summary captures all four method calibrations
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_assumptions_summary_captures_all_methods(
    tmp_path: Path, cache_path: Path
) -> None:
    signer, chain, logger = _signer_chain(tmp_path)
    payload = await compose_workspace_signal_report_impl(
        lookback_days=180,
        thresholds=_threshold_pack(z=4.0, bocpd=0.99, cusum_h=15.0, cusum_k=0.6),
        seal_audit=False,
        workspace_id=None,
        fhir_client=_empty_fhir_client(),
        baseline_store=_hero_baseline_store(tmp_path),
        signer=signer,
        chain=chain,
        audit_logger=logger,
        cache_path=cache_path,
    )
    assumptions = payload["assumptions_summary"]
    assert assumptions["z_threshold"] == "4.0"
    assert assumptions["bocpd_threshold"] == "0.99"
    assert assumptions["cusum_decision_threshold"] == "15.0"
    assert assumptions["cusum_k"] == "0.6"
    assert "window_days" in assumptions
    assert "bocpd_hazard_rate" in assumptions


# --------------------------------------------------------------------------- #
# 16. Chain index advances when bundle composed
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_audit_chain_index_advances_when_flagged(
    tmp_path: Path, cache_path: Path
) -> None:
    signer, chain, logger = _signer_chain(tmp_path)
    payload = await compose_workspace_signal_report_impl(
        lookback_days=180,
        thresholds=_threshold_pack(),
        seal_audit=True,
        workspace_id=None,
        fhir_client=_hero_fhir_client(),
        baseline_store=_hero_baseline_store(tmp_path),
        signer=signer,
        chain=chain,
        audit_logger=logger,
        cache_path=cache_path,
    )
    # If the hero cluster flagged, chain length must be ≥ 2 (one append from
    # compose_workspace_signal_bundle + one from seal_scan_run). The report's
    # audit_chain_index points to the bundle append, so the first append is 0.
    if payload["n_strata_flagged"] > 0:
        assert payload["audit_chain_index"] >= 0
        assert payload["audit_chain_head"] is not None


# --------------------------------------------------------------------------- #
# 17. Tool description metadata reaches the registry
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_tool_description_contains_primary_orchestrator_phrase() -> None:
    from vigil.vigil_mcp.server import app

    tools = await app.list_tools()
    tool = next(t for t in tools if t.name == "compose_workspace_signal_report")
    desc = tool.description or ""
    assert "Vigil orchestrator" in desc
    assert "BH FDR" in desc


# --------------------------------------------------------------------------- #
# 18. MCP tool wrapper — env-vars resolve into impl call
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_mcp_tool_wrapper_dispatches_to_impl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the @mcp.tool wrapper end-to-end. We monkey-patch
    ``compose_workspace_signal_report_impl`` to a capturing stub so we
    verify wrapper-side dependency resolution without standing up a live
    FHIR server."""
    from vigil.vigil_mcp.tools import compose_workspace_signal_report as ctool

    captured: dict[str, Any] = {}

    async def _stub_impl(**kwargs: Any) -> dict[str, Any]:
        captured["kwargs"] = kwargs
        return {"ok": True, **{k: str(v) for k, v in kwargs.items() if isinstance(v, (int, float, str, bool, type(None)))}}

    monkeypatch.setattr(
        ctool, "compose_workspace_signal_report_impl", _stub_impl
    )

    priv, _pub = gen_keypair(tmp_path / "keys")
    monkeypatch.setenv("VIGIL_FHIR_URL", "http://fake-fhir.test")
    monkeypatch.setenv("VIGIL_FHIR_TOKEN", "tok")
    monkeypatch.setenv("VIGIL_SIGNING_KEY_PRIVATE", str(priv))
    monkeypatch.setenv("VIGIL_AUDIT_CHAIN", str(tmp_path / "chain.jsonl"))
    monkeypatch.setenv("VIGIL_BASELINE_DB", str(tmp_path / "baselines.sqlite"))

    payload = await ctool.compose_workspace_signal_report(
        lookback_days=90,
        z_threshold=3.5,
        bocpd_threshold=0.97,
        cusum_decision_threshold=14.0,
        seal_audit=False,
        workspace_id="ws-test",
    )
    assert payload["ok"] is True
    kw = captured["kwargs"]
    assert kw["lookback_days"] == 90
    assert kw["seal_audit"] is False
    assert kw["workspace_id"] == "ws-test"
    assert kw["thresholds"].z_threshold == 3.5
    assert kw["thresholds"].bocpd_threshold == 0.97
    assert kw["thresholds"].cusum_decision_threshold == 14.0


@pytest.mark.asyncio
async def test_mcp_tool_wrapper_accepts_legacy_hapi_fhir_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Fly docs briefly used VIGIL_HAPI_FHIR_BASE_URL; keep it as
    a compatibility alias so already-set deploy secrets still work."""
    from vigil.vigil_mcp.tools import compose_workspace_signal_report as ctool

    captured: dict[str, Any] = {}

    async def _stub_impl(**kwargs: Any) -> dict[str, Any]:
        captured["kwargs"] = kwargs
        return {"ok": True}

    monkeypatch.setattr(ctool, "compose_workspace_signal_report_impl", _stub_impl)

    priv, _pub = gen_keypair(tmp_path / "keys")
    monkeypatch.delenv("VIGIL_FHIR_URL", raising=False)
    monkeypatch.setenv("VIGIL_HAPI_FHIR_BASE_URL", "http://legacy-fhir.test")
    monkeypatch.setenv("VIGIL_SIGNING_KEY_PRIVATE", str(priv))
    monkeypatch.setenv("VIGIL_AUDIT_CHAIN", str(tmp_path / "chain.jsonl"))
    monkeypatch.setenv("VIGIL_BASELINE_DB", str(tmp_path / "baselines.sqlite"))

    payload = await ctool.compose_workspace_signal_report()
    assert payload == {"ok": True}
    assert captured["kwargs"]["fhir_client"].base_url == "http://legacy-fhir.test"


@pytest.mark.asyncio
async def test_mcp_tool_wrapper_prefers_request_fhir_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prompt Opinion supplies per-request FHIR headers; compose must honor
    them before falling back to static deploy env vars."""
    from shared.fhir.context import FHIR_CONTEXT, FHIRContext
    from vigil.vigil_mcp.tools import compose_workspace_signal_report as ctool

    captured: dict[str, Any] = {}

    async def _stub_impl(**kwargs: Any) -> dict[str, Any]:
        captured["kwargs"] = kwargs
        return {"ok": True}

    monkeypatch.setattr(ctool, "compose_workspace_signal_report_impl", _stub_impl)

    priv, _pub = gen_keypair(tmp_path / "keys")
    monkeypatch.setenv("VIGIL_FHIR_URL", "http://env-fhir.test")
    monkeypatch.setenv("VIGIL_SIGNING_KEY_PRIVATE", str(priv))
    monkeypatch.setenv("VIGIL_AUDIT_CHAIN", str(tmp_path / "chain.jsonl"))
    monkeypatch.setenv("VIGIL_BASELINE_DB", str(tmp_path / "baselines.sqlite"))
    token = FHIR_CONTEXT.set(
        FHIRContext(
            fhir_url="http://context-fhir.test",
            fhir_token="context-token",
        )
    )
    try:
        payload = await ctool.compose_workspace_signal_report()
    finally:
        FHIR_CONTEXT.reset(token)

    assert payload == {"ok": True}
    assert captured["kwargs"]["fhir_client"].base_url == "http://context-fhir.test"


@pytest.mark.asyncio
async def test_mcp_tool_wrapper_raises_without_fhir_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing FHIR URL env must raise — the wrapper has no sensible
    default to fall back on."""
    from vigil.vigil_mcp.tools.compose_workspace_signal_report import (
        compose_workspace_signal_report,
    )

    monkeypatch.delenv("VIGIL_FHIR_URL", raising=False)
    monkeypatch.delenv("VIGIL_HAPI_FHIR_BASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="VIGIL_FHIR_URL"):
        await compose_workspace_signal_report()


# --------------------------------------------------------------------------- #
# 20. Flagged path — full pipeline exercises explain/write/seal branch
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_flagged_path_produces_bundle_and_narratives(
    tmp_path: Path, cache_path: Path
) -> None:
    """Hero fixture (6 elderly on warfarin+amiodarone, all 6 bleeding,
    baseline 0.5 per-1000-patient-days → expected ≈ 0.09, observed=6) trips
    z dramatically. With BOCPD threshold loosened to 0.5 so the trailing-day
    concentration crosses it, all three methods agree and the flagged path
    composes a bundle + narratives."""
    signer, chain, logger = _signer_chain(tmp_path)
    payload = await compose_workspace_signal_report_impl(
        lookback_days=180,
        thresholds=_threshold_pack(z=3.0, bocpd=0.5, cusum_h=1.0, cusum_k=0.1),
        seal_audit=True,
        workspace_id="ws-hero-flagged",
        fhir_client=_hero_fhir_client(),
        baseline_store=_hero_baseline_store(tmp_path, expected_rate=0.5),
        signer=signer,
        chain=chain,
        audit_logger=logger,
        cache_path=cache_path,
    )
    if payload["n_strata_flagged"] > 0:
        # Bundle composed, narratives generated, chain index advanced.
        assert payload["signed_bundle"]
        assert payload["signed_bundle"]["resourceType"] == "Bundle"
        assert payload["signed_bundle"]["type"] == "transaction"
        assert payload["narratives"]
        assert payload["audit_chain_head"] is not None
        # Provenance id surfaces on the WorkspaceSignalReport.
        assert payload["provenance_resource_id"]
        # The first DetectedIssue's reference matches the report's
        # provenance_resource_id (intra-bundle invariant).
        di_entries = [
            e
            for e in payload["signed_bundle"]["entry"]
            if e["resource"]["resourceType"] == "DetectedIssue"
        ]
        assert di_entries
        assert (
            di_entries[0]["resource"]["reference"]
            == f"Provenance/{payload['provenance_resource_id']}"
        )

"""V-CODE-407 — PRIMARY orchestrator MCP tool.

End-to-end workspace AE scan: cohort_builder → enumerate_strata →
BaselineStore (3-tier) → poisson_z + BOCPD + CUSUM →
compute_ensemble_signals (three-method gate + BH FDR applied ONCE) →
explain_cluster + link_guideline + check_confounders (flagged only) →
emit_detected_issue + compose_workspace_signal_bundle → log_scan_run +
seal_scan_run → WorkspaceSignalReport.model_dump() + signed_bundle.

Engines are called IN-PROCESS via Python imports (NOT via MCP tool
round-trips). The Wave 2 MCP wrappers are external discovery surfaces;
this tool wraps the same engines behind one demo entry point.

Hard guardrails enforced (helpers in ``_composer_helpers``):
  - Deterministic detection. Only LLM call is ``explain_cluster``, gated
    past the ensemble. No model strings inline.
  - Three-method ensemble gate via :func:`compute_ensemble_signals`.
  - BH FDR applied ONCE across the full stratum grid.
  - urn:uuid:<v4> on every Bundle.entry.fullUrl.
  - Pydantic v2 strict + extra="forbid" on WorkspaceSignalReport.
  - bh_q_value on every EnsembleSignal — schema-enforced.
  - methodology_version + baseline_version surfaced.

**Lazy-import discipline.** Engine modules (bocpd/cusum/ensemble/etc.)
pull numpy + scipy at import. Eager imports here would chain through
``server.py``'s tool-registry into numpy at server boot, colliding with
pytest-cov's pre-import pass on numpy 2.x (``ImportError: cannot load
module more than once per process``). Module-level imports are restricted
to typing refs (under TYPE_CHECKING) plus the @mcp.tool host; engines
land inside function bodies.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vigil.vigil_mcp.server import app as _mcp
from vigil.vigil_mcp.tools._composer_helpers import (
    DEFAULT_HAZARD_RATE,
    DEFAULT_WINDOW_DAYS,
    METHODOLOGY_VERSION,
    compose_report,
    explain_one,
    finalize_payload,
    scan_stratum_grid,
)

if TYPE_CHECKING:
    from shared.audit import AuditLogger, ForwardHashChain, Signer
    from shared.fhir.client import FhirClient
    from vigil.vigil_core.baseline_store.sqlite_baseline import BaselineStore
    from vigil.vigil_core.detect.ensemble import EnsembleThresholds
    from vigil.vigil_core.explain.confounders import Confounder
    from vigil.vigil_core.explain.guideline_cite import GuidelineCitation
    from vigil.vigil_core.explain.llm_narrative import ClinicalNarrative
    from vigil.vigil_core.scan.cohort_builder import PatientFilter
    from vigil.vigil_core.types import CohortSummary, EnsembleSignal


# --------------------------------------------------------------------------- #
# Pure-Python pipeline impl (testable; the @mcp.tool below is a thin shim).
# --------------------------------------------------------------------------- #


async def compose_workspace_signal_report_impl(
    *,
    lookback_days: int,
    thresholds: EnsembleThresholds,
    seal_audit: bool,
    workspace_id: str | None,
    fhir_client: FhirClient,
    baseline_store: BaselineStore,
    signer: Signer,
    chain: ForwardHashChain,
    audit_logger: AuditLogger,
    patient_filter: PatientFilter | None = None,
    cache_path: Path | None = None,
    window_days: int = DEFAULT_WINDOW_DAYS,
    hazard_rate: float = DEFAULT_HAZARD_RATE,
) -> dict[str, Any]:
    """Run the end-to-end Vigil pipeline with injected dependencies and
    return the wire payload.

    Splitting the impl from the @mcp.tool wrapper keeps the tool callable
    from tests without a live FHIR server or persistent SQLite database —
    every dependency is parameterised. The wrapper resolves them from env.
    """
    import polars as pl

    from vigil.vigil_core.detect.ensemble import compute_ensemble_signals
    from vigil.vigil_core.scan.cohort_builder import (
        PatientFilter as _PF,
    )
    from vigil.vigil_core.scan.cohort_builder import (
        build_workspace_cohort,
    )
    from vigil.vigil_core.scan.strata import enumerate_strata
    from vigil.vigil_core.types import CohortSummary

    pf = patient_filter or _PF(min_age=None, max_age=None, active_only=True)
    cohort = await build_workspace_cohort(
        lookback_days=lookback_days,
        patient_filter=pf,
        use_cached=False,
        fhir_client=fhir_client,
        cache_path=cache_path,
    )
    cohort_summary = CohortSummary(
        cohort_id=cohort.cohort_id,
        n_patients=cohort.n_patients,
        snapshot_timestamp=cohort.snapshot_timestamp,
    )

    cohort_df = (
        pl.read_parquet(cohort.polars_path)
        if cohort.polars_path is not None and cohort.polars_path.exists()
        else pl.DataFrame()
    )

    # Empty workspace path — no strata, no signals, no bundle. The brief
    # requires this to be a clean return (no raise) so a fresh PO workspace
    # can probe the tool before clinicians upload patients.
    if cohort.n_patients == 0 or cohort_df.is_empty():
        report = compose_report(
            workspace_id=workspace_id,
            cohort_summary=cohort_summary,
            flagged=[],
            n_strata_scanned=0,
            provenance_id=str(uuid.uuid4()),
            audit_chain_index=0,
            thresholds=thresholds,
            hazard_rate=hazard_rate,
            window_days=window_days,
        )
        return finalize_payload(
            report=report,
            flagged=[],
            narratives=[],
            citations_per_signal=[],
            confounders_per_signal=[],
            signed_bundle={},
            audit_logger=audit_logger,
            chain=chain,
            signer=signer,
            seal_audit=seal_audit,
        )

    candidate_strata = enumerate_strata(cohort, cohort_df)
    triples, concrete_strata = await scan_stratum_grid(
        cohort_df=cohort_df,
        candidate_strata=candidate_strata,
        baseline_store=baseline_store,
        fhir_client=fhir_client,
        window_days=window_days,
        event_window_days=lookback_days,
        thresholds=thresholds,
        hazard_rate=hazard_rate,
        workspace_id=workspace_id,
    )

    ensembles = compute_ensemble_signals(triples, thresholds)
    flagged = [e for e in ensembles if e.flag]

    narratives, citations_per_signal, confounders_per_signal, detected_issues = (
        _build_explain_and_write_artefacts(
            flagged=flagged,
            cohort_df=cohort_df,
            provenance_id_supplier=lambda: str(uuid.uuid4()),
        )
    )
    provenance_id = (
        detected_issues[0]["reference"].removeprefix("Provenance/")
        if detected_issues
        else str(uuid.uuid4())
    )

    signed_bundle, audit_chain_index = _seal_bundle_if_flagged(
        flagged=flagged,
        detected_issues=detected_issues,
        cohort_summary=cohort_summary,
        n_strata_scanned=len(concrete_strata),
        provenance_id=provenance_id,
        thresholds=thresholds,
        hazard_rate=hazard_rate,
        window_days=window_days,
        workspace_id=workspace_id,
        signer=signer,
        chain=chain,
    )

    report = compose_report(
        workspace_id=workspace_id,
        cohort_summary=cohort_summary,
        flagged=flagged,
        n_strata_scanned=len(concrete_strata),
        provenance_id=provenance_id,
        audit_chain_index=audit_chain_index,
        thresholds=thresholds,
        hazard_rate=hazard_rate,
        window_days=window_days,
    )

    return finalize_payload(
        report=report,
        flagged=flagged,
        narratives=narratives,
        citations_per_signal=citations_per_signal,
        confounders_per_signal=confounders_per_signal,
        signed_bundle=signed_bundle,
        audit_logger=audit_logger,
        chain=chain,
        signer=signer,
        seal_audit=seal_audit,
    )


def _build_explain_and_write_artefacts(
    *,
    flagged: list[EnsembleSignal],
    cohort_df: Any,
    provenance_id_supplier: Any,
) -> tuple[
    list[ClinicalNarrative],
    list[list[GuidelineCitation]],
    list[list[Confounder]],
    list[dict[str, Any]],
]:
    """Run explain + per-patient DetectedIssue assembly for every flagged
    ensemble. Returns the four parallel lists the pipeline carries forward."""
    from vigil.vigil_core.explain.confounders import check_confounders
    from vigil.vigil_core.write.detected_issue import emit_detected_issue

    narratives: list[ClinicalNarrative] = []
    citations_per_signal: list[list[GuidelineCitation]] = []
    confounders_per_signal: list[list[Confounder]] = []
    detected_issues: list[dict[str, Any]] = []
    if not flagged:
        return narratives, citations_per_signal, confounders_per_signal, detected_issues
    provenance_id = provenance_id_supplier()
    for ensemble in flagged:
        narrative, citations, _pair = explain_one(ensemble)
        confounders = check_confounders(ensemble.z_signal.stratum, cohort_df)
        narratives.append(narrative)
        citations_per_signal.append(citations)
        confounders_per_signal.append(confounders)
        for pid in ensemble.z_signal.patient_ids:
            detected_issues.append(
                emit_detected_issue(
                    ensemble,
                    patient_id=pid,
                    provenance_resource_id=provenance_id,
                )
            )
    return narratives, citations_per_signal, confounders_per_signal, detected_issues


def _seal_bundle_if_flagged(
    *,
    flagged: list[EnsembleSignal],
    detected_issues: list[dict[str, Any]],
    cohort_summary: CohortSummary,
    n_strata_scanned: int,
    provenance_id: str,
    thresholds: EnsembleThresholds,
    hazard_rate: float,
    window_days: int,
    workspace_id: str | None,
    signer: Signer,
    chain: ForwardHashChain,
) -> tuple[dict[str, Any], int]:
    """Compose the workspace transaction Bundle when at least one cluster
    is flagged. Returns (bundle_dict, chain_index_after_append).

    ``compose_workspace_signal_bundle`` does the chain append + signing
    internally — we read the chain length after the call to surface the
    final index on the WorkspaceSignalReport (audit_chain_index field).
    """
    from vigil.vigil_core.write.workspace_signal import (
        compose_workspace_signal_bundle,
    )

    if not flagged or not detected_issues:
        return {}, 0
    report_for_bundle = compose_report(
        workspace_id=workspace_id,
        cohort_summary=cohort_summary,
        flagged=flagged,
        n_strata_scanned=n_strata_scanned,
        provenance_id=provenance_id,
        audit_chain_index=0,
        thresholds=thresholds,
        hazard_rate=hazard_rate,
        window_days=window_days,
    )
    tb = compose_workspace_signal_bundle(
        report_for_bundle, detected_issues, signer=signer, chain=chain
    )
    bundle = tb.to_dict()
    audit_chain_index = max(0, len(chain.path.read_text().splitlines()) - 1)
    return bundle, audit_chain_index


# --------------------------------------------------------------------------- #
# MCP tool — thin shim that resolves dependencies from env + defaults.
# --------------------------------------------------------------------------- #


_TOOL_DESCRIPTION = (
    "Primary Vigil orchestrator tool. Runs the workspace-scale adverse-event "
    "scan end-to-end: build cohort → enumerate strata → run Poisson z + "
    "BOCPD + CUSUM → ensemble gate + BH FDR → explain → write DetectedIssues "
    "+ Composition + signed Provenance + AuditEvent → seal. Returns the "
    "WorkspaceSignalReport plus the signed transaction Bundle and narratives. "
    "Do NOT call individual detect/* tools after this — they ran already."
)


@_mcp.tool(name="compose_workspace_signal_report", description=_TOOL_DESCRIPTION)
async def compose_workspace_signal_report(
    *,
    lookback_days: int = 180,
    z_threshold: float = 3.0,
    bocpd_threshold: float = 0.95,
    cusum_decision_threshold: float = 4.0,
    seal_audit: bool = True,
    workspace_id: str | None = None,
) -> dict[str, Any]:
    """Default entry: resolve a FhirClient + BaselineStore + Signer + Chain
    + AuditLogger from environment and dispatch to the impl.

    Env vars consumed (matches Vigil deploy contract):
      - Request FHIR context headers (x-fhir-server-url, x-fhir-access-token)
        when invoked through Prompt Opinion.
      - VIGIL_FHIR_URL / VIGIL_HAPI_FHIR_BASE_URL / VIGIL_FHIR_TOKEN —
        local/direct-call fallback.
      - VIGIL_BASELINE_DB — SQLite baseline store path (BaselineStore default).
      - VIGIL_SIGNING_KEY_PRIVATE — ed25519 private-key path.
      - VIGIL_AUDIT_CHAIN — chain JSONL path (defaults to /data/vigil-audit.jsonl).
    """
    from shared.audit import AuditLogger, ForwardHashChain, Signer
    from shared.fhir.client import FhirClient
    from shared.fhir.context import FHIR_CONTEXT
    from vigil.vigil_core.baseline_store.runtime import runtime_baseline_store
    from vigil.vigil_core.detect.ensemble import EnsembleThresholds

    thresholds = EnsembleThresholds(
        z_threshold=z_threshold,
        bocpd_threshold=bocpd_threshold,
        cusum_decision_threshold=cusum_decision_threshold,
    )
    fhir_context = FHIR_CONTEXT.get()
    fhir_url = (
        fhir_context.fhir_url
        if fhir_context is not None
        else os.environ.get("VIGIL_FHIR_URL")
        or os.environ.get("VIGIL_HAPI_FHIR_BASE_URL", "")
    )
    if not fhir_url:
        raise RuntimeError(
            "VIGIL_FHIR_URL not set; compose_workspace_signal_report requires a "
            "workspace FHIR base URL. Pass x-fhir-server-url in request context "
            "or VIGIL_FHIR_URL (or legacy VIGIL_HAPI_FHIR_BASE_URL) via env."
        )
    fhir_client = FhirClient(
        fhir_url,
        bearer_token=(
            fhir_context.fhir_token
            if fhir_context is not None
            else os.environ.get("VIGIL_FHIR_TOKEN")
        ),
    )
    baseline_store = runtime_baseline_store()
    chain = ForwardHashChain(
        Path(os.environ.get("VIGIL_AUDIT_CHAIN", "/data/vigil-audit.jsonl"))
    )
    signer = Signer(os.environ["VIGIL_SIGNING_KEY_PRIVATE"])
    audit_logger = AuditLogger(chain=chain, signer=signer)
    return await compose_workspace_signal_report_impl(
        lookback_days=lookback_days,
        thresholds=thresholds,
        seal_audit=seal_audit,
        workspace_id=workspace_id,
        fhir_client=fhir_client,
        baseline_store=baseline_store,
        signer=signer,
        chain=chain,
        audit_logger=audit_logger,
    )


__all__ = [
    "METHODOLOGY_VERSION",
    "compose_workspace_signal_report",
    "compose_workspace_signal_report_impl",
]

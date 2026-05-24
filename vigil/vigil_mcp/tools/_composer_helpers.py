"""V-CODE-407 — Helpers for ``compose_workspace_signal_report``.

Split out of the tool file to honour the 400-line cap. Same lazy-import
discipline as the tool file: engine modules (BOCPD/CUSUM/poisson_z/etc.)
pull numpy + scipy at import, so module-level imports here stay
typing-only (under TYPE_CHECKING). Engines land inside function bodies
— defers the numpy load until the tool is invoked. Otherwise the
@mcp.tool decorator's host chain hits pytest-cov's numpy 2.x pre-import
``ImportError: cannot load module more than once per process``.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import polars as pl

    from shared.audit import AuditLogger, ForwardHashChain, Signer
    from shared.fhir.client import FhirClient
    from vigil.vigil_core.baseline_store.sqlite_baseline import BaselineStore
    from vigil.vigil_core.detect.ensemble import EnsembleThresholds
    from vigil.vigil_core.explain.confounders import Confounder
    from vigil.vigil_core.explain.guideline_cite import GuidelineCitation
    from vigil.vigil_core.explain.llm_narrative import ClinicalNarrative
    from vigil.vigil_core.types import (
        BaselineSource,
        CohortSummary,
        EnsembleSignal,
        Signal,
        Stratum,
        WorkspaceSignalReport,
    )

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Operational primitives (carry their assumptions per the hard guardrail)
# --------------------------------------------------------------------------- #

#: Stamp on returned dict so A2A/marketplace consumers can pin the deployed
#: detection-engine version. Bump when detect/* assumptions change.
METHODOLOGY_VERSION: str = "vigil-detect/v0.1"

#: Surveillance window for observed event counting. Mirrors
#: ``scripts/calibrate_demo_thresholds.py`` so BOCPD/CUSUM key on the same
#: trailing-day concentration the calibration script characterised.
DEFAULT_WINDOW_DAYS: int = 30

#: BOCPD hazard rate. Mirrors ``detect.bocpd.DEFAULT_HAZARD_RATE = 1/250``
#: (VIGIL_SPEC §7.2). Hard-coded so the tool file skips a bocpd import.
DEFAULT_HAZARD_RATE: float = 1.0 / 250.0

#: Event_conditions evaluated per drug-cohort stratum: hero-cluster keys +
#: FAERS-seed SNOMED ids (V-CODE-301 normalize_event values).
EVENT_CONDITION_CANDIDATES: tuple[str, ...] = (
    "bleeding", "AKI", "hypoglycaemia", "LFT_elevation",
    "131148009", "14669001", "302866003", "166603001",
)

#: V-CODE-103 _CONDITION_CODE_TO_EVENT pre-image — maps event_condition
#: keys to the SNOMED/ICD-10 codes that appear in the cohort snapshot.
_EVENT_TAXONOMY: dict[str, frozenset[str]] = {
    "bleeding": frozenset({"74474003", "131148009", "274100004", "K92.2", "I61.9"}),
    "AKI": frozenset({"14669001", "N17.9"}),
    "hypoglycaemia": frozenset({"271327008", "302866003", "E16.2"}),
    "LFT_elevation": frozenset({"197321007", "K71.6", "166603001"}),
}

#: Default FAERS seed metadata path — surfaces ``baseline_version`` on the
#: returned dict so judges can correlate the run with a specific seed.
_FAERS_METADATA_PATH: Path = (
    Path(__file__).resolve().parent.parent.parent / "data" / "faers_seed_metadata.json"
)


def event_targets_for(event_condition: str) -> frozenset[str]:
    """Resolve an event-condition key into the set of cohort codes that
    count as one. Direct SNOMED ids pass through as singletons."""
    if event_condition in _EVENT_TAXONOMY:
        return _EVENT_TAXONOMY[event_condition]
    return frozenset({event_condition})


def engineered_event_series(observed: int, window_days: int) -> list[int]:
    """Shared engineered event placement used by calibration + evals.

    Import locally to keep this module's no-heavy-engine import discipline
    intact while avoiding a second copy of the harness logic.
    """
    from vigil.vigil_core.scan.engineered_series import (
        engineered_event_series as _shared_engineered_event_series,
    )

    return _shared_engineered_event_series(observed, window_days)


async def observed_events_for_stratum(
    cohort_df: pl.DataFrame,
    stratum: Stratum,
    patient_ids: list[str],
    fhir_client: FhirClient,
    window_days: int,
) -> tuple[int, list[str]]:
    """Run the V-CODE-103 extractor for one concrete stratum.

    The cohort cache stores enough for fast stratification, but not exposure
    dates or condition onset dates. Hydrating the event frame here keeps the
    primary compose path aligned with scan/extract_recent_events.
    """
    if cohort_df.is_empty() or not patient_ids:
        return 0, []
    from vigil.vigil_core.scan.event_frame import build_event_frame_for_patients
    from vigil.vigil_core.scan.events import extract_events

    event_frame = await build_event_frame_for_patients(
        cohort_df, set(patient_ids), fhir_client
    )
    events = extract_events(event_frame, stratum, window_days=window_days)
    if events.is_empty():
        return 0, []
    event_patient_ids = sorted(
        {str(row["patient_id"]) for row in events.iter_rows(named=True)}
    )
    return events.height, event_patient_ids


def baseline_version_from_seed() -> str:
    """Read the FAERS seed metadata's snapshot date and return it as the
    ``baseline_version`` stamp. Falls back to a sentinel when the file is
    missing so V-CODE-407 doesn't crash on a fresh checkout."""
    try:
        with _FAERS_METADATA_PATH.open("r", encoding="utf-8") as fh:
            blob = json.load(fh)
        retrieved = str(blob.get("retrieved_at") or "")
        return retrieved.split("T", 1)[0] or "faers-unknown"
    except (OSError, json.JSONDecodeError):
        return "faers-unknown"


def build_signal_triple(
    *,
    stratum: Stratum,
    observed: int,
    expected: float,
    patient_ids: list[str],
    baseline_source: BaselineSource,
    baseline_version: str,
    window_days: int,
    thresholds: EnsembleThresholds,
    hazard_rate: float,
) -> tuple[Signal, Signal, Signal]:
    """Build the three per-method Signals for one (stratum × event) bucket.
    Mirrors ``vigil.evals.runner._build_triple`` so V-CODE-407 and the C30
    runner key on identical engine wiring. Engine imports are lazy here so
    the module load doesn't drag numpy in."""
    from vigil.vigil_core.detect.bocpd import BOCPD
    from vigil.vigil_core.detect.cusum import CUSUM
    from vigil.vigil_core.detect.poisson_z import compute_z_score
    from vigil.vigil_core.types import Signal

    series = engineered_event_series(observed, window_days)

    z, _ = compute_z_score(observed, expected)
    z_signal = Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum,
        method="poisson_z",
        z_score=z,
        posterior=None,
        cusum_stat=None,
        observed_count=observed,
        expected_count=expected,
        patient_ids=list(patient_ids),
        baseline_source=baseline_source,
        baseline_version=baseline_version,
        assumptions={"window_days": str(window_days)},
    )

    bocpd = BOCPD(hazard_rate=hazard_rate)
    for x in series:
        bocpd.step(int(x))
    bocpd_signal = bocpd.to_signal(
        stratum=stratum,
        baseline_source=baseline_source,
        baseline_version=baseline_version,
        observed_count=observed,
        expected_count=expected,
        patient_ids=list(patient_ids),
    )

    cusum = CUSUM(
        reference=expected / float(window_days),
        decision_threshold=thresholds.cusum_decision_threshold,
        k=thresholds.cusum_k,
    )
    for x in series:
        cusum.step(float(x))
    cusum_signal = Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum,
        method="cusum",
        z_score=None,
        posterior=None,
        cusum_stat=cusum.S_high,
        observed_count=observed,
        expected_count=expected,
        patient_ids=list(patient_ids),
        baseline_source=baseline_source,
        baseline_version=baseline_version,
        assumptions={
            "decision_threshold": str(thresholds.cusum_decision_threshold),
            "k": str(thresholds.cusum_k),
        },
    )
    return z_signal, bocpd_signal, cusum_signal


async def scan_stratum_grid(
    *,
    cohort_df: pl.DataFrame,
    candidate_strata: list[Stratum],
    baseline_store: BaselineStore,
    fhir_client: FhirClient,
    window_days: int,
    event_window_days: int,
    thresholds: EnsembleThresholds,
    hazard_rate: float,
    workspace_id: str | None,
) -> tuple[list[tuple[Signal, Signal, Signal]], list[Stratum]]:
    """Walk the (stratum × event) grid and return per-grid-slot Signal
    triples plus the matching concrete strata.

    Strata without any baseline (workspace → faers_prior → literature_meta)
    are skipped with a structured warning so a missing prior never raises.
    """
    from vigil.vigil_core.scan.strata import patient_ids_in_stratum

    triples: list[tuple[Signal, Signal, Signal]] = []
    concrete_strata: list[Stratum] = []
    for candidate in candidate_strata:
        for event in EVENT_CONDITION_CANDIDATES:
            stratum = candidate.model_copy(update={"event_condition": event})
            baseline = baseline_store.get(stratum)
            if baseline is None:
                logger.warning(
                    "vigil.scan.baseline_missing stratum_hash=%s event=%s "
                    "drug_combination=%s workspace_id=%s",
                    stratum.stratum_hash,
                    event,
                    stratum.drug_combination,
                    workspace_id,
                )
                continue
            patient_ids = patient_ids_in_stratum(stratum, cohort_df)
            if not patient_ids:
                continue
            observed, event_patient_ids = await observed_events_for_stratum(
                cohort_df, stratum, patient_ids, fhir_client, event_window_days
            )
            expected = (
                baseline.expected_rate_per_1000_patient_days
                * len(patient_ids)
                * window_days
                / 1000.0
            )
            triple = build_signal_triple(
                stratum=stratum,
                observed=observed,
                expected=expected,
                patient_ids=event_patient_ids,
                baseline_source=baseline.source,
                baseline_version=baseline.baseline_version,
                window_days=window_days,
                thresholds=thresholds,
                hazard_rate=hazard_rate,
            )
            triples.append(triple)
            concrete_strata.append(stratum)
    return triples, concrete_strata


def explain_one(
    ensemble: EnsembleSignal,
) -> tuple[ClinicalNarrative, list[GuidelineCitation], str]:
    """Generate narrative + citations for one flagged ensemble.

    ``explain_cluster`` absorbs LLM failures into a deterministic template
    fallback; we surface the resulting ClinicalNarrative as-is.
    ``confidence_level`` is overridden inside ``explain_cluster`` so it is
    a function of the ensemble, not whatever the LLM returned.
    """
    from vigil.vigil_core.explain.guideline_cite import link_guideline
    from vigil.vigil_core.explain.llm_narrative import explain_cluster

    stratum = ensemble.z_signal.stratum
    drugs = " + ".join(stratum.drug_combination or []) or "(no drugs)"
    drug_event_pair = f"{drugs} → {stratum.event_condition}"
    narrative = explain_cluster(
        ensemble,
        patient_count=len(ensemble.z_signal.patient_ids),
        drug_event_pair=drug_event_pair,
    )
    citations = link_guideline(stratum, stratum.event_condition)
    return narrative, citations, drug_event_pair


def compose_report(
    *,
    workspace_id: str | None,
    cohort_summary: CohortSummary,
    flagged: list[EnsembleSignal],
    n_strata_scanned: int,
    provenance_id: str,
    audit_chain_index: int,
    thresholds: EnsembleThresholds,
    hazard_rate: float,
    window_days: int,
) -> WorkspaceSignalReport:
    """Build the strict :class:`WorkspaceSignalReport`. ``assumptions_summary``
    embeds every method's calibration so the wire payload is self-describing
    (the statistical-primitives hard guardrail, lifted to the report level)."""
    from vigil.vigil_core.types import WorkspaceSignalReport as _WSR

    return _WSR(
        report_id=uuid.uuid4(),
        workspace_id=workspace_id,
        cohort_summary=cohort_summary,
        signals=flagged,
        n_strata_scanned=n_strata_scanned,
        n_strata_flagged=len(flagged),
        provenance_resource_id=provenance_id,
        audit_chain_index=audit_chain_index,
        submission_timestamp=datetime.now(tz=timezone.utc),
        assumptions_summary={
            "z_threshold": str(thresholds.z_threshold),
            "bocpd_threshold": str(thresholds.bocpd_threshold),
            "bocpd_hazard_rate": str(hazard_rate),
            "cusum_decision_threshold": str(thresholds.cusum_decision_threshold),
            "cusum_k": str(thresholds.cusum_k),
            "window_days": str(window_days),
        },
    )


def finalize_payload(
    *,
    report: WorkspaceSignalReport,
    flagged: list[EnsembleSignal],
    narratives: list[ClinicalNarrative],
    citations_per_signal: list[list[GuidelineCitation]],
    confounders_per_signal: list[list[Confounder]],
    signed_bundle: dict[str, Any],
    audit_logger: AuditLogger,
    chain: ForwardHashChain,
    signer: Signer,
    seal_audit: bool,
) -> dict[str, Any]:
    """Run audit log + optional seal; assemble the wire payload."""
    from vigil.vigil_core.write.audit import log_scan_run, seal_scan_run

    log_scan_run(report, logger=audit_logger)
    audit_chain_head: str | None = None
    if seal_audit:
        sealed = seal_scan_run(report, signer=signer, chain=chain)
        audit_chain_head = sealed.this_hash

    return {
        **report.model_dump(mode="json"),
        "signed_bundle": signed_bundle,
        "narratives": [n.model_dump(mode="json") for n in narratives],
        "guideline_citations": [
            [c.model_dump(mode="json") for c in row]
            for row in citations_per_signal
        ],
        "confounders": [
            [c.model_dump(mode="json") for c in row]
            for row in confounders_per_signal
        ],
        "audit_chain_head": audit_chain_head,
        "methodology_version": METHODOLOGY_VERSION,
        "baseline_version": baseline_version_from_seed(),
        "n_flagged": len(flagged),
    }


__all__ = [
    "DEFAULT_HAZARD_RATE",
    "DEFAULT_WINDOW_DAYS",
    "EVENT_CONDITION_CANDIDATES",
    "METHODOLOGY_VERSION",
    "baseline_version_from_seed",
    "build_signal_triple",
    "compose_report",
    "engineered_event_series",
    "event_targets_for",
    "explain_one",
    "finalize_payload",
    "observed_events_for_stratum",
    "scan_stratum_grid",
]

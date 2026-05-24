"""V-CODE-401 — FHIR ``DetectedIssue`` writer (VIGIL_SPEC.md §5.4).

For each patient in a confirmed cluster, build one FHIR R4 ``DetectedIssue``
resource as a plain dict. The Bundle.entry composition (and the ``fullUrl =
urn:uuid:<v4>`` stamping) is V-CODE-402's job; this module only emits the
resource body. Memory-locked invariant (``feedback_fhir_uuid_spec``): the
``id`` field is a v4 UUID so the eventual ``urn:uuid:`` fullUrl stays HAPI-
compatible.

Severity gradient (per orchestrator hard guardrail):

    ensemble_confidence < 0.60  → "low"
    ensemble_confidence < 0.85  → "moderate"
    ensemble_confidence >= 0.85 → "high"

The ``detail`` free-text surfaces all four statistical citations
(Poisson z, BOCPD posterior, CUSUM stat, BH q-value) plus the cluster
patient count, satisfying the false-discovery-control hard guardrail
(``EnsembleSignal.bh_q_value`` is mandatory at the schema layer; we surface
it on the wire here so a downstream reader sees the q-value alongside the
raw signal magnitudes).

The Provenance back-reference uses the FHIR R4 ``DetectedIssue.reference``
URI field (a documentation URL), not a Reference object — that's the spec
shape (one of the rare FHIR fields that's a literal ``uri``).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from vigil.vigil_core.types import EnsembleSignal

_DRG_CODING: dict[str, str] = {
    "system": "http://terminology.hl7.org/CodeSystem/v3-ActCode",
    "code": "DRG",
    "display": "Drug Interaction Alert",
}

# FHIR DetectedIssue.severity ValueSet (R4): high | moderate | low
_SEVERITY_HIGH_THRESHOLD = 0.85
_SEVERITY_MODERATE_THRESHOLD = 0.60


def _severity_for(confidence: float) -> str:
    """Map ensemble confidence to FHIR DetectedIssue.severity code."""
    if confidence >= _SEVERITY_HIGH_THRESHOLD:
        return "high"
    if confidence >= _SEVERITY_MODERATE_THRESHOLD:
        return "moderate"
    return "low"


def _implicated_for(ensemble_signal: EnsembleSignal) -> list[dict[str, Any]]:
    """Build ``implicated`` references for each drug in the stratum's combo.

    We don't have concrete MedicationRequest IDs at this layer — those live
    in the cohort's FHIR snapshot, not in EnsembleSignal. Use the FHIR
    Reference idiom of an empty ``reference`` plus a ``display`` so the
    resource validates without dangling references. The orchestrator that
    composes the Bundle alongside the cohort can rewrite these with concrete
    ``MedicationRequest/<id>`` URLs if needed.
    """
    drugs = ensemble_signal.z_signal.stratum.drug_combination or []
    return [
        {
            "type": "MedicationRequest",
            "display": drug,
        }
        for drug in drugs
    ]


def _detail_text(ensemble_signal: EnsembleSignal, *, patient_count: int) -> str:
    """Compose the human-readable detail string.

    Cites every method's statistic, the BH q-value, the patient count, and
    the expected vs observed counts — exactly what the spec example in
    VIGIL_SPEC §5.4 surfaces. The Provenance attachment carries the full
    methodology; this string is the at-a-glance summary clinicians read in
    the EHR.
    """
    z = ensemble_signal.z_signal
    b = ensemble_signal.bocpd_signal
    c = ensemble_signal.cusum_signal
    stratum = z.stratum
    drugs = " + ".join(stratum.drug_combination or []) or "(no drugs)"
    return (
        f"Cluster signal: {patient_count} patients in workspace on {drugs}, "
        f"{z.observed_count} with {stratum.event_condition} events. "
        f"Expected {z.expected_count:.2f}. "
        f"Z = {z.z_score:.2f}, BOCPD posterior {b.posterior:.2f}, "
        f"CUSUM stat {c.cusum_stat:.2f}. "
        f"BH q-value = {ensemble_signal.bh_q_value:.4f}. "
        f"See Provenance for methodology."
    )


def emit_detected_issue(
    ensemble_signal: EnsembleSignal,
    *,
    patient_id: str,
    provenance_resource_id: str,
) -> dict[str, Any]:
    """Emit one FHIR R4 DetectedIssue resource for a single patient.

    Parameters
    ----------
    ensemble_signal:
        Confirmed three-method ensemble verdict for one stratum. We do NOT
        check ``flag`` here — the orchestrator must filter to flagged
        clusters before calling. The schema-level ``bh_q_value`` guarantee
        is propagated into ``detail``.
    patient_id:
        Patient resource ID (no prefix); becomes ``Patient/<id>``.
    provenance_resource_id:
        v4 UUID of the workspace-level Provenance written in the same
        transaction Bundle. Stamped onto ``DetectedIssue.reference`` so the
        FHIR reader can find the signed methodology attachment.

    Returns
    -------
    dict
        FHIR R4 DetectedIssue resource ready for Bundle.entry composition.
        ``id`` is a fresh v4 UUID so the eventual ``urn:uuid:<id>`` fullUrl
        is HAPI-compatible.
    """
    confidence = ensemble_signal.ensemble_confidence
    patient_count = len(ensemble_signal.z_signal.patient_ids)
    now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    return {
        "resourceType": "DetectedIssue",
        "id": str(uuid4()),
        "status": "preliminary",
        "code": {"coding": [_DRG_CODING]},
        "severity": _severity_for(confidence),
        "patient": {"reference": f"Patient/{patient_id}"},
        "identifiedDateTime": now_iso,
        "author": {"display": "Vigil"},
        "implicated": _implicated_for(ensemble_signal),
        "detail": _detail_text(ensemble_signal, patient_count=patient_count),
        "reference": f"Provenance/{provenance_resource_id}",
    }


__all__ = ["emit_detected_issue"]

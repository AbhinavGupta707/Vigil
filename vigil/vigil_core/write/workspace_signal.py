"""V-CODE-402 — Workspace-level transaction Bundle composer (VIGIL_SPEC §5.4).

Wraps every artefact a workspace scan emits into one HAPI-compliant
transaction Bundle:

  - One ``Composition`` resource — the headline "report" object, with one
    section per confirmed cluster. Each section's ``entry`` array links to
    the DetectedIssue resources for the patients in that cluster via the
    intra-bundle ``urn:uuid:`` fullUrls (see ``shared/fhir/transactions``).
  - Every input ``DetectedIssue`` — already built by V-CODE-401.
  - One ``Provenance`` resource, composed via
    ``shared.audit.compose_provenance``, carrying the six methodology
    citations as a signed text attachment (Adams & MacKay 2007, CDC EARS,
    FDA Sentinel, Benjamini-Hochberg 1995, KDIGO 2023, Beers 2023).
  - One ``AuditEvent`` linking back to the Provenance via
    ``entity.what.reference``.

Cross-bundle ``urn:uuid:`` references DO NOT resolve in HAPI
(``feedback_fhir_cross_bundle_refs`` memory); we keep every reference inside
this single Bundle. Provenance is matched to the per-patient
DetectedIssue ``reference`` field by reusing the caller-coordinated
provenance resource id (the orchestrator assigns one id, passes it through
both V-CODE-401 and here, then we stamp it on the Provenance after
``compose_provenance`` mints its own).

Safety: ``chain.append`` propagates per FINAL_DECISIONS.md §1.5 — a
chain-level failure must NOT be swallowed by this writer (the swallowing
``AuditLogger`` is a separate primitive used elsewhere).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from shared.audit import ForwardHashChain, Signer, compose_provenance
from shared.fhir import TransactionBundle
from vigil.vigil_core.types import EnsembleSignal, WorkspaceSignalReport

METHODOLOGY_CITATIONS: str = (
    "Vigil workspace adverse-event scan — statistical methodology citations:\n"
    "1. Adams & MacKay 2007 — Bayesian Online Changepoint Detection (BOCPD).\n"
    "2. CDC EARS — Early Aberration Reporting System (syndromic surveillance).\n"
    "3. FDA Sentinel Initiative — Active post-marketing surveillance.\n"
    "4. Benjamini & Hochberg 1995 — Controlling the False Discovery Rate.\n"
    "5. KDIGO 2023 — Acute Kidney Injury clinical practice guideline.\n"
    "6. Beers Criteria 2023 — Potentially Inappropriate Medications in older adults.\n"
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _extract_provenance_id(detected_issues: list[dict[str, Any]]) -> str:
    """Pull the (uniform) Provenance resource id out of the input DIs.

    V-CODE-401 stamps ``DetectedIssue.reference = "Provenance/<id>"`` so the
    orchestrator can coordinate a single Provenance id across the cluster.
    Every input DI must reference the same id; otherwise the bundle would
    contain dangling references.
    """
    if not detected_issues:
        raise ValueError(
            "compose_workspace_signal_bundle requires at least one DetectedIssue."
        )

    seen: set[str] = set()
    for di in detected_issues:
        ref = di.get("reference")
        if not isinstance(ref, str) or not ref.startswith("Provenance/"):
            raise ValueError(
                f"DetectedIssue is missing a 'Provenance/<id>' reference: {ref!r}"
            )
        seen.add(ref.removeprefix("Provenance/"))

    if len(seen) != 1:
        raise ValueError(
            "All DetectedIssue.reference values must point to the same "
            f"Provenance id; got {len(seen)} distinct ids: {sorted(seen)}"
        )
    return next(iter(seen))


def _patient_id_of(di: dict[str, Any]) -> str:
    ref: str = di["patient"]["reference"]
    # FHIR Reference format: "Patient/<id>"
    return ref.split("/", 1)[1]


def _build_audit_event(
    report: WorkspaceSignalReport,
    *,
    provenance_url: str,
) -> dict[str, Any]:
    """Workspace-scope AuditEvent linked to the bundle's Provenance.

    Type code DCM/110100 (Application Activity) matches the convention used
    in ``shared/fhir/resource_builders.build_audit_event``; we lift the
    shape locally rather than calling it because that helper is patient-
    scoped and we need a workspace-scoped entity.
    """
    return {
        "resourceType": "AuditEvent",
        "type": {
            "system": "http://dicom.nema.org/resources/ontology/DCM",
            "code": "110100",
            "display": "Application Activity",
        },
        "action": "C",
        "recorded": _now_iso(),
        "outcome": "0",
        "outcomeDesc": (
            f"Vigil workspace scan emitted {report.n_strata_flagged} signals "
            f"across {report.n_strata_scanned} strata."
        ),
        "agent": [
            {
                "type": {
                    "coding": [
                        {
                            "system": "http://dicom.nema.org/resources/ontology/DCM",
                            "code": "110153",
                            "display": "Source Role ID",
                        }
                    ]
                },
                "who": {"display": "Vigil"},
                "requestor": False,
            }
        ],
        "source": {
            "observer": {"display": "Vigil"},
            "type": [
                {
                    "system": "http://terminology.hl7.org/CodeSystem/security-source-type",
                    "code": "4",
                    "display": "Application Server",
                }
            ],
        },
        "entity": [
            {
                "what": {"reference": provenance_url},
                "role": {
                    "system": "http://terminology.hl7.org/CodeSystem/object-role",
                    "code": "4",
                    "display": "Domain Resource",
                },
            }
        ],
    }


def _section_title(signal: EnsembleSignal) -> str:
    s = signal.z_signal.stratum
    drugs = " + ".join(s.drug_combination or []) or "(no drugs)"
    return f"Cluster: {drugs} → {s.event_condition}"


def _section_for(
    signal: EnsembleSignal,
    *,
    di_url_by_patient: dict[str, str],
) -> dict[str, Any] | None:
    """One Composition.section per confirmed cluster.

    Returns None if no DetectedIssue URLs were composed for any patient in
    this cluster (defensive — keeps the section's ``entry`` non-empty so a
    FHIR validator doesn't reject the Composition).
    """
    patient_ids = signal.z_signal.patient_ids
    entries = [
        {"reference": di_url_by_patient[pid]}
        for pid in patient_ids
        if pid in di_url_by_patient
    ]
    if not entries:
        return None
    return {
        "title": _section_title(signal),
        "code": {
            "coding": [
                {
                    "system": "http://terminology.hl7.org/CodeSystem/v3-ActCode",
                    "code": "DRG",
                    "display": "Drug Interaction Alert",
                }
            ]
        },
        "entry": entries,
        "text": {
            "status": "generated",
            "div": (
                f"<div xmlns='http://www.w3.org/1999/xhtml'>"
                f"BH q-value = {signal.bh_q_value:.4f}; "
                f"ensemble confidence = {signal.ensemble_confidence:.2f}; "
                f"agreeing methods = {', '.join(signal.agreeing_methods)}."
                f"</div>"
            ),
        },
    }


def _build_composition(
    report: WorkspaceSignalReport,
    *,
    sections: list[dict[str, Any]],
    provenance_url: str,
) -> dict[str, Any]:
    """Workspace-level FHIR Composition — the report artefact."""
    return {
        "resourceType": "Composition",
        "id": str(uuid4()),
        "status": "preliminary",
        "type": {
            "coding": [
                {
                    "system": "http://loinc.org",
                    "code": "11502-2",
                    "display": "Laboratory report",
                }
            ],
            "text": "Workspace adverse-event signal report",
        },
        "date": _now_iso(),
        "author": [{"display": "Vigil"}],
        "title": (
            f"Vigil workspace adverse-event scan — "
            f"{report.n_strata_flagged} signal(s) across "
            f"{report.n_strata_scanned} strata"
        ),
        "section": sections,
        "relatesTo": [
            {
                "code": "appends",
                "targetReference": {"reference": provenance_url},
            }
        ],
    }


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def compose_workspace_signal_bundle(
    report: WorkspaceSignalReport,
    detected_issues: list[dict[str, Any]],
    *,
    signer: Signer,
    chain: ForwardHashChain,
) -> TransactionBundle:
    """Build the workspace-level transaction Bundle.

    Cross-bundle references break HAPI (memory-locked), so the Provenance
    id is reused from the input DetectedIssues — they were stamped with the
    coordinated id at V-CODE-401 time. ``compose_provenance`` mints its own
    uuid; we overwrite that with the coordinated id before composing into
    the bundle.

    Order of operations (matters):
      1. Pull the coordinated Provenance id out of the DI inputs.
      2. ``chain.append`` the scan-run payload. Propagates on chain
         corruption (FINAL_DECISIONS §1.5).
      3. ``compose_provenance`` with the six methodology citations as the
         signed proof tree. Propagates on ``Signer.sign`` failure.
      4. Overwrite Provenance.id with the coordinated id.
      5. Add DetectedIssues to the bundle, capturing each entry's fullUrl
         (so we can link them from Composition sections).
      6. Add the Provenance entry, then the AuditEvent linked to its url.
      7. Compose the Composition with sections grouped by cluster and add.
    """
    provenance_resource_id = _extract_provenance_id(detected_issues)

    # Audit chain append — propagates per the hard guardrail.
    chain_entry = chain.append(
        {
            "event_type": "vigil.workspace_signal_scan",
            "report_id": str(report.report_id),
            "workspace_id": report.workspace_id,
            "n_strata_scanned": report.n_strata_scanned,
            "n_strata_flagged": report.n_strata_flagged,
            "submission_timestamp": report.submission_timestamp.isoformat(),
        }
    )

    provenance = compose_provenance(
        verification_id=str(report.report_id),
        patient_id=report.workspace_id or "workspace",
        verdict=f"signals_emitted={report.n_strata_flagged}",
        recommendation={
            "workspace_id": report.workspace_id,
            "report_id": str(report.report_id),
            "n_signals": report.n_strata_flagged,
            "n_strata_scanned": report.n_strata_scanned,
        },
        proof_tree=METHODOLOGY_CITATIONS,
        signer=signer,
        chain_index=chain_entry.index,
    )
    # Coordinate the Provenance id with the DI references (HAPI-safe).
    provenance["id"] = provenance_resource_id

    tb = TransactionBundle()
    di_url_by_patient: dict[str, str] = {}
    for di in detected_issues:
        url = tb.add("DetectedIssue", di)
        di_url_by_patient[_patient_id_of(di)] = url

    provenance_url = tb.add("Provenance", provenance)
    audit_event = _build_audit_event(report, provenance_url=provenance_url)
    tb.add("AuditEvent", audit_event)

    sections = [
        section
        for signal in report.signals
        if (section := _section_for(signal, di_url_by_patient=di_url_by_patient))
        is not None
    ]
    composition = _build_composition(
        report,
        sections=sections,
        provenance_url=provenance_url,
    )
    tb.add("Composition", composition)
    return tb


__all__ = [
    "METHODOLOGY_CITATIONS",
    "compose_workspace_signal_bundle",
]

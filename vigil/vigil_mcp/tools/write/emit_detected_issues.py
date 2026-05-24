"""V-CODE-404 — ``write/emit_detected_issues`` MCP wrapper.

Thin wrapper over :func:`vigil.vigil_core.write.detected_issue.emit_detected_issue`
that re-hydrates the JSON-RPC payload (Pydantic v2 on the wire) and emits
one FHIR R4 DetectedIssue resource per patient in the confirmed cluster.

Inputs (per spec ``§5.4`` and the orchestrator brief):

* ``ensemble_signal`` — :class:`vigil.vigil_core.types.EnsembleSignal` dump.
* ``patient_count``   — cluster size; must equal
  ``len(ensemble_signal.z_signal.patient_ids)``. Surfaced as a flat
  parameter so the calling LLM doesn't have to count the list.
* ``narrative`` — optional :class:`ClinicalNarrative` dump from
  ``explain/explain_cluster``. When present, its ``signal_summary``
  replaces the engine's template ``detail`` text. Missing narrative
  → falls back to the engine's auto-generated template summary, which
  cites z / posterior / cusum / BH q-value verbatim.

Per-cluster Provenance coordination: this wrapper mints ONE v4 UUID and
stamps it on every emitted DetectedIssue (``reference = "Provenance/<id>"``).
V-CODE-405's ``compose_workspace_signal`` extracts that id back out via
:func:`vigil.vigil_core.write.workspace_signal._extract_provenance_id` so a
single Provenance covers the whole cluster (memory-locked: cross-bundle
``urn:uuid:`` refs do NOT resolve in HAPI — keep refs inside one bundle).

The wrapper returns a ``list[dict]`` so V-CODE-405 can splice the result
directly into its ``detected_issues`` argument.
"""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from vigil.vigil_core.explain.llm_narrative import ClinicalNarrative
from vigil.vigil_core.types import EnsembleSignal
from vigil.vigil_core.write.detected_issue import emit_detected_issue
from vigil.vigil_mcp.server import app


@app.tool(
    name="emit_detected_issues",
    description=(
        "Emit one FHIR R4 DetectedIssue resource per patient in a "
        "confirmed cluster. Optionally enrich the resource's `detail` "
        "text with a ClinicalNarrative.signal_summary."
    ),
)
async def emit_detected_issues(
    ensemble_signal: dict[str, Any],
    patient_count: int,
    narrative: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build per-patient DetectedIssue resources for a confirmed cluster.

    Args:
        ensemble_signal: ``EnsembleSignal.model_dump()`` payload — the
            three-method ensemble verdict for one stratum. Pydantic
            re-validates on entry so a malformed input fails loudly.
        patient_count: number of patients in the cluster. Must equal
            ``len(ensemble_signal.z_signal.patient_ids)``; mismatches
            raise ``ValueError`` rather than silently mis-counting.
        narrative: optional ``ClinicalNarrative.model_dump()`` payload.
            When present, ``signal_summary`` replaces the engine's
            auto-generated ``detail`` text on every emitted resource.

    Returns:
        ``list[dict]`` — one FHIR DetectedIssue per patient in the
        cluster. All emitted resources share a single
        ``reference = "Provenance/<id>"`` so V-CODE-405 can match them
        to one workspace-level Provenance in the same transaction Bundle.
    """
    # Re-validate via JSON so wire-shaped strings (UUIDs, datetimes) parse
    # correctly under the Pydantic strict-mode contracts.
    signal = EnsembleSignal.model_validate_json(json.dumps(ensemble_signal))
    cn = (
        ClinicalNarrative.model_validate_json(json.dumps(narrative))
        if narrative is not None
        else None
    )

    patient_ids = signal.z_signal.patient_ids
    if patient_count != len(patient_ids):
        raise ValueError(
            f"patient_count={patient_count} does not match "
            f"len(ensemble_signal.z_signal.patient_ids)={len(patient_ids)}"
        )

    # One Provenance id per cluster — V-CODE-405 extracts this back out.
    provenance_resource_id = str(uuid4())

    issues: list[dict[str, Any]] = []
    for patient_id in patient_ids:
        di = emit_detected_issue(
            signal,
            patient_id=patient_id,
            provenance_resource_id=provenance_resource_id,
        )
        if cn is not None:
            di["detail"] = cn.signal_summary
        issues.append(di)
    return issues


__all__ = ["emit_detected_issues"]

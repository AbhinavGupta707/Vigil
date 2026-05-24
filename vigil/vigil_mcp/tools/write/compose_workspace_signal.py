"""V-CODE-405 — ``write/compose_workspace_signal`` MCP wrapper.

Thin wrapper over
:func:`vigil.vigil_core.write.workspace_signal.compose_workspace_signal_bundle`.
Builds a HAPI-compliant transaction Bundle stitching together:

  * Every input ``DetectedIssue`` (from V-CODE-404).
  * One workspace-level ``Composition`` (the report artefact).
  * One signed ``Provenance`` carrying the six methodology citations.
  * One ``AuditEvent`` linked to the Provenance.

The MCP signature accepts only ``detected_issues`` and ``workspace_id``;
the engine additionally needs a :class:`WorkspaceSignalReport`, a
:class:`Signer`, and a :class:`ForwardHashChain`. The wrapper synthesises
all three:

  * ``WorkspaceSignalReport`` is built minimally from the DI cohort
    (signals list left empty — full statistical signals belong to
    V-CODE-407's end-to-end orchestrator, not this thin compose tool).
  * The :class:`Signer` is loaded from ``VIGIL_SIGNING_KEY_PATH`` (or
    its compatibility alias ``VIGIL_SIGNING_KEY_PRIVATE``).
  * The :class:`ForwardHashChain` is opened at ``VIGIL_AUDIT_CHAIN_PATH``
    (default ``audit/chain.jsonl`` relative to CWD).

Every ``Bundle.entry.fullUrl`` is ``urn:uuid:<v4>`` — the memory-locked
HAPI invariant. Cross-bundle ``urn:uuid:`` refs are NOT used (they don't
resolve in HAPI); the per-cluster Provenance id minted by V-CODE-404 is
extracted back out and re-stamped onto the freshly-composed Provenance
inside the engine.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from shared.audit import ForwardHashChain, Signer
from vigil.vigil_core.types import CohortSummary, WorkspaceSignalReport
from vigil.vigil_core.write.workspace_signal import compose_workspace_signal_bundle
from vigil.vigil_mcp.server import app

_ENV_SIGNING_KEY = "VIGIL_SIGNING_KEY_PATH"
_ENV_SIGNING_KEY_LEGACY = "VIGIL_SIGNING_KEY_PRIVATE"
_ENV_CHAIN_PATH = "VIGIL_AUDIT_CHAIN_PATH"
_DEFAULT_CHAIN_PATH = Path("audit/chain.jsonl")


def _resolve_signing_path() -> Path:
    """Return the ed25519 private-key path from env vars.

    Resolution order: ``VIGIL_SIGNING_KEY_PATH`` (per VIGIL_SPEC §11.1)
    then ``VIGIL_SIGNING_KEY_PRIVATE`` (legacy, set in ``/healthz``).
    """
    raw = os.environ.get(_ENV_SIGNING_KEY) or os.environ.get(_ENV_SIGNING_KEY_LEGACY)
    if not raw:
        raise RuntimeError(
            f"signing key path not set. Set ${_ENV_SIGNING_KEY} or "
            f"${_ENV_SIGNING_KEY_LEGACY} to the PEM-encoded ed25519 private key."
        )
    return Path(raw)


def _resolve_chain_path() -> Path:
    """Forward-hash chain location; default ``audit/chain.jsonl``."""
    raw = os.environ.get(_ENV_CHAIN_PATH)
    return Path(raw) if raw else _DEFAULT_CHAIN_PATH


def _distinct_patient_count(detected_issues: list[dict[str, Any]]) -> int:
    """Count distinct ``Patient/<id>`` references across the input DIs."""
    patients: set[str] = set()
    for di in detected_issues:
        ref = di.get("patient", {}).get("reference")
        if isinstance(ref, str):
            patients.add(ref)
    return len(patients)


def _build_minimal_report(
    detected_issues: list[dict[str, Any]],
    workspace_id: str,
) -> WorkspaceSignalReport:
    """Synthesize a minimal report header for the compose tool.

    The engine consumes ``report.report_id``, ``workspace_id``,
    ``n_strata_*``, ``submission_timestamp`` for the Composition header
    and audit-event outcome description; ``signals`` is left empty
    because the full ``EnsembleSignal`` list belongs to the end-to-end
    V-CODE-407 path. With empty signals, the engine emits an empty
    ``section`` list — still a valid FHIR Composition.
    """
    now = datetime.now(timezone.utc)
    return WorkspaceSignalReport(
        report_id=uuid4(),
        workspace_id=workspace_id,
        cohort_summary=CohortSummary(
            cohort_id=uuid4(),
            n_patients=_distinct_patient_count(detected_issues),
            snapshot_timestamp=now,
        ),
        signals=[],
        n_strata_scanned=0,
        n_strata_flagged=0,
        # Engine extracts the real Provenance id from the DI references and
        # overrides ``compose_provenance``'s minted uuid; this field on the
        # report itself is informational only inside the compose pipeline.
        provenance_resource_id=str(uuid4()),
        audit_chain_index=0,
        submission_timestamp=now,
        assumptions_summary={},
    )


@app.tool(
    name="compose_workspace_signal",
    description=(
        "Compose a HAPI-compliant FHIR transaction Bundle wrapping the "
        "input DetectedIssue resources with a workspace Composition, "
        "signed Provenance, and AuditEvent."
    ),
)
async def compose_workspace_signal(
    detected_issues: list[dict[str, Any]],
    workspace_id: str,
) -> dict[str, Any]:
    """Compose the workspace-level transaction Bundle.

    Args:
        detected_issues: list of DetectedIssue resource dicts emitted by
            V-CODE-404. Every entry must carry a
            ``reference = "Provenance/<id>"`` pointing to the same id;
            the engine validates this.
        workspace_id: opaque workspace identifier (stamped onto the
            Composition + Provenance + AuditEvent for cross-resource
            correlation).

    Returns:
        ``Bundle.to_dict()`` — the transaction Bundle ready to POST to a
        FHIR server. Every ``entry.fullUrl`` is ``urn:uuid:<v4>``.
    """
    signer = Signer(_resolve_signing_path())
    chain = ForwardHashChain(_resolve_chain_path())

    report = _build_minimal_report(detected_issues, workspace_id)

    bundle = compose_workspace_signal_bundle(
        report,
        detected_issues,
        signer=signer,
        chain=chain,
    )
    return bundle.to_dict()


__all__ = ["compose_workspace_signal"]

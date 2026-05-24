"""Vigil A2A agent card builder (V-CODE-408 / VIGIL_SPEC §6).

Workspace-scope variant: `fhir_context_required=False`, `patient_optional=True`.
Mirrors po-community-a2a's AgentCardV1 surface so the Prompt Opinion
Marketplace ingests Vigil identically to a patient-scope agent.

The card is built dynamically (not loaded from JSON) because base_url
varies between local dev (http://localhost:8081) and Fly
(https://vigil-a2a.fly.dev) — the marketplace fetches the JSON from
`/.well-known/agent-card.json` and the URLs in `supportedInterfaces`
MUST resolve.
"""

from __future__ import annotations

from typing import Any

PROTOCOL_VERSION = "1.0"
AGENT_VERSION = "1.0.0"
AGENT_NAME = "Vigil"

DESCRIPTION = (
    "Vigil is the first workspace-scale adverse-event horizon scanner for "
    "clinical AI on Prompt Opinion. Bayesian change-point detection + "
    "Poisson z-score + CUSUM ensemble + LLM contextualization detect "
    "emerging adverse-event clusters across all patients in a workspace, "
    "emit signed FHIR DetectedIssue resources per-patient, and deliver a "
    "workspace-level Composition with full statistical methodology in a "
    "signed Provenance attachment."
)

API_KEY_HEADER = "X-API-Key"

FHIR_CONTEXT_EXTENSION_URI = (
    "https://app.promptopinion.ai/schemas/a2a/v1/fhir-context"
)
SURVEILLANCE_EXTENSION_URI = (
    "https://vigil.signal/schemas/a2a/v1/surveillance"
)


def _fhir_context_extension() -> dict[str, Any]:
    """Workspace-scope FHIR context: not required, patient optional.

    Three reference submissions confirm a workspace-scope agent declares
    `required: False` here and lists scopes that the agent *may* exercise
    if the platform happens to provide them. Vigil only reads — the
    `cuds` scopes (DetectedIssue/Provenance/AuditEvent) are listed
    because Vigil writes those during the pipeline, but workspace-scope
    means the writes target the workspace bundle, not a single patient.
    """
    return {
        "uri": FHIR_CONTEXT_EXTENSION_URI,
        "description": (
            "FHIR context for workspace-scope adverse-event surveillance. "
            "Patient context is optional; Vigil scans the entire workspace."
        ),
        "required": False,
        "params": {
            "scopes": [
                {"name": "patient/Patient.rs", "required": True},
                {"name": "patient/Condition.rs", "required": True},
                {"name": "patient/MedicationRequest.rs", "required": True},
                {"name": "patient/Observation.rs", "required": True},
                {"name": "patient/AllergyIntolerance.rs", "required": True},
                {"name": "patient/Encounter.rs"},
                {"name": "patient/DetectedIssue.cuds"},
                {"name": "patient/Provenance.cuds"},
                {"name": "patient/AuditEvent.cuds"},
            ],
            "workspace_scope": True,
            "patient_optional": True,
        },
    }


def _surveillance_extension() -> dict[str, Any]:
    """Vigil's surveillance protocol declaration."""
    return {
        "uri": SURVEILLANCE_EXTENSION_URI,
        "description": (
            "Vigil's workspace-surveillance protocol. Emits structured "
            "WorkspaceSignalReports."
        ),
        "required": False,
        "params": {
            "scope": "workspace",
            "patientOptional": True,
            "supportsBaseline": True,
            "ensembleMethods": ["poisson_z", "bocpd", "cusum"],
        },
    }


def _skills() -> list[dict[str, Any]]:
    """Marketplace-facing catalog. Every id maps to SKILL_REGISTRY."""
    return [
        {
            "id": "scan_workspace_for_emerging_clusters",
            "name": "Scan the workspace for emerging adverse-event clusters",
            "description": (
                "PRIMARY skill. When Prompt Opinion supplies workspace FHIR "
                "context, runs the full compose_workspace_signal_report "
                "pipeline: cohort build, strata scan, Poisson z + BOCPD + "
                "CUSUM ensemble, narrative, signed DetectedIssue bundle. "
                "Without FHIR context it returns the V-CONT-001 hero catalog."
            ),
            "tags": ["surveillance", "workspace", "headline"],
        },
        {
            "id": "explain_cluster_narrative",
            "name": "Explain a confirmed cluster",
            "description": (
                "Generate a clinician-facing narrative for a confirmed "
                "EnsembleSignal through Vigil's single sanctioned LLM path, "
                "with deterministic fallback and BH q-value preserved."
            ),
            "tags": ["explain", "clinician"],
        },
        {
            "id": "lookup_baseline",
            "name": "Look up a baseline rate",
            "description": (
                "Resolve the workspace/FAERS/literature baseline for a drug "
                "or condition stratum and return the source, version, and "
                "expected rate per 1000 patient-days."
            ),
            "tags": ["baseline"],
        },
        {
            "id": "verify_signed_report",
            "name": "Verify a signed report",
            "description": (
                "Verify the ed25519 signature attached to a Vigil FHIR "
                "Provenance resource and return a structured validity verdict."
            ),
            "tags": ["audit", "signature"],
        },
        {
            "id": "list_hero_scenarios",
            "name": "List Vigil hero scenarios",
            "description": (
                "Return the four committed V-CONT-001 demo clusters and "
                "their expected three-method agreement."
            ),
            "tags": ["demo", "catalog"],
        },
    ]


def build_agent_card(base_url: str) -> dict[str, Any]:
    """Build the workspace-scope Vigil A2A agent card.

    The card is returned as a dict (not a Pydantic model) so the
    `/.well-known/agent-card.json` handler can return it directly via
    JSONResponse — the marketplace consumes JSON, and an extra
    BaseModel layer would only add dump steps without validation
    benefit (the schema is fixed and tested directly).
    """
    base = base_url.rstrip("/")
    return {
        "name": AGENT_NAME,
        "description": DESCRIPTION,
        "url": base,
        "version": AGENT_VERSION,
        "protocolVersion": PROTOCOL_VERSION,
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["text/plain"],
        "supportedInterfaces": [
            {
                "url": f"{base}/rpc",
                "protocolBinding": "JSONRPC",
                "protocolVersion": PROTOCOL_VERSION,
            },
            {
                "url": f"{base}/a2a-http-json",
                "protocolBinding": "HTTP+JSON",
                "protocolVersion": PROTOCOL_VERSION,
            },
        ],
        "securitySchemes": {
            "apiKey": {
                "apiKeySecurityScheme": {
                    "name": API_KEY_HEADER,
                    "location": "header",
                    "description": (
                        "API key required to access Vigil Orchestrator. "
                        "Workspace-scope: a patient context is optional, "
                        "but a valid key is mandatory."
                    ),
                }
            }
        },
        "security": [{"apiKey": []}],
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
            "stateTransitionHistory": False,
            "extensions": [
                _fhir_context_extension(),
                _surveillance_extension(),
            ],
        },
        "skills": _skills(),
    }


__all__ = [
    "AGENT_NAME",
    "AGENT_VERSION",
    "API_KEY_HEADER",
    "DESCRIPTION",
    "FHIR_CONTEXT_EXTENSION_URI",
    "PROTOCOL_VERSION",
    "SURVEILLANCE_EXTENSION_URI",
    "build_agent_card",
]

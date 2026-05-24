"""Vigil MCP — FastMCP instance + workspace-scope capability monkey-patch.

VIGIL_SPEC §4 conformance: Vigil declares `experimental.fhir_context_required.value = false`
and `experimental.workspace_scope.value = true`. Unlike Lumen, Vigil scans the whole
workspace; a selected patient is OPTIONAL (drill-down focus), not required.

Implementation mirrors `lumen/lumen_mcp/server.py` (LUMEN_SPEC §4.5):

  * Build the FastMCP instance from ``mcp.server.fastmcp`` — the same MCP SDK
    Lumen uses. We deliberately do NOT import the standalone ``fastmcp`` package
    here: that package's transitive dep ``py-key-value-aio`` calls
    ``beartype.claw.beartype_this_package()`` at import time, which interacts
    badly with ``coverage`` instrumentation (observed: ``ImportError: cannot
    import name 'claw_state' from partially initialized module
    'beartype.claw._clawstate'`` during ``pytest_configure``).
  * Monkey-patch ``Server.get_capabilities`` to inject Vigil's ``experimental``
    block and the literal ``extensions`` key with the FHIR-context +
    ``vigil.signal/v1/surveillance-session`` payloads. ``ServerCapabilities`` is
    ``extra="allow"``; the extras live on ``__pydantic_extra__`` and survive
    serialization.

Tool-registry pattern: at module-bottom, we side-effect-import each tool
subpackage. Each ``vigil/vigil_mcp/tools/<verb>/__init__.py`` owns its tool
registration against this ``mcp``. Wave 2 sessions (P3-scan-mcp / P3-detect-mcp
/ P3-explain-mcp / P3-write-mcp) add tool files there — server.py is not
edited again.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.lowlevel.server import NotificationOptions
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ServerCapabilities

SERVER_INSTRUCTIONS = """\
Vigil MCP — workspace-scale adverse-event horizon scanning.

PRIMARY TOOL: compose_workspace_signal_report
  Use this for any "scan the workspace" or "are there any emerging signals"
  request. Runs the full pipeline. Do not call individual detect/* tools after
  compose_workspace_signal_report — it has already done that work.

If the user asks a focused question:
  - "build me the cohort"          -> scan/build_workspace_cohort
  - "is this cluster real?"         -> detect/ensemble_signal
  - "what's driving this signal?"   -> explain/explain_cluster
  - "write an alert for this"       -> write/emit_detected_issues

Vigil does not require a selected patient. It is a workspace-scope agent.
When called with X-Patient-ID set, Vigil treats that patient as the cluster
drill-down focus but still scans the whole workspace.

Determinism guarantees:
  - LLMs do not decide signal significance. Bayesian change-point + Poisson
    z-score + CUSUM ensemble decides. (detect/* tools)
  - LLMs do not decide baseline rates. Stored baselines + FAERS priors decide.
  - The LLM is used only in explain/explain_cluster and explain/draft_alert_narrative
    for narrative generation, never detection.

Always call build_workspace_cohort FIRST. Always call compose_workspace_signal_report LAST.
"""

EXPERIMENTAL_CAPS: dict[str, dict[str, Any]] = {
    "fhir_context_required": {"value": False},
    "workspace_scope": {"value": True, "patient_optional": True},
}

_FHIR_CONTEXT_SCOPES: Sequence[dict[str, Any]] = (
    {"name": "patient/Patient.rs", "required": True},
    {"name": "patient/Condition.rs", "required": True},
    {"name": "patient/MedicationRequest.rs", "required": True},
    {"name": "patient/Observation.rs", "required": True},
    {"name": "patient/AllergyIntolerance.rs", "required": True},
    {"name": "patient/Encounter.rs"},
    {"name": "patient/DetectedIssue.cuds"},
    {"name": "patient/Provenance.cuds"},
    {"name": "patient/AuditEvent.cuds"},
)

_SURVEILLANCE_SESSION_HEADERS: Sequence[str] = (
    "x-vigil-scan-id",
    "x-vigil-cohort-snapshot",
    "x-vigil-baseline-version",
)


def _capability_extensions() -> dict[str, Any]:
    """Build the ``extensions`` block injected into the initialize response."""
    return {
        "ai.promptopinion/fhir-context": {
            "scopes": [dict(scope) for scope in _FHIR_CONTEXT_SCOPES],
        },
        "vigil.signal/v1/surveillance-session": {
            "version": "0.1",
            "headers": list(_SURVEILLANCE_SESSION_HEADERS),
            "description": (
                "Optional headers for grouping MCP calls within a single "
                "workspace scan, enabling baseline-version pinning and "
                "audit-chain grouping."
            ),
        },
    }


EXTENSIONS = _capability_extensions()


def _allowed_hosts() -> list[str]:
    """Resolve MCP_ALLOWED_HOSTS for DNS-rebinding defense.

    Same env-var contract Lumen uses. Default: production Fly hostname +
    localhost, comma-separated env-var override.
    """
    raw = os.environ.get("MCP_ALLOWED_HOSTS", "vigil.fly.dev,localhost")
    return [host.strip() for host in raw.split(",") if host.strip()]


def _build_mcp() -> FastMCP:
    """Construct the stateless FastMCP instance with Vigil defaults."""
    return FastMCP(
        "vigil-mcp",
        stateless_http=True,
        host="0.0.0.0",  # noqa: S104 — required for container deployment
        instructions=SERVER_INSTRUCTIONS,
        # Serve streamable HTTP at `/` so :mod:`.main` can dual-mount `/` and `/mcp`
        # against the same internal route without sub-path mismatch.
        streamable_http_path="/",
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=_allowed_hosts(),
            allowed_origins=["*"],
        ),
    )


def install_capability_patch(server_mcp: FastMCP) -> None:
    """Monkey-patch ``get_capabilities`` to inject Vigil's experimental + extensions.

    Idempotent: re-applying is a no-op (the wrapped callable carries
    ``__vigil_patched__``). Tests that recreate the instance per-case rely on
    this to stay green.
    """
    inner = server_mcp._mcp_server
    original = inner.get_capabilities
    if getattr(original, "__vigil_patched__", False):
        return

    def patched(
        notification_options: NotificationOptions,
        experimental_capabilities: dict[str, dict[str, Any]],
    ) -> ServerCapabilities:
        merged_experimental = {**EXPERIMENTAL_CAPS, **experimental_capabilities}
        caps = original(notification_options, merged_experimental)
        extras = caps.__pydantic_extra__
        if extras is None:
            extras = {}
            caps.__pydantic_extra__ = extras
        extras["extensions"] = _capability_extensions()
        return caps

    patched.__vigil_patched__ = True  # type: ignore[attr-defined]
    inner.get_capabilities = patched  # type: ignore[method-assign]


def build_server() -> FastMCP:
    """Construct the FastMCP and apply the capability monkey-patch.

    The factory shape lets tests build clean instances when they need to
    inspect un-patched behavior or run lifespan more than once (the
    ``StreamableHTTPSessionManager`` is single-use per instance).
    """
    instance = _build_mcp()
    install_capability_patch(instance)
    return instance


app: FastMCP = build_server()
"""Singleton MCP server. Tools register against this via side-effect imports
below; Wave 2 spawns add their per-tool files without editing server.py."""


# Tool registration via import side effects (FastMCP @app.tool decorator).
# Wave 2 sessions add tool files; this server.py never edits again.
import vigil.vigil_mcp.tools.detect  # noqa: E402, F401
import vigil.vigil_mcp.tools.explain  # noqa: E402, F401
import vigil.vigil_mcp.tools.scan  # noqa: E402, F401
import vigil.vigil_mcp.tools.write  # noqa: E402, F401

__all__ = [
    "app",
    "build_server",
    "install_capability_patch",
    "EXPERIMENTAL_CAPS",
    "EXTENSIONS",
    "SERVER_INSTRUCTIONS",
]

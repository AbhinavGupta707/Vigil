"""Private :class:`FhirClient` factory shared across the scan MCP tools.

Consolidates per-request FHIR client construction so tests can monkey-patch
one entry point. Production tools call :func:`make_scan_fhir_client` and
receive a fully-configured :class:`FhirClient` bound to the current
request's :data:`shared.fhir.FHIR_CONTEXT`.

Tests substitute a transport-mocking client by patching
:func:`make_scan_fhir_client` (or by setting :data:`FHIR_CONTEXT` and
patching the constructor). Keeping the factory here means the three
tool modules don't each re-implement the same two lines and the test
seam stays in one place.
"""

from __future__ import annotations

from shared.fhir.client import FhirClient
from shared.fhir.context import require_fhir_context


def make_scan_fhir_client() -> FhirClient:
    """Build an :class:`FhirClient` from the request's FHIR context.

    Raises ``RuntimeError`` (via :func:`require_fhir_context`) if the
    middleware did not stash a :class:`FHIRContext`. Workspace-scope
    Vigil tools that genuinely need to talk to FHIR (the scan/* family)
    must surface that as a clear error rather than guessing a URL.
    """
    ctx = require_fhir_context()
    return FhirClient(ctx.fhir_url, bearer_token=ctx.fhir_token)


__all__ = ["make_scan_fhir_client"]

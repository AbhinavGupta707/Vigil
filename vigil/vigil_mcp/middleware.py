"""Workspace-scope FHIRContextMiddleware for Vigil.

Vigil scans the whole workspace. A selected patient is OPTIONAL (drill-down
focus); FHIR auth headers are needed only by the scan/* tools that actually
query the FHIR server. This middleware therefore differs from Lumen's:

  - Sets `FHIR_CONTEXT` (ContextVar) if `x-fhir-server-url` is present.
  - **Never** rejects on missing FHIR headers — workspace-scope is the rule.

The bypass list (`WORKSPACE_BYPASS_METHODS`) is belt-and-braces: Vigil does
not gate on FHIR context, so it is currently advisory. It exists so future
tool additions or downstream middleware can rely on the same client-discovery
short-list (`initialize`, `tools/list`, `ping`, ...) Lumen uses, and so a
future maintainer adding a gate accidentally doesn't lock out PO's discovery
calls.

Logging:
  - Each workspace-scope invocation without `x-patient-id` writes a DEBUG
    breadcrumb so operators can confirm the patient-optional path was taken.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

from shared.fhir import FHIR_CONTEXT, FHIRContext
from shared.fhir.context import (
    HEADER_FHIR_ACCESS_TOKEN,
    HEADER_FHIR_SERVER_URL,
    HEADER_PATIENT_ID,
)

logger = logging.getLogger("vigil.vigil_mcp.middleware")

WORKSPACE_BYPASS_METHODS: frozenset[str] = frozenset(
    {
        "initialize",
        "ping",
        "tools/list",
        "resources/list",
        "prompts/list",
        "notifications/initialized",
    }
)
"""JSON-RPC methods that never need FHIR context. Belt-and-braces: Vigil does
not gate on FHIR context at all, but downstream middleware (or a future
auth-check addition) can rely on this set as the no-FHIR-required short-list."""

_MCP_PATHS: frozenset[str] = frozenset({"/", "/mcp"})


class VigilFHIRContextMiddleware(BaseHTTPMiddleware):
    """Set `FHIR_CONTEXT` if headers present; never reject for missing context.

    Workspace-scope contract:
      - If `x-fhir-server-url` is present, build a `FHIRContext` and stash it
        on the per-request ContextVar so tools can call `require_fhir_context()`.
      - If absent: pass through unchanged. Tools that DO need FHIR context will
        raise from `require_fhir_context()` themselves; tools that work at
        pure workspace scope (compose_workspace_signal_report on stored
        baselines, etc.) proceed.

    The ContextVar is reset in `finally` to prevent leaks across requests
    sharing an event loop (same pattern as `shared.fhir.FHIRContextMiddleware`).
    """

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        token = None
        try:
            ctx = self._extract_context(request)
            if ctx is not None:
                token = FHIR_CONTEXT.set(ctx)
            if request.url.path in _MCP_PATHS:
                await self._log_workspace_invocation(request, ctx)
            response: Response = await call_next(request)
            return response
        finally:
            if token is not None:
                FHIR_CONTEXT.reset(token)

    @staticmethod
    def _extract_context(request: Request) -> FHIRContext | None:
        fhir_url = request.headers.get(HEADER_FHIR_SERVER_URL)
        if not fhir_url:
            return None
        return FHIRContext(
            fhir_url=fhir_url.rstrip("/"),
            fhir_token=request.headers.get(HEADER_FHIR_ACCESS_TOKEN),
            patient_id=request.headers.get(HEADER_PATIENT_ID),
        )

    @staticmethod
    async def _log_workspace_invocation(
        request: Request, ctx: FHIRContext | None
    ) -> None:
        """Emit a workspace-scope breadcrumb. Cheap, DEBUG-level."""
        if not logger.isEnabledFor(logging.DEBUG):
            return
        method = await _peek_method(request)
        bypass = method in WORKSPACE_BYPASS_METHODS
        patient_id = ctx.patient_id if ctx is not None else None
        logger.debug(
            "workspace-scope invocation method=%s bypass=%s patient_id=%s fhir_context_present=%s",
            method or "<none>",
            bypass,
            patient_id or "<none>",
            ctx is not None,
        )


async def _peek_method(request: Request) -> str:
    """Read the JSON-RPC method from the request body without consuming it.

    Starlette's `request.body()` caches the body on first read, so downstream
    handlers still see the cached bytes. Returns empty string on parse failure.
    """
    try:
        body = await request.body()
        if not body:
            return ""
        payload: Any = json.loads(body)
        if isinstance(payload, dict):
            method = payload.get("method", "")
            return method if isinstance(method, str) else ""
    except (ValueError, json.JSONDecodeError):
        pass
    return ""


__all__ = ["VigilFHIRContextMiddleware", "WORKSPACE_BYPASS_METHODS"]

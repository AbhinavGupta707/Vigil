"""FHIR request context — ContextVar + FastAPI middleware (LUMEN_SPEC §4.7).

The MCP framework injects FHIR connection details via `x-fhir-*` headers
on every JSON-RPC request that requires patient scope. Threading those
headers through every tool signature is noisy (TrustedRisk's `ctx: Context`
parameter pattern), so we follow the Pharmacovigil pattern instead: a
`ContextVar` is set by middleware on request entry and read by tools via
`require_fhir_context()`.

The middleware also implements the **TrustedRisk `_FRAMEWORK_RPC_METHODS`
frozenset bypass** (LUMEN_SPEC §0 #17, §4.6) — JSON-RPC framework methods
like `initialize` / `tools/list` MUST succeed without FHIR context, because
clients call them to *discover* that FHIR is required.

Header names (lowercase, as received by FastAPI/Starlette):
  - `x-fhir-server-url`     — base URL of the workspace FHIR server (required)
  - `x-fhir-access-token`   — bearer token for FHIR auth (optional)
  - `x-patient-id`          — active patient ID (optional)
"""

from __future__ import annotations

import json
from contextvars import ContextVar
from typing import Any

from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

HEADER_FHIR_SERVER_URL = "x-fhir-server-url"
HEADER_FHIR_ACCESS_TOKEN = "x-fhir-access-token"
HEADER_PATIENT_ID = "x-patient-id"


class FHIRContext(BaseModel):
    """Immutable FHIR connection context for the current request.

    Frozen-by-config so downstream tools can pass it around without
    worrying about hidden mutation. Field set is the LUMEN_SPEC §4.7
    contract; refresh fields are optional and only populated when the
    workspace platform forwards them.
    """

    model_config = {"frozen": True}

    fhir_url: str = Field(..., description="Base URL of the workspace FHIR server")
    fhir_token: str | None = Field(
        default=None, description="Bearer token for FHIR server auth"
    )
    patient_id: str | None = Field(
        default=None, description="Active patient ID for patient-scope tools"
    )
    refresh_token: str | None = None
    refresh_url: str | None = None


FHIR_CONTEXT: ContextVar[FHIRContext | None] = ContextVar(
    "fhir_context", default=None
)
"""Per-request FHIR context, set by FHIRContextMiddleware."""


def has_fhir_context(ctx: FHIRContext | None) -> bool:
    """Type guard helper. Pure boolean — see require_fhir_context for the
    raising version used inside tools."""
    return ctx is not None


def require_fhir_context() -> FHIRContext:
    """Read the current request's FHIR context. Raises if unset.

    Tools call this at the top of their handlers instead of accepting a
    `ctx` parameter. If this raises, the middleware was not installed
    correctly or the request bypassed it (which is itself a bug).
    """
    ctx = FHIR_CONTEXT.get()
    if not has_fhir_context(ctx):
        raise RuntimeError("FHIR context not set; middleware misconfigured")
    assert ctx is not None  # narrow for type-checker
    return ctx


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------


_FRAMEWORK_RPC_METHODS: frozenset[str] = frozenset(
    {
        "initialize",
        "ping",
        "tools/list",
        "resources/list",
        "prompts/list",
        "notifications/initialized",
    }
)
"""TrustedRisk pattern (LUMEN_SPEC §4.6). These JSON-RPC methods MUST
succeed without FHIR context so clients can discover the requirement."""

_MCP_PATHS: frozenset[str] = frozenset({"/", "/mcp"})


class FHIRContextMiddleware(BaseHTTPMiddleware):
    """Set FHIR_CONTEXT from request headers; reject tool calls without it.

    Behavior:
      - Non-MCP paths (anything outside `/` and `/mcp`) still get context
        if the headers are present, but tool-call rejection only applies
        to MCP paths. This keeps FastAPI health endpoints and HTTP probes
        usable. (LUMEN_SPEC §4.6 — middleware should not 403 framework
        traffic.)
      - For MCP paths, peek the JSON-RPC method. If it's in
        `_FRAMEWORK_RPC_METHODS`, bypass the requirement.
      - Otherwise, require `x-fhir-server-url`; reject with HTTP 400 +
        JSON-RPC error if missing.

    The middleware resets the ContextVar after the request to prevent leaks
    between requests sharing an event loop.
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
            ctx = await self._extract_context(request)
            if ctx is not None:
                token = FHIR_CONTEXT.set(ctx)
            elif request.url.path in _MCP_PATHS:
                method = await _peek_method(request)
                if method not in _FRAMEWORK_RPC_METHODS:
                    return _missing_context_response(request, method)
            response: Response = await call_next(request)
            return response
        finally:
            if token is not None:
                FHIR_CONTEXT.reset(token)

    async def _extract_context(self, request: Request) -> FHIRContext | None:
        fhir_url = request.headers.get(HEADER_FHIR_SERVER_URL)
        if not fhir_url:
            return None
        return FHIRContext(
            fhir_url=fhir_url.rstrip("/"),
            fhir_token=request.headers.get(HEADER_FHIR_ACCESS_TOKEN),
            patient_id=request.headers.get(HEADER_PATIENT_ID),
        )


async def _peek_method(request: Request) -> str:
    """Read the JSON-RPC method from the request body without consuming it.

    Starlette's `request.body()` caches the body on first read, so peeking
    is safe — downstream handlers will see the cached bytes. Returns
    empty string on parse failure.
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


def _missing_context_response(request: Request, method: str) -> JSONResponse:
    """JSON-RPC-shaped 400 when a tool call lacks FHIR context."""
    request_id: Any = None
    return JSONResponse(
        {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {
                "code": -32001,
                "message": (
                    "FHIR context required. Set x-fhir-server-url "
                    "(and optionally x-fhir-access-token, x-patient-id)."
                ),
                "data": {"method": method},
            },
        },
        status_code=400,
    )


__all__ = [
    "FHIRContext",
    "FHIRContextMiddleware",
    "FHIR_CONTEXT",
    "HEADER_FHIR_ACCESS_TOKEN",
    "HEADER_FHIR_SERVER_URL",
    "HEADER_PATIENT_ID",
    "has_fhir_context",
    "require_fhir_context",
]

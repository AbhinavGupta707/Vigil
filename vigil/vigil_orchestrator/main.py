"""Vigil A2A FastAPI app (V-CODE-408).

Endpoints:
  - GET  /healthz                          — liveness probe (unauthenticated)
  - GET  /.well-known/agent-card.json     — workspace-scope agent card (unauth)
  - POST /rpc                              — JSONRPC envelope (V-CODE-410 wires real dispatch)
  - POST /a2a-http-json                    — HTTP+JSON envelope (V-CODE-410 wires real dispatch)

API-key auth is enforced by middleware: the agent card is *public*
(marketplace fetches it before issuing a key), the health probe is
public, every other path requires `X-API-Key` matching VIGIL_A2A_API_KEY.

Workspace-scope: missing `X-Patient-ID` is *not* an error — Vigil scans
the entire workspace by default. Patient context, when supplied, is
forwarded to drill-down skills via FHIR_CONTEXT (shared/fhir/context.py).

CRITICAL: uvicorn is launched single-worker by Dockerfile.a2a and
fly.a2a.toml (HARD RULE — see VIGIL_ORCH_MASTER.md §4). This module
must not be imported by any code that creates additional worker
processes.
"""

from __future__ import annotations

import os
from typing import Any, Awaitable, Callable

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

from shared.fhir.context import (
    HEADER_FHIR_ACCESS_TOKEN,
    HEADER_FHIR_SERVER_URL,
    HEADER_PATIENT_ID,
    FHIRContextMiddleware,
)
from vigil.vigil_orchestrator.card import API_KEY_HEADER, build_agent_card
from vigil.vigil_orchestrator.jsonrpc import dispatch as _real_dispatch

ENV_API_KEY = "VIGIL_A2A_API_KEY"
ENV_BASE_URL = "VIGIL_A2A_BASE_URL"
ENV_SIGNING_KEY = "VIGIL_SIGNING_KEY_PRIVATE"

DEFAULT_BASE_URL = "http://localhost:8081"

PUBLIC_PATHS: frozenset[str] = frozenset(
    {
        "/healthz",
        "/.well-known/agent-card.json",
    }
)


# Dispatcher signature: (body) -> JSONRPC response dict. Production
# dispatcher is `vigil.vigil_orchestrator.jsonrpc.dispatch` (V-CODE-410);
# tests can install fakes via `set_jsonrpc_dispatcher`.
JsonRpcDispatcher = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


async def _default_dispatcher(body: dict[str, Any]) -> dict[str, Any]:
    """Production dispatcher: delegate to V-CODE-410's jsonrpc.dispatch."""
    return await _real_dispatch(body)


_DISPATCHER: JsonRpcDispatcher = _default_dispatcher


def set_jsonrpc_dispatcher(dispatcher: JsonRpcDispatcher) -> None:
    """Install the real JSONRPC dispatcher (called from V-CODE-410)."""
    global _DISPATCHER
    _DISPATCHER = dispatcher


def get_jsonrpc_dispatcher() -> JsonRpcDispatcher:
    """Return the currently installed dispatcher (used by route handlers + tests)."""
    return _DISPATCHER


def _expected_api_key() -> str | None:
    """Return the configured API key, or None if unset.

    Returning None (not raising) lets `/healthz` and the agent-card
    endpoint stay reachable in misconfigured environments — the operator
    sees a 503 on `/rpc` rather than a 500 on every probe.
    """
    key = os.environ.get(ENV_API_KEY)
    return key if key else None


def _resolved_base_url() -> str:
    """Public URL of this service, used to populate the agent card."""
    return os.environ.get(ENV_BASE_URL) or DEFAULT_BASE_URL


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Reject any non-public request without a valid `X-API-Key`.

    Auth is HTTP-layer (returns 401), *not* JSONRPC-layer (-326xx errors).
    Per V-CODE-410 spec: missing key is 401, malformed JSONRPC body is
    -32600. The marketplace's onboarding flow depends on this split.
    """

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        path = request.url.path or ""
        if path in PUBLIC_PATHS:
            return await call_next(request)
        expected = _expected_api_key()
        if expected is None:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "error": "VIGIL_A2A_API_KEY not configured",
                    "hint": "Set VIGIL_A2A_API_KEY in the orchestrator env.",
                },
            )
        provided = request.headers.get(API_KEY_HEADER)
        if provided != expected:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"error": "invalid_api_key"},
                headers={"WWW-Authenticate": API_KEY_HEADER},
            )
        return await call_next(request)


def create_app() -> FastAPI:
    """Build the FastAPI app. Factory pattern keeps tests isolated."""
    app = FastAPI(
        title="Vigil A2A Orchestrator",
        description=(
            "Workspace-scale adverse-event horizon scanner. Workspace-"
            "scope agent: patient context is optional."
        ),
        version="1.0.0",
        redirect_slashes=False,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=[
            "*",
            API_KEY_HEADER,
            HEADER_FHIR_SERVER_URL,
            HEADER_FHIR_ACCESS_TOKEN,
            HEADER_PATIENT_ID,
        ],
    )
    app.add_middleware(FHIRContextMiddleware)
    app.add_middleware(APIKeyMiddleware)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "vigil-a2a-orchestrator",
            "scope": "workspace",
            "signing_key_loaded": bool(os.environ.get(ENV_SIGNING_KEY)),
        }

    @app.get("/.well-known/agent-card.json")
    async def agent_card() -> JSONResponse:
        card = build_agent_card(_resolved_base_url())
        return JSONResponse(content=card)

    @app.post("/rpc")
    async def rpc(request: Request) -> JSONResponse:
        body = await _read_json_body(request)
        result = await get_jsonrpc_dispatcher()(body)
        return JSONResponse(content=result)

    @app.post("/a2a-http-json")
    async def a2a_http_json(request: Request) -> JSONResponse:
        # The HTTP+JSON binding wraps the same envelope as /rpc; the
        # only difference is the protocolBinding label in the agent card.
        body = await _read_json_body(request)
        result = await get_jsonrpc_dispatcher()(body)
        return JSONResponse(content=result)

    return app


async def _read_json_body(request: Request) -> dict[str, Any]:
    """Parse the JSON body or raise HTTP 400.

    JSONRPC's own -32700 (parse error) is reported via HTTP 400 for
    malformed bodies; the dispatcher handles structural validation
    (-32600) once we hand it a dict.
    """
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"invalid_json: {exc}",
        ) from exc
    if not isinstance(body, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="json_body_must_be_object",
        )
    return body


app = create_app()


__all__ = [
    "APIKeyMiddleware",
    "DEFAULT_BASE_URL",
    "ENV_API_KEY",
    "ENV_BASE_URL",
    "ENV_SIGNING_KEY",
    "JsonRpcDispatcher",
    "PUBLIC_PATHS",
    "app",
    "create_app",
    "get_jsonrpc_dispatcher",
    "set_jsonrpc_dispatcher",
]

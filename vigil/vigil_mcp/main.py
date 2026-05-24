"""Vigil MCP FastAPI app — `/` + `/mcp` MCP endpoints, `/healthz` liveness probe.

Aegis comment: PO platform sometimes POSTs to `/`, sometimes to `/mcp`,
depending on the client build. Both endpoints delegate to the same
``StreamableHTTPSessionManager`` from the MCP SDK. The session manager runs
inside the FastAPI lifespan so PO can hold a long-lived connection while
tool invocations stream.

We rewrite the request scope path to ``/`` before delegation because the
underlying streamable transport is configured with ``streamable_http_path='/'``
(see :func:`vigil.vigil_mcp.server.build_server`); its single internal route
only matches exact ``/``.

Uvicorn loads this module as ``vigil.vigil_mcp.main:app`` (see
``vigil/Dockerfile.mcp``). Single-worker is load-bearing — the FastMCP
instance, capability patch closure, and session manager all live in-process.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, MutableMapping
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from vigil.vigil_mcp.middleware import VigilFHIRContextMiddleware
from vigil.vigil_mcp.server import app as mcp_server

_SIGNING_KEY_ENV = "VIGIL_SIGNING_KEY_PRIVATE"

_streamable_app: ASGIApp = mcp_server.streamable_http_app()
"""Starlette app from the MCP SDK with a single Route('/', StreamableHTTPASGIApp).
We pull the inner ASGI handler out below so both `/` and `/mcp` FastAPI routes
delegate to the same handler without inheriting Starlette's Mount slash-redirect."""


def _resolve_streamable_handler() -> ASGIApp:
    """Pull the path-agnostic StreamableHTTPASGIApp off its Starlette wrapper.

    Both Starlette ``Route`` and ``Mount`` expose the inner ASGI on ``.app``.
    """
    route: Any = _streamable_app.routes[0]  # type: ignore[attr-defined]
    return route.app  # type: ignore[no-any-return]


_streamable: ASGIApp = _resolve_streamable_handler()


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Drive the MCP SDK's StreamableHTTPSessionManager across FastAPI lifespan.

    The MCP SDK does not run sub-app lifespans for mounted apps automatically,
    so we enter ``session_manager.run()`` directly. Single-use per instance —
    tests that need a fresh app construct a new FastMCP via ``build_server()``.
    """
    async with mcp_server.session_manager.run():
        yield


app = FastAPI(
    title="vigil-mcp",
    version="1.0.0",
    lifespan=_lifespan,
)
app.add_middleware(VigilFHIRContextMiddleware)


async def _delegate_to_mcp(request: Request) -> Response:
    """Run a request through the StreamableHTTPASGIApp with the path rewritten to ``/``.

    Buffers the full ASGI response. JSON-RPC responses for ``initialize``,
    ``tools/list``, etc. are short SSE-framed JSON payloads — buffering is
    correct and keeps the FastAPI middleware chain (FHIR context) intact.
    Long-running streaming tools (Wave 2) can switch to a StreamingResponse
    adapter without changing the public route shape.
    """
    sent: list[MutableMapping[str, Any]] = []

    async def _capture(message: MutableMapping[str, Any]) -> None:
        sent.append(message)

    scope: MutableMapping[str, Any] = dict(request.scope)
    scope["path"] = "/"
    scope["raw_path"] = b"/"

    await _streamable(scope, request.receive, _capture)

    start_msg = next(m for m in sent if m["type"] == "http.response.start")
    body_bytes = b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    )
    headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in start_msg["headers"]}
    return Response(
        content=body_bytes,
        status_code=int(start_msg["status"]),
        headers=headers,
    )


@app.post("/")
async def mcp_root(request: Request) -> Response:
    return await _delegate_to_mcp(request)


@app.post("/mcp")
async def mcp_alias(request: Request) -> Response:
    return await _delegate_to_mcp(request)


@app.get("/healthz")
async def healthz() -> JSONResponse:
    """Liveness probe — no FHIR context required.

    ``signing_key_loaded`` reflects whether ``VIGIL_SIGNING_KEY_PRIVATE`` is set
    in the environment, so deploys can verify the ed25519 signing material is
    present before traffic flows.
    """
    return JSONResponse(
        {
            "status": "ok",
            "signing_key_loaded": bool(os.getenv(_SIGNING_KEY_ENV)),
        }
    )


__all__ = ["app"]

"""Tests for V-CODE-104 — Vigil MCP server scaffolding.

Coverage targets (VIGIL_SPEC §4 + task acceptance):
  - Workspace-scope capability declaration matches the spec verbatim
  - `initialize` succeeds with NO FHIR headers and NO X-Patient-ID
  - `initialize` succeeds with FHIR URL + bearer but no patient_id (drill-down optional)
  - `tools/list` returns the framework list (empty pre-Wave 2; 14 post-Wave 2)
  - `/healthz` returns 200 + signing_key_loaded flag
  - Middleware never rejects on missing x-patient-id (workspace-scope)
  - Middleware logs confirm workspace-scope invocation without patient

HTTP tests are collapsed into a single async function so the FastMCP
`StreamableHTTPSessionManager` (which can only `.run()` once per instance and
whose anyio task group must enter and exit on the same task) is exercised
exactly once per test session, in one anyio task. This avoids both
pytest-asyncio's setup/teardown-task split and the session manager's single-use
constraint, neither of which has a clean fix at the fixture layer.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import httpx
import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport

from vigil.vigil_mcp.main import app as fastapi_app
from vigil.vigil_mcp.middleware import WORKSPACE_BYPASS_METHODS
from vigil.vigil_mcp.server import EXPERIMENTAL_CAPS, EXTENSIONS
from vigil.vigil_mcp.server import app as mcp_app

INITIALIZE_PAYLOAD: dict[str, Any] = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2024-11-05",
        "capabilities": {},
        "clientInfo": {"name": "vigil-tests", "version": "0.0.0"},
    },
}

TOOLS_LIST_PAYLOAD: dict[str, Any] = {
    "jsonrpc": "2.0",
    "id": 2,
    "method": "tools/list",
    "params": {},
}

JSONRPC_HEADERS = {
    "content-type": "application/json",
    "accept": "application/json, text/event-stream",
}


def _parse_sse_or_json(text: str) -> dict[str, Any]:
    """FastMCP streamable-HTTP returns event-stream framed JSON. Parse either."""
    for raw in text.splitlines():
        if raw.startswith("data:"):
            payload: dict[str, Any] = json.loads(raw[len("data:") :].strip())
            return payload
    return json.loads(text)


# ---------------------------------------------------------------------------
# Unit-level: capability declaration (VIGIL_SPEC §4 conformance)
# ---------------------------------------------------------------------------


def test_experimental_caps_workspace_scope_shape() -> None:
    """experimental block matches VIGIL_SPEC §4 verbatim."""
    assert EXPERIMENTAL_CAPS == {
        "fhir_context_required": {"value": False},
        "workspace_scope": {"value": True, "patient_optional": True},
    }


def test_extensions_declare_fhir_context_and_surveillance_session() -> None:
    """Extensions block contains both PO FHIR-context and vigil surveillance-session."""
    assert "ai.promptopinion/fhir-context" in EXTENSIONS
    assert "vigil.signal/v1/surveillance-session" in EXTENSIONS

    scopes = EXTENSIONS["ai.promptopinion/fhir-context"]["scopes"]
    required_names = {s["name"] for s in scopes if s.get("required")}
    assert {
        "patient/Patient.rs",
        "patient/Condition.rs",
        "patient/MedicationRequest.rs",
        "patient/Observation.rs",
        "patient/AllergyIntolerance.rs",
    }.issubset(required_names)

    session_ext = EXTENSIONS["vigil.signal/v1/surveillance-session"]
    assert session_ext["version"] == "0.1"
    assert "x-vigil-scan-id" in session_ext["headers"]
    assert "x-vigil-cohort-snapshot" in session_ext["headers"]
    assert "x-vigil-baseline-version" in session_ext["headers"]


def test_capability_monkey_patch_applied_to_mcp_server() -> None:
    """Direct call into the patched get_capabilities carries Vigil's caps."""
    from mcp.server.lowlevel.server import NotificationOptions  # noqa: PLC0415

    caps_obj = mcp_app._mcp_server.get_capabilities(NotificationOptions(), {})
    caps = caps_obj.model_dump(exclude_none=True)
    assert caps["experimental"]["fhir_context_required"]["value"] is False
    assert caps["experimental"]["workspace_scope"]["value"] is True
    assert caps["experimental"]["workspace_scope"]["patient_optional"] is True
    assert "extensions" in caps
    assert caps["extensions"]["ai.promptopinion/fhir-context"]["scopes"][0]["required"] is True
    assert caps["extensions"]["vigil.signal/v1/surveillance-session"]["version"] == "0.1"
    assert "tools" in caps  # `listChanged` flag itself depends on SDK defaults


def test_workspace_bypass_methods_cover_framework_rpc() -> None:
    """Bypass list contains every client-discovery RPC method."""
    expected = {
        "initialize",
        "ping",
        "tools/list",
        "resources/list",
        "prompts/list",
        "notifications/initialized",
    }
    assert expected.issubset(WORKSPACE_BYPASS_METHODS)


def test_tool_registry_imports_resolve() -> None:
    """server.py's side-effect imports must resolve (Wave 2 wires real tools)."""
    import vigil.vigil_mcp.tools.detect  # noqa: F401, PLC0415
    import vigil.vigil_mcp.tools.explain  # noqa: F401, PLC0415
    import vigil.vigil_mcp.tools.scan  # noqa: F401, PLC0415
    import vigil.vigil_mcp.tools.write  # noqa: F401, PLC0415


def test_dockerfile_entrypoint_resolves() -> None:
    """uvicorn loads `vigil.vigil_mcp.main:app` — must be a FastAPI instance."""
    from fastapi import FastAPI  # noqa: PLC0415

    from vigil.vigil_mcp.main import app  # noqa: PLC0415

    assert isinstance(app, FastAPI)


def test_signing_key_env_default_absent() -> None:
    """Sanity: no leaked signing key in the test environment."""
    assert os.getenv("VIGIL_SIGNING_KEY_PRIVATE") in (None, "")


# ---------------------------------------------------------------------------
# Middleware unit tests (no FastMCP session manager needed)
# ---------------------------------------------------------------------------


async def test_middleware_sets_fhir_context_when_headers_present() -> None:
    """FHIRContextMiddleware stashes a `FHIRContext` on the ContextVar when headers exist."""
    from fastapi import FastAPI  # noqa: PLC0415

    from shared.fhir import FHIR_CONTEXT  # noqa: PLC0415
    from vigil.vigil_mcp.middleware import VigilFHIRContextMiddleware  # noqa: PLC0415

    captured: dict[str, Any] = {}

    probe = FastAPI()
    probe.add_middleware(VigilFHIRContextMiddleware)

    @probe.get("/peek")
    async def peek() -> dict[str, Any]:
        ctx = FHIR_CONTEXT.get()
        captured["ctx"] = ctx
        return {"present": ctx is not None}

    transport = ASGITransport(app=probe)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.get(
            "/peek",
            headers={
                "x-fhir-server-url": "https://fhir.example.org/",
                "x-fhir-access-token": "tok",
                "x-patient-id": "p-1",
            },
        )
    assert r.status_code == 200
    assert r.json()["present"] is True
    ctx = captured["ctx"]
    assert ctx.fhir_url == "https://fhir.example.org"
    assert ctx.fhir_token == "tok"
    assert ctx.patient_id == "p-1"


async def test_middleware_passes_through_without_fhir_headers() -> None:
    """Workspace-scope: no FHIR headers => still 200 (no 400, no -32001 envelope)."""
    from fastapi import FastAPI  # noqa: PLC0415

    from vigil.vigil_mcp.middleware import VigilFHIRContextMiddleware  # noqa: PLC0415

    probe = FastAPI()
    probe.add_middleware(VigilFHIRContextMiddleware)

    @probe.post("/")
    async def root() -> dict[str, str]:
        return {"ok": "yes"}

    tool_call = {
        "jsonrpc": "2.0",
        "id": 99,
        "method": "tools/call",
        "params": {"name": "some_tool", "arguments": {}},
    }
    transport = ASGITransport(app=probe)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.post("/", json=tool_call, headers=JSONRPC_HEADERS)
    assert r.status_code == 200
    assert r.json() == {"ok": "yes"}


async def test_middleware_logs_workspace_invocation_breadcrumb(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A workspace-scope invocation without `x-patient-id` leaves a DEBUG breadcrumb."""
    from fastapi import FastAPI  # noqa: PLC0415

    from vigil.vigil_mcp.middleware import VigilFHIRContextMiddleware  # noqa: PLC0415

    caplog.set_level(logging.DEBUG, logger="vigil.vigil_mcp.middleware")

    probe = FastAPI()
    probe.add_middleware(VigilFHIRContextMiddleware)

    @probe.post("/")
    async def root() -> dict[str, str]:
        return {"ok": "yes"}

    transport = ASGITransport(app=probe)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        await c.post("/", json=INITIALIZE_PAYLOAD, headers=JSONRPC_HEADERS)

    messages = " ".join(rec.getMessage() for rec in caplog.records)
    assert "workspace-scope" in messages.lower()
    assert "patient_id=<none>" in messages.lower() or "patient_id=none" in messages.lower()


# ---------------------------------------------------------------------------
# Full HTTP round-trip via FastMCP session manager — single async function
# so the StreamableHTTPSessionManager runs once, in one anyio task.
# ---------------------------------------------------------------------------


async def test_full_mcp_http_round_trip() -> None:
    """Exercise /healthz, initialize, and tools/list end-to-end in one lifespan.

    FastMCP's session manager refuses a second `.run()` per instance, and anyio
    cancel scopes must stay in one task. Collapsing the HTTP scenarios into one
    test gives us a single lifespan enter/exit on a single task — every scenario
    runs inside it.
    """
    async with LifespanManager(fastapi_app) as manager:
        transport = ASGITransport(app=manager.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://localhost", timeout=10.0
        ) as client:
            # /healthz — basic liveness
            r = await client.get("/healthz")
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["status"] == "ok"
            assert isinstance(body["signing_key_loaded"], bool)

            # initialize at / with NO FHIR / NO patient headers — workspace-scope
            r = await client.post("/", json=INITIALIZE_PAYLOAD, headers=JSONRPC_HEADERS)
            assert r.status_code == 200, r.text
            body = _parse_sse_or_json(r.text)
            assert body["jsonrpc"] == "2.0"
            assert body["id"] == 1
            caps = body["result"]["capabilities"]
            assert caps["experimental"]["workspace_scope"]["value"] is True
            assert caps["experimental"]["fhir_context_required"]["value"] is False
            # serverInfo.name is fixed; .version is the MCP SDK's release
            # (the SDK does not honor a user-supplied version kwarg).
            assert body["result"]["serverInfo"]["name"] == "vigil-mcp"
            assert "version" in body["result"]["serverInfo"]

            # initialize at /mcp (Aegis: PO uses either path) — still works
            r = await client.post(
                "/mcp", json=INITIALIZE_PAYLOAD, headers=JSONRPC_HEADERS
            )
            assert r.status_code == 200, r.text
            body = _parse_sse_or_json(r.text)
            assert body["result"]["serverInfo"]["name"] == "vigil-mcp"

            # initialize with FHIR URL + bearer but no patient_id — still 200
            r = await client.post(
                "/",
                json=INITIALIZE_PAYLOAD,
                headers={
                    **JSONRPC_HEADERS,
                    "x-fhir-server-url": "https://example.org/fhir",
                    "x-fhir-access-token": "test-bearer-token",
                },
            )
            assert r.status_code == 200, r.text
            body = _parse_sse_or_json(r.text)
            assert body["result"]["capabilities"]["experimental"]["workspace_scope"][
                "value"
            ] is True

            # initialize with patient_id (drill-down focus, NOT a gate)
            r = await client.post(
                "/",
                json=INITIALIZE_PAYLOAD,
                headers={
                    **JSONRPC_HEADERS,
                    "x-fhir-server-url": "https://example.org/fhir",
                    "x-fhir-access-token": "test-bearer-token",
                    "x-patient-id": "patient-123",
                },
            )
            assert r.status_code == 200, r.text
            body = _parse_sse_or_json(r.text)
            assert body["result"]["capabilities"]["experimental"]["workspace_scope"][
                "patient_optional"
            ] is True

            # tools/list — stateless_http=True means no session id required.
            # Pre-Wave 2: 0 tools; post-Wave 2: 14. Either is acceptable here.
            r = await client.post("/", json=TOOLS_LIST_PAYLOAD, headers=JSONRPC_HEADERS)
            assert r.status_code == 200, r.text
            body = _parse_sse_or_json(r.text)
            assert "result" in body, body
            assert "tools" in body["result"], body
            assert isinstance(body["result"]["tools"], list)


def test_healthz_reflects_signing_key_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`signing_key_loaded` follows VIGIL_SIGNING_KEY_PRIVATE in the healthz body.

    We call the route handler directly to avoid re-entering the FastMCP lifespan
    (`StreamableHTTPSessionManager` is single-use per instance). The handler is a
    pure function over env — direct invocation is the minimum useful coverage.
    """
    import asyncio  # noqa: PLC0415

    from vigil.vigil_mcp.main import healthz  # noqa: PLC0415

    monkeypatch.setenv("VIGIL_SIGNING_KEY_PRIVATE", "fake-key-for-test")
    response = asyncio.run(healthz())
    payload = json.loads(response.body.decode("utf-8"))
    assert payload["status"] == "ok"
    assert payload["signing_key_loaded"] is True

    monkeypatch.delenv("VIGIL_SIGNING_KEY_PRIVATE", raising=False)
    response = asyncio.run(healthz())
    payload = json.loads(response.body.decode("utf-8"))
    assert payload["signing_key_loaded"] is False

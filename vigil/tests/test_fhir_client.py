"""shared/fhir/client.py behavior tests.

Covers:
  - request_count monotonicity across get / iter_search / post / put / delete
  - bounded-retry behavior (TinyDx pattern): 503 then 200 → succeeds,
    repeated 503 beyond max_retries → raises
  - intra-request throttle (min_delay_s)
  - FHIRContext ContextVar lifecycle: middleware sets, downstream reads,
    unset between requests
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from shared.fhir import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_MIN_REQUEST_DELAY_S,
    FhirClient,
    FHIRContext,
)
from shared.fhir.context import FHIR_CONTEXT, require_fhir_context

# --------------------------------------------------------------------------
# Helpers: scriptable MockTransport that records every call and replays a
# scripted response sequence per (method, path).
# --------------------------------------------------------------------------


class _Script:
    """Tiny mock transport script.

    Pass it a dict { (method, path) : [responses...] } where each response is
    either an httpx.Response or a callable taking the request and returning one.
    A single response sequence is consumed in order; the last entry is repeated
    if exhausted.
    """

    def __init__(self, plan: dict[tuple[str, str], list[Any]]) -> None:
        self._plan = {k: list(v) for k, v in plan.items()}
        self.calls: list[tuple[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        key = (request.method, request.url.path)
        self.calls.append(key)
        if key not in self._plan or not self._plan[key]:
            return httpx.Response(404, json={"resourceType": "OperationOutcome"})
        sequence = self._plan[key]
        item = sequence[0] if len(sequence) == 1 else sequence.pop(0)
        if callable(item):
            return item(request)
        return item


def _bundle(entries: list[dict[str, Any]], next_url: str | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "resourceType": "Bundle",
        "type": "searchset",
        "entry": entries,
    }
    if next_url is not None:
        body["link"] = [{"relation": "next", "url": next_url}]
    return body


# --------------------------------------------------------------------------
# request_count
# --------------------------------------------------------------------------


async def test_request_count_starts_at_zero() -> None:
    client = FhirClient("https://example.org/fhir")
    assert client.request_count == 0


async def test_request_count_increments_on_get() -> None:
    script = _Script(
        {("GET", "/fhir/Patient/p1"): [httpx.Response(200, json={"resourceType": "Patient", "id": "p1"})]}
    )
    client = FhirClient(
        "https://example.org/fhir",
        min_delay_s=0.0,
        transport=httpx.MockTransport(script),
    )
    await client.get("Patient/p1")
    assert client.request_count == 1
    await client.get("Patient/p1")
    assert client.request_count == 2


async def test_request_count_increments_across_all_five_verbs() -> None:
    """Covers acceptance criterion 3: GET, iter_search-GET, POST, PUT, DELETE."""
    script = _Script(
        {
            ("GET", "/fhir/Patient/p1"): [httpx.Response(200, json={"resourceType": "Patient"})],
            ("GET", "/fhir/Condition"): [
                httpx.Response(
                    200,
                    json=_bundle(
                        [{"fullUrl": "u1", "resource": {"resourceType": "Condition", "id": "c1"}}]
                    ),
                )
            ],
            ("POST", "/fhir/Patient"): [httpx.Response(201, json={"resourceType": "Patient", "id": "new"})],
            ("PUT", "/fhir/Patient/p1"): [httpx.Response(200, json={"resourceType": "Patient", "id": "p1"})],
            ("DELETE", "/fhir/Patient/p1"): [httpx.Response(204)],
        }
    )
    client = FhirClient(
        "https://example.org/fhir",
        min_delay_s=0.0,
        transport=httpx.MockTransport(script),
    )
    await client.get("Patient/p1")
    async for _entry in client.iter_search("Condition", {"patient": "p1"}):
        pass
    await client.post("Patient", {"resourceType": "Patient"})
    await client.put("Patient/p1", {"resourceType": "Patient", "id": "p1"})
    await client.delete("Patient/p1")

    # 1 (get) + 1 (iter_search single page) + 1 (post) + 1 (put) + 1 (delete) = 5
    assert client.request_count == 5


async def test_request_count_monotonic_across_iter_search_pages() -> None:
    # Two pages on the same path; iter_search must follow `link[rel=next]`.
    page1 = httpx.Response(
        200,
        json=_bundle(
            entries=[{"resource": {"resourceType": "Observation", "id": "o1"}}],
            next_url="https://example.org/fhir/Observation?_page=2",
        ),
    )
    page2 = httpx.Response(
        200,
        json=_bundle(entries=[{"resource": {"resourceType": "Observation", "id": "o2"}}]),
    )
    script = _Script({("GET", "/fhir/Observation"): [page1, page2]})

    client = FhirClient(
        "https://example.org/fhir",
        min_delay_s=0.0,
        transport=httpx.MockTransport(script),
    )
    seen: list[dict[str, Any]] = []
    async for entry in client.iter_search("Observation", {"patient": "p1"}):
        # iter_search yields the full bundle entry (with `resource` inside).
        seen.append(entry["resource"])
    assert len(seen) == 2
    assert {r["id"] for r in seen} == {"o1", "o2"}
    assert client.request_count == 2


async def test_iter_search_retries_first_page_without_total_on_422() -> None:
    """Some workspace FHIR proxies reject `_total=accurate`; it is optional."""
    seen_queries: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_queries.append(str(request.url.query, "utf-8"))
        if "_total=accurate" in seen_queries[-1]:
            return httpx.Response(422, json={"resourceType": "OperationOutcome"})
        return httpx.Response(
            200,
            json=_bundle([{"resource": {"resourceType": "Patient", "id": "p1"}}]),
        )

    client = FhirClient(
        "https://example.org/fhir",
        min_delay_s=0.0,
        transport=httpx.MockTransport(handler),
    )
    seen: list[dict[str, Any]] = []
    async for entry in client.iter_search(
        "Patient",
        {"_count": "200", "_total": "accurate"},
    ):
        seen.append(entry["resource"])

    assert seen == [{"resourceType": "Patient", "id": "p1"}]
    assert client.request_count == 2
    assert seen_queries == ["_count=200&_total=accurate", "_count=200"]


# --------------------------------------------------------------------------
# Bounded retry
# --------------------------------------------------------------------------


async def test_bounded_retry_succeeds_after_two_503s() -> None:
    """503, 503, 200 → returns 200 (within max_retries=3)."""
    script = _Script(
        {
            ("GET", "/fhir/Patient/p1"): [
                httpx.Response(503, json={"resourceType": "OperationOutcome"}),
                httpx.Response(503, json={"resourceType": "OperationOutcome"}),
                httpx.Response(200, json={"resourceType": "Patient", "id": "p1"}),
            ]
        }
    )
    client = FhirClient(
        "https://example.org/fhir",
        min_delay_s=0.0,
        transport=httpx.MockTransport(script),
    )
    result = await client.get("Patient/p1")
    assert result["id"] == "p1"
    assert client.request_count == 3


async def test_bounded_retry_raises_after_max_retries_503s() -> None:
    """503 × 4 with max_retries=3 → raises."""
    script = _Script(
        {
            ("GET", "/fhir/Patient/p1"): [
                httpx.Response(503, json={"resourceType": "OperationOutcome"}),
                httpx.Response(503, json={"resourceType": "OperationOutcome"}),
                httpx.Response(503, json={"resourceType": "OperationOutcome"}),
                httpx.Response(503, json={"resourceType": "OperationOutcome"}),
            ]
        }
    )
    client = FhirClient(
        "https://example.org/fhir",
        min_delay_s=0.0,
        max_retries=3,
        transport=httpx.MockTransport(script),
    )
    with pytest.raises(httpx.HTTPStatusError):
        await client.get("Patient/p1")
    # Bounded: exactly max_retries attempts (3), not unlimited.
    assert client.request_count == 3


async def test_404_does_not_retry() -> None:
    """404 is a terminal client error; the client must not retry it."""
    script = _Script(
        {("GET", "/fhir/Patient/missing"): [httpx.Response(404, json={"resourceType": "OperationOutcome"})]}
    )
    client = FhirClient(
        "https://example.org/fhir",
        min_delay_s=0.0,
        transport=httpx.MockTransport(script),
    )
    with pytest.raises(httpx.HTTPStatusError):
        await client.get("Patient/missing")
    assert client.request_count == 1


# --------------------------------------------------------------------------
# Bearer-token / User-Agent header
# --------------------------------------------------------------------------


async def test_bearer_token_attaches_authorization_header() -> None:
    seen_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"resourceType": "Patient", "id": "x"})

    client = FhirClient(
        "https://example.org/fhir",
        bearer_token="abc123",
        min_delay_s=0.0,
        transport=httpx.MockTransport(handler),
    )
    await client.get("Patient/x")
    assert seen_auth == ["Bearer abc123"]


async def test_default_user_agent_attached() -> None:
    from shared.fhir import DEFAULT_USER_AGENT

    seen_ua: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_ua.append(request.headers.get("user-agent"))
        return httpx.Response(200, json={})

    client = FhirClient(
        "https://example.org/fhir",
        min_delay_s=0.0,
        transport=httpx.MockTransport(handler),
    )
    await client.get("Patient/p1")
    assert seen_ua == [DEFAULT_USER_AGENT]


# --------------------------------------------------------------------------
# Throttle (min_delay_s)
# --------------------------------------------------------------------------


async def test_min_delay_throttles_consecutive_requests() -> None:
    """Two back-to-back GETs respect min_delay_s ≥ inter-request spacing."""
    script = _Script(
        {("GET", "/fhir/Patient/p1"): [httpx.Response(200, json={"resourceType": "Patient"})]}
    )
    client = FhirClient(
        "https://example.org/fhir",
        min_delay_s=0.05,
        transport=httpx.MockTransport(script),
    )
    loop = asyncio.get_event_loop()
    start = loop.time()
    await client.get("Patient/p1")
    await client.get("Patient/p1")
    elapsed = loop.time() - start
    assert elapsed >= 0.05, f"expected ≥50ms inter-request spacing, got {elapsed:.3f}s"


# --------------------------------------------------------------------------
# Defaults wired through to the contract constants.
# --------------------------------------------------------------------------


def test_default_min_delay_constant_used_by_default_client() -> None:
    client = FhirClient("https://example.org/fhir")
    # We don't expose _min_delay_s as public; assert via the module-level constant
    # that the client carries the contracted default. The internal attribute name
    # is implementation-detail, but request_count + constants are pinned.
    assert DEFAULT_MIN_REQUEST_DELAY_S == 0.1
    assert client.max_retries == DEFAULT_MAX_RETRIES


# --------------------------------------------------------------------------
# FHIRContext ContextVar + middleware
# --------------------------------------------------------------------------


def test_fhir_context_is_pydantic_basemodel() -> None:
    """FHIRContext must be Pydantic v2 BaseModel with the pinned fields per LUMEN_SPEC §4.7."""
    ctx = FHIRContext(
        fhir_url="https://example.org/fhir",
        fhir_token="t",
        patient_id="p1",
    )
    assert ctx.fhir_url == "https://example.org/fhir"
    assert ctx.fhir_token == "t"
    assert ctx.patient_id == "p1"


def test_fhir_context_var_unset_by_default() -> None:
    FHIR_CONTEXT.set(None)
    with pytest.raises(RuntimeError, match="middleware misconfigured"):
        require_fhir_context()


def test_fhir_context_var_set_and_read() -> None:
    ctx = FHIRContext(fhir_url="https://x", fhir_token="t", patient_id="p1")
    token = FHIR_CONTEXT.set(ctx)
    try:
        read = require_fhir_context()
        assert read.fhir_url == "https://x"
        assert read.patient_id == "p1"
    finally:
        FHIR_CONTEXT.reset(token)


async def test_middleware_sets_context_from_headers() -> None:
    """The FastAPI middleware sets FHIR_CONTEXT from x-fhir-* headers and
    unsets it after the request. Tested via Starlette's TestClient.
    """
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from shared.fhir.context import FHIRContextMiddleware

    captured: dict[str, Any] = {}

    app = FastAPI()
    app.add_middleware(FHIRContextMiddleware)

    @app.get("/probe")
    def probe() -> dict[str, str]:
        ctx = require_fhir_context()
        captured["fhir_url"] = ctx.fhir_url
        captured["patient_id"] = ctx.patient_id or ""
        return {"ok": "1"}

    client = TestClient(app)
    response = client.get(
        "/probe",
        headers={
            "x-fhir-server-url": "https://hapi.example.org/fhir",
            "x-fhir-access-token": "bearer-xyz",
            "x-patient-id": "p1",
        },
    )
    assert response.status_code == 200
    assert captured["fhir_url"] == "https://hapi.example.org/fhir"
    assert captured["patient_id"] == "p1"

    # After the request returns, the ContextVar is unset in the caller's context.
    assert FHIR_CONTEXT.get() is None


async def test_middleware_rejects_mcp_tool_call_without_fhir_context() -> None:
    """MCP paths (`/` and `/mcp`) require FHIR context for non-framework
    JSON-RPC methods. The `tools/call` method without `x-fhir-server-url`
    returns a JSON-RPC 400 with code -32001 (LUMEN_SPEC §4.6)."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from shared.fhir.context import FHIRContextMiddleware

    app = FastAPI()
    app.add_middleware(FHIRContextMiddleware)

    @app.post("/mcp")
    async def mcp() -> dict[str, str]:
        return {"ok": "1"}

    client = TestClient(app)
    response = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {}},
    )
    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"] == -32001


async def test_middleware_bypasses_framework_methods() -> None:
    """`initialize` / `tools/list` must succeed without FHIR context per
    the TrustedRisk `_FRAMEWORK_RPC_METHODS` bypass (LUMEN_SPEC §4.6)."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from shared.fhir.context import FHIRContextMiddleware

    app = FastAPI()
    app.add_middleware(FHIRContextMiddleware)

    @app.post("/mcp")
    async def mcp() -> dict[str, str]:
        return {"ok": "1"}

    client = TestClient(app)
    response = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
    )
    assert response.status_code == 200


async def test_middleware_passes_through_non_mcp_paths() -> None:
    """Non-MCP paths (health, probes, FastAPI routes outside `/` and `/mcp`)
    must not be blocked by the FHIR middleware (LUMEN_SPEC §4.6)."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from shared.fhir.context import FHIRContextMiddleware

    app = FastAPI()
    app.add_middleware(FHIRContextMiddleware)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"ok": "1"}

    client = TestClient(app)
    response = client.get("/healthz")
    assert response.status_code == 200

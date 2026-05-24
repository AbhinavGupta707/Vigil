"""Tests for Vigil A2A FastAPI app + agent card (V-CODE-408)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from vigil.vigil_orchestrator.card import (
    AGENT_NAME,
    AGENT_VERSION,
    API_KEY_HEADER,
    DESCRIPTION,
    FHIR_CONTEXT_EXTENSION_URI,
    PROTOCOL_VERSION,
    SURVEILLANCE_EXTENSION_URI,
    build_agent_card,
)
from vigil.vigil_orchestrator.main import (
    DEFAULT_BASE_URL,
    ENV_API_KEY,
    ENV_BASE_URL,
    PUBLIC_PATHS,
    create_app,
    get_jsonrpc_dispatcher,
    set_jsonrpc_dispatcher,
)

API_KEY = "test-vigil-key"


@pytest.fixture
def configured_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv(ENV_API_KEY, API_KEY)
    monkeypatch.setenv(ENV_BASE_URL, "https://vigil-fly-orchestrator.fly.dev")
    yield


@pytest.fixture
def client(configured_env: None) -> Iterator[TestClient]:
    app = create_app()
    with TestClient(app) as c:
        yield c


@pytest.fixture
def unconfigured_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.delenv(ENV_API_KEY, raising=False)
    monkeypatch.delenv(ENV_BASE_URL, raising=False)
    app = create_app()
    with TestClient(app) as c:
        yield c


# --- card.py ---------------------------------------------------------------


class TestAgentCard:
    def test_static_metadata(self) -> None:
        card = build_agent_card("https://example.test")
        assert card["name"] == AGENT_NAME == "Vigil"
        assert card["description"] == DESCRIPTION
        assert card["version"] == AGENT_VERSION == "1.0.0"
        assert card["protocolVersion"] == PROTOCOL_VERSION == "1.0"
        assert card["defaultInputModes"] == ["text/plain"]
        assert card["defaultOutputModes"] == ["text/plain"]

    def test_supported_interfaces_carry_base_url(self) -> None:
        card = build_agent_card("https://example.test")
        ifaces = {i["protocolBinding"]: i for i in card["supportedInterfaces"]}
        assert "JSONRPC" in ifaces
        assert "HTTP+JSON" in ifaces
        assert ifaces["JSONRPC"]["url"] == "https://example.test/rpc"
        assert ifaces["JSONRPC"]["protocolVersion"] == "1.0"
        assert ifaces["HTTP+JSON"]["url"] == "https://example.test/a2a-http-json"
        assert ifaces["HTTP+JSON"]["protocolVersion"] == "1.0"

    def test_security_scheme_is_x_api_key_header(self) -> None:
        card = build_agent_card("https://example.test")
        scheme = card["securitySchemes"]["apiKey"]["apiKeySecurityScheme"]
        assert scheme["name"] == API_KEY_HEADER == "X-API-Key"
        assert scheme["location"] == "header"
        assert card["security"] == [{"apiKey": []}]

    def test_workspace_scope_extensions(self) -> None:
        card = build_agent_card("https://example.test")
        exts = {e["uri"]: e for e in card["capabilities"]["extensions"]}
        assert FHIR_CONTEXT_EXTENSION_URI in exts
        assert SURVEILLANCE_EXTENSION_URI in exts
        fhir = exts[FHIR_CONTEXT_EXTENSION_URI]
        assert fhir["required"] is False
        assert fhir["params"]["workspace_scope"] is True
        assert fhir["params"]["patient_optional"] is True
        # Required scopes match VIGIL_SPEC §6 (rs scopes are mandatory).
        scope_names = {s["name"]: s for s in fhir["params"]["scopes"]}
        assert scope_names["patient/Patient.rs"]["required"] is True
        assert scope_names["patient/Condition.rs"]["required"] is True
        assert scope_names["patient/MedicationRequest.rs"]["required"] is True
        surv = exts[SURVEILLANCE_EXTENSION_URI]
        assert surv["params"]["scope"] == "workspace"
        assert surv["params"]["patientOptional"] is True
        assert surv["params"]["supportsBaseline"] is True
        assert surv["params"]["ensembleMethods"] == ["poisson_z", "bocpd", "cusum"]

    def test_five_skills_with_required_fields(self) -> None:
        from vigil.vigil_orchestrator.skills import list_skill_ids

        card = build_agent_card("https://example.test")
        skill_ids = [s["id"] for s in card["skills"]]
        assert skill_ids == [
            "scan_workspace_for_emerging_clusters",
            "explain_cluster_narrative",
            "lookup_baseline",
            "verify_signed_report",
            "list_hero_scenarios",
        ]
        assert skill_ids == list_skill_ids()
        for skill in card["skills"]:
            assert isinstance(skill["name"], str) and skill["name"]
            assert isinstance(skill["description"], str) and skill["description"]
            assert isinstance(skill["tags"], list) and skill["tags"]

    def test_base_url_trailing_slash_normalized(self) -> None:
        card = build_agent_card("https://example.test/")
        assert card["url"] == "https://example.test"
        for iface in card["supportedInterfaces"]:
            assert "//rpc" not in iface["url"]
            assert "//a2a-http-json" not in iface["url"]


# --- main.py: public endpoints --------------------------------------------


class TestHealthz:
    def test_healthz_public_no_auth(self, client: TestClient) -> None:
        resp = client.get("/healthz")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["service"] == "vigil-a2a-orchestrator"
        assert body["scope"] == "workspace"

    def test_healthz_path_is_public(self) -> None:
        assert "/healthz" in PUBLIC_PATHS

    def test_healthz_works_even_without_api_key_configured(
        self, unconfigured_client: TestClient
    ) -> None:
        resp = unconfigured_client.get("/healthz")
        assert resp.status_code == 200


class TestAgentCardEndpoint:
    def test_agent_card_returns_spec_conformant_json(self, client: TestClient) -> None:
        resp = client.get("/.well-known/agent-card.json")
        assert resp.status_code == 200
        card: dict[str, Any] = resp.json()
        assert card["name"] == "Vigil"
        assert card["description"] == DESCRIPTION
        assert card["url"] == "https://vigil-fly-orchestrator.fly.dev"
        # 2 supported interfaces
        assert len(card["supportedInterfaces"]) == 2
        # 5 skills
        assert len(card["skills"]) == 5

    def test_agent_card_path_is_public(self) -> None:
        assert "/.well-known/agent-card.json" in PUBLIC_PATHS

    def test_agent_card_uses_default_base_url_when_unset(
        self, unconfigured_client: TestClient
    ) -> None:
        resp = unconfigured_client.get("/.well-known/agent-card.json")
        assert resp.status_code == 200
        assert resp.json()["url"] == DEFAULT_BASE_URL


# --- main.py: API-key middleware -------------------------------------------


class TestAPIKeyMiddleware:
    def test_rpc_without_api_key_returns_401(self, client: TestClient) -> None:
        resp = client.post("/rpc", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert resp.status_code == 401
        assert resp.json() == {"error": "invalid_api_key"}
        assert resp.headers.get("WWW-Authenticate") == API_KEY_HEADER

    def test_rpc_wrong_api_key_returns_401(self, client: TestClient) -> None:
        resp = client.post(
            "/rpc",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={API_KEY_HEADER: "wrong-key"},
        )
        assert resp.status_code == 401

    def test_rpc_unconfigured_returns_503(
        self, unconfigured_client: TestClient
    ) -> None:
        resp = unconfigured_client.post(
            "/rpc",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={API_KEY_HEADER: "anything"},
        )
        assert resp.status_code == 503
        body = resp.json()
        assert "VIGIL_A2A_API_KEY" in body["error"]

    def test_a2a_http_json_also_gated(self, client: TestClient) -> None:
        resp = client.post(
            "/a2a-http-json",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert resp.status_code == 401

    def test_valid_key_no_patient_id_still_returns_workspace_card(
        self, client: TestClient
    ) -> None:
        # Workspace-scope: a request authenticated by API key, *without*
        # X-Patient-ID, must still fetch the agent card cleanly.
        # (The card itself is on a public path; this test pins the rule
        # that authenticated requests w/o patient context are accepted.)
        resp = client.get(
            "/.well-known/agent-card.json", headers={API_KEY_HEADER: API_KEY}
        )
        assert resp.status_code == 200
        card = resp.json()
        # Patient-optional declared
        exts = {e["uri"]: e for e in card["capabilities"]["extensions"]}
        assert exts[FHIR_CONTEXT_EXTENSION_URI]["params"]["patient_optional"] is True

    def test_rpc_with_valid_key_invokes_dispatcher(self, client: TestClient) -> None:
        resp = client.post(
            "/rpc",
            json={"jsonrpc": "2.0", "id": "abc", "method": "unknown_method"},
            headers={API_KEY_HEADER: API_KEY},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["jsonrpc"] == "2.0"
        assert body["id"] == "abc"
        assert "error" in body
        assert body["error"]["code"] == -32601

    def test_rpc_sets_fhir_context_from_prompt_opinion_headers(
        self, client: TestClient
    ) -> None:
        from shared.fhir.context import FHIR_CONTEXT

        seen: dict[str, str | None] = {}

        async def _fake_dispatch(body: dict[str, Any]) -> dict[str, Any]:
            ctx = FHIR_CONTEXT.get()
            seen["method"] = str(body.get("method"))
            seen["fhir_url"] = ctx.fhir_url if ctx is not None else None
            seen["fhir_token"] = ctx.fhir_token if ctx is not None else None
            return {"jsonrpc": "2.0", "id": body.get("id"), "result": {"ok": True}}

        old = get_jsonrpc_dispatcher()
        set_jsonrpc_dispatcher(_fake_dispatch)
        try:
            resp = client.post(
                "/rpc",
                json={"jsonrpc": "2.0", "id": 7, "method": "ping"},
                headers={
                    API_KEY_HEADER: API_KEY,
                    "x-fhir-server-url": "https://po-fhir.example/baseR4/",
                    "x-fhir-access-token": "fhir-token",
                },
            )
        finally:
            set_jsonrpc_dispatcher(old)

        assert resp.status_code == 200
        assert seen == {
            "method": "ping",
            "fhir_url": "https://po-fhir.example/baseR4",
            "fhir_token": "fhir-token",
        }


# --- main.py: malformed bodies + dispatcher hook ---------------------------


class TestRequestParsing:
    def test_rpc_invalid_json_returns_400(self, client: TestClient) -> None:
        resp = client.post(
            "/rpc",
            content=b"not-json",
            headers={
                API_KEY_HEADER: API_KEY,
                "content-type": "application/json",
            },
        )
        assert resp.status_code == 400
        assert "invalid_json" in resp.json()["detail"]

    def test_rpc_array_body_rejected(self, client: TestClient) -> None:
        resp = client.post(
            "/rpc",
            json=[{"jsonrpc": "2.0", "id": 1, "method": "ping"}],
            headers={API_KEY_HEADER: API_KEY},
        )
        assert resp.status_code == 400
        assert resp.json()["detail"] == "json_body_must_be_object"


class TestDispatcherHook:
    def test_dispatcher_can_be_swapped(self, client: TestClient) -> None:
        original = get_jsonrpc_dispatcher()
        try:
            calls: list[dict[str, Any]] = []

            async def fake(body: dict[str, Any]) -> dict[str, Any]:
                calls.append(body)
                return {"jsonrpc": "2.0", "id": body.get("id"), "result": "stubbed"}

            set_jsonrpc_dispatcher(fake)
            resp = client.post(
                "/rpc",
                json={"jsonrpc": "2.0", "id": 7, "method": "ping"},
                headers={API_KEY_HEADER: API_KEY},
            )
            assert resp.status_code == 200
            assert resp.json() == {"jsonrpc": "2.0", "id": 7, "result": "stubbed"}
            assert calls == [{"jsonrpc": "2.0", "id": 7, "method": "ping"}]
        finally:
            set_jsonrpc_dispatcher(original)

    def test_default_dispatcher_returns_method_not_found(
        self, client: TestClient
    ) -> None:
        resp = client.post(
            "/a2a-http-json",
            json={"jsonrpc": "2.0", "id": "x", "method": "anything"},
            headers={API_KEY_HEADER: API_KEY},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["error"]["code"] == -32601
        assert body["error"]["message"] == "method_not_found"


class TestAppFactory:
    def test_create_app_returns_fastapi(self) -> None:
        from fastapi import FastAPI

        app = create_app()
        assert isinstance(app, FastAPI)
        assert app.title == "Vigil A2A Orchestrator"

    def test_redirect_slashes_disabled(self) -> None:
        # POST /rpc/ should not silently redirect to /rpc; the marketplace
        # client follows POST→POST poorly across redirects.
        app = create_app()
        assert app.router.redirect_slashes is False

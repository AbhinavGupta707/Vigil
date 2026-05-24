"""V-CODE-105..107 — Tests for the scan/* MCP tool wrappers.

Coverage focus:
  * Happy-path: each tool, invoked with a mocked FHIR transport, returns a
    payload matching its Pydantic output model.
  * Schema validation: each tool surfaces a Pydantic ``ValidationError``
    on out-of-bound inputs (``lookback_days = -1`` for V-CODE-105/107,
    ``min_patients = 0`` for V-CODE-106).
  * Tool registration: ``tools/list`` returns all three tool names after
    server boot.
  * HTTP round-trip: ``tools/list`` is reached via the FastMCP session
    manager driven by ``LifespanManager`` — the same single-lifespan
    pattern used by ``test_mcp_server.test_full_mcp_http_round_trip``.

FHIR is never reached on the wire; tests stub the per-request client by
monkey-patching :func:`vigil.vigil_mcp.tools.scan._client.make_scan_fhir_client`.
The patched client uses :class:`httpx.MockTransport` to serve a tiny
five-patient workspace shaped like V-CODE-101's
``test_cohort_builder.py`` fixtures.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport
from pydantic import ValidationError

import vigil.vigil_mcp.tools.scan.build_workspace_cohort as bwc_module
import vigil.vigil_mcp.tools.scan.extract_recent_events as ere_module
import vigil.vigil_mcp.tools.scan.stratify_cohort as sc_module
from shared.fhir.client import FhirClient

# --------------------------------------------------------------------------- #
# Synthetic FHIR fixtures (mirrors test_cohort_builder.py shape)
# --------------------------------------------------------------------------- #


def _rxnorm(code: str) -> dict[str, Any]:
    return {"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": code}


def _snomed(code: str) -> dict[str, Any]:
    return {"system": "http://snomed.info/sct", "code": code}


def _loinc(code: str) -> dict[str, Any]:
    return {"system": "http://loinc.org", "code": code}


_PATIENTS: list[dict[str, Any]] = [
    {"id": "p1", "gender": "female", "birthDate": "1955-06-15"},  # 70y
    {"id": "p2", "gender": "male", "birthDate": "1962-02-10"},  # 64y
    {"id": "p3", "gender": "female", "birthDate": "1948-11-01"},  # 77y
    {"id": "p4", "gender": "male", "birthDate": "1970-07-21"},  # 55y
    {"id": "p5", "gender": "male", "birthDate": "2016-03-04"},  # 10y (filtered)
]

_MEDS: dict[str, list[dict[str, Any]]] = {
    "p1": [
        {
            "medicationCodeableConcept": {"coding": [_rxnorm("11289")]},
            "authoredOn": "2025-12-01",
        }
    ],
    "p2": [
        {
            "medicationCodeableConcept": {"coding": [_rxnorm("11289")]},
            "authoredOn": "2025-12-15",
        }
    ],
    "p3": [
        {
            "medicationCodeableConcept": {"coding": [_rxnorm("11289")]},
            "authoredOn": "2025-12-20",
        },
        {
            "medicationCodeableConcept": {"coding": [_rxnorm("703")]},
            "authoredOn": "2025-12-22",
        },
    ],
    "p4": [],
    "p5": [],
}

_CONDS: dict[str, list[dict[str, Any]]] = {
    "p1": [
        {"code": {"coding": [_snomed("49436004")]}, "onsetDateTime": "2025-11-01"},
    ],
    "p2": [
        {"code": {"coding": [_snomed("38341003")]}, "onsetDateTime": "2025-09-01"},
    ],
    "p3": [
        {"code": {"coding": [_snomed("49436004")]}, "onsetDateTime": "2025-08-01"},
        {"code": {"coding": [_snomed("38341003")]}, "onsetDateTime": "2025-08-01"},
    ],
    "p4": [],
    "p5": [],
}

_OBS: dict[str, list[dict[str, Any]]] = {
    "p1": [
        {
            "code": {"coding": [_loinc("6301-6")]},
            "valueQuantity": {"value": 3.8, "unit": "ratio"},
            "effectiveDateTime": "2026-05-01T10:00:00Z",
        }
    ],
    "p2": [
        {
            "code": {"coding": [_loinc("6301-6")]},
            "valueQuantity": {"value": 2.4, "unit": "ratio"},
            "effectiveDateTime": "2026-05-01T10:00:00Z",
        }
    ],
    "p3": [
        {
            "code": {"coding": [_loinc("6301-6")]},
            "valueQuantity": {"value": 4.5, "unit": "ratio"},
            "effectiveDateTime": "2026-05-08T10:00:00Z",
        }
    ],
    "p4": [],
    "p5": [],
}


def _bundle(entries: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "resourceType": "Bundle",
        "type": "searchset",
        "total": len(entries),
        "entry": [{"resource": e} for e in entries],
    }


def _mock_handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    params = dict(request.url.params)
    if path.endswith("/Patient"):
        return httpx.Response(200, json=_bundle(list(_PATIENTS)))
    if path.endswith("/MedicationRequest"):
        return httpx.Response(200, json=_bundle(_MEDS.get(params.get("patient", ""), [])))
    if path.endswith("/Condition"):
        return httpx.Response(200, json=_bundle(_CONDS.get(params.get("patient", ""), [])))
    if path.endswith("/Observation"):
        return httpx.Response(200, json=_bundle(_OBS.get(params.get("patient", ""), [])))
    if path.endswith("/DetectedIssue"):
        return httpx.Response(200, json=_bundle([]))
    return httpx.Response(404, json={"resourceType": "OperationOutcome"})


def _make_mock_client() -> FhirClient:
    transport = httpx.MockTransport(_mock_handler)
    return FhirClient(
        "http://fake-fhir.test",
        bearer_token="t0ken",
        min_delay_s=0.0,
        transport=transport,
    )


@pytest.fixture
def cohort_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect the cohort_builder cache to a tmpdir per-test."""
    cache_path = tmp_path / "cohort_cache.parquet"
    monkeypatch.setenv("VIGIL_COHORT_CACHE", str(cache_path))
    return cache_path


@pytest.fixture
def patched_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch ``make_scan_fhir_client`` in every scan tool module to return a mock."""
    monkeypatch.setattr(
        bwc_module, "make_scan_fhir_client", _make_mock_client
    )
    monkeypatch.setattr(
        sc_module, "make_scan_fhir_client", _make_mock_client
    )
    monkeypatch.setattr(
        ere_module, "make_scan_fhir_client", _make_mock_client
    )


# --------------------------------------------------------------------------- #
# V-CODE-105 — build_workspace_cohort
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_build_workspace_cohort_happy_path(
    cohort_cache: Path, patched_clients: None
) -> None:
    payload = await bwc_module.build_workspace_cohort(lookback_days=180)
    parsed = bwc_module.BuildWorkspaceCohortOutput.model_validate(payload)
    # PatientFilter() defaults are unbounded — child p5 is NOT filtered.
    assert parsed.n_patients == 5
    assert parsed.n_active_medications == 4
    assert parsed.n_conditions == 4
    assert parsed.n_observations == 3
    assert parsed.preview.row_count == parsed.n_patients
    assert "patient_id" in parsed.preview.column_names
    assert len(parsed.preview.rows) <= 3
    assert parsed.cohort_summary_text.endswith(".")
    assert parsed.polars_path == str(cohort_cache)


@pytest.mark.asyncio
async def test_build_workspace_cohort_rejects_negative_lookback(
    cohort_cache: Path, patched_clients: None
) -> None:
    with pytest.raises(ValidationError):
        await bwc_module.build_workspace_cohort(lookback_days=-1)


@pytest.mark.asyncio
async def test_build_workspace_cohort_rejects_excessive_lookback(
    cohort_cache: Path, patched_clients: None
) -> None:
    with pytest.raises(ValidationError):
        await bwc_module.build_workspace_cohort(lookback_days=10_000)


def test_build_workspace_cohort_input_extra_forbidden() -> None:
    with pytest.raises(ValidationError):
        bwc_module.BuildWorkspaceCohortInput.model_validate(
            {"lookback_days": 30, "extra_field": "no"}
        )


# --------------------------------------------------------------------------- #
# V-CODE-106 — stratify_cohort
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_stratify_cohort_happy_path(
    cohort_cache: Path, patched_clients: None
) -> None:
    payload = await sc_module.stratify_cohort(min_patients=2)
    parsed = sc_module.StratifyCohortOutput.model_validate(payload)
    assert parsed.n_patients >= 1
    assert parsed.n_strata == len(parsed.strata)
    if parsed.strata:
        for stratum_payload in parsed.strata:
            assert stratum_payload.stratum_hash
            # Each emitted stratum carries event_condition; the wrapper does
            # not bind it (events extractor's job per V-CODE-103 contract).
            assert "event_condition" in stratum_payload.stratum


@pytest.mark.asyncio
async def test_stratify_cohort_high_threshold_returns_zero_strata(
    cohort_cache: Path, patched_clients: None
) -> None:
    payload = await sc_module.stratify_cohort(min_patients=9999)
    parsed = sc_module.StratifyCohortOutput.model_validate(payload)
    assert parsed.n_strata == 0
    assert parsed.strata == []


@pytest.mark.asyncio
async def test_stratify_cohort_rejects_min_patients_zero(
    cohort_cache: Path, patched_clients: None
) -> None:
    with pytest.raises(ValidationError):
        await sc_module.stratify_cohort(min_patients=0)


def test_stratify_cohort_input_extra_forbidden() -> None:
    with pytest.raises(ValidationError):
        sc_module.StratifyCohortInput.model_validate(
            {"min_patients": 5, "rogue": True}
        )


# --------------------------------------------------------------------------- #
# V-CODE-107 — extract_recent_events
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_extract_recent_events_unknown_hash_returns_empty(
    cohort_cache: Path, patched_clients: None
) -> None:
    payload = await ere_module.extract_recent_events(
        stratum_hash="0" * 40, lookback_days=180
    )
    parsed = ere_module.ExtractRecentEventsOutput.model_validate(payload)
    assert parsed.n_matching_patients == 0
    assert parsed.n_events == 0
    assert parsed.events == []
    assert parsed.stratum_hash == "0" * 40


@pytest.mark.asyncio
async def test_extract_recent_events_known_stratum_returns_payload(
    cohort_cache: Path, patched_clients: None
) -> None:
    # First stratify to discover a real hash, then ask for events on it.
    sc_payload = await sc_module.stratify_cohort(min_patients=2)
    parsed_sc = sc_module.StratifyCohortOutput.model_validate(sc_payload)
    if parsed_sc.n_strata == 0:
        pytest.skip("Stratifier yielded no strata for this fixture; nothing to query.")
    target_hash = parsed_sc.strata[0].stratum_hash
    payload = await ere_module.extract_recent_events(
        stratum_hash=target_hash, lookback_days=180
    )
    parsed = ere_module.ExtractRecentEventsOutput.model_validate(payload)
    assert parsed.stratum_hash == target_hash
    assert parsed.n_matching_patients >= 1
    # n_events may be 0 (no Condition codes in fixture map to event_condition)
    # but the contract is just that the payload validates.
    assert parsed.n_events == len(parsed.events)


@pytest.mark.asyncio
async def test_extract_recent_events_rejects_negative_lookback(
    cohort_cache: Path, patched_clients: None
) -> None:
    with pytest.raises(ValidationError):
        await ere_module.extract_recent_events(stratum_hash="abc", lookback_days=-1)


@pytest.mark.asyncio
async def test_extract_recent_events_rejects_empty_hash(
    cohort_cache: Path, patched_clients: None
) -> None:
    with pytest.raises(ValidationError):
        await ere_module.extract_recent_events(stratum_hash="", lookback_days=180)


def test_extract_recent_events_input_extra_forbidden() -> None:
    with pytest.raises(ValidationError):
        ere_module.ExtractRecentEventsInput.model_validate(
            {"stratum_hash": "abc", "lookback_days": 30, "x": 1}
        )


# --------------------------------------------------------------------------- #
# Tool registration / round-trip
# --------------------------------------------------------------------------- #


async def test_all_three_tools_registered_with_fastmcp() -> None:
    """The FastMCP instance returns the three scan tools from list_tools()."""
    from vigil.vigil_mcp.server import app as mcp_app  # noqa: PLC0415

    tools = await mcp_app.list_tools()
    names = {t.name for t in tools}
    assert {
        "build_workspace_cohort",
        "stratify_cohort",
        "extract_recent_events",
    }.issubset(names)


def _parse_sse_or_json(text: str) -> dict[str, Any]:
    for raw in text.splitlines():
        if raw.startswith("data:"):
            return json.loads(raw[len("data:"):].strip())
    return json.loads(text)


async def test_tools_list_round_trip_via_http() -> None:
    """End-to-end: tools/list over HTTP returns all three scan tools.

    Constructs a *fresh* FastMCP via :func:`build_server` to get a clean
    ``StreamableHTTPSessionManager`` — the SDK's session manager is
    single-use per instance, so reusing :data:`vigil.vigil_mcp.main.app`
    here would clash with ``test_mcp_server.test_full_mcp_http_round_trip``.
    Drives the fresh FastMCP's ``streamable_http_app()`` directly through
    a Starlette app so we exercise the real JSON-RPC transport end to end.
    """
    from starlette.applications import Starlette  # noqa: PLC0415
    from starlette.routing import Mount  # noqa: PLC0415

    from vigil.vigil_mcp.server import build_server  # noqa: PLC0415

    fresh_mcp = build_server()
    # Re-register the three scan tools on the fresh instance. The
    # @app.tool decorators ran at import time against the production
    # singleton; a new FastMCP starts with an empty registry, so we
    # bind the same async callables (with the same names + descriptions)
    # here. The functions themselves are unchanged.
    fresh_mcp.tool(name="build_workspace_cohort")(bwc_module.build_workspace_cohort)
    fresh_mcp.tool(name="stratify_cohort")(sc_module.stratify_cohort)
    fresh_mcp.tool(name="extract_recent_events")(ere_module.extract_recent_events)
    streamable_app = fresh_mcp.streamable_http_app()

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> Any:
        async with fresh_mcp.session_manager.run():
            yield

    test_app = Starlette(
        lifespan=lifespan,
        routes=[Mount("/", app=streamable_app)],
    )

    tools_list_payload = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/list",
        "params": {},
    }
    headers = {
        "content-type": "application/json",
        "accept": "application/json, text/event-stream",
    }
    async with LifespanManager(test_app) as manager:
        transport = ASGITransport(app=manager.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://localhost", timeout=10.0
        ) as client:
            response = await client.post("/", json=tools_list_payload, headers=headers)
            assert response.status_code == 200, response.text
            body_payload = _parse_sse_or_json(response.text)
            tool_names = {t["name"] for t in body_payload["result"]["tools"]}
            assert {
                "build_workspace_cohort",
                "stratify_cohort",
                "extract_recent_events",
            }.issubset(tool_names)

"""V-CODE-206..210 — detect MCP tool unit + integration tests.

Per tool: happy-path + schema-validation-error. Plus three integration paths:
``update_baseline`` put → get round-trip, ensemble all-three-agree (flag=True),
and ensemble one-method-fails (flag=False + disagreement_reason). Finally a
``http://localhost`` round-trip via ``asgi_lifespan.LifespanManager`` proves
the FastMCP transport surfaces all five tools (V-CODE-104 finding #4 —
DNS-rebinding protection rejects ``http://test``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from asgi_lifespan import LifespanManager
from fastapi import FastAPI
from httpx import ASGITransport
from pydantic import ValidationError
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

from vigil.vigil_core.baseline_store.sqlite_baseline import BaselineStore
from vigil.vigil_core.types import Stratum
from vigil.vigil_mcp.server import build_server
from vigil.vigil_mcp.tools.detect.compute_z_score import (
    _compute as compute_z_score_impl,
)
from vigil.vigil_mcp.tools.detect.compute_z_score import compute_z_score
from vigil.vigil_mcp.tools.detect.detect_change_point import (
    _compute as detect_change_point_impl,
)
from vigil.vigil_mcp.tools.detect.detect_change_point import detect_change_point
from vigil.vigil_mcp.tools.detect.ensemble_signal import (
    _compute as ensemble_signal_impl,
)
from vigil.vigil_mcp.tools.detect.ensemble_signal import ensemble_signal
from vigil.vigil_mcp.tools.detect.run_cusum_chart import (
    _compute as run_cusum_chart_impl,
)
from vigil.vigil_mcp.tools.detect.run_cusum_chart import run_cusum_chart
from vigil.vigil_mcp.tools.detect.update_baseline import (
    _compute as update_baseline_impl,
)
from vigil.vigil_mcp.tools.detect.update_baseline import update_baseline

JSONRPC_HEADERS: dict[str, str] = {
    "content-type": "application/json",
    "accept": "application/json, text/event-stream",
}

# A stratum_hash the three method tools share; the synthetic-Stratum
# construction puts it in ``event_condition`` so the ensemble step's
# Stratum-equality check holds.
STRATUM_HASH = "cluster-warfarin-amiodarone-bleed"


def _parse_sse_or_json(text: str) -> dict[str, Any]:
    """FastMCP streamable-HTTP returns event-stream framed JSON. Parse either."""
    for raw in text.splitlines():
        if raw.startswith("data:"):
            payload: dict[str, Any] = json.loads(raw[len("data:") :].strip())
            return payload
    return json.loads(text)


# --------------------------------------------------------------------------- #
# V-CODE-206 — compute_z_score
# --------------------------------------------------------------------------- #


def test_compute_z_score_happy_path() -> None:
    """Returns a Signal-shaped dict with method='poisson_z' + assumptions block."""
    out = compute_z_score_impl(STRATUM_HASH, observed_count=20, expected_count=4.0)
    assert out["method"] == "poisson_z"
    assert out["observed_count"] == 20
    assert out["expected_count"] == 4.0
    # z = (20 - 4) / sqrt(4) = 8.0
    assert out["z_score"] == pytest.approx(8.0, rel=1e-6)
    # method-required assumption key per Signal validator
    assert "window_days" in out["assumptions"]
    # synthetic-stratum convention: event_condition carries the input hash
    assert out["stratum"]["event_condition"] == STRATUM_HASH


def test_compute_z_score_rejects_negative_expected() -> None:
    """Schema validation: expected_count must be >= 0."""
    with pytest.raises(ValidationError):
        compute_z_score_impl(STRATUM_HASH, observed_count=10, expected_count=-1.0)


# --------------------------------------------------------------------------- #
# V-CODE-207 — detect_change_point
# --------------------------------------------------------------------------- #


def test_detect_change_point_happy_path() -> None:
    """Recent change-point: posterior on run-length<10 should hit ~1.0."""
    series = [1] * 50 + [10] * 5  # baseline burn-in, then short tail of high counts
    out = detect_change_point_impl(STRATUM_HASH, series)
    assert out["method"] == "bocpd"
    assert out["posterior"] is not None
    assert out["posterior"] > 0.95
    # method-required assumption key
    assert "hazard_rate" in out["assumptions"]
    assert out["stratum"]["event_condition"] == STRATUM_HASH


def test_detect_change_point_rejects_empty_series() -> None:
    """Schema validation: event_series must be non-empty."""
    with pytest.raises(ValidationError):
        detect_change_point_impl(STRATUM_HASH, [])


def test_detect_change_point_rejects_negative_count() -> None:
    """ValueError surfaces for negative counts even if Pydantic accepts the list."""
    with pytest.raises(ValueError):
        detect_change_point_impl(STRATUM_HASH, [1, -2, 3])


# --------------------------------------------------------------------------- #
# V-CODE-208 — run_cusum_chart
# --------------------------------------------------------------------------- #


def test_run_cusum_chart_happy_path() -> None:
    """A sustained excess over (reference + k) drives cusum_stat past the threshold."""
    series = [10] * 30  # well above reference=2.5 + k=0.5
    out = run_cusum_chart_impl(STRATUM_HASH, series, 2.5, 13.0, 0.5)
    assert out["method"] == "cusum"
    assert out["cusum_stat"] is not None
    assert out["cusum_stat"] > 13.0
    # both per-method assumption keys present per Signal validator
    assert "decision_threshold" in out["assumptions"]
    assert "k" in out["assumptions"]
    assert out["stratum"]["event_condition"] == STRATUM_HASH


def test_run_cusum_chart_rejects_zero_threshold() -> None:
    """Schema validation: decision_threshold must be > 0."""
    with pytest.raises(ValidationError):
        run_cusum_chart_impl(STRATUM_HASH, [1, 2, 3], 1.0, 0.0, 0.5)


# --------------------------------------------------------------------------- #
# V-CODE-209 — ensemble_signal
# --------------------------------------------------------------------------- #


def _build_all_agree_triple() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """All three channels far over their thresholds → flag=True case."""
    z = compute_z_score_impl(STRATUM_HASH, observed_count=30, expected_count=5.0)
    series = [1] * 50 + [10] * 5
    b = detect_change_point_impl(STRATUM_HASH, series)
    c = run_cusum_chart_impl(STRATUM_HASH, series, 2.5, 13.0, 0.5)
    return z, b, c


def test_ensemble_signal_all_three_agree_returns_flag_true() -> None:
    """Three-method gate fires when every channel crosses its threshold."""
    z, b, c = _build_all_agree_triple()
    out = ensemble_signal_impl(z, b, c)
    assert out["flag"] is True
    assert set(out["agreeing_methods"]) == {"poisson_z", "bocpd", "cusum"}
    assert out["disagreement_reason"] is None
    # single-stratum BH collapses to q = p
    assert 0.0 <= out["bh_q_value"] <= 1.0


def test_ensemble_signal_one_method_fails_returns_flag_false() -> None:
    """Flag=False + disagreement_reason names the failing method."""
    z, b, _good_cusum = _build_all_agree_triple()
    # Re-run CUSUM with a flat series so cusum_stat stays at 0 → fails gate.
    flat_series = [1] * 50
    failing_cusum = run_cusum_chart_impl(STRATUM_HASH, flat_series, 2.5, 13.0, 0.5)
    out = ensemble_signal_impl(z, b, failing_cusum)
    assert out["flag"] is False
    assert "cusum" in (out["disagreement_reason"] or "")
    assert out["ensemble_confidence"] == 0.0


def test_ensemble_signal_rejects_extra_keys() -> None:
    """Strict input model — extra keys at the boundary are a ValidationError."""
    z, b, c = _build_all_agree_triple()
    # Inject an unexpected key into the z_signal dict.
    bad = dict(z) | {"unexpected_field": "drift"}
    with pytest.raises(ValidationError):
        ensemble_signal_impl(bad, b, c)


# --------------------------------------------------------------------------- #
# V-CODE-210 — update_baseline
# --------------------------------------------------------------------------- #


def _make_isolated_store(tmp_path: Path) -> BaselineStore:
    """Per-test SQLite file so writes don't pollute the shared baseline DB."""
    db_path = tmp_path / "baselines.sqlite"
    return BaselineStore(db_path=db_path)


def test_update_baseline_happy_path(tmp_path: Path) -> None:
    """Returns the new rate and persists a row to the store."""
    store = _make_isolated_store(tmp_path)
    out = update_baseline_impl(
        stratum_hash="strat-h-1",
        drug_combination=["warfarin", "amiodarone"],
        event_condition="bleed",
        observed_count=5,
        patient_days=10_000,
        source="workspace",
        store=store,
    )
    assert out["updated"] is True
    assert out["stratum_hash"] == "strat-h-1"
    # 5 / 10000 * 1000 = 0.5
    assert out["new_rate_per_1000_patient_days"] == pytest.approx(0.5, rel=1e-6)


def test_update_baseline_rejects_zero_patient_days(tmp_path: Path) -> None:
    """patient_days must be > 0 to avoid divide-by-zero on the rate formula."""
    store = _make_isolated_store(tmp_path)
    with pytest.raises(ValidationError):
        update_baseline_impl(
            stratum_hash="strat-h-1",
            drug_combination=["warfarin"],
            event_condition="bleed",
            observed_count=5,
            patient_days=0,
            source="workspace",
            store=store,
        )


def test_update_baseline_round_trip(tmp_path: Path) -> None:
    """put → BaselineStore.get returns the same rate."""
    store = _make_isolated_store(tmp_path)
    drug_combo = ["warfarin", "amiodarone"]
    event_condition = "bleed"
    stratum = Stratum(
        drug_combination=drug_combo,
        condition_combination=None,
        age_band=None,
        sex=None,
        event_condition=event_condition,
    )
    out = update_baseline_impl(
        stratum_hash=stratum.stratum_hash,
        drug_combination=drug_combo,
        event_condition=event_condition,
        observed_count=7,
        patient_days=10_000,
        source="workspace",
        store=store,
    )
    expected_rate = out["new_rate_per_1000_patient_days"]

    fetched = store.get(stratum)
    assert fetched is not None
    assert fetched.source == "workspace"
    assert fetched.event_condition == event_condition
    assert fetched.expected_rate_per_1000_patient_days == pytest.approx(
        expected_rate, rel=1e-6
    )


def test_update_baseline_default_store_uses_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When ``store`` is not injected, BaselineStore() honors VIGIL_BASELINE_DB."""
    db_path = tmp_path / "default-store.sqlite"
    monkeypatch.setenv("VIGIL_BASELINE_DB", str(db_path))
    out = update_baseline_impl(
        stratum_hash="strat-h-default",
        drug_combination=["lisinopril"],
        event_condition="cough",
        observed_count=2,
        patient_days=1_000,
        source="workspace",
        store=None,
    )
    assert out["updated"] is True
    # Sanity: the env-pointed DB now exists.
    assert db_path.exists()


# --------------------------------------------------------------------------- #
# Full HTTP round-trip — one async function, one StreamableHTTPSessionManager
# --------------------------------------------------------------------------- #


def _build_isolated_fastapi() -> FastAPI:
    """Build a fresh FastAPI + FastMCP combo with the five detect tools.

    ``StreamableHTTPSessionManager.run()`` can only be called once per instance.
    The repo's singleton in :mod:`vigil.vigil_mcp.main` is already run by
    ``test_mcp_server.py::test_full_mcp_http_round_trip`` earlier in the
    session, so this HTTP round-trip builds its own instance via
    :func:`vigil.vigil_mcp.server.build_server` and re-registers the five
    detect tools against it via :meth:`FastMCP.add_tool`. The factory pattern
    is documented in ``vigil/vigil_mcp/main.py``'s lifespan docstring.
    """
    from collections.abc import AsyncIterator, MutableMapping
    from contextlib import asynccontextmanager

    mcp_local = build_server()
    for fn, name in (
        (compute_z_score, "compute_z_score"),
        (detect_change_point, "detect_change_point"),
        (run_cusum_chart, "run_cusum_chart"),
        (ensemble_signal, "ensemble_signal"),
        (update_baseline, "update_baseline"),
    ):
        mcp_local.add_tool(fn, name=name)

    streamable_app: ASGIApp = mcp_local.streamable_http_app()
    inner: ASGIApp = streamable_app.routes[0].app  # type: ignore[attr-defined]

    @asynccontextmanager
    async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with mcp_local.session_manager.run():
            yield

    api = FastAPI(title="vigil-mcp-test", lifespan=_lifespan)

    async def _delegate(request: Request) -> Response:
        sent: list[MutableMapping[str, Any]] = []

        async def _capture(message: MutableMapping[str, Any]) -> None:
            sent.append(message)

        scope: MutableMapping[str, Any] = dict(request.scope)
        scope["path"] = "/"
        scope["raw_path"] = b"/"
        await inner(scope, request.receive, _capture)
        start_msg = next(m for m in sent if m["type"] == "http.response.start")
        body_bytes = b"".join(
            m.get("body", b"") for m in sent if m["type"] == "http.response.body"
        )
        headers = {
            k.decode("latin-1"): v.decode("latin-1") for k, v in start_msg["headers"]
        }
        return Response(
            content=body_bytes,
            status_code=int(start_msg["status"]),
            headers=headers,
        )

    @api.post("/")
    async def root(request: Request) -> Response:
        return await _delegate(request)

    return api


async def test_full_http_round_trip_lists_detect_tools() -> None:
    """The five detect tools are visible via JSON-RPC ``tools/list``.

    Uses ``http://localhost`` because DNS-rebinding protection rejects
    ``http://test`` (V-CODE-104 finding #4). Builds an isolated FastAPI +
    FastMCP combo via :func:`_build_isolated_fastapi` so the singleton
    session manager (already consumed elsewhere in the suite) doesn't
    bottleneck this round-trip.
    """
    tools_list_payload: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }
    api = _build_isolated_fastapi()
    async with LifespanManager(api) as manager:
        transport = ASGITransport(app=manager.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://localhost", timeout=10.0
        ) as client:
            r = await client.post("/", json=tools_list_payload, headers=JSONRPC_HEADERS)
            assert r.status_code == 200, r.text
            body = _parse_sse_or_json(r.text)
            assert "result" in body
            names = {tool["name"] for tool in body["result"]["tools"]}
            assert {
                "compute_z_score",
                "detect_change_point",
                "run_cusum_chart",
                "ensemble_signal",
                "update_baseline",
            }.issubset(names)

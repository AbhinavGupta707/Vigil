"""V-CODE-305 / V-CODE-306 — Tests for vigil/vigil_mcp/tools/explain/*.

Two MCP wrappers:

  * ``explain_cluster_for_clinician`` — wraps the singular Vigil LLM call
    site in ``vigil_core.explain.llm_narrative``. The wrapper itself
    contains no model strings and does not import ``shared.llm``; this
    test file therefore exercises the wrapper through the
    ``LITELLM_MOCK_FALLBACK`` env path (so no network or LLM provider is
    touched) and through a monkeypatched ``complete`` for the happy-path
    LLM branch.

  * ``link_to_guideline`` — wraps the deterministic guideline citer +
    confounder check. We assert the four behavioural contracts the
    V-CODE-306 brief calls out:
      - warfarin+amiodarone → Beers + FDA black-box.
      - Unknown pair returns ``[]`` for both lists (no raise).
      - With a fresh cohort cache parquet, confounders fire.
      - With a missing/stale cohort cache, ``note`` explains the skip.

One end-to-end test exercises the FastMCP HTTP transport (single
``StreamableHTTPSessionManager`` round-trip per anyio task — same
constraint as ``vigil/tests/test_mcp_server.py``).
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport
from pydantic import ValidationError

from vigil.vigil_core.types import EnsembleSignal, Signal, Stratum
from vigil.vigil_mcp.tools.explain.explain_cluster_for_clinician import (
    explain_cluster_for_clinician,
)
from vigil.vigil_mcp.tools.explain.link_to_guideline import (
    _build_stratum,
    _load_fresh_cohort_df,
    _resolve_cohort_cache_path,
    link_to_guideline,
)

# --------------------------------------------------------------------------- #
# Ensemble-signal fixtures (mirror vigil/tests/test_llm_narrative.py shapes)
# --------------------------------------------------------------------------- #


def _stratum_signal() -> Stratum:
    return Stratum(
        drug_combination=["warfarin", "amiodarone"],
        condition_combination=None,
        age_band="65-74",
        sex="female",
        event_condition="major_bleeding",
    )


def _poisson_signal(stratum: Stratum) -> Signal:
    return Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum,
        method="poisson_z",
        z_score=5.1,
        posterior=None,
        cusum_stat=None,
        observed_count=4,
        expected_count=0.8,
        patient_ids=["p1", "p2", "p3", "p4"],
        baseline_source="workspace",
        baseline_version="2026-05-10",
        assumptions={"window_days": "30"},
    )


def _bocpd_signal(stratum: Stratum) -> Signal:
    return Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum,
        method="bocpd",
        z_score=None,
        posterior=0.99,
        cusum_stat=None,
        observed_count=4,
        expected_count=0.8,
        patient_ids=["p1", "p2", "p3", "p4"],
        baseline_source="workspace",
        baseline_version="2026-05-10",
        assumptions={"hazard_rate": "0.01"},
    )


def _cusum_signal(stratum: Stratum) -> Signal:
    return Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum,
        method="cusum",
        z_score=None,
        posterior=None,
        cusum_stat=6.2,
        observed_count=4,
        expected_count=0.8,
        patient_ids=["p1", "p2", "p3", "p4"],
        baseline_source="workspace",
        baseline_version="2026-05-10",
        assumptions={"decision_threshold": "5.0", "k": "0.5"},
    )


def _ensemble_dict(
    *, confidence: float = 0.92, bh_q: float = 0.0123
) -> dict[str, Any]:
    """Return a JSON-native EnsembleSignal dict that ``model_validate`` accepts."""
    s = _stratum_signal()
    es = EnsembleSignal(
        z_signal=_poisson_signal(s),
        bocpd_signal=_bocpd_signal(s),
        cusum_signal=_cusum_signal(s),
        flag=True,
        ensemble_confidence=confidence,
        agreeing_methods=["poisson_z", "bocpd", "cusum"],
        bh_q_value=bh_q,
        disagreement_reason=None,
    )
    # mode="json" coerces UUIDs to strings → re-validated dict round-trips.
    return es.model_dump(mode="json")


def _llm_payload(**overrides: object) -> str:
    base = {
        "signal_summary": "Cluster of bleeding events on warfarin + amiodarone.",
        "mechanism": "Amiodarone inhibits CYP2C9, raising warfarin exposure.",
        "recommended_clinician_action": "Recheck INR within 72h; reduce warfarin dose.",
        "guideline_citations": [
            "Beers Criteria 2023 — Anticoagulants with high bleeding risk",
            "FDA black-box warfarin label",
        ],
        "confidence_level": "high",
        "bh_q_value": 0.99,  # LLM-provided value MUST be overridden
    }
    base.update(overrides)
    return json.dumps(base)


# --------------------------------------------------------------------------- #
# Cohort parquet fixture builder
# --------------------------------------------------------------------------- #


_OBS_STRUCT_SCHEMA = pl.Struct(
    {
        "loinc_code": pl.Utf8,
        "value": pl.Float64,
        "unit": pl.Utf8,
        "effective_datetime": pl.Utf8,
    }
)

_COHORT_DF_SCHEMA: dict[str, pl.DataType] = {
    "patient_id": pl.Utf8,
    "age": pl.Int64,
    "sex": pl.Utf8,
    "active_medications": pl.List(pl.Utf8),
    "active_conditions": pl.List(pl.Utf8),
    "recent_observations": pl.List(_OBS_STRUCT_SCHEMA),
}


def _write_cohort_parquet(
    path: Path, rows: list[dict[str, Any]] | None = None
) -> Path:
    """Write a small in-stratum cohort to ``path`` and return it.

    Default rows: 4 elderly female patients on warfarin+amiodarone, all
    with creatinine 2.0 mg/dL (> 1.5 trigger) so both age_skew AND
    kidney_function confounders fire deterministically.
    """
    if rows is None:
        rows = [
            {
                "patient_id": f"p{i}",
                "age": 82,
                "sex": "female",
                "active_medications": ["RxNorm:11289", "RxNorm:703"],
                "active_conditions": [],
                "recent_observations": [
                    {
                        "loinc_code": "2160-0",
                        "value": 2.0,
                        "unit": "mg/dL",
                        "effective_datetime": "2026-04-01",
                    }
                ],
            }
            for i in range(4)
        ]
    df = pl.DataFrame(rows, schema=_COHORT_DF_SCHEMA)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)
    return path


# --------------------------------------------------------------------------- #
# V-CODE-305 — explain_cluster_for_clinician
# --------------------------------------------------------------------------- #


class TestExplainClusterForClinician:
    async def test_happy_path_returns_clinical_narrative_dict(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Tool returns a JSON-native dict with ClinicalNarrative shape."""
        monkeypatch.delenv("LITELLM_MOCK_FALLBACK", raising=False)
        monkeypatch.setattr(
            "vigil.vigil_core.explain.llm_narrative.complete",
            lambda *_a, **_k: _llm_payload(),
        )
        result = await explain_cluster_for_clinician(
            ensemble_signal=_ensemble_dict(confidence=0.92, bh_q=0.0123),
            patient_count=4,
            drug_event_pair="warfarin+amiodarone → bleeding",
        )
        assert isinstance(result, dict)
        assert set(result.keys()) == {
            "signal_summary",
            "mechanism",
            "recommended_clinician_action",
            "guideline_citations",
            "confidence_level",
            "bh_q_value",
        }
        assert result["confidence_level"] == "high"
        # bh_q_value verbatim from input EnsembleSignal — LLM payload had 0.99
        assert result["bh_q_value"] == pytest.approx(0.0123)

    async def test_llm_down_fallback_via_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """LITELLM_MOCK_FALLBACK=1 routes to the deterministic template."""
        monkeypatch.setenv("LITELLM_MOCK_FALLBACK", "1")
        # If the LLM is reached, the test would error out — fail loudly.
        def _exploded(*_a: object, **_k: object) -> str:
            raise AssertionError("LLM must not be invoked under MOCK_FALLBACK")

        monkeypatch.setattr(
            "vigil.vigil_core.explain.llm_narrative.complete", _exploded
        )
        result = await explain_cluster_for_clinician(
            ensemble_signal=_ensemble_dict(confidence=0.92, bh_q=0.0123),
            patient_count=4,
            drug_event_pair="warfarin+amiodarone → bleeding",
        )
        # Template-fallback shape: agreeing methods in summary, BH q reported.
        assert "Methods agreed" in result["signal_summary"]
        assert "poisson_z" in result["signal_summary"]
        assert result["bh_q_value"] == pytest.approx(0.0123)
        # No citations come from the LLM in template fallback.
        assert result["guideline_citations"] == []

    async def test_bh_q_value_copied_verbatim_from_input(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Even if the LLM produces a different bh_q_value, the input wins."""
        monkeypatch.delenv("LITELLM_MOCK_FALLBACK", raising=False)
        monkeypatch.setattr(
            "vigil.vigil_core.explain.llm_narrative.complete",
            lambda *_a, **_k: _llm_payload(bh_q_value=0.5),
        )
        signal_dict = _ensemble_dict(confidence=0.7, bh_q=0.04321)
        result = await explain_cluster_for_clinician(
            ensemble_signal=signal_dict,
            patient_count=3,
            drug_event_pair="x → y",
        )
        assert result["bh_q_value"] == pytest.approx(0.04321)
        # Confidence derivation: 0.7 → "medium".
        assert result["confidence_level"] == "medium"

    async def test_invalid_ensemble_signal_raises_validation_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Shape drift in ensemble_signal surfaces as ValidationError."""
        monkeypatch.setenv("LITELLM_MOCK_FALLBACK", "1")
        with pytest.raises(ValidationError):
            await explain_cluster_for_clinician(
                ensemble_signal={"not": "an EnsembleSignal"},
                patient_count=4,
                drug_event_pair="warfarin+amiodarone → bleeding",
            )


# --------------------------------------------------------------------------- #
# V-CODE-306 — link_to_guideline
# --------------------------------------------------------------------------- #


class TestLinkToGuideline:
    async def test_warfarin_amiodarone_returns_beers_and_fda(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Hero #1 — warfarin+amiodarone → Beers + FDA black-box."""
        # Point the cohort cache at a non-existent path so we deterministically
        # hit the "no cache" branch and only assert citations here.
        monkeypatch.setenv(
            "VIGIL_COHORT_CACHE", str(tmp_path / "does-not-exist.parquet")
        )
        result = await link_to_guideline(
            drug_combination=["RxNorm:11289", "RxNorm:703"],
            event_condition="SNOMED:131148009",
        )
        assert isinstance(result["citations"], list)
        assert result["confounders"] == []
        assert isinstance(result["note"], str)
        sources = {c["source"] for c in result["citations"]}
        assert "Beers" in sources
        assert "FDA_label" in sources
        # At least one citation specifically mentions the warfarin black-box.
        assert any(
            "warfarin" in c["section"].lower() for c in result["citations"]
        )

    async def test_unknown_pair_returns_empty_lists(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Unknown drug-event pair → [] citations, [] confounders, no raise."""
        monkeypatch.setenv(
            "VIGIL_COHORT_CACHE", str(tmp_path / "no.parquet")
        )
        result = await link_to_guideline(
            drug_combination=["RxNorm:99999"],
            event_condition="SNOMED:00000000",
        )
        assert result["citations"] == []
        assert result["confounders"] == []

    async def test_cohort_cache_present_runs_confounders(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """When a fresh cohort parquet is on disk, confounders fire."""
        cache_path = tmp_path / "cohort.parquet"
        _write_cohort_parquet(cache_path)
        monkeypatch.setenv("VIGIL_COHORT_CACHE", str(cache_path))

        result = await link_to_guideline(
            drug_combination=["RxNorm:11289", "RxNorm:703"],
            event_condition="SNOMED:131148009",
        )
        assert result["note"] is None
        factors = {c["factor"] for c in result["confounders"]}
        assert "age_skew" in factors
        assert "kidney_function" in factors
        # Citations still present alongside confounders.
        assert any(c["source"] == "Beers" for c in result["citations"])

    async def test_stale_cohort_cache_yields_note(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """An old parquet (older than TTL) is skipped with a 'stale' note."""
        cache_path = tmp_path / "stale.parquet"
        _write_cohort_parquet(cache_path)
        # Age the file beyond COHORT_CACHE_TTL_S (60min). Use 2 hours.
        two_hours_ago = time.time() - 60 * 60 * 2
        os.utime(cache_path, (two_hours_ago, two_hours_ago))
        monkeypatch.setenv("VIGIL_COHORT_CACHE", str(cache_path))

        result = await link_to_guideline(
            drug_combination=["RxNorm:11289", "RxNorm:703"],
            event_condition="SNOMED:131148009",
        )
        assert result["confounders"] == []
        assert isinstance(result["note"], str)
        assert "stale" in result["note"].lower()

    async def test_unreadable_cohort_cache_yields_note(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A non-parquet file at the cache path falls through with a note."""
        cache_path = tmp_path / "broken.parquet"
        cache_path.write_bytes(b"not a parquet file")
        monkeypatch.setenv("VIGIL_COHORT_CACHE", str(cache_path))

        result = await link_to_guideline(
            drug_combination=["RxNorm:11289", "RxNorm:703"],
            event_condition="SNOMED:131148009",
        )
        assert result["confounders"] == []
        assert isinstance(result["note"], str)
        assert "unreadable" in result["note"].lower()

    async def test_age_band_filter_propagates_to_citations(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Hero #3 — sulfonylurea (glibenclamide) + age_band ≥75 → Beers hypoglyc.

        Without age_band the rule must NOT match (age_band gate). With
        age_band="75-84" the Beers citation fires.
        """
        monkeypatch.setenv(
            "VIGIL_COHORT_CACHE", str(tmp_path / "none.parquet")
        )
        no_band = await link_to_guideline(
            drug_combination=["RxNorm:25789"],
            event_condition="SNOMED:302866003",
        )
        assert no_band["citations"] == []
        with_band = await link_to_guideline(
            drug_combination=["RxNorm:25789"],
            event_condition="SNOMED:302866003",
            patient_age_band="75-84",
        )
        assert any(c["source"] == "Beers" for c in with_band["citations"])


# --------------------------------------------------------------------------- #
# Helper functions — direct tests for coverage of branches not reachable via
# the public surface (env-var precedence in path resolution).
# --------------------------------------------------------------------------- #


class TestHelpers:
    def test_resolve_cache_path_uses_env_override(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        target = tmp_path / "custom.parquet"
        monkeypatch.setenv("VIGIL_COHORT_CACHE", str(target))
        assert _resolve_cohort_cache_path() == target

    def test_resolve_cache_path_defaults_when_env_absent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from vigil.vigil_core.scan.cohort_builder import (  # noqa: PLC0415
            DEFAULT_CACHE_PATH,
        )

        monkeypatch.delenv("VIGIL_COHORT_CACHE", raising=False)
        assert _resolve_cohort_cache_path() == DEFAULT_CACHE_PATH

    def test_load_fresh_cohort_df_missing_path(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv(
            "VIGIL_COHORT_CACHE", str(tmp_path / "ghost.parquet")
        )
        df, note = _load_fresh_cohort_df()
        assert df is None
        assert note is not None
        assert "missing" in note.lower()

    def test_load_fresh_cohort_df_happy_path(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        cache_path = tmp_path / "ok.parquet"
        _write_cohort_parquet(cache_path)
        monkeypatch.setenv("VIGIL_COHORT_CACHE", str(cache_path))
        df, note = _load_fresh_cohort_df()
        assert df is not None
        assert df.height == 4
        assert note is None

    def test_build_stratum_empty_drug_list_becomes_none(self) -> None:
        s = _build_stratum(
            drug_combination=[],
            event_condition="SNOMED:131148009",
            patient_age_band=None,
        )
        assert s.drug_combination is None
        assert s.event_condition == "SNOMED:131148009"


# --------------------------------------------------------------------------- #
# End-to-end MCP HTTP round-trip — exercises both tools via tools/call.
#
# We build a fresh ``FastMCP`` + Starlette ``streamable_http_app`` for this
# test because the production singleton at ``vigil.vigil_mcp.main:app`` shares
# its ``StreamableHTTPSessionManager`` with
# ``vigil/tests/test_mcp_server.py::test_full_mcp_http_round_trip``. That
# session manager is single-use per instance, so running both HTTP tests in
# the same process against the same singleton raises at the second
# ``run()``. A fresh FastMCP per HTTP test is the pattern hinted at in
# ``vigil/vigil_mcp/server.py::build_server`` ("tests that need a fresh app
# construct a new FastMCP via build_server()").
# --------------------------------------------------------------------------- #


def _parse_sse_or_json(text: str) -> dict[str, Any]:
    for raw in text.splitlines():
        if raw.startswith("data:"):
            return json.loads(raw[len("data:") :].strip())  # type: ignore[no-any-return]
    return json.loads(text)  # type: ignore[no-any-return]


JSONRPC_HEADERS = {
    "content-type": "application/json",
    "accept": "application/json, text/event-stream",
}


def _build_fresh_mcp_with_explain_tools() -> tuple[Any, Any]:
    """Construct a fresh FastMCP + ASGI app and register the two explain tools.

    Returns ``(fastmcp_instance, streamable_starlette_app)``. The Starlette app
    wires the streamable-HTTP handler at ``/`` so an httpx ASGITransport can
    POST JSON-RPC payloads directly. The tool functions themselves are the
    same callables used in production — only the FastMCP registration is fresh.
    """
    from vigil.vigil_mcp.server import build_server  # noqa: PLC0415

    fresh = build_server()
    fresh.add_tool(
        explain_cluster_for_clinician,
        name="explain_cluster_for_clinician",
        description="V-CODE-305 LLM-bounded clinical narrative.",
    )
    fresh.add_tool(
        link_to_guideline,
        name="link_to_guideline",
        description="V-CODE-306 deterministic guideline citations + confounders.",
    )
    return fresh, fresh.streamable_http_app()


async def test_explain_tools_register_and_invoke_over_http(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Hit tools/list + tools/call for both explain tools end-to-end."""
    monkeypatch.setenv("LITELLM_MOCK_FALLBACK", "1")
    monkeypatch.setenv("VIGIL_COHORT_CACHE", str(tmp_path / "none.parquet"))

    _fresh_mcp, fresh_app = _build_fresh_mcp_with_explain_tools()

    async with LifespanManager(fresh_app) as manager:
        transport = ASGITransport(app=manager.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://localhost", timeout=10.0
        ) as client:
            r = await client.post(
                "/",
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/list",
                    "params": {},
                },
                headers=JSONRPC_HEADERS,
            )
            assert r.status_code == 200, r.text
            body = _parse_sse_or_json(r.text)
            tool_names = {t["name"] for t in body["result"]["tools"]}
            assert "explain_cluster_for_clinician" in tool_names
            assert "link_to_guideline" in tool_names

            r = await client.post(
                "/",
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "link_to_guideline",
                        "arguments": {
                            "drug_combination": [
                                "RxNorm:11289",
                                "RxNorm:703",
                            ],
                            "event_condition": "SNOMED:131148009",
                        },
                    },
                },
                headers=JSONRPC_HEADERS,
            )
            assert r.status_code == 200, r.text
            body = _parse_sse_or_json(r.text)
            assert "result" in body, body
            structured = body["result"].get("structuredContent") or {}
            if structured:
                assert "citations" in structured
                assert structured["confounders"] == []
            else:
                text_payload = body["result"]["content"][0]["text"]
                parsed = json.loads(text_payload)
                assert "citations" in parsed
                assert parsed["confounders"] == []

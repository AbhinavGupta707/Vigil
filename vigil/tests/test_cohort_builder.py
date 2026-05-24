"""V-CODE-101 — Tests for vigil/vigil_core/scan/cohort_builder.py.

Mocks FHIR via httpx.MockTransport — never hits a real server. Uses a 5-patient
synthetic workspace (4 adults + 1 child) engineered so the cohort exercises:
  - patient_filter (min_age=18 drops the child)
  - active_medications (warfarin, amiodarone — RxNorm codes)
  - active_conditions (afib, hypertension — SNOMED)
  - recent_observations (INR, creatinine — LOINC)

Coverage targets: ≥80% on vigil.vigil_core.scan.cohort_builder and the
shared.fhir.client paged-GET surface it exercises.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import pytest

from shared.fhir.client import FhirClient
from vigil.vigil_core.scan.cohort_builder import (
    PatientFilter,
    build_workspace_cohort,
)
from vigil.vigil_core.types import WorkspaceCohort

# --------------------------------------------------------------------------- #
# Synthetic FHIR fixtures
# --------------------------------------------------------------------------- #


def _rxnorm(code: str, display: str) -> dict[str, Any]:
    return {
        "system": "http://www.nlm.nih.gov/research/umls/rxnorm",
        "code": code,
        "display": display,
    }


def _snomed(code: str, display: str) -> dict[str, Any]:
    return {
        "system": "http://snomed.info/sct",
        "code": code,
        "display": display,
    }


def _loinc(code: str, display: str) -> dict[str, Any]:
    return {"system": "http://loinc.org", "code": code, "display": display}


# Five patients: 4 adults exposed to varying anticoag combos, 1 child filtered.
_PATIENTS = [
    {"id": "p1", "gender": "female", "birthDate": "1955-06-15"},  # 70y, warfarin
    {"id": "p2", "gender": "male", "birthDate": "1962-02-10"},  # 64y, warfarin
    {"id": "p3", "gender": "female", "birthDate": "1948-11-01"},  # 77y, warf+amio
    {"id": "p4", "gender": "male", "birthDate": "1970-07-21"},  # 55y, control
    {"id": "p5", "gender": "male", "birthDate": "2016-03-04"},  # 10y, child
]

_MEDS: dict[str, list[dict[str, Any]]] = {
    "p1": [{"medicationCodeableConcept": {"coding": [_rxnorm("11289", "warfarin")]}}],
    "p2": [{"medicationCodeableConcept": {"coding": [_rxnorm("11289", "warfarin")]}}],
    "p3": [
        {"medicationCodeableConcept": {"coding": [_rxnorm("11289", "warfarin")]}},
        {"medicationCodeableConcept": {"coding": [_rxnorm("703", "amiodarone")]}},
    ],
    "p4": [],
    "p5": [{"medicationCodeableConcept": {"coding": [_rxnorm("1191", "aspirin")]}}],
}

_CONDS: dict[str, list[dict[str, Any]]] = {
    "p1": [{"code": {"coding": [_snomed("49436004", "atrial fibrillation")]}}],
    "p2": [{"code": {"coding": [_snomed("38341003", "hypertension")]}}],
    "p3": [
        {"code": {"coding": [_snomed("49436004", "atrial fibrillation")]}},
        {"code": {"coding": [_snomed("38341003", "hypertension")]}},
    ],
    "p4": [],
    "p5": [],
}

_OBS: dict[str, list[dict[str, Any]]] = {
    "p1": [
        {
            "code": {"coding": [_loinc("6301-6", "INR")]},
            "valueQuantity": {"value": 3.8, "unit": "ratio"},
            "effectiveDateTime": "2026-05-01T10:00:00Z",
        }
    ],
    "p2": [
        {
            "code": {"coding": [_loinc("6301-6", "INR")]},
            "valueQuantity": {"value": 2.4, "unit": "ratio"},
            "effectiveDateTime": "2026-05-01T10:00:00Z",
        }
    ],
    "p3": [
        {
            "code": {"coding": [_loinc("6301-6", "INR")]},
            "valueQuantity": {"value": 4.5, "unit": "ratio"},
            "effectiveDateTime": "2026-05-08T10:00:00Z",
        }
    ],
    "p4": [],  # control — no labs
    "p5": [],
}


def _bundle(entries: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "resourceType": "Bundle",
        "type": "searchset",
        "total": len(entries),
        "entry": [{"resource": e} for e in entries],
    }


def _make_transport(call_log: list[str]) -> httpx.MockTransport:
    """Mock transport routing /Patient, /MedicationRequest, /Condition, /Observation."""

    def handler(request: httpx.Request) -> httpx.Response:
        call_log.append(str(request.url))
        path = request.url.path
        params = dict(request.url.params)
        if path.endswith("/Patient"):
            return httpx.Response(200, json=_bundle(list(_PATIENTS)))
        if path.endswith("/MedicationRequest"):
            return httpx.Response(200, json=_bundle(_MEDS.get(params["patient"], [])))
        if path.endswith("/Condition"):
            return httpx.Response(200, json=_bundle(_CONDS.get(params["patient"], [])))
        if path.endswith("/Observation"):
            return httpx.Response(200, json=_bundle(_OBS.get(params["patient"], [])))
        return httpx.Response(404, json={"resourceType": "OperationOutcome"})

    return httpx.MockTransport(handler)


@pytest.fixture
def call_log() -> list[str]:
    return []


@pytest.fixture
def fhir_client(call_log: list[str]) -> FhirClient:
    transport = _make_transport(call_log)
    # min_delay_s=0 in tests so suite stays fast; default-constant check below.
    return FhirClient(
        "http://fake-fhir.test",
        bearer_token="t0ken",
        min_delay_s=0.0,
        transport=transport,
    )


@pytest.fixture
def cache_path(tmp_path: Path) -> Path:
    return tmp_path / "cohort_cache.parquet"


# --------------------------------------------------------------------------- #
# Build cohort — happy path
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_returns_workspace_cohort(
    fhir_client: FhirClient, cache_path: Path
) -> None:
    cohort = await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=18, max_age=None, active_only=True),
        use_cached=False,
        fhir_client=fhir_client,
        cache_path=cache_path,
    )
    assert isinstance(cohort, WorkspaceCohort)
    assert isinstance(cohort.cohort_id, uuid.UUID)
    assert cohort.n_patients == 4  # child filtered out
    assert cohort.polars_path == cache_path


@pytest.mark.asyncio
async def test_min_age_filters_child(
    fhir_client: FhirClient, cache_path: Path
) -> None:
    await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=18, max_age=None, active_only=True),
        use_cached=False,
        fhir_client=fhir_client,
        cache_path=cache_path,
    )
    df = pl.read_parquet(cache_path)
    assert "p5" not in df["patient_id"].to_list()
    assert set(df["patient_id"].to_list()) == {"p1", "p2", "p3", "p4"}


@pytest.mark.asyncio
async def test_max_age_filters_elderly(
    fhir_client: FhirClient, cache_path: Path
) -> None:
    cohort = await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=18, max_age=70, active_only=True),
        use_cached=False,
        fhir_client=fhir_client,
        cache_path=cache_path,
    )
    df = pl.read_parquet(cache_path)
    # p3 (born 1948) is 77; p1 (born 1955) is 70 — both >= 70, so max_age=70 keeps p1 only on lower end.
    # Adults remaining: p1 (70), p2 (64), p4 (55). p3 (77) dropped.
    assert "p3" not in df["patient_id"].to_list()
    assert cohort.n_patients == 3


@pytest.mark.asyncio
async def test_polars_schema(
    fhir_client: FhirClient, cache_path: Path
) -> None:
    await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=18, max_age=None, active_only=True),
        use_cached=False,
        fhir_client=fhir_client,
        cache_path=cache_path,
    )
    df = pl.read_parquet(cache_path)
    assert set(df.columns) == {
        "patient_id",
        "age",
        "sex",
        "active_medications",
        "active_conditions",
        "recent_observations",
    }
    p3_row = df.filter(pl.col("patient_id") == "p3").row(0, named=True)
    assert sorted(p3_row["active_medications"]) == ["11289", "703"]
    assert "49436004" in p3_row["active_conditions"]
    assert p3_row["sex"] == "female"


@pytest.mark.asyncio
async def test_aggregates_match_dataframe(
    fhir_client: FhirClient, cache_path: Path
) -> None:
    cohort = await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=18, max_age=None, active_only=True),
        use_cached=False,
        fhir_client=fhir_client,
        cache_path=cache_path,
    )
    # Adults: p1 (1 med, 1 cond, 1 obs), p2 (1, 1, 1), p3 (2, 2, 1), p4 (0, 0, 0)
    assert cohort.n_active_medications == 4
    assert cohort.n_conditions == 4
    assert cohort.n_observations == 3


@pytest.mark.asyncio
async def test_data_completeness_is_computed(
    fhir_client: FhirClient, cache_path: Path
) -> None:
    cohort = await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=18, max_age=None, active_only=True),
        use_cached=False,
        fhir_client=fhir_client,
        cache_path=cache_path,
    )
    # 3 of 4 adults have meds (p1, p2, p3); 3 of 4 have labs (p1, p2, p3); p4 has none.
    assert cohort.data_completeness.patients_with_medications == pytest.approx(0.75)
    assert cohort.data_completeness.patients_with_recent_labs == pytest.approx(0.75)
    assert cohort.data_completeness.median_chart_age_days >= 0


@pytest.mark.asyncio
async def test_returned_cohort_json_round_trips(
    fhir_client: FhirClient, cache_path: Path
) -> None:
    cohort = await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=18, max_age=None, active_only=True),
        use_cached=False,
        fhir_client=fhir_client,
        cache_path=cache_path,
    )
    recovered = WorkspaceCohort.model_validate_json(cohort.model_dump_json())
    assert recovered == cohort


# --------------------------------------------------------------------------- #
# Throttle + request budget
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_request_count_under_500(
    fhir_client: FhirClient, cache_path: Path, call_log: list[str]
) -> None:
    await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=18, max_age=None, active_only=True),
        use_cached=False,
        fhir_client=fhir_client,
        cache_path=cache_path,
    )
    # 1 Patient page + 3 per-patient resources × 4 kept adults = 13 GETs.
    # We filter at the patient gate (early-reject) to save sub-queries on
    # excluded patients — important for large workspaces with many out-of-
    # scope records.
    assert fhir_client.request_count == 13
    assert fhir_client.request_count < 500


@pytest.mark.asyncio
async def test_min_delay_respected(call_log: list[str], cache_path: Path) -> None:
    transport = _make_transport(call_log)
    delayed_client = FhirClient(
        "http://fake-fhir.test",
        min_delay_s=0.01,  # 10 ms — keeps tests fast
        transport=transport,
    )
    start = time.monotonic()
    await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=18, max_age=None, active_only=True),
        use_cached=False,
        fhir_client=delayed_client,
        cache_path=cache_path,
    )
    elapsed = time.monotonic() - start
    # 16 paced GETs at 10 ms each ≈ ≥ 150 ms. Allow slack.
    assert elapsed >= 0.10, f"min-delay not respected — elapsed {elapsed:.3f}s"


# --------------------------------------------------------------------------- #
# Cache behavior
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_cache_hit_skips_fhir(
    fhir_client: FhirClient, cache_path: Path, call_log: list[str]
) -> None:
    await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=18, max_age=None, active_only=True),
        use_cached=False,
        fhir_client=fhir_client,
        cache_path=cache_path,
    )
    first_count = fhir_client.request_count
    await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=18, max_age=None, active_only=True),
        use_cached=True,
        fhir_client=fhir_client,
        cache_path=cache_path,
    )
    assert fhir_client.request_count == first_count, (
        "cache hit issued additional FHIR GETs"
    )


@pytest.mark.asyncio
async def test_use_cached_false_rebuilds(
    fhir_client: FhirClient, cache_path: Path
) -> None:
    await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=18, max_age=None, active_only=True),
        use_cached=False,
        fhir_client=fhir_client,
        cache_path=cache_path,
    )
    count_after_first = fhir_client.request_count
    await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=18, max_age=None, active_only=True),
        use_cached=False,
        fhir_client=fhir_client,
        cache_path=cache_path,
    )
    assert fhir_client.request_count == count_after_first * 2


@pytest.mark.asyncio
async def test_stale_cache_rebuilds(
    fhir_client: FhirClient, cache_path: Path
) -> None:
    await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=18, max_age=None, active_only=True),
        use_cached=False,
        fhir_client=fhir_client,
        cache_path=cache_path,
    )
    count_after_first = fhir_client.request_count
    # Backdate the cache file to 65 minutes ago — older than the 60-min TTL.
    stale_mtime = time.time() - 65 * 60
    cache_path.touch()
    import os

    os.utime(cache_path, (stale_mtime, stale_mtime))
    await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=18, max_age=None, active_only=True),
        use_cached=True,
        fhir_client=fhir_client,
        cache_path=cache_path,
    )
    assert fhir_client.request_count > count_after_first


# --------------------------------------------------------------------------- #
# Patient filter — sanity edge cases
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_no_filter_includes_everyone(
    fhir_client: FhirClient, cache_path: Path
) -> None:
    cohort = await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=None, max_age=None, active_only=True),
        use_cached=False,
        fhir_client=fhir_client,
        cache_path=cache_path,
    )
    assert cohort.n_patients == 5


@pytest.mark.asyncio
async def test_empty_workspace_returns_zeros(
    cache_path: Path, call_log: list[str]
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        call_log.append(str(request.url))
        if request.url.path.endswith("/Patient"):
            return httpx.Response(200, json=_bundle([]))
        return httpx.Response(200, json=_bundle([]))

    transport = httpx.MockTransport(handler)
    client = FhirClient(
        "http://fake-fhir.test", min_delay_s=0.0, transport=transport
    )
    cohort = await build_workspace_cohort(
        lookback_days=180,
        patient_filter=PatientFilter(min_age=18, max_age=None, active_only=True),
        use_cached=False,
        fhir_client=client,
        cache_path=cache_path,
    )
    assert cohort.n_patients == 0
    assert cohort.n_active_medications == 0
    assert cohort.data_completeness.patients_with_medications == 0.0

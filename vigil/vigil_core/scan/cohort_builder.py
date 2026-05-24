"""V-CODE-101 — Workspace cohort builder.

Pages a workspace FHIR server, builds a Polars-backed cohort dataframe, and
returns a :class:`vigil.vigil_core.types.WorkspaceCohort`. The dataframe is
cached to ``cache_path`` (default ``/data/cohort_cache.parquet`` or
``$VIGIL_COHORT_CACHE``) with a 60-minute TTL.

Operational primitives (carry their assumptions per the orchestrator's
"statistical primitives carry assumptions" guardrail, extended to ops):
  * ``COHORT_CACHE_TTL_S`` — 60 min, matches Vigil spec §5.1.
  * ``FHIR_PAGE_SIZE`` — 200 patients per page (HAPI default).
  * ``OBSERVATION_PAGE_SIZE`` — 500 observations per patient page.
  * ``MAX_REQUESTS_PER_BUILD`` — 500 GETs/build, enforced via
    ``FhirClient.request_count``; guards against pathological paging.

Filter / caching notes:
  * ``min_age`` / ``max_age`` are inclusive bounds on integer age in years
    derived from ``Patient.birthDate``. ``active_only`` is informational
    today (FHIR ``Patient`` lacks a status field on most servers).
  * Cache hit = file exists AND mtime within ``COHORT_CACHE_TTL_S``.
    Invalidation on filter changes is the caller's job (use_cached=False).
"""

from __future__ import annotations

import logging
import os
import statistics
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from shared.fhir.client import FhirClient
from vigil.vigil_core.types import CohortDataCompleteness, WorkspaceCohort

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Operational primitives
# --------------------------------------------------------------------------- #

COHORT_CACHE_TTL_S: int = 60 * 60
FHIR_PAGE_SIZE: int = 200
OBSERVATION_PAGE_SIZE: int = 500
MAX_REQUESTS_PER_BUILD: int = 500
DEFAULT_CACHE_PATH: Path = Path("/data/cohort_cache.parquet")

_RXNORM_SYSTEM = "http://www.nlm.nih.gov/research/umls/rxnorm"
_SNOMED_SYSTEM = "http://snomed.info/sct"
_ICD10_SYSTEM = "http://hl7.org/fhir/sid/icd-10-cm"
_LOINC_SYSTEM = "http://loinc.org"
_VALID_SEXES = frozenset({"male", "female"})


# --------------------------------------------------------------------------- #
# Public types
# --------------------------------------------------------------------------- #


class PatientFilter(BaseModel):
    """Cohort-shaping filter applied after the Patient page is fetched."""

    model_config = ConfigDict(strict=True, extra="forbid")

    min_age: int | None = Field(default=None, ge=0, le=130)
    max_age: int | None = Field(default=None, ge=0, le=130)
    active_only: bool = True


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


async def build_workspace_cohort(
    *,
    lookback_days: int,
    patient_filter: PatientFilter,
    use_cached: bool,
    fhir_client: FhirClient,
    cache_path: Path | None = None,
) -> WorkspaceCohort:
    """Build (or load from cache) the workspace cohort dataframe.

    Returns a populated :class:`WorkspaceCohort`. Side-effect: writes the
    dataframe to ``cache_path`` (creates parent directories as needed).

    Raises ``RuntimeError`` if the FHIR client exceeds
    ``MAX_REQUESTS_PER_BUILD`` during the build — guards against runaway
    pagination loops on an unexpectedly large workspace.
    """
    effective_cache_path = _resolve_cache_path(cache_path)
    if use_cached and _cache_is_fresh(effective_cache_path):
        df = pl.read_parquet(effective_cache_path)
        logger.info("cohort cache HIT: %s (%d rows)", effective_cache_path, df.height)
        return _cohort_from_dataframe(df, effective_cache_path)

    df = await _fetch_cohort_dataframe(
        lookback_days=lookback_days,
        patient_filter=patient_filter,
        fhir_client=fhir_client,
    )
    effective_cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(effective_cache_path)
    logger.info("cohort cache WRITE: %s (%d rows)", effective_cache_path, df.height)
    return _cohort_from_dataframe(df, effective_cache_path)


# --------------------------------------------------------------------------- #
# FHIR fetch path
# --------------------------------------------------------------------------- #


async def _fetch_cohort_dataframe(
    *,
    lookback_days: int,
    patient_filter: PatientFilter,
    fhir_client: FhirClient,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    async for entry in fhir_client.iter_search(
        "Patient",
        {"_count": str(FHIR_PAGE_SIZE), "_total": "accurate"},
    ):
        resource = entry.get("resource") or {}
        if not _patient_passes_filter(resource, patient_filter):
            continue
        rows.append(await _build_patient_row(resource, lookback_days, fhir_client))
        _enforce_request_budget(fhir_client)

    return _rows_to_dataframe(rows)


async def _build_patient_row(
    patient: dict[str, Any],
    lookback_days: int,
    fhir_client: FhirClient,
) -> dict[str, Any]:
    pid = str(patient.get("id") or "")
    meds = await _collect_resources(
        fhir_client, "MedicationRequest",
        {"patient": pid, "status": "active", "_count": str(FHIR_PAGE_SIZE)},
    )
    conds = await _collect_resources(
        fhir_client, "Condition",
        {"patient": pid, "clinical-status": "active", "_count": str(FHIR_PAGE_SIZE)},
    )
    obs = await _collect_resources(
        fhir_client, "Observation",
        {
            "patient": pid,
            "date": f"gt{_lookback_iso(lookback_days)}",
            "_count": str(OBSERVATION_PAGE_SIZE),
        },
    )
    return {
        "patient_id": pid,
        "age": _age_from_birthdate(patient.get("birthDate")),
        "sex": _normalize_sex(patient.get("gender")),
        "active_medications": [c for r in meds for c in _rxnorm_codes(r)],
        "active_conditions": [c for r in conds for c in _condition_codes(r)],
        "recent_observations": [_observation_struct(r) for r in obs],
    }


async def _collect_resources(
    fhir_client: FhirClient,
    resource_type: str,
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    async for entry in fhir_client.iter_search(resource_type, params):
        res = entry.get("resource") or {}
        if res:
            out.append(res)
    return out


def _enforce_request_budget(fhir_client: FhirClient) -> None:
    if fhir_client.request_count > MAX_REQUESTS_PER_BUILD:
        raise RuntimeError(
            f"FHIR request budget exceeded: {fhir_client.request_count} "
            f"> {MAX_REQUESTS_PER_BUILD}. Aborting cohort build."
        )


# --------------------------------------------------------------------------- #
# Resource → field extractors
# --------------------------------------------------------------------------- #


def _patient_passes_filter(patient: dict[str, Any], pf: PatientFilter) -> bool:
    age = _age_from_birthdate(patient.get("birthDate"))
    if age is None:
        # Without a birthDate we have no basis for age filtering. Keep only
        # if no age bounds were requested.
        return pf.min_age is None and pf.max_age is None
    if pf.min_age is not None and age < pf.min_age:
        return False
    if pf.max_age is not None and age > pf.max_age:
        return False
    return True


def _age_from_birthdate(birthdate_iso: str | None) -> int | None:
    if not birthdate_iso:
        return None
    try:
        bd = date.fromisoformat(birthdate_iso[:10])
    except ValueError:
        return None
    today = date.today()
    return today.year - bd.year - ((today.month, today.day) < (bd.month, bd.day))


def _normalize_sex(gender: str | None) -> str:
    if gender is None:
        return "unknown"
    g = gender.strip().lower()
    return g if g in _VALID_SEXES else "unknown"


def _rxnorm_codes(med_resource: dict[str, Any]) -> list[str]:
    mcc = med_resource.get("medicationCodeableConcept") or {}
    out: list[str] = []
    for c in mcc.get("coding") or []:
        if c.get("system") == _RXNORM_SYSTEM and c.get("code"):
            out.append(str(c["code"]))
    return out


def _condition_codes(cond_resource: dict[str, Any]) -> list[str]:
    code = cond_resource.get("code") or {}
    out: list[str] = []
    for c in code.get("coding") or []:
        if c.get("system") in (_SNOMED_SYSTEM, _ICD10_SYSTEM) and c.get("code"):
            out.append(str(c["code"]))
    return out


def _observation_struct(obs: dict[str, Any]) -> dict[str, Any]:
    code = obs.get("code") or {}
    loinc = ""
    for c in code.get("coding") or []:
        if c.get("system") == _LOINC_SYSTEM and c.get("code"):
            loinc = str(c["code"])
            break
    vq = obs.get("valueQuantity") or {}
    return {
        "loinc_code": loinc,
        "value": float(vq["value"]) if isinstance(vq.get("value"), (int, float)) else None,
        "unit": str(vq.get("unit") or ""),
        "effective_datetime": str(obs.get("effectiveDateTime") or ""),
    }


def _lookback_iso(lookback_days: int) -> str:
    today = datetime.now(tz=timezone.utc).date()
    return (today - timedelta(days=lookback_days)).isoformat()


# --------------------------------------------------------------------------- #
# DataFrame ↔ cohort
# --------------------------------------------------------------------------- #


def _rows_to_dataframe(rows: list[dict[str, Any]]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(
            schema={
                "patient_id": pl.Utf8,
                "age": pl.Int64,
                "sex": pl.Utf8,
                "active_medications": pl.List(pl.Utf8),
                "active_conditions": pl.List(pl.Utf8),
                "recent_observations": pl.List(
                    pl.Struct(
                        {
                            "loinc_code": pl.Utf8,
                            "value": pl.Float64,
                            "unit": pl.Utf8,
                            "effective_datetime": pl.Utf8,
                        }
                    )
                ),
            }
        )
    return pl.DataFrame(rows)


def _cohort_from_dataframe(df: pl.DataFrame, cache_path: Path) -> WorkspaceCohort:
    n_patients = df.height
    n_meds = int(df["active_medications"].list.len().sum()) if n_patients else 0
    n_conds = int(df["active_conditions"].list.len().sum()) if n_patients else 0
    n_obs = int(df["recent_observations"].list.len().sum()) if n_patients else 0
    return WorkspaceCohort(
        cohort_id=uuid.uuid4(),
        n_patients=n_patients,
        n_active_medications=n_meds,
        n_conditions=n_conds,
        n_observations=n_obs,
        snapshot_timestamp=datetime.now(tz=timezone.utc),
        cohort_summary_text=_cohort_summary_text(df),
        data_completeness=_data_completeness(df),
        polars_path=cache_path,
    )


def _data_completeness(df: pl.DataFrame) -> CohortDataCompleteness:
    n = df.height
    if n == 0:
        return CohortDataCompleteness(
            patients_with_medications=0.0,
            patients_with_recent_labs=0.0,
            median_chart_age_days=0,
        )
    with_meds = int((df["active_medications"].list.len() > 0).sum())
    with_labs = int((df["recent_observations"].list.len() > 0).sum())
    return CohortDataCompleteness(
        patients_with_medications=with_meds / n,
        patients_with_recent_labs=with_labs / n,
        median_chart_age_days=_median_chart_age_days(df),
    )


def _median_chart_age_days(df: pl.DataFrame) -> int:
    today = datetime.now(tz=timezone.utc).date()
    per_patient_days: list[int] = []
    for row in df.iter_rows(named=True):
        obs = row.get("recent_observations") or []
        latest = _latest_observation_date(obs)
        if latest is None:
            continue
        per_patient_days.append((today - latest).days)
    return int(statistics.median(per_patient_days)) if per_patient_days else 0


def _latest_observation_date(obs_list: list[dict[str, Any]]) -> date | None:
    latest: date | None = None
    for o in obs_list:
        eff = (o or {}).get("effective_datetime") or ""
        if not eff:
            continue
        try:
            d = date.fromisoformat(eff[:10])
        except ValueError:
            continue
        if latest is None or d > latest:
            latest = d
    return latest


def _cohort_summary_text(df: pl.DataFrame) -> str:
    if df.height == 0:
        return "0 patients in workspace cohort."
    n = df.height
    n_with_meds = int((df["active_medications"].list.len() > 0).sum())
    return (
        f"{n} patient{'s' if n != 1 else ''} in workspace cohort; "
        f"{n_with_meds} on active medication{'s' if n_with_meds != 1 else ''}."
    )


# --------------------------------------------------------------------------- #
# Cache helpers
# --------------------------------------------------------------------------- #


def _resolve_cache_path(arg: Path | None) -> Path:
    if arg is not None:
        return arg
    env_path = os.environ.get("VIGIL_COHORT_CACHE")
    return Path(env_path) if env_path else DEFAULT_CACHE_PATH


def _cache_is_fresh(path: Path) -> bool:
    if not path.exists():
        return False
    age_s = time.time() - path.stat().st_mtime
    return age_s < COHORT_CACHE_TTL_S


__all__ = [
    "COHORT_CACHE_TTL_S",
    "DEFAULT_CACHE_PATH",
    "FHIR_PAGE_SIZE",
    "MAX_REQUESTS_PER_BUILD",
    "OBSERVATION_PAGE_SIZE",
    "PatientFilter",
    "build_workspace_cohort",
]

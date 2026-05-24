"""Build extractor-compatible event frames from FHIR resources.

V-CODE-103's ``extract_events`` needs timestamp-bearing medication,
condition, observation, and DetectedIssue records. The lightweight cohort
cache keeps only active code lists plus recent observations, so live callers
hydrate this richer frame for the matching patients immediately before event
extraction.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from shared.fhir.client import FhirClient
from vigil.vigil_core.scan.cohort_builder import FHIR_PAGE_SIZE, OBSERVATION_PAGE_SIZE

_RXNORM_SYSTEM = "http://www.nlm.nih.gov/research/umls/rxnorm"
_SNOMED_SYSTEM = "http://snomed.info/sct"
_ICD10_SYSTEM = "http://hl7.org/fhir/sid/icd-10-cm"

EVENT_COHORT_SCHEMA: dict[str, Any] = {
    "patient_id": pl.Utf8,
    "age": pl.Int64,
    "sex": pl.Utf8,
    "medication_exposures": pl.List(
        pl.Struct({"rxnorm_code": pl.Utf8, "authored_on": pl.Utf8})
    ),
    "recent_conditions": pl.List(
        pl.Struct(
            {"snomed_code": pl.Utf8, "icd10_code": pl.Utf8, "onset_datetime": pl.Utf8}
        )
    ),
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
    "detected_issues": pl.List(
        pl.Struct({"code": pl.Utf8, "identified_datetime": pl.Utf8, "severity": pl.Utf8})
    ),
}


async def collect_resources(
    client: FhirClient, resource_type: str, params: dict[str, Any]
) -> list[dict[str, Any]]:
    """Page a FHIR search and return resource bodies."""
    out: list[dict[str, Any]] = []
    async for entry in client.iter_search(resource_type, params):
        res = entry.get("resource") or {}
        if res:
            out.append(res)
    return out


def empty_event_cohort() -> pl.DataFrame:
    return pl.DataFrame(schema=EVENT_COHORT_SCHEMA)


async def build_event_frame_for_patients(
    cohort_df: pl.DataFrame, patient_ids: set[str], client: FhirClient
) -> pl.DataFrame:
    """Hydrate the V-CODE-103 event-extractor frame for selected patients."""
    rows: list[dict[str, Any]] = []
    for raw_row in cohort_df.iter_rows(named=True):
        if str(raw_row["patient_id"]) in patient_ids:
            rows.append(await build_event_row(raw_row, client))
    if not rows:
        return empty_event_cohort()
    return pl.DataFrame(rows, schema=EVENT_COHORT_SCHEMA)


async def build_event_row(
    cohort_row: dict[str, Any], client: FhirClient
) -> dict[str, Any]:
    """Fetch timestamp-bearing FHIR resources for one cohort patient."""
    pid = str(cohort_row["patient_id"])
    meds = await collect_resources(
        client,
        "MedicationRequest",
        {"patient": pid, "status": "active", "_count": str(FHIR_PAGE_SIZE)},
    )
    conds = await collect_resources(
        client,
        "Condition",
        {"patient": pid, "clinical-status": "active", "_count": str(FHIR_PAGE_SIZE)},
    )
    issues = await collect_resources(
        client,
        "DetectedIssue",
        {"patient": pid, "_count": str(OBSERVATION_PAGE_SIZE)},
    )
    return {
        "patient_id": pid,
        "age": int(cohort_row["age"]) if cohort_row.get("age") is not None else None,
        "sex": str(cohort_row.get("sex") or "unknown"),
        "medication_exposures": med_exposures(meds),
        "recent_conditions": condition_records(conds),
        "recent_observations": observations_from_cohort_row(cohort_row),
        "detected_issues": detected_issue_records(issues),
    }


def med_exposures(meds: list[dict[str, Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for med in meds:
        codes = _coding_codes(med.get("medicationCodeableConcept"), _RXNORM_SYSTEM)
        authored = str(med.get("authoredOn") or "")
        for code in codes:
            out.append({"rxnorm_code": code, "authored_on": authored})
    return out


def condition_records(conds: list[dict[str, Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for cond in conds:
        snomed = _coding_codes(cond.get("code"), _SNOMED_SYSTEM)
        icd10 = _coding_codes(cond.get("code"), _ICD10_SYSTEM)
        onset = str(cond.get("onsetDateTime") or "")
        for code in snomed:
            out.append({"snomed_code": code, "icd10_code": "", "onset_datetime": onset})
        for code in icd10:
            out.append({"snomed_code": "", "icd10_code": code, "onset_datetime": onset})
    return out


def detected_issue_records(issues: list[dict[str, Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for di in issues:
        code = ""
        for c in (di.get("code") or {}).get("coding") or []:
            if c.get("code"):
                code = str(c["code"])
                break
        out.append(
            {
                "code": code,
                "identified_datetime": str(di.get("identifiedDateTime") or ""),
                "severity": str(di.get("severity") or "moderate"),
            }
        )
    return out


def observations_from_cohort_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    """V-CODE-101's cohort row already carries observations in events.py shape."""
    out: list[dict[str, Any]] = []
    for obs in row.get("recent_observations") or []:
        if not obs:
            continue
        out.append(
            {
                "loinc_code": str(obs.get("loinc_code") or ""),
                "value": float(obs["value"]) if obs.get("value") is not None else None,
                "unit": str(obs.get("unit") or ""),
                "effective_datetime": str(obs.get("effective_datetime") or ""),
            }
        )
    return out


def _coding_codes(coding_block: dict[str, Any] | None, system: str) -> list[str]:
    out: list[str] = []
    for c in (coding_block or {}).get("coding") or []:
        if c.get("system") == system and c.get("code"):
            out.append(str(c["code"]))
    return out


__all__ = [
    "EVENT_COHORT_SCHEMA",
    "build_event_frame_for_patients",
    "build_event_row",
    "collect_resources",
    "condition_records",
    "detected_issue_records",
    "empty_event_cohort",
    "med_exposures",
    "observations_from_cohort_row",
]

"""V-CODE-103 — Per-stratum event extractor.

Pulls adverse-outcome ("event") rows from a workspace cohort for one
:class:`Stratum`. Three source channels — :class:`Condition` resources
mapped to ``stratum.event_condition``, :class:`Observation` resources
clearing a threshold rule, and :class:`DetectedIssue` resources — each
gated by a time window anchored on patient-specific exposure.

Acceptance contract (VIGIL_IMPLEMENTATION_PLAN.md V-CODE-103):
  * Exposure date = ``max(authored_on)`` over the stratum's
    ``drug_combination``. Patients missing any required drug are unexposed.
  * In-window iff ``exposure_date <= event_date <= exposure_date + window_days``.
  * Output columns: ``patient_id, event_type, event_date, severity,
    source_resource_type``.

Required cohort schema (super-set of V-CODE-101's cohort frame; integration
with the live cohort builder is the V-CODE-105/107 wrapper's job)::

    patient_id: Utf8
    medication_exposures:  List[Struct{rxnorm_code, authored_on}]
    recent_conditions:     List[Struct{snomed_code, icd10_code,
                                       onset_datetime}]
    recent_observations:   List[Struct{loinc_code, value, unit,
                                       effective_datetime}]
    detected_issues:       List[Struct{code, identified_datetime, severity}]

Operational primitives carry their assumptions (orchestrator guardrail):
see :data:`THRESHOLDS` for clinical sources behind each cutoff.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

import polars as pl

from vigil.vigil_core.types import Stratum

# --------------------------------------------------------------------------- #
# Operational primitives — thresholds carry clinical sources.
# --------------------------------------------------------------------------- #

THRESHOLDS: dict[str, float] = {
    # KDIGO AKI 2023: serum creatinine ≥ 1.5× recent baseline.
    "aki_creatinine_multiplier": 1.5,
    # NICE NG28 severe-hypoglycaemia plasma glucose cutoff.
    "hypoglycaemia_glucose_mmol_per_L": 3.0,
    # NIH LiverTox / BSG: ALT > 3× ULN signals drug-induced liver injury.
    # ULN reference for adult serum ALT ≈ 40 U/L.
    "lft_alt_multiplier_of_uln": 3.0,
    "lft_alt_uln_u_per_L": 40.0,
}

_OUT_SCHEMA: dict[str, Any] = {
    "patient_id": pl.Utf8,
    "event_type": pl.Utf8,
    "event_date": pl.Date,
    "severity": pl.Utf8,
    "source_resource_type": pl.Utf8,
}

# Dedup precedence — higher source wins for the same (patient, type, date).
_SOURCE_PRECEDENCE: dict[str, int] = {"Condition": 3, "Observation": 2, "DetectedIssue": 1}

# Condition code → event_type taxonomy. Covers the four demo clusters;
# extend by registering more codes (SNOMED + ICD-10 share one map).
_CONDITION_CODE_TO_EVENT: dict[str, str] = {
    "74474003": "bleeding",
    "131148009": "bleeding",
    "274100004": "bleeding",
    "K92.2": "bleeding",
    "I61.9": "bleeding",
    "14669001": "AKI",
    "N17.9": "AKI",
    "271327008": "hypoglycaemia",
    "302866003": "hypoglycaemia",
    "E16.2": "hypoglycaemia",
    "197321007": "LFT_elevation",
    "K71.6": "LFT_elevation",
}

_LOINC_CREATININE = "2160-0"
_LOINC_GLUCOSE = "2345-7"
_LOINC_ALT = "1742-6"


# --------------------------------------------------------------------------- #
# Observation rules — one row per event_condition. ``predicate`` returns a
# (matched, severity) pair given (value, baseline, thresholds).
# --------------------------------------------------------------------------- #


def _aki_predicate(
    value: float, baseline: float, t: dict[str, float]
) -> tuple[bool, str]:
    if baseline <= 0:
        return False, "moderate"
    if value < t["aki_creatinine_multiplier"] * baseline:
        return False, "moderate"
    return True, ("severe" if value >= 2.0 * baseline else "moderate")


def _hypo_predicate(
    value: float, _baseline: float, t: dict[str, float]
) -> tuple[bool, str]:
    if value >= t["hypoglycaemia_glucose_mmol_per_L"]:
        return False, "moderate"
    return True, ("severe" if value < 2.5 else "moderate")


def _lft_predicate(
    value: float, _baseline: float, t: dict[str, float]
) -> tuple[bool, str]:
    uln = t["lft_alt_uln_u_per_L"]
    cutoff = t["lft_alt_multiplier_of_uln"] * uln
    if value <= cutoff:
        return False, "moderate"
    return True, ("severe" if value > 5.0 * uln else "moderate")


_ObsRule = tuple[str, Callable[[list[float]], float], Callable[[float, float, dict[str, float]], tuple[bool, str]]]

_OBSERVATION_RULES: dict[str, _ObsRule] = {
    "AKI": (_LOINC_CREATININE, lambda vals: min(vals), _aki_predicate),
    "hypoglycaemia": (_LOINC_GLUCOSE, lambda vals: 0.0, _hypo_predicate),
    "LFT_elevation": (_LOINC_ALT, lambda vals: 0.0, _lft_predicate),
}


# --------------------------------------------------------------------------- #
# Public entrypoint
# --------------------------------------------------------------------------- #


def extract_events(
    cohort_df: pl.DataFrame,
    stratum: Stratum,
    window_days: int,
    observation_thresholds: dict[str, float] | None = None,
) -> pl.DataFrame:
    """Extract events for one stratum from ``cohort_df``.

    Returns a Polars DataFrame ``[patient_id, event_type, event_date,
    severity, source_resource_type]``; correctly-typed empty frame if no
    events match.
    """
    thresholds = {**THRESHOLDS, **(observation_thresholds or {})}
    if cohort_df.height == 0:
        return pl.DataFrame(schema=_OUT_SCHEMA)

    rows: list[dict[str, Any]] = []
    for patient in cohort_df.iter_rows(named=True):
        if not _patient_matches_demographics(patient, stratum):
            continue
        exposure_date = _exposure_date(patient, stratum)
        if exposure_date is None:
            continue
        window_end = exposure_date + timedelta(days=window_days)
        rows.extend(_condition_events(patient, stratum, exposure_date, window_end))
        rows.extend(
            _observation_events(patient, stratum, exposure_date, window_end, thresholds)
        )
        rows.extend(_detected_issue_events(patient, stratum, exposure_date, window_end))

    return _to_dataframe(_dedupe(rows))


# --------------------------------------------------------------------------- #
# Exposure + stratum membership
# --------------------------------------------------------------------------- #


def _exposure_date(patient: dict[str, Any], stratum: Stratum) -> date | None:
    required = stratum.drug_combination or []
    if not required:
        return None
    by_code: dict[str, date] = {}
    for entry in patient.get("medication_exposures") or []:
        rx = (entry or {}).get("rxnorm_code") or ""
        if rx not in required:
            continue
        d = _parse_date((entry or {}).get("authored_on"))
        if d is None:
            continue
        if rx not in by_code or d > by_code[rx]:
            by_code[rx] = d
    if any(rx not in by_code for rx in required):
        return None
    return max(by_code.values())


def _patient_matches_demographics(patient: dict[str, Any], stratum: Stratum) -> bool:
    if stratum.sex and stratum.sex != "unknown":
        if str(patient.get("sex") or "unknown") != stratum.sex:
            return False
    if stratum.age_band:
        age = patient.get("age")
        if age is None or not _age_in_band(int(age), stratum.age_band):
            return False
    required_conds = stratum.condition_combination or []
    if required_conds:
        held: set[str] = set()
        for c in patient.get("recent_conditions") or []:
            held.add((c or {}).get("snomed_code") or "")
            held.add((c or {}).get("icd10_code") or "")
        if any(rc not in held for rc in required_conds):
            return False
    return True


def _age_in_band(age: int, band: str) -> bool:
    b = band.strip()
    if b.endswith("+"):
        try:
            return age >= int(b[:-1])
        except ValueError:
            return True
    if "-" in b:
        try:
            lo_s, hi_s = b.split("-", 1)
            return int(lo_s) <= age <= int(hi_s)
        except ValueError:
            return True
    return True


# --------------------------------------------------------------------------- #
# Source-specific extractors
# --------------------------------------------------------------------------- #


def _condition_events(
    patient: dict[str, Any],
    stratum: Stratum,
    exposure_date: date,
    window_end: date,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for cond in patient.get("recent_conditions") or []:
        cond = cond or {}
        event_type = _condition_event_type(cond)
        direct_codes = _condition_codes(cond)
        if event_type != stratum.event_condition and stratum.event_condition not in direct_codes:
            continue
        onset = _parse_date(cond.get("onset_datetime"))
        if onset is None or not _in_window(onset, exposure_date, window_end):
            continue
        out.append(
            {
                "patient_id": str(patient["patient_id"]),
                "event_type": event_type or stratum.event_condition,
                "event_date": onset,
                "severity": "moderate",
                "source_resource_type": "Condition",
            }
        )
    return out


def _condition_codes(cond: dict[str, Any]) -> set[str]:
    return {
        str(code)
        for code in (cond.get("snomed_code"), cond.get("icd10_code"))
        if code
    }


def _condition_event_type(cond: dict[str, Any]) -> str | None:
    for key in (cond.get("snomed_code"), cond.get("icd10_code")):
        if not key:
            continue
        mapped = _CONDITION_CODE_TO_EVENT.get(str(key))
        if mapped:
            return mapped
    return None


def _observation_events(
    patient: dict[str, Any],
    stratum: Stratum,
    exposure_date: date,
    window_end: date,
    thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    rule = _OBSERVATION_RULES.get(stratum.event_condition)
    if rule is None:
        return []
    loinc, baseline_fn, predicate = rule
    obs_list = patient.get("recent_observations") or []
    relevant = [o for o in obs_list if (o or {}).get("loinc_code") == loinc]
    if not relevant:
        return []
    values = [float(o["value"]) for o in relevant if o.get("value") is not None]
    if not values:
        return []
    baseline = baseline_fn(values)
    out: list[dict[str, Any]] = []
    for o in relevant:
        val = o.get("value")
        eff = _parse_date(o.get("effective_datetime"))
        if val is None or eff is None or not _in_window(eff, exposure_date, window_end):
            continue
        matched, severity = predicate(float(val), baseline, thresholds)
        if not matched:
            continue
        out.append(
            {
                "patient_id": str(patient["patient_id"]),
                "event_type": stratum.event_condition,
                "event_date": eff,
                "severity": severity,
                "source_resource_type": "Observation",
            }
        )
    return out


def _detected_issue_events(
    patient: dict[str, Any],
    stratum: Stratum,
    exposure_date: date,
    window_end: date,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for di in patient.get("detected_issues") or []:
        di = di or {}
        if (di.get("code") or "") != stratum.event_condition:
            continue
        when = _parse_date(di.get("identified_datetime"))
        if when is None or not _in_window(when, exposure_date, window_end):
            continue
        out.append(
            {
                "patient_id": str(patient["patient_id"]),
                "event_type": stratum.event_condition,
                "event_date": when,
                "severity": str(di.get("severity") or "moderate"),
                "source_resource_type": "DetectedIssue",
            }
        )
    return out


# --------------------------------------------------------------------------- #
# Dedup + framing + time helpers
# --------------------------------------------------------------------------- #


def _dedupe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse (patient_id, event_type, event_date) collisions to one row,
    keeping the highest-precedence source (Condition > Observation > DetectedIssue)."""
    by_key: dict[tuple[str, str, date], dict[str, Any]] = {}
    for r in rows:
        key = (r["patient_id"], r["event_type"], r["event_date"])
        prev = by_key.get(key)
        if prev is None or _SOURCE_PRECEDENCE[r["source_resource_type"]] > _SOURCE_PRECEDENCE[
            prev["source_resource_type"]
        ]:
            by_key[key] = r
    return list(by_key.values())


def _to_dataframe(rows: list[dict[str, Any]]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(schema=_OUT_SCHEMA)
    return pl.DataFrame(rows, schema=_OUT_SCHEMA)


def _in_window(event_date: date, exposure_date: date, window_end: date) -> bool:
    return exposure_date <= event_date <= window_end


def _parse_date(value: Any) -> date | None:
    if value is None:
        return None
    s = str(value)
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


__all__ = [
    "THRESHOLDS",
    "extract_events",
]

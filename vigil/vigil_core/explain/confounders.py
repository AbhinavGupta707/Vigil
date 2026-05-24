"""V-CODE-304 — Deterministic confounder check for confirmed Vigil clusters.

PURE CODE, NO LLM. Per VIGIL_IMPLEMENTATION_PLAN V-CODE-304, walks a
cohort dataframe restricted to the in-stratum patients and reports
known confounders that might explain a signal away. Each rule fires
deterministically; the LLM narrative consumer is then expected to
acknowledge each one in the recommended-action text.

Three checks (P3-explain-B brief):

  (a) age_skew         — > 70% of in-stratum patients are ≥ 75 yo.
                         severity = "moderate".
  (b) kidney_function  — recent_observations LOINC 2160-0 (creatinine,
                         mg/dL) > 1.5 × baseline (assumed ULN of
                         1.0 mg/dL → trigger > 1.5 mg/dL) in ≥ 30%
                         of in-stratum patients. severity = "major".
  (c) beers_concomitant — any in-stratum patient also on a high-risk
                         Beers-flagged medication NOT already in the
                         stratum drug-set. severity = "minor", reported
                         once per the in-stratum cohort with the count
                         of affected patients (per the brief: "minor
                         per affected patient" — surfaced via
                         n_patients_affected).

Returns [] if cohort_df is empty OR no patient matches the stratum;
never raises on shape-conformant input.

Stratum membership is determined here (rather than reusing
`vigil.vigil_core.scan.strata.patient_ids_in_stratum`) so this module
stays import-cycle-free under the explain/ package boundary and so the
confounder check can be exercised without needing the full scan engine
fixture set.
"""

from __future__ import annotations

from typing import Any, Iterable, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from vigil.vigil_core.types import Stratum

# --------------------------------------------------------------------------- #
# Confounder model
# --------------------------------------------------------------------------- #


_STRICT = ConfigDict(strict=True, extra="forbid")

ConfounderSeverity = Literal["minor", "moderate", "major"]


class Confounder(BaseModel):
    """One named confounder that might attenuate a signal's interpretation."""

    model_config = _STRICT

    factor: str
    severity: ConfounderSeverity
    description: str
    n_patients_affected: int = Field(ge=0)


# --------------------------------------------------------------------------- #
# Rule constants (single source of truth — easy to expand later)
# --------------------------------------------------------------------------- #


_AGE_THRESHOLD_YEARS = 75
_AGE_FRACTION_TRIGGER = 0.70

_LOINC_CREATININE = "LOINC:2160-0"
_LOINC_CREATININE_BARE = "2160-0"
_CREATININE_BASELINE_MG_DL = 1.0  # adult upper-limit-of-normal proxy
_CREATININE_TRIGGER_MULTIPLIER = 1.5
_CREATININE_FRACTION_TRIGGER = 0.30

# Beers Criteria 2023 high-risk RxNorm codes (curated subset; the table
# is intentionally small and additive — extending it does not change
# the rule, only the recall).
BEERS_HIGH_RISK_RXNORM_CODES: frozenset[str] = frozenset(
    {
        "RxNorm:3498",  # diphenhydramine (anticholinergic)
        "RxNorm:704",  # amitriptyline (TCA, anticholinergic)
        "RxNorm:8745",  # promethazine
        "RxNorm:3322",  # diazepam (long-acting benzodiazepine)
        "RxNorm:25789",  # glibenclamide / glyburide (long-acting sulfonylurea)
        "RxNorm:5781",  # indomethacin (NSAID — long-term avoidance)
        "RxNorm:6691",  # megestrol
    }
)


# --------------------------------------------------------------------------- #
# Stratum membership — minimal, reuse-free
# --------------------------------------------------------------------------- #


_AGE_BAND_BOUNDS: dict[str, tuple[int, int]] = {
    "0-17": (0, 17),
    "18-44": (18, 44),
    "45-54": (45, 54),
    "55-64": (55, 64),
    "65-74": (65, 74),
    "75-84": (75, 84),
    "85-94": (85, 94),
    "≥75": (75, 130),
    "75+": (75, 130),
}


def _row_in_stratum(row: dict[str, Any], stratum: Stratum) -> bool:
    drugs = row.get("active_medications") or []
    if stratum.drug_combination:
        drug_set = set(drugs)
        if not all(d in drug_set for d in stratum.drug_combination):
            return False
    conds = row.get("active_conditions") or []
    if stratum.condition_combination:
        cond_set = set(conds)
        if not all(c in cond_set for c in stratum.condition_combination):
            return False
    if stratum.age_band is not None:
        bounds = _AGE_BAND_BOUNDS.get(stratum.age_band)
        age = row.get("age")
        if bounds is None or age is None:
            return False
        lo, hi = bounds
        if not (lo <= int(age) <= hi):
            return False
    if stratum.sex is not None and (row.get("sex") or "unknown") != stratum.sex:
        return False
    return True


def _in_stratum_rows(
    cohort_df: pl.DataFrame, stratum: Stratum
) -> list[dict[str, Any]]:
    if cohort_df.is_empty():
        return []
    return [
        row
        for row in cohort_df.iter_rows(named=True)
        if _row_in_stratum(row, stratum)
    ]


# --------------------------------------------------------------------------- #
# Per-rule helpers
# --------------------------------------------------------------------------- #


def _check_age_skew(rows: list[dict[str, Any]]) -> Confounder | None:
    elderly = [r for r in rows if (r.get("age") or 0) >= _AGE_THRESHOLD_YEARS]
    if not rows or len(elderly) / len(rows) <= _AGE_FRACTION_TRIGGER:
        return None
    return Confounder(
        factor="age_skew",
        severity="moderate",
        description=(
            f"{len(elderly)} of {len(rows)} in-stratum patients are "
            f"≥{_AGE_THRESHOLD_YEARS} yo (>"
            f"{int(_AGE_FRACTION_TRIGGER * 100)}% threshold)."
        ),
        n_patients_affected=len(elderly),
    )


def _latest_creatinine_mg_dl(obs_list: Iterable[dict[str, Any]]) -> float | None:
    """Return the most recent creatinine value, or None if none recorded."""
    candidates: list[tuple[str, float]] = []
    for o in obs_list or []:
        code = (o or {}).get("loinc_code") or ""
        if code not in (_LOINC_CREATININE, _LOINC_CREATININE_BARE):
            continue
        value = (o or {}).get("value")
        if value is None:
            continue
        eff = (o or {}).get("effective_datetime") or ""
        try:
            candidates.append((eff, float(value)))
        except (TypeError, ValueError):
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda kv: kv[0])
    return candidates[-1][1]


def _check_kidney_function(
    rows: list[dict[str, Any]],
) -> Confounder | None:
    trigger = _CREATININE_BASELINE_MG_DL * _CREATININE_TRIGGER_MULTIPLIER
    elevated = 0
    for row in rows:
        latest = _latest_creatinine_mg_dl(row.get("recent_observations") or [])
        if latest is not None and latest > trigger:
            elevated += 1
    if not rows or elevated / len(rows) < _CREATININE_FRACTION_TRIGGER:
        return None
    return Confounder(
        factor="kidney_function",
        severity="major",
        description=(
            f"{elevated} of {len(rows)} in-stratum patients have a "
            f"recent creatinine > {trigger:.2f} mg/dL "
            f"(>{_CREATININE_TRIGGER_MULTIPLIER}× baseline ULN of "
            f"{_CREATININE_BASELINE_MG_DL:.2f} mg/dL)."
        ),
        n_patients_affected=elevated,
    )


def _check_beers_concomitant(
    rows: list[dict[str, Any]], stratum: Stratum
) -> Confounder | None:
    in_stratum_drugs = set(stratum.drug_combination or [])
    affected = 0
    flagged_codes: set[str] = set()
    for row in rows:
        drugs = set(row.get("active_medications") or [])
        # Beers drugs in this patient's regimen, excluding any drug
        # already part of the stratum being studied.
        concomitants = (drugs & BEERS_HIGH_RISK_RXNORM_CODES) - in_stratum_drugs
        if concomitants:
            affected += 1
            flagged_codes.update(concomitants)
    if affected == 0:
        return None
    return Confounder(
        factor="beers_concomitant",
        severity="minor",
        description=(
            f"{affected} in-stratum patient(s) also receive a Beers Criteria "
            f"high-risk medication outside the stratum drug-set "
            f"(codes: {', '.join(sorted(flagged_codes))})."
        ),
        n_patients_affected=affected,
    )


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def check_confounders(
    stratum: Stratum, cohort_df: pl.DataFrame
) -> list[Confounder]:
    """Run the three deterministic confounder checks for a stratum.

    Args:
      stratum: The Stratum the cluster was detected on. Used to filter
        the cohort dataframe to the in-stratum patient subset.
      cohort_df: Polars DataFrame in the canonical cohort shape produced
        by `vigil.vigil_core.scan.cohort_builder` (columns:
        patient_id, age, sex, active_medications, active_conditions,
        recent_observations).

    Returns:
      A list of `Confounder` rows, one per check that fires. Returns
      [] when the dataframe is empty OR no patient matches the stratum
      (no in-stratum sub-cohort to evaluate).
    """
    rows = _in_stratum_rows(cohort_df, stratum)
    if not rows:
        return []
    found: list[Confounder] = []
    for confounder in (
        _check_age_skew(rows),
        _check_kidney_function(rows),
        _check_beers_concomitant(rows, stratum),
    ):
        if confounder is not None:
            found.append(confounder)
    return found


__all__ = [
    "BEERS_HIGH_RISK_RXNORM_CODES",
    "Confounder",
    "ConfounderSeverity",
    "check_confounders",
]

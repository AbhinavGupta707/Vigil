"""V-CODE-102 — Workspace cohort stratifier.

Given a :class:`vigil.vigil_core.types.WorkspaceCohort` and the Polars cohort
DataFrame produced by :mod:`vigil.vigil_core.scan.cohort_builder`, enumerate
the candidate :class:`Stratum` set the V-CODE-103 event extractor and the
V-CODE-201/202/203 detect engines will scan.

Stratum categories enumerated (each toggleable via :class:`StratifierConfig`):
  * single drug — e.g. methotrexate alone (cluster 4 of V-CONT-001)
  * drug-drug combinations of size 2..``max_drug_combination_size`` —
    e.g. warfarin+amiodarone (cluster 1) or NSAID+ACE+diuretic (cluster 2)
  * drug + condition pair — e.g. NSAID + CKD
  * drug + age-band — e.g. sulfonylurea + ≥75y (cluster 3)

Operational primitives — values carry their assumptions per the orchestrator's
"statistical primitives carry assumptions in metadata" hard guardrail
(extended to ops):

    MIN_PATIENTS_PER_STRATUM = 5
        Strata with N<5 are unscoreable for Poisson z, BOCPD, and CUSUM
        at the false-discovery thresholds Vigil reports — drop pre-scan.

    MAX_DRUG_COMBINATION_SIZE = 3
        Cluster 2 (NSAID+ACE+diuretic) needs k=3. k>3 explodes the
        combinatorial space without medical motivation in our hero set.

    TOP_K_DRUGS = 12, TOP_K_CONDITIONS = 10
        Cap enumeration to the most-prescribed/most-coded codes so we
        never produce O(n_drugs^3) strata on a multi-thousand-patient
        workspace.

    DEFAULT_AGE_BANDS = (65-74, ≥75)
        Two clinically motivated elderly bands; ≥75 is the sulfonylurea
        cluster's design band (V-CONT-001 cluster 3).

    EVENT_CONDITION_PENDING = "*"
        Sentinel string written to ``Stratum.event_condition`` here.
        V-CODE-103 (event extractor) replaces it with the concrete
        SNOMED/ICD-10 outcome code per stratum during event extraction.
        Kept as a sentinel rather than empty string so downstream
        pattern-matching code can fail loudly on un-bound strata.

Determinism: same input DataFrame → byte-identical Stratum list, in
N-descending order with sorted-tuple tie-break on
(drug_combination, condition_combination, age_band, sex). All set/dict
iteration is sorted explicitly; ``itertools.combinations`` is fed
``sorted(top_drugs)``.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Iterable, TypedDict, cast

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

from vigil.vigil_core.types import Sex, Stratum, WorkspaceCohort

# --------------------------------------------------------------------------- #
# Operational primitives (see module docstring for assumptions)
# --------------------------------------------------------------------------- #

MIN_PATIENTS_PER_STRATUM: int = 5
MAX_DRUG_COMBINATION_SIZE: int = 3
TOP_K_DRUGS: int = 12
TOP_K_CONDITIONS: int = 10
EVENT_CONDITION_PENDING: str = "*"


# --------------------------------------------------------------------------- #
# Public types
# --------------------------------------------------------------------------- #


class AgeBand(BaseModel):
    """Inclusive integer-year age range with a stable label.

    Frozen so it can sit in :attr:`StratifierConfig.age_bands` without
    surprise mutation. Bound checks use ``min_age <= age <= max_age``.
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    label: str = Field(min_length=1)
    min_age: int = Field(ge=0, le=130)
    max_age: int = Field(ge=0, le=130)

    @model_validator(mode="after")
    def _check_bounds(self) -> "AgeBand":
        if self.min_age > self.max_age:
            raise ValueError(
                f"AgeBand({self.label!r}) min_age={self.min_age} > "
                f"max_age={self.max_age}."
            )
        return self


DEFAULT_AGE_BANDS: tuple[AgeBand, ...] = (
    AgeBand(label="65-74", min_age=65, max_age=74),
    AgeBand(label="≥75", min_age=75, max_age=130),
)


class StratifierConfig(BaseModel):
    """Tunable thresholds and toggles for :func:`enumerate_strata`."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    min_patients_per_stratum: int = Field(
        default=MIN_PATIENTS_PER_STRATUM, ge=1
    )
    max_drug_combination_size: int = Field(
        default=MAX_DRUG_COMBINATION_SIZE, ge=1, le=5
    )
    top_k_drugs: int = Field(default=TOP_K_DRUGS, ge=1)
    top_k_conditions: int = Field(default=TOP_K_CONDITIONS, ge=1)
    age_bands: tuple[AgeBand, ...] = DEFAULT_AGE_BANDS
    include_single_drug: bool = True
    include_drug_combinations: bool = True
    include_drug_condition: bool = True
    include_drug_agebanded: bool = True


# --------------------------------------------------------------------------- #
# Internal projection
# --------------------------------------------------------------------------- #


class _PatientRow(TypedDict):
    pid: str
    age: int | None
    sex: str
    drugs: frozenset[str]
    conds: frozenset[str]


def _patient_rows(df: pl.DataFrame) -> list[_PatientRow]:
    """Project the cohort df into a deterministic in-memory row list."""
    out: list[_PatientRow] = []
    for raw in df.iter_rows(named=True):
        out.append(
            _PatientRow(
                pid=str(raw["patient_id"]),
                age=(int(raw["age"]) if raw.get("age") is not None else None),
                sex=str(raw.get("sex") or "unknown"),
                drugs=frozenset(raw.get("active_medications") or []),
                conds=frozenset(raw.get("active_conditions") or []),
            )
        )
    return out


def _frequency(items: Iterable[str]) -> dict[str, int]:
    return dict(Counter(items))


def _top_k(freq: dict[str, int], k: int) -> list[str]:
    """Top-K codes by frequency, alphabetical tie-break, deterministic."""
    return [c for c, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def enumerate_strata(
    cohort: WorkspaceCohort,
    df: pl.DataFrame,
    *,
    config: StratifierConfig | None = None,
) -> list[Stratum]:
    """Enumerate ranked candidate strata for one workspace cohort.

    The ``cohort`` argument participates in the contract surface (V-CODE-105
    will pass through the MCP ``stratify_cohort`` tool wrapper) but the
    enumeration logic itself reads only ``df``; the cohort header is left
    intact for downstream consumers.

    Returns a list ordered by ``(-patient_count, sort_key)`` where
    ``sort_key`` is a stable tuple of the stratum's identifying fields.
    """
    _ = cohort  # signal the typed dependency to readers; df is authoritative
    cfg = config or StratifierConfig()
    if df.height == 0:
        return []

    rows = _patient_rows(df)
    drug_freq = _frequency(d for r in rows for d in r["drugs"])
    cond_freq = _frequency(c for r in rows for c in r["conds"])
    top_drugs = _top_k(drug_freq, cfg.top_k_drugs)
    top_conds = _top_k(cond_freq, cfg.top_k_conditions)

    candidates: list[tuple[int, Stratum]] = []
    if cfg.include_single_drug:
        candidates.extend(_drug_combo_strata(rows, top_drugs, 1, cfg))
    if cfg.include_drug_combinations:
        for k in range(2, cfg.max_drug_combination_size + 1):
            candidates.extend(_drug_combo_strata(rows, top_drugs, k, cfg))
    if cfg.include_drug_condition:
        candidates.extend(_drug_condition_strata(rows, top_drugs, top_conds, cfg))
    if cfg.include_drug_agebanded:
        candidates.extend(_drug_ageband_strata(rows, top_drugs, cfg))

    # Deduplicate by stratum_hash (a single (drug,cond,band,sex) tuple
    # could otherwise be emitted twice if two enumerators converge on it).
    by_hash: dict[str, tuple[int, Stratum]] = {}
    for n, stratum in candidates:
        if n < cfg.min_patients_per_stratum:
            continue
        existing = by_hash.get(stratum.stratum_hash)
        if existing is None or n > existing[0]:
            by_hash[stratum.stratum_hash] = (n, stratum)

    return [
        s
        for _, s in sorted(
            by_hash.values(), key=lambda x: (-x[0], _sort_key(x[1]))
        )
    ]


def patient_ids_in_stratum(
    stratum: Stratum,
    df: pl.DataFrame,
    *,
    age_bands: tuple[AgeBand, ...] = DEFAULT_AGE_BANDS,
) -> list[str]:
    """Return ordered patient_ids matching the stratum criteria.

    ``age_bands`` must include any non-default band labels referenced by
    ``stratum.age_band`` — pass the same tuple used to build the stratum.
    """
    rows = _patient_rows(df)
    band_index = {b.label: b for b in age_bands}
    return [r["pid"] for r in rows if _row_matches_stratum(r, stratum, band_index)]


# --------------------------------------------------------------------------- #
# Stratum factories
# --------------------------------------------------------------------------- #


def _drug_combo_strata(
    rows: list[_PatientRow],
    top_drugs: list[str],
    k: int,
    cfg: StratifierConfig,
) -> list[tuple[int, Stratum]]:
    out: list[tuple[int, Stratum]] = []
    for combo in combinations(sorted(top_drugs), k):
        n = sum(1 for r in rows if all(d in r["drugs"] for d in combo))
        if n < cfg.min_patients_per_stratum:
            continue
        out.append((n, _stratum(drug_combination=list(combo))))
    return out


def _drug_condition_strata(
    rows: list[_PatientRow],
    top_drugs: list[str],
    top_conds: list[str],
    cfg: StratifierConfig,
) -> list[tuple[int, Stratum]]:
    out: list[tuple[int, Stratum]] = []
    for d in sorted(top_drugs):
        for c in sorted(top_conds):
            n = sum(1 for r in rows if d in r["drugs"] and c in r["conds"])
            if n < cfg.min_patients_per_stratum:
                continue
            out.append(
                (n, _stratum(drug_combination=[d], condition_combination=[c]))
            )
    return out


def _drug_ageband_strata(
    rows: list[_PatientRow],
    top_drugs: list[str],
    cfg: StratifierConfig,
) -> list[tuple[int, Stratum]]:
    out: list[tuple[int, Stratum]] = []
    for d in sorted(top_drugs):
        for band in cfg.age_bands:
            n = sum(
                1
                for r in rows
                if d in r["drugs"]
                and r["age"] is not None
                and band.min_age <= r["age"] <= band.max_age
            )
            if n < cfg.min_patients_per_stratum:
                continue
            out.append((n, _stratum(drug_combination=[d], age_band=band.label)))
    return out


def _stratum(
    *,
    drug_combination: list[str] | None = None,
    condition_combination: list[str] | None = None,
    age_band: str | None = None,
    sex: Sex | None = None,
) -> Stratum:
    return Stratum(
        drug_combination=sorted(drug_combination) if drug_combination else None,
        condition_combination=(
            sorted(condition_combination) if condition_combination else None
        ),
        age_band=age_band,
        sex=sex,
        event_condition=EVENT_CONDITION_PENDING,
    )


# --------------------------------------------------------------------------- #
# Sort + match helpers
# --------------------------------------------------------------------------- #


def _sort_key(s: Stratum) -> tuple[tuple[str, ...], tuple[str, ...], str, str]:
    return (
        tuple(s.drug_combination or ()),
        tuple(s.condition_combination or ()),
        s.age_band or "",
        s.sex or "",
    )


def _row_matches_stratum(
    row: _PatientRow,
    stratum: Stratum,
    band_index: dict[str, AgeBand],
) -> bool:
    if stratum.drug_combination:
        if not all(d in row["drugs"] for d in stratum.drug_combination):
            return False
    if stratum.condition_combination:
        if not all(c in row["conds"] for c in stratum.condition_combination):
            return False
    if stratum.age_band is not None:
        age = row["age"]
        if age is None:
            return False
        band = band_index.get(stratum.age_band)
        if band is None or not (band.min_age <= age <= band.max_age):
            return False
    if stratum.sex is not None and row["sex"] != cast(str, stratum.sex):
        return False
    return True


__all__ = [
    "DEFAULT_AGE_BANDS",
    "EVENT_CONDITION_PENDING",
    "MAX_DRUG_COMBINATION_SIZE",
    "MIN_PATIENTS_PER_STRATUM",
    "TOP_K_CONDITIONS",
    "TOP_K_DRUGS",
    "AgeBand",
    "StratifierConfig",
    "enumerate_strata",
    "patient_ids_in_stratum",
]

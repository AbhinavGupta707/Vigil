"""V-CODE-304 — Tests for vigil/vigil_core/explain/confounders.py.

TDD spec for the deterministic confounder checker. PURE CODE — no LLM —
so each confounder is reproducible across runs and shows up in the
Provenance trail. Three checks per the P3-explain-B brief:

  (a) age skew  — > 70% of in-stratum patients ≥ 75 yo → moderate.
  (b) kidney    — recent_observations LOINC 2160-0 (creatinine)
                  > 1.5 × baseline (1.0 mg/dL ULN) in ≥ 30% of
                  in-stratum patients → major.
  (c) Beers     — any in-stratum patient also on a high-risk
                  Beers-flagged medication outside the stratum
                  drug-set → minor (per affected patient).

Returns [] if cohort_df is empty OR no patient matches the stratum.
JSON round-trip on `Confounder` is part of the contract surface.
"""

from __future__ import annotations

import polars as pl
import pytest
from pydantic import ValidationError

from vigil.vigil_core.explain.confounders import (
    BEERS_HIGH_RISK_RXNORM_CODES,
    Confounder,
    check_confounders,
)
from vigil.vigil_core.types import Stratum

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


_OBS_STRUCT_SCHEMA = pl.Struct(
    {
        "loinc_code": pl.Utf8,
        "value": pl.Float64,
        "unit": pl.Utf8,
        "effective_datetime": pl.Utf8,
    }
)

_DF_SCHEMA: dict[str, pl.DataType] = {
    "patient_id": pl.Utf8,
    "age": pl.Int64,
    "sex": pl.Utf8,
    "active_medications": pl.List(pl.Utf8),
    "active_conditions": pl.List(pl.Utf8),
    "recent_observations": pl.List(_OBS_STRUCT_SCHEMA),
}


def _patient(
    *,
    pid: str,
    age: int,
    drugs: list[str],
    creatinine_mg_dl: float | None = None,
    extra_obs: list[dict] | None = None,
    sex: str = "female",
    conditions: list[str] | None = None,
) -> dict:
    obs: list[dict] = list(extra_obs or [])
    if creatinine_mg_dl is not None:
        obs.append(
            {
                "loinc_code": "2160-0",
                "value": float(creatinine_mg_dl),
                "unit": "mg/dL",
                "effective_datetime": "2026-04-01",
            }
        )
    return {
        "patient_id": pid,
        "age": age,
        "sex": sex,
        "active_medications": drugs,
        "active_conditions": conditions or [],
        "recent_observations": obs,
    }


def _df(rows: list[dict]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(schema=_DF_SCHEMA)
    return pl.DataFrame(rows, schema=_DF_SCHEMA)


def _stratum(
    *,
    drugs: list[str] | None = None,
    age_band: str | None = None,
    sex: str | None = None,
    event: str = "AKI",
) -> Stratum:
    return Stratum(
        drug_combination=drugs,
        condition_combination=None,
        age_band=age_band,
        sex=sex,  # type: ignore[arg-type]
        event_condition=event,
    )


# --------------------------------------------------------------------------- #
# Confounder model
# --------------------------------------------------------------------------- #


class TestConfounderModel:
    def _kwargs(self) -> dict:
        return {
            "factor": "age_skew",
            "severity": "moderate",
            "description": "70% of in-stratum patients are ≥75 yo",
            "n_patients_affected": 7,
        }

    def test_construct_valid(self) -> None:
        c = Confounder(**self._kwargs())
        assert c.severity == "moderate"

    def test_invalid_severity_rejected(self) -> None:
        kw = self._kwargs()
        kw["severity"] = "extreme"
        with pytest.raises(ValidationError):
            Confounder(**kw)

    def test_extra_field_rejected(self) -> None:
        kw = self._kwargs()
        kw["unexpected"] = "boom"
        with pytest.raises(ValidationError):
            Confounder(**kw)

    def test_negative_n_patients_rejected(self) -> None:
        kw = self._kwargs()
        kw["n_patients_affected"] = -1
        with pytest.raises(ValidationError):
            Confounder(**kw)

    def test_json_round_trip(self) -> None:
        c = Confounder(**self._kwargs())
        recovered = Confounder.model_validate_json(c.model_dump_json())
        assert recovered == c


# --------------------------------------------------------------------------- #
# (a) Age skew check
# --------------------------------------------------------------------------- #


class TestAgeSkewConfounder:
    def test_engineered_age_skew_yields_age_confounder(self) -> None:
        # 8/10 patients ≥75 → 80% > 70% threshold.
        rows = [
            _patient(pid=f"p{i}", age=age, drugs=["RxNorm:6809"])  # metformin
            for i, age in enumerate(
                [78, 80, 82, 76, 79, 85, 90, 77, 60, 50]
            )
        ]
        df = _df(rows)
        out = check_confounders(_stratum(drugs=["RxNorm:6809"]), df)
        ages = [c for c in out if c.factor == "age_skew"]
        assert len(ages) == 1
        assert ages[0].severity == "moderate"
        assert ages[0].n_patients_affected == 8

    def test_below_threshold_does_not_fire(self) -> None:
        # 5/10 patients ≥75 → 50% < 70% threshold.
        rows = [
            _patient(pid=f"p{i}", age=age, drugs=["RxNorm:6809"])
            for i, age in enumerate([78, 80, 82, 76, 79, 60, 50, 65, 55, 70])
        ]
        df = _df(rows)
        out = check_confounders(_stratum(drugs=["RxNorm:6809"]), df)
        assert not [c for c in out if c.factor == "age_skew"]


# --------------------------------------------------------------------------- #
# (b) Kidney function check
# --------------------------------------------------------------------------- #


class TestKidneyConfounder:
    def test_engineered_creatinine_yields_kidney_confounder(self) -> None:
        # 4/10 patients with creatinine > 1.5 mg/dL (1.5× ULN of 1.0).
        rows = [
            _patient(
                pid=f"p{i}",
                age=70,
                drugs=["RxNorm:6809"],
                creatinine_mg_dl=cr,
            )
            for i, cr in enumerate(
                [2.0, 1.8, 2.4, 1.7, 1.0, 0.9, 1.1, 0.8, 1.2, 1.0]
            )
        ]
        df = _df(rows)
        out = check_confounders(_stratum(drugs=["RxNorm:6809"]), df)
        kidneys = [c for c in out if c.factor == "kidney_function"]
        assert len(kidneys) == 1
        assert kidneys[0].severity == "major"
        assert kidneys[0].n_patients_affected == 4

    def test_below_threshold_does_not_fire(self) -> None:
        # 2/10 patients with creatinine > 1.5 → 20% < 30% threshold.
        rows = [
            _patient(
                pid=f"p{i}",
                age=70,
                drugs=["RxNorm:6809"],
                creatinine_mg_dl=cr,
            )
            for i, cr in enumerate(
                [2.0, 1.8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
            )
        ]
        df = _df(rows)
        out = check_confounders(_stratum(drugs=["RxNorm:6809"]), df)
        assert not [c for c in out if c.factor == "kidney_function"]

    def test_missing_creatinine_observations_do_not_fire(self) -> None:
        rows = [
            _patient(pid=f"p{i}", age=70, drugs=["RxNorm:6809"])
            for i in range(5)
        ]
        df = _df(rows)
        out = check_confounders(_stratum(drugs=["RxNorm:6809"]), df)
        assert not [c for c in out if c.factor == "kidney_function"]


# --------------------------------------------------------------------------- #
# (c) Beers concomitants
# --------------------------------------------------------------------------- #


class TestBeersConfounder:
    def test_concomitant_beers_drug_yields_confounder(self) -> None:
        # Stratum drug = warfarin; one patient ALSO on diphenhydramine
        # (Beers high-risk anticholinergic).
        beers = next(iter(BEERS_HIGH_RISK_RXNORM_CODES))
        rows = [
            _patient(
                pid="p1", age=70, drugs=["RxNorm:11289", beers]
            ),
            _patient(pid="p2", age=70, drugs=["RxNorm:11289"]),
            _patient(pid="p3", age=70, drugs=["RxNorm:11289"]),
        ]
        df = _df(rows)
        out = check_confounders(
            _stratum(drugs=["RxNorm:11289"]), df
        )
        beers_confs = [c for c in out if c.factor == "beers_concomitant"]
        assert len(beers_confs) == 1
        assert beers_confs[0].severity == "minor"
        assert beers_confs[0].n_patients_affected == 1

    def test_no_concomitant_beers_drug_no_confounder(self) -> None:
        rows = [
            _patient(pid=f"p{i}", age=70, drugs=["RxNorm:11289"])
            for i in range(3)
        ]
        df = _df(rows)
        out = check_confounders(
            _stratum(drugs=["RxNorm:11289"]), df
        )
        assert not [c for c in out if c.factor == "beers_concomitant"]

    def test_beers_drug_already_in_stratum_does_not_count(self) -> None:
        # Stratum drug IS the Beers drug — co-prescription with itself
        # is not a confounder. (E.g. sulfonylurea is on the Beers list
        # but if the stratum is studying sulfonylureas the drug doesn't
        # double-count.)
        beers = "RxNorm:25789"  # glibenclamide — Beers
        rows = [
            _patient(pid="p1", age=70, drugs=[beers]),
            _patient(pid="p2", age=70, drugs=[beers]),
        ]
        df = _df(rows)
        out = check_confounders(
            _stratum(drugs=[beers]), df
        )
        assert not [c for c in out if c.factor == "beers_concomitant"]


# --------------------------------------------------------------------------- #
# Empty / no-match paths
# --------------------------------------------------------------------------- #


class TestEmptyAndNoMatch:
    def test_clean_cohort_yields_empty(self) -> None:
        rows = [
            _patient(pid=f"p{i}", age=60, drugs=["RxNorm:6809"])
            for i in range(5)
        ]
        df = _df(rows)
        out = check_confounders(_stratum(drugs=["RxNorm:6809"]), df)
        assert out == []

    def test_empty_dataframe_yields_empty(self) -> None:
        df = _df([])
        out = check_confounders(_stratum(drugs=["RxNorm:6809"]), df)
        assert out == []

    def test_stratum_with_no_matching_patients_yields_empty(self) -> None:
        rows = [
            _patient(pid="p1", age=80, drugs=["RxNorm:6809"]),
            _patient(pid="p2", age=80, drugs=["RxNorm:6809"]),
        ]
        df = _df(rows)
        # Stratum requires a drug nobody is on.
        out = check_confounders(_stratum(drugs=["RxNorm:99999"]), df)
        assert out == []

    def test_age_band_filter_narrows_stratum_membership(self) -> None:
        # All patients are ≥75; restricting stratum to "65-74" age_band
        # excludes them all → no confounders.
        rows = [
            _patient(pid=f"p{i}", age=80, drugs=["RxNorm:6809"])
            for i in range(5)
        ]
        df = _df(rows)
        out = check_confounders(
            _stratum(drugs=["RxNorm:6809"], age_band="65-74"),
            df,
        )
        assert out == []

    def test_sex_filter_narrows_stratum_membership(self) -> None:
        # All patients are female; stratum requires male → empty.
        rows = [
            _patient(pid=f"p{i}", age=80, drugs=["RxNorm:6809"], sex="female")
            for i in range(5)
        ]
        df = _df(rows)
        out = check_confounders(
            _stratum(drugs=["RxNorm:6809"], sex="male"),
            df,
        )
        assert out == []

    def test_unknown_age_band_excludes_all(self) -> None:
        rows = [
            _patient(pid=f"p{i}", age=80, drugs=["RxNorm:6809"])
            for i in range(5)
        ]
        df = _df(rows)
        out = check_confounders(
            _stratum(drugs=["RxNorm:6809"], age_band="not-a-band"),
            df,
        )
        assert out == []

    def test_creatinine_obs_missing_value_is_skipped(self) -> None:
        # Mix of valid and value=None creatinine obs; the None ones must
        # not crash and must not count as elevated.
        rows = []
        for i in range(10):
            obs: list[dict] = [
                {
                    "loinc_code": "2160-0",
                    "value": None,
                    "unit": "mg/dL",
                    "effective_datetime": "2026-04-01",
                }
            ]
            if i < 4:
                obs.append(
                    {
                        "loinc_code": "2160-0",
                        "value": 2.0,
                        "unit": "mg/dL",
                        "effective_datetime": "2026-04-15",
                    }
                )
            rows.append(
                {
                    "patient_id": f"p{i}",
                    "age": 70,
                    "sex": "female",
                    "active_medications": ["RxNorm:6809"],
                    "active_conditions": [],
                    "recent_observations": obs,
                }
            )
        df = _df(rows)
        out = check_confounders(_stratum(drugs=["RxNorm:6809"]), df)
        kidneys = [c for c in out if c.factor == "kidney_function"]
        assert len(kidneys) == 1
        assert kidneys[0].n_patients_affected == 4


# --------------------------------------------------------------------------- #
# JSON round-trip on real linker output
# --------------------------------------------------------------------------- #


def test_all_returned_confounders_round_trip() -> None:
    beers = next(iter(BEERS_HIGH_RISK_RXNORM_CODES))
    rows = [
        _patient(
            pid=f"p{i}",
            age=80,
            drugs=["RxNorm:6809", beers] if i == 0 else ["RxNorm:6809"],
            creatinine_mg_dl=2.0 if i < 4 else 1.0,
        )
        for i in range(10)
    ]
    df = _df(rows)
    out = check_confounders(_stratum(drugs=["RxNorm:6809"]), df)
    assert out  # at least one confounder
    for c in out:
        recovered = Confounder.model_validate_json(c.model_dump_json())
        assert recovered == c

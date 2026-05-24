"""V-CODE-102 — Tests for vigil/vigil_core/scan/strata.py.

Strategy:
  - Build Polars DataFrames matching the cohort_builder schema directly
    (no FHIR client, no MockTransport — strata.py is a pure data-frame
    function so the stratifier surface is the only thing under test).
  - Synthetic 5-patient cohort exercises drug-pair / single-drug / N<5
    filter / event_condition sentinel.
  - V-CONT-001 demo workspace bundles are loaded into a cohort frame and
    every engineered cluster is asserted as a recovered Stratum at its
    designed N (12 / 8 / 5 / 6).
"""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from vigil.vigil_core.scan.strata import (
    DEFAULT_AGE_BANDS,
    EVENT_CONDITION_PENDING,
    AgeBand,
    StratifierConfig,
    enumerate_strata,
    patient_ids_in_stratum,
)
from vigil.vigil_core.types import (
    CohortDataCompleteness,
    Stratum,
    WorkspaceCohort,
)

_BUNDLES_ROOT = Path(__file__).resolve().parents[1] / "fhir-bundles"
_TODAY_ANCHOR = date(2026, 5, 10)  # workspace-demo.json:today_anchor
_RXNORM_SYS = "http://www.nlm.nih.gov/research/umls/rxnorm"
_SNOMED_SYS = "http://snomed.info/sct"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _row(
    pid: str,
    age: int | None,
    sex: str,
    meds: list[str],
    conds: list[str],
) -> dict[str, Any]:
    return {
        "patient_id": pid,
        "age": age,
        "sex": sex,
        "active_medications": list(meds),
        "active_conditions": list(conds),
        "recent_observations": [],
    }


def _empty_obs_schema() -> dict[str, pl.DataType]:
    return {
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


def _df(rows: list[dict[str, Any]]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(schema=_empty_obs_schema())
    return pl.DataFrame(rows)


def _wrap_cohort(df: pl.DataFrame) -> WorkspaceCohort:
    n = df.height
    n_meds = int(df["active_medications"].list.len().sum()) if n else 0
    n_conds = int(df["active_conditions"].list.len().sum()) if n else 0
    return WorkspaceCohort(
        cohort_id=uuid.uuid4(),
        n_patients=n,
        n_active_medications=n_meds,
        n_conditions=n_conds,
        n_observations=0,
        snapshot_timestamp=datetime.now(tz=timezone.utc),
        cohort_summary_text=f"{n} patients",
        data_completeness=CohortDataCompleteness(
            patients_with_medications=1.0 if n else 0.0,
            patients_with_recent_labs=0.0,
            median_chart_age_days=0,
        ),
        polars_path=None,
    )


def _bundle_to_row(bundle: dict[str, Any]) -> dict[str, Any] | None:
    pid = ""
    birthdate: str | None = None
    sex_raw = "unknown"
    meds: list[str] = []
    conds: list[str] = []
    for entry in bundle["entry"]:
        r = entry["resource"]
        rt = r["resourceType"]
        if rt == "Patient":
            pid = str(r["id"])
            birthdate = r.get("birthDate")
            sex_raw = (r.get("gender") or "unknown").lower()
        elif rt == "MedicationRequest":
            if r.get("status") != "active":
                continue
            for c in r.get("medicationCodeableConcept", {}).get("coding", []):
                if c.get("system") == _RXNORM_SYS and c.get("code"):
                    meds.append(str(c["code"]))
        elif rt == "Condition":
            cs = (
                (r.get("clinicalStatus") or {})
                .get("coding", [{}])[0]
                .get("code")
            )
            if cs != "active":
                continue
            for c in r.get("code", {}).get("coding", []):
                if c.get("system") == _SNOMED_SYS and c.get("code"):
                    conds.append(str(c["code"]))
    if not pid:
        return None
    age: int | None = None
    if birthdate:
        b0 = date.fromisoformat(birthdate[:10])
        age = (
            _TODAY_ANCHOR.year
            - b0.year
            - ((_TODAY_ANCHOR.month, _TODAY_ANCHOR.day) < (b0.month, b0.day))
        )
    sex = sex_raw if sex_raw in {"male", "female"} else "unknown"
    return _row(pid, age, sex, sorted(set(meds)), sorted(set(conds)))


@pytest.fixture(scope="module")
def demo_workspace_df() -> pl.DataFrame:
    bundles = sorted(_BUNDLES_ROOT.rglob("patient-vigil-*.json"))
    rows: list[dict[str, Any]] = []
    for f in bundles:
        row = _bundle_to_row(json.loads(f.read_text()))
        if row is not None:
            rows.append(row)
    return _df(rows)


# --------------------------------------------------------------------------- #
# Synthetic 5-patient tests
# --------------------------------------------------------------------------- #


def test_synthetic_5_patient_cohort_yields_known_strata() -> None:
    """5 patients on warfarin+amiodarone with afib → known stratum set."""
    rows = [
        _row("p1", 70, "female", ["11289", "703"], ["49436004"]),
        _row("p2", 76, "female", ["11289", "703"], ["49436004"]),
        _row("p3", 80, "male", ["11289", "703"], ["49436004"]),
        _row("p4", 65, "female", ["11289", "703"], ["49436004"]),
        _row("p5", 82, "male", ["11289", "703"], ["49436004"]),
    ]
    df = _df(rows)
    strata = enumerate_strata(_wrap_cohort(df), df)
    pair = _find_drug_combo(strata, ["11289", "703"])
    assert pair is not None, f"warfarin+amiodarone pair missing; got {strata!r}"
    assert _find_drug_combo(strata, ["11289"]) is not None
    assert _find_drug_combo(strata, ["703"]) is not None
    # ≥75 age band has only 3 patients (76, 80, 82) → filtered (<5)
    assert not [s for s in strata if s.age_band == "≥75"]


def test_strata_with_fewer_than_five_patients_filtered() -> None:
    rows = [
        _row("p1", 70, "female", ["11289"], []),
        _row("p2", 71, "female", ["11289"], []),
        _row("p3", 72, "female", ["11289"], []),
    ]
    df = _df(rows)
    assert enumerate_strata(_wrap_cohort(df), df) == []


def test_strata_use_event_condition_sentinel_for_v_code_103() -> None:
    rows = [_row(f"p{i}", 70, "female", ["11289"], []) for i in range(5)]
    df = _df(rows)
    strata = enumerate_strata(_wrap_cohort(df), df)
    assert strata, "expected at least one stratum"
    assert all(s.event_condition == EVENT_CONDITION_PENDING for s in strata)


def test_drug_condition_pair_enumeration() -> None:
    """6 ibuprofen+CKD patients → drug-condition pair stratum."""
    rows = [_row(f"p{i}", 70, "male", ["5640"], ["14669001"]) for i in range(6)]
    df = _df(rows)
    strata = enumerate_strata(_wrap_cohort(df), df)
    match = next(
        (
            s
            for s in strata
            if s.drug_combination == ["5640"]
            and s.condition_combination == ["14669001"]
        ),
        None,
    )
    assert match is not None, f"NSAID+CKD pair missing: {strata!r}"


def test_age_band_stratum_filters_age_none() -> None:
    """Patients without an age must not contribute to any age-band stratum."""
    rows = [
        _row("p1", None, "female", ["11289"], []),
        _row("p2", None, "female", ["11289"], []),
        _row("p3", 80, "female", ["11289"], []),
        _row("p4", 80, "female", ["11289"], []),
        _row("p5", 80, "female", ["11289"], []),
    ]
    df = _df(rows)
    strata = enumerate_strata(_wrap_cohort(df), df)
    age_strata = [s for s in strata if s.age_band == "≥75"]
    # only 3 patients in ≥75 → filtered (<5)
    assert age_strata == []


def test_empty_cohort_returns_empty_strata() -> None:
    df = _df([])
    assert enumerate_strata(_wrap_cohort(df), df) == []


def test_disabling_single_drug_strata_drops_them() -> None:
    rows = [_row(f"p{i}", 70, "male", ["5640"], []) for i in range(6)]
    df = _df(rows)
    cfg = StratifierConfig(include_single_drug=False)
    strata = enumerate_strata(_wrap_cohort(df), df, config=cfg)
    # No bare single-drug strata
    for s in strata:
        if (
            s.drug_combination is not None
            and len(s.drug_combination) == 1
            and s.condition_combination is None
            and s.age_band is None
            and s.sex is None
        ):
            pytest.fail(f"single-drug stratum leaked: {s!r}")


def test_top_k_drugs_truncates_combinatorial_space() -> None:
    """top_k_drugs=1 keeps only the most-frequent drug; pairs disappear."""
    rows = [
        _row("a1", 70, "male", ["11289", "703"], []),
        _row("a2", 70, "male", ["11289", "703"], []),
        _row("a3", 70, "male", ["11289", "703"], []),
        _row("a4", 70, "male", ["11289", "703"], []),
        _row("a5", 70, "male", ["11289", "703"], []),
        _row("a6", 70, "male", ["11289"], []),  # tip warfarin to higher freq
    ]
    df = _df(rows)
    cfg = StratifierConfig(top_k_drugs=1)
    strata = enumerate_strata(_wrap_cohort(df), df, config=cfg)
    # warfarin (11289) is sole top-1 drug; amiodarone strata disappear
    for s in strata:
        if s.drug_combination is not None:
            assert s.drug_combination == ["11289"], f"unexpected: {s!r}"


def test_custom_age_band_passes_through() -> None:
    band = AgeBand(label="adult", min_age=18, max_age=64)
    cfg = StratifierConfig(age_bands=(band,))
    rows = [_row(f"p{i}", 30, "male", ["11289"], []) for i in range(5)]
    df = _df(rows)
    strata = enumerate_strata(_wrap_cohort(df), df, config=cfg)
    age_band_strata = [s for s in strata if s.age_band == "adult"]
    assert age_band_strata, f"custom age-band missing: {strata!r}"
    # patient_ids_in_stratum honours custom bands when supplied
    pids = patient_ids_in_stratum(
        age_band_strata[0], df, age_bands=(band,)
    )
    assert len(pids) == 5


# --------------------------------------------------------------------------- #
# V-CONT-001 demo workspace tests
# --------------------------------------------------------------------------- #


def test_demo_workspace_has_all_65_patients(demo_workspace_df: pl.DataFrame) -> None:
    """Sanity: the V-CONT-001 fixture loads cleanly."""
    assert demo_workspace_df.height == 65


def test_demo_workspace_yields_expected_strata_count(
    demo_workspace_df: pl.DataFrame,
) -> None:
    cohort = _wrap_cohort(demo_workspace_df)
    strata = enumerate_strata(cohort, demo_workspace_df)
    assert 15 <= len(strata) <= 50, (
        f"expected 15-50 strata, got {len(strata)}: {strata!r}"
    )


def test_engineered_clusters_present_as_strata(
    demo_workspace_df: pl.DataFrame,
) -> None:
    """Acceptance criterion: 4 engineered V-CONT-001 clusters recovered."""
    df = demo_workspace_df
    strata = enumerate_strata(_wrap_cohort(df), df)

    # Cluster 1 — warfarin (11289) + amiodarone (703), N=15
    s1 = _find_drug_combo(strata, ["11289", "703"])
    assert s1 is not None, "cluster 1 (warfarin+amiodarone) missing"
    assert len(patient_ids_in_stratum(s1, df)) == 15

    # Cluster 2 — ibuprofen (5640) + lisinopril (29046) + furosemide (4603), N=12
    s2 = _find_drug_combo(strata, ["29046", "4603", "5640"])
    assert s2 is not None, "cluster 2 (NSAID+ACE+diuretic) missing"
    assert len(patient_ids_in_stratum(s2, df)) == 12

    # Cluster 3 — gliclazide (25789) + age≥75, N=10
    s3 = next(
        (
            s
            for s in strata
            if s.drug_combination == ["25789"] and s.age_band == "≥75"
        ),
        None,
    )
    assert s3 is not None, "cluster 3 (sulfonylurea+age≥75) missing"
    assert len(patient_ids_in_stratum(s3, df)) == 10

    # Cluster 4 — methotrexate (6851) alone, N=8
    s4 = _find_drug_combo(strata, ["6851"])
    assert s4 is not None, "cluster 4 (methotrexate) missing"
    assert len(patient_ids_in_stratum(s4, df)) == 8


def test_enumerate_strata_is_deterministic(
    demo_workspace_df: pl.DataFrame,
) -> None:
    cohort = _wrap_cohort(demo_workspace_df)
    s1 = enumerate_strata(cohort, demo_workspace_df)
    s2 = enumerate_strata(cohort, demo_workspace_df)
    # stratum_hash sequence identical
    assert [x.stratum_hash for x in s1] == [x.stratum_hash for x in s2]
    # JSON byte-identical (catches list-order drift inside lists)
    j1 = json.dumps([x.model_dump(mode="json") for x in s1], sort_keys=True)
    j2 = json.dumps([x.model_dump(mode="json") for x in s2], sort_keys=True)
    assert j1 == j2


def test_strata_ranked_by_patient_count_descending(
    demo_workspace_df: pl.DataFrame,
) -> None:
    cohort = _wrap_cohort(demo_workspace_df)
    strata = enumerate_strata(cohort, demo_workspace_df)
    counts = [
        len(patient_ids_in_stratum(s, demo_workspace_df)) for s in strata
    ]
    assert counts == sorted(counts, reverse=True), counts


def test_default_age_bands_are_documented_constants() -> None:
    labels = [b.label for b in DEFAULT_AGE_BANDS]
    assert "≥75" in labels


# --------------------------------------------------------------------------- #
# Helpers (test-internal)
# --------------------------------------------------------------------------- #


def _find_drug_combo(strata: list[Stratum], combo: list[str]) -> Stratum | None:
    target = sorted(combo)
    for s in strata:
        if s.drug_combination is None:
            continue
        if sorted(s.drug_combination) != target:
            continue
        if s.condition_combination is not None:
            continue
        if s.age_band is not None or s.sex is not None:
            continue
        return s
    return None

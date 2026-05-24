"""V-CODE-103 — Tests for vigil/vigil_core/scan/events.py.

Covers time-anchoring, observation threshold rules, dedup, and the
V-CONT-001 demo-workspace integration where event counts are engineered:
cluster-1 → 15 bleeding, cluster-2 → 12 AKI, cluster-3 → 10 hypoglycaemia,
cluster-4 → 8 LFT (Observation-only), controls → 0 events.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from vigil.vigil_core.scan.events import THRESHOLDS, extract_events
from vigil.vigil_core.types import Stratum

BUNDLES_ROOT = Path(__file__).resolve().parent.parent / "fhir-bundles"

# RxNorm codes used in the demo bundles.
RX_WARFARIN, RX_AMIODARONE = "11289", "703"
RX_IBUPROFEN, RX_LISINOPRIL, RX_FUROSEMIDE = "5640", "29046", "4603"
RX_GLICLAZIDE, RX_METHOTREXATE = "25789", "6851"

# LOINC codes the threshold rules look at.
LOINC_CREATININE, LOINC_GLUCOSE, LOINC_ALT = "2160-0", "2345-7", "1742-6"

_COHORT_SCHEMA: dict[str, pl.DataType] = {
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
        pl.Struct(
            {"code": pl.Utf8, "identified_datetime": pl.Utf8, "severity": pl.Utf8}
        )
    ),
}


def _row(
    patient_id: str,
    *,
    age: int = 70,
    sex: str = "female",
    meds: list[tuple[str, str]] | None = None,
    conds: list[tuple[str, str, str]] | None = None,
    obs: list[tuple[str, float, str, str]] | None = None,
    issues: list[tuple[str, str, str]] | None = None,
) -> dict[str, Any]:
    return {
        "patient_id": patient_id,
        "age": age,
        "sex": sex,
        "medication_exposures": [
            {"rxnorm_code": rx, "authored_on": d} for rx, d in (meds or [])
        ],
        "recent_conditions": [
            {"snomed_code": s, "icd10_code": i, "onset_datetime": d}
            for s, i, d in (conds or [])
        ],
        "recent_observations": [
            {"loinc_code": loinc, "value": val, "unit": unit, "effective_datetime": eff}
            for loinc, val, unit, eff in (obs or [])
        ],
        "detected_issues": [
            {"code": c, "identified_datetime": d, "severity": s}
            for c, d, s in (issues or [])
        ],
    }


def _cohort(rows: list[dict[str, Any]]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(schema=_COHORT_SCHEMA)
    return pl.DataFrame(rows, schema=_COHORT_SCHEMA)


def _stratum(
    *,
    drugs: list[str] | None,
    event_condition: str,
    conditions: list[str] | None = None,
    age_band: str | None = None,
    sex: str | None = None,
) -> Stratum:
    return Stratum(
        drug_combination=drugs,
        condition_combination=conditions,
        age_band=age_band,
        sex=sex,
        event_condition=event_condition,
    )


# --------------------------------------------------------------------------- #
# Output-shape contract
# --------------------------------------------------------------------------- #


def test_returns_polars_dataframe_with_expected_columns() -> None:
    df = extract_events(_cohort([]), _stratum(drugs=None, event_condition="bleeding"), 365)
    assert isinstance(df, pl.DataFrame)
    assert set(df.columns) == {
        "patient_id",
        "event_type",
        "event_date",
        "severity",
        "source_resource_type",
    }


def test_empty_cohort_returns_empty_dataframe() -> None:
    df = extract_events(
        _cohort([]), _stratum(drugs=[RX_WARFARIN], event_condition="bleeding"), 365
    )
    assert df.height == 0


def test_thresholds_module_constant_carries_assumptions() -> None:
    assert THRESHOLDS["aki_creatinine_multiplier"] == 1.5
    assert THRESHOLDS["hypoglycaemia_glucose_mmol_per_L"] == 3.0
    assert THRESHOLDS["lft_alt_multiplier_of_uln"] == 3.0
    assert THRESHOLDS["lft_alt_uln_u_per_L"] == 40.0


# --------------------------------------------------------------------------- #
# Time-anchoring — exposure / window edges
# --------------------------------------------------------------------------- #


def test_event_before_exposure_excluded() -> None:
    cohort = _cohort(
        [
            _row(
                "pX",
                meds=[(RX_WARFARIN, "2024-01-01"), (RX_AMIODARONE, "2025-10-22")],
                conds=[("74474003", "K92.2", "2024-06-15")],  # pre-amiodarone
            )
        ]
    )
    s = _stratum(drugs=[RX_WARFARIN, RX_AMIODARONE], event_condition="bleeding")
    assert extract_events(cohort, s, 365).height == 0


def test_event_after_window_excluded() -> None:
    cohort = _cohort(
        [
            _row(
                "pY",
                meds=[(RX_WARFARIN, "2024-01-01"), (RX_AMIODARONE, "2024-01-01")],
                conds=[("74474003", "K92.2", "2025-01-02")],  # 367 days post-exposure
            )
        ]
    )
    s = _stratum(drugs=[RX_WARFARIN, RX_AMIODARONE], event_condition="bleeding")
    assert extract_events(cohort, s, 365).height == 0


def test_event_on_exposure_day_included() -> None:
    cohort = _cohort(
        [
            _row(
                "pZ",
                meds=[(RX_WARFARIN, "2025-10-22"), (RX_AMIODARONE, "2025-10-22")],
                conds=[("74474003", "K92.2", "2025-10-22")],
            )
        ]
    )
    s = _stratum(drugs=[RX_WARFARIN, RX_AMIODARONE], event_condition="bleeding")
    df = extract_events(cohort, s, 365)
    assert df.height == 1
    assert df.row(0, named=True)["event_type"] == "bleeding"


def test_event_on_window_edge_included() -> None:
    cohort = _cohort(
        [
            _row(
                "pW",
                meds=[(RX_WARFARIN, "2024-01-01"), (RX_AMIODARONE, "2024-01-01")],
                conds=[("74474003", "K92.2", "2024-12-31")],  # exactly 365 days
            )
        ]
    )
    s = _stratum(drugs=[RX_WARFARIN, RX_AMIODARONE], event_condition="bleeding")
    assert extract_events(cohort, s, 365).height == 1


# --------------------------------------------------------------------------- #
# Stratum exposure semantics
# --------------------------------------------------------------------------- #


def test_patient_missing_a_stratum_drug_not_exposed() -> None:
    cohort = _cohort(
        [
            _row(
                "pNoAmio",
                meds=[(RX_WARFARIN, "2024-01-01")],
                conds=[("74474003", "K92.2", "2025-06-15")],
            )
        ]
    )
    s = _stratum(drugs=[RX_WARFARIN, RX_AMIODARONE], event_condition="bleeding")
    assert extract_events(cohort, s, 365).height == 0


def test_stratum_with_no_drug_combo_returns_no_events() -> None:
    cohort = _cohort(
        [_row("p0", obs=[(LOINC_GLUCOSE, 2.5, "mmol/L", "2026-04-01")])]
    )
    s = _stratum(drugs=None, event_condition="hypoglycaemia")
    assert extract_events(cohort, s, 365).height == 0


def test_sex_and_age_filters_drop_non_matching_patients() -> None:
    cohort = _cohort(
        [
            _row(
                "pYoungM",
                age=40,
                sex="male",
                meds=[(RX_GLICLAZIDE, "2025-01-01")],
                obs=[(LOINC_GLUCOSE, 2.5, "mmol/L", "2025-06-01")],
            ),
            _row(
                "pOldF",
                age=80,
                sex="female",
                meds=[(RX_GLICLAZIDE, "2025-01-01")],
                obs=[(LOINC_GLUCOSE, 2.5, "mmol/L", "2025-06-01")],
            ),
        ]
    )
    s = _stratum(
        drugs=[RX_GLICLAZIDE],
        event_condition="hypoglycaemia",
        age_band="75+",
        sex="female",
    )
    df = extract_events(cohort, s, 365)
    assert df.height == 1
    assert df.row(0, named=True)["patient_id"] == "pOldF"


def test_condition_combination_filters_out_patient_missing_required_condition() -> None:
    cohort = _cohort(
        [
            _row(
                "pNoAF",
                meds=[(RX_WARFARIN, "2024-01-01"), (RX_AMIODARONE, "2024-01-01")],
                conds=[("74474003", "K92.2", "2024-06-15")],
            )
        ]
    )
    s = _stratum(
        drugs=[RX_WARFARIN, RX_AMIODARONE],
        event_condition="bleeding",
        conditions=["49436004"],  # require atrial fibrillation, not held
    )
    assert extract_events(cohort, s, 365).height == 0


# --------------------------------------------------------------------------- #
# Observation threshold rules
# --------------------------------------------------------------------------- #


def test_aki_observation_above_baseline_multiplier_triggers_event() -> None:
    cohort = _cohort(
        [
            _row(
                "pAKI",
                meds=[(RX_LISINOPRIL, "2025-01-01")],
                obs=[
                    (LOINC_CREATININE, 90.0, "umol/L", "2025-02-01"),
                    (LOINC_CREATININE, 200.0, "umol/L", "2025-06-01"),
                ],
            )
        ]
    )
    df = extract_events(cohort, _stratum(drugs=[RX_LISINOPRIL], event_condition="AKI"), 365)
    assert df.height == 1
    row = df.row(0, named=True)
    assert row["event_type"] == "AKI"
    assert row["source_resource_type"] == "Observation"


def test_aki_observation_below_threshold_no_event() -> None:
    cohort = _cohort(
        [
            _row(
                "pNoAKI",
                meds=[(RX_LISINOPRIL, "2025-01-01")],
                obs=[
                    (LOINC_CREATININE, 90.0, "umol/L", "2025-02-01"),
                    (LOINC_CREATININE, 120.0, "umol/L", "2025-06-01"),
                ],
            )
        ]
    )
    assert (
        extract_events(
            cohort, _stratum(drugs=[RX_LISINOPRIL], event_condition="AKI"), 365
        ).height
        == 0
    )


def test_hypoglycaemia_threshold_rule() -> None:
    cohort = _cohort(
        [
            _row(
                "pHypo",
                meds=[(RX_GLICLAZIDE, "2025-01-01")],
                obs=[(LOINC_GLUCOSE, 2.6, "mmol/L", "2026-01-01")],
            ),
            _row(
                "pEugly",
                meds=[(RX_GLICLAZIDE, "2025-01-01")],
                obs=[(LOINC_GLUCOSE, 4.5, "mmol/L", "2026-01-01")],
            ),
        ]
    )
    df = extract_events(
        cohort, _stratum(drugs=[RX_GLICLAZIDE], event_condition="hypoglycaemia"), 730
    )
    assert df.height == 1
    assert df.row(0, named=True)["patient_id"] == "pHypo"


def test_lft_threshold_rule() -> None:
    cohort = _cohort(
        [
            _row(
                "pLFT",
                meds=[(RX_METHOTREXATE, "2024-01-01")],
                obs=[(LOINC_ALT, 150.0, "U/L", "2025-09-01")],
            ),
            _row(
                "pLFTok",
                meds=[(RX_METHOTREXATE, "2024-01-01")],
                obs=[(LOINC_ALT, 100.0, "U/L", "2025-09-01")],
            ),
        ]
    )
    df = extract_events(
        cohort,
        _stratum(drugs=[RX_METHOTREXATE], event_condition="LFT_elevation"),
        730,
    )
    assert df.height == 1
    assert df.row(0, named=True)["patient_id"] == "pLFT"


def test_observation_thresholds_overridable() -> None:
    cohort = _cohort(
        [
            _row(
                "pCustom",
                meds=[(RX_GLICLAZIDE, "2025-01-01")],
                obs=[(LOINC_GLUCOSE, 3.5, "mmol/L", "2026-01-01")],
            )
        ]
    )
    df = extract_events(
        cohort,
        _stratum(drugs=[RX_GLICLAZIDE], event_condition="hypoglycaemia"),
        730,
        observation_thresholds={"hypoglycaemia_glucose_mmol_per_L": 4.0},
    )
    assert df.height == 1


# --------------------------------------------------------------------------- #
# DetectedIssue + dedup + event_condition gating
# --------------------------------------------------------------------------- #


def test_detected_issue_in_window_counts_as_event() -> None:
    cohort = _cohort(
        [
            _row(
                "pDI",
                meds=[(RX_WARFARIN, "2025-01-01"), (RX_AMIODARONE, "2025-01-01")],
                issues=[("bleeding", "2025-06-01", "moderate")],
            )
        ]
    )
    df = extract_events(
        cohort,
        _stratum(drugs=[RX_WARFARIN, RX_AMIODARONE], event_condition="bleeding"),
        365,
    )
    assert df.height == 1
    assert df.row(0, named=True)["source_resource_type"] == "DetectedIssue"


def test_dedup_condition_wins_over_observation_same_day() -> None:
    cohort = _cohort(
        [
            _row(
                "pDup",
                meds=[(RX_LISINOPRIL, "2025-01-01")],
                conds=[("14669001", "N17.9", "2026-01-15")],
                obs=[
                    (LOINC_CREATININE, 90.0, "umol/L", "2025-02-01"),
                    (LOINC_CREATININE, 200.0, "umol/L", "2026-01-15"),
                ],
            )
        ]
    )
    df = extract_events(
        cohort, _stratum(drugs=[RX_LISINOPRIL], event_condition="AKI"), 730
    )
    assert df.height == 1
    assert df.row(0, named=True)["source_resource_type"] == "Condition"


def test_only_events_matching_stratum_event_condition_returned() -> None:
    cohort = _cohort(
        [
            _row(
                "pMixed",
                meds=[(RX_WARFARIN, "2025-01-01"), (RX_AMIODARONE, "2025-01-01")],
                conds=[
                    ("74474003", "K92.2", "2025-06-01"),
                    ("14669001", "N17.9", "2025-07-01"),
                ],
            )
        ]
    )
    s_bleed = _stratum(drugs=[RX_WARFARIN, RX_AMIODARONE], event_condition="bleeding")
    s_aki = _stratum(drugs=[RX_WARFARIN, RX_AMIODARONE], event_condition="AKI")
    assert extract_events(cohort, s_bleed, 365).row(0, named=True)["event_type"] == "bleeding"
    assert extract_events(cohort, s_aki, 365).row(0, named=True)["event_type"] == "AKI"


# --------------------------------------------------------------------------- #
# V-CONT-001 demo workspace integration
# --------------------------------------------------------------------------- #


def _bundle_to_row(bundle: dict[str, Any]) -> dict[str, Any]:
    patient_id, sex, age = "", "unknown", 0
    meds: list[dict[str, str]] = []
    conds: list[dict[str, str]] = []
    obs: list[dict[str, Any]] = []
    issues: list[dict[str, str]] = []
    rxn_sys = "http://www.nlm.nih.gov/research/umls/rxnorm"
    snomed_sys = "http://snomed.info/sct"
    icd_sys = "http://hl7.org/fhir/sid/icd-10"
    loinc_sys = "http://loinc.org"
    for entry in bundle.get("entry", []):
        r = entry["resource"]
        rt = r["resourceType"]
        if rt == "Patient":
            patient_id = str(r["id"])
            sex = str(r.get("gender") or "unknown")
            bd = r.get("birthDate") or ""
            age = (2026 - int(bd[:4])) if bd else 0
        elif rt == "MedicationRequest":
            for c in r.get("medicationCodeableConcept", {}).get("coding", []):
                if c.get("system") == rxn_sys:
                    meds.append(
                        {
                            "rxnorm_code": str(c["code"]),
                            "authored_on": str(r.get("authoredOn") or ""),
                        }
                    )
        elif rt == "Condition":
            snomed = icd10 = ""
            for c in r.get("code", {}).get("coding", []):
                if c.get("system") == snomed_sys:
                    snomed = str(c["code"])
                elif c.get("system") == icd_sys:
                    icd10 = str(c["code"])
            onset = r.get("onsetDateTime") or (r.get("onsetPeriod") or {}).get("start") or ""
            conds.append(
                {"snomed_code": snomed, "icd10_code": icd10, "onset_datetime": str(onset)}
            )
        elif rt == "Observation":
            loinc = ""
            for c in r.get("code", {}).get("coding", []):
                if c.get("system") == loinc_sys:
                    loinc = str(c["code"])
                    break
            vq = r.get("valueQuantity") or {}
            obs.append(
                {
                    "loinc_code": loinc,
                    "value": float(vq["value"]) if isinstance(vq.get("value"), (int, float)) else 0.0,
                    "unit": str(vq.get("unit") or ""),
                    "effective_datetime": str(r.get("effectiveDateTime") or ""),
                }
            )
        elif rt == "DetectedIssue":
            issues.append(
                {
                    "code": str((r.get("code") or {}).get("text") or ""),
                    "identified_datetime": str(r.get("identifiedDateTime") or ""),
                    "severity": str(r.get("severity") or "moderate"),
                }
            )
    return {
        "patient_id": patient_id,
        "age": age,
        "sex": sex,
        "medication_exposures": meds,
        "recent_conditions": conds,
        "recent_observations": obs,
        "detected_issues": issues,
    }


def _load_cluster(cluster_id: str) -> pl.DataFrame:
    rows = [
        _bundle_to_row(json.loads(p.read_text()))
        for p in sorted((BUNDLES_ROOT / cluster_id).glob("*.json"))
    ]
    return pl.DataFrame(rows, schema=_COHORT_SCHEMA)


@pytest.fixture(scope="module")
def cluster1_cohort() -> pl.DataFrame:
    return _load_cluster("patient-cluster-1")


@pytest.fixture(scope="module")
def cluster2_cohort() -> pl.DataFrame:
    return _load_cluster("patient-cluster-2")


@pytest.fixture(scope="module")
def cluster3_cohort() -> pl.DataFrame:
    return _load_cluster("patient-cluster-3")


@pytest.fixture(scope="module")
def cluster4_cohort() -> pl.DataFrame:
    return _load_cluster("patient-cluster-4")


@pytest.fixture(scope="module")
def controls_cohort() -> pl.DataFrame:
    return _load_cluster("controls")


def test_cluster1_recovers_15_bleeding_events(cluster1_cohort: pl.DataFrame) -> None:
    assert cluster1_cohort.height == 15
    df = extract_events(
        cluster1_cohort,
        _stratum(drugs=[RX_WARFARIN, RX_AMIODARONE], event_condition="bleeding"),
        730,
    )
    assert df.height == 15
    assert set(df["patient_id"].to_list()) == {
        f"vigil-c1-{i:03d}" for i in range(1, 16)
    }
    assert all(t == "bleeding" for t in df["event_type"].to_list())


def test_cluster2_recovers_12_aki_events(cluster2_cohort: pl.DataFrame) -> None:
    assert cluster2_cohort.height == 12
    df = extract_events(
        cluster2_cohort,
        _stratum(
            drugs=[RX_IBUPROFEN, RX_LISINOPRIL, RX_FUROSEMIDE],
            event_condition="AKI",
        ),
        730,
    )
    assert df.height == 12
    assert all(t == "AKI" for t in df["event_type"].to_list())


def test_cluster3_recovers_10_hypoglycaemia_events(cluster3_cohort: pl.DataFrame) -> None:
    assert cluster3_cohort.height == 10
    df = extract_events(
        cluster3_cohort,
        _stratum(drugs=[RX_GLICLAZIDE], event_condition="hypoglycaemia"),
        730,
    )
    assert df.height == 10
    assert all(t == "hypoglycaemia" for t in df["event_type"].to_list())


def test_cluster4_recovers_8_lft_events_observation_only(
    cluster4_cohort: pl.DataFrame,
) -> None:
    # Cluster-4 deliberately has NO Condition resources for hepatotoxicity —
    # detection keys on Observation thresholds alone.
    assert cluster4_cohort.height == 8
    df = extract_events(
        cluster4_cohort,
        _stratum(drugs=[RX_METHOTREXATE], event_condition="LFT_elevation"),
        1095,
    )
    assert df.height == 8
    assert all(t == "LFT_elevation" for t in df["event_type"].to_list())
    assert all(s == "Observation" for s in df["source_resource_type"].to_list())


def test_controls_yield_zero_events(controls_cohort: pl.DataFrame) -> None:
    assert controls_cohort.height == 20
    df = extract_events(
        controls_cohort,
        _stratum(drugs=[RX_WARFARIN, RX_AMIODARONE], event_condition="bleeding"),
        730,
    )
    assert df.height == 0

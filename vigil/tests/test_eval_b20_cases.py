"""V-EVAL-B20 — schema-validator + corpus tests for the B20 baseline-calibration cases.

Scope:
- 20 case files at vigil/evals/cases/baseline_calibration/b_NNN_<slug>.json with
  monotonic IDs b_001..b_020.
- Each case cross-checks against the committed FAERS seed at
  vigil/data/faers_seed.parquet (curated drug-event pairs).
- ≥7 distinct drug classes covered.
- Validator (_validate.py) is stand-alone — no engine deps — and is what V-CODE-205
  will reuse when wiring real baseline lookups.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vigil.evals.cases.baseline_calibration import _validate

CASE_DIR = Path(_validate.__file__).resolve().parent


def _snapshot_date() -> str:
    return _validate.expected_snapshot_date()


def test_twenty_case_files_exist() -> None:
    files = _validate.discover_case_files()
    assert len(files) == 20, f"expected 20 cases, got {len(files)}"


def test_monotonic_ids() -> None:
    files = _validate.discover_case_files()
    for i, path in enumerate(files, start=1):
        with path.open() as f:
            case = json.load(f)
        assert case["case_id"].startswith(
            f"b_{i:03d}_"
        ), f"file {path.name} has case_id {case['case_id']!r}, expected prefix b_{i:03d}_"


def test_validator_passes_on_all_cases() -> None:
    count, errors, _ = _validate.validate_all()
    assert errors == [], "Validation errors:\n" + "\n".join(errors)
    assert count == 20


def test_drug_class_diversity_at_least_seven() -> None:
    _, _, drug_classes = _validate.validate_all()
    assert (
        len(drug_classes) >= 7
    ), f"need ≥7 distinct drug classes, got {len(drug_classes)}: {sorted(drug_classes)}"


def test_n_reports_matches_seed() -> None:
    """Every case's n_reports must equal the seed parquet's report_count."""
    seed = _validate.load_seed_index()
    for path in _validate.discover_case_files():
        with path.open() as f:
            case = json.load(f)
        fr = case["faers_reference"]
        key = (fr["drug_name"].lower().strip(), fr["event_pt"].lower().strip())
        assert key in seed, f"{case['case_id']}: ({key!r}) not in seed"
        assert (
            fr["n_reports"] == seed[key]
        ), f"{case['case_id']}: n_reports {fr['n_reports']} != seed {seed[key]}"


def test_rate_matches_derivation_formula() -> None:
    """rate_per_1000_patient_days must equal round(n_reports / RATE_DIVISOR, 4)."""
    for path in _validate.discover_case_files():
        with path.open() as f:
            case = json.load(f)
        fr = case["faers_reference"]
        expected = round(fr["n_reports"] / _validate.RATE_DIVISOR, 4)
        assert fr["rate_per_1000_patient_days"] == pytest.approx(
            expected, rel=1e-6, abs=1e-4
        ), f"{case['case_id']}: rate {fr['rate_per_1000_patient_days']} != formula {expected}"


def test_validator_catches_missing_seed_row() -> None:
    seed = _validate.load_seed_index()
    snap = _snapshot_date()
    case = {
        "case_id": "b_001_fake_pair",
        "description": "fake",
        "drug_class": "fictional",
        "stratum": {"drug_combination": ["99999"], "event_condition": "00000"},
        "faers_reference": {
            "drug_name": "nonexistentdrug",
            "event_pt": "nonexistentevent",
            "rate_per_1000_patient_days": 0.001,
            "n_reports": 5,
            "openfda_query_url": "https://api.fda.gov/drug/event.json?search=fake",
            "snapshot_date": snap,
            "derivation": "report_count / 5000",
        },
        "expected": {"vigil_baseline_within_pct": 15, "baseline_source": "faers_prior"},
    }
    errors = _validate.validate_case(case, 1, seed, snap)
    assert any("not in FAERS seed" in e for e in errors), errors


def test_validator_catches_n_reports_mismatch() -> None:
    seed = _validate.load_seed_index()
    snap = _snapshot_date()
    case = {
        "case_id": "b_001_warfarin_haemorrhage",
        "description": "x",
        "drug_class": "anticoagulants",
        "stratum": {"drug_combination": ["11289"], "event_condition": "131148009"},
        "faers_reference": {
            "drug_name": "warfarin",
            "event_pt": "haemorrhage",
            "rate_per_1000_patient_days": 3.9546,
            "n_reports": 1,
            "openfda_query_url": "x",
            "snapshot_date": snap,
            "derivation": "report_count / 5000",
        },
        "expected": {"vigil_baseline_within_pct": 15, "baseline_source": "faers_prior"},
    }
    errors = _validate.validate_case(case, 1, seed, snap)
    assert any("n_reports" in e for e in errors), errors


def test_validator_catches_snapshot_mismatch() -> None:
    seed = _validate.load_seed_index()
    snap = _snapshot_date()
    case = {
        "case_id": "b_001_warfarin_haemorrhage",
        "description": "x",
        "drug_class": "anticoagulants",
        "stratum": {"drug_combination": ["11289"], "event_condition": "131148009"},
        "faers_reference": {
            "drug_name": "warfarin",
            "event_pt": "haemorrhage",
            "rate_per_1000_patient_days": round(19773 / _validate.RATE_DIVISOR, 4),
            "n_reports": 19773,
            "openfda_query_url": "x",
            "snapshot_date": "1999-01-01",
            "derivation": "report_count / 5000",
        },
        "expected": {"vigil_baseline_within_pct": 15, "baseline_source": "faers_prior"},
    }
    errors = _validate.validate_case(case, 1, seed, snap)
    assert any("snapshot_date" in e for e in errors), errors


def test_validator_catches_rate_formula_violation() -> None:
    seed = _validate.load_seed_index()
    snap = _snapshot_date()
    case = {
        "case_id": "b_001_warfarin_haemorrhage",
        "description": "x",
        "drug_class": "anticoagulants",
        "stratum": {"drug_combination": ["11289"], "event_condition": "131148009"},
        "faers_reference": {
            "drug_name": "warfarin",
            "event_pt": "haemorrhage",
            "rate_per_1000_patient_days": 99.9,
            "n_reports": 19773,
            "openfda_query_url": "x",
            "snapshot_date": snap,
            "derivation": "report_count / 5000",
        },
        "expected": {"vigil_baseline_within_pct": 15, "baseline_source": "faers_prior"},
    }
    errors = _validate.validate_case(case, 1, seed, snap)
    assert any("rate" in e for e in errors), errors


def test_validator_catches_missing_top_keys() -> None:
    seed = _validate.load_seed_index()
    snap = _snapshot_date()
    case: dict = {"case_id": "b_001_x"}
    errors = _validate.validate_case(case, 1, seed, snap)
    assert any("top-level missing keys" in e for e in errors), errors


def test_validator_catches_wrong_id_prefix() -> None:
    seed = _validate.load_seed_index()
    snap = _snapshot_date()
    case = {
        "case_id": "b_005_warfarin_haemorrhage",
        "description": "x",
        "drug_class": "anticoagulants",
        "stratum": {"drug_combination": ["11289"], "event_condition": "131148009"},
        "faers_reference": {
            "drug_name": "warfarin",
            "event_pt": "haemorrhage",
            "rate_per_1000_patient_days": round(19773 / _validate.RATE_DIVISOR, 4),
            "n_reports": 19773,
            "openfda_query_url": "x",
            "snapshot_date": snap,
            "derivation": "report_count / 5000",
        },
        "expected": {"vigil_baseline_within_pct": 15, "baseline_source": "faers_prior"},
    }
    errors = _validate.validate_case(case, 1, seed, snap)
    assert any("expected prefix b_001_" in e for e in errors), errors


def test_validator_catches_wrong_baseline_source() -> None:
    seed = _validate.load_seed_index()
    snap = _snapshot_date()
    case = {
        "case_id": "b_001_warfarin_haemorrhage",
        "description": "x",
        "drug_class": "anticoagulants",
        "stratum": {"drug_combination": ["11289"], "event_condition": "131148009"},
        "faers_reference": {
            "drug_name": "warfarin",
            "event_pt": "haemorrhage",
            "rate_per_1000_patient_days": round(19773 / _validate.RATE_DIVISOR, 4),
            "n_reports": 19773,
            "openfda_query_url": "x",
            "snapshot_date": snap,
            "derivation": "report_count / 5000",
        },
        "expected": {"vigil_baseline_within_pct": 15, "baseline_source": "workspace"},
    }
    errors = _validate.validate_case(case, 1, seed, snap)
    assert any("baseline_source" in e for e in errors), errors


def test_validator_catches_wrong_within_pct() -> None:
    seed = _validate.load_seed_index()
    snap = _snapshot_date()
    case = {
        "case_id": "b_001_warfarin_haemorrhage",
        "description": "x",
        "drug_class": "anticoagulants",
        "stratum": {"drug_combination": ["11289"], "event_condition": "131148009"},
        "faers_reference": {
            "drug_name": "warfarin",
            "event_pt": "haemorrhage",
            "rate_per_1000_patient_days": round(19773 / _validate.RATE_DIVISOR, 4),
            "n_reports": 19773,
            "openfda_query_url": "x",
            "snapshot_date": snap,
            "derivation": "report_count / 5000",
        },
        "expected": {"vigil_baseline_within_pct": 25, "baseline_source": "faers_prior"},
    }
    errors = _validate.validate_case(case, 1, seed, snap)
    assert any("vigil_baseline_within_pct" in e for e in errors), errors


def test_validator_catches_invalid_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If a case file is malformed JSON, validate_all reports it (doesn't crash)."""
    bad_dir = tmp_path / "baseline_calibration"
    bad_dir.mkdir()
    (bad_dir / "b_001_broken.json").write_text("{not json")
    monkeypatch.setattr(_validate, "CASE_DIR", bad_dir)
    _, errors, _ = _validate.validate_all()
    assert any("invalid JSON" in e for e in errors), errors


def test_main_returns_zero_when_clean(capsys: pytest.CaptureFixture[str]) -> None:
    rc = _validate.main()
    assert rc == 0
    out = capsys.readouterr().out
    assert "All cases pass" in out
    assert "Drug-class diversity" in out


def test_main_returns_one_when_dirty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_dir = tmp_path / "baseline_calibration"
    bad_dir.mkdir()
    (bad_dir / "b_001_broken.json").write_text("{not json")
    monkeypatch.setattr(_validate, "CASE_DIR", bad_dir)
    rc = _validate.main()
    assert rc == 1
    assert "ERRORS" in capsys.readouterr().out

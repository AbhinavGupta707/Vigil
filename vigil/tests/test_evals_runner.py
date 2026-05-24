"""V-EVAL-C30 — pytest harness for the cluster-detection eval runner.

Covers:
  * Schema validation (positive and negative paths).
  * Corpus invariants (30 cases, 10/10/10 distribution, hero bundles, FDR).
  * Stub evaluator returns PENDING_DETECT_ENGINE while V-CODE-201..204 are
    unwired, so the runner exits 0 (no failures) but never claims false
    success.
  * CLI entry points: ``--frozen submission-v1`` and the
    rejected-on-unknown-tag path.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from vigil.evals import runner
from vigil.evals.runner import (
    MAX_EXPECTED_FDR,
    CaseStatus,
    EvalCase,
    RangeSpec,
    assert_corpus_shape,
    evaluate_case,
    load_cases,
    main,
    summarise,
)

HERO_BUNDLE_ROOT = Path(__file__).resolve().parent.parent / "fhir-bundles"
HERO_CASE_PREFIXES = ("c_001", "c_002", "c_003", "c_004")


# --------------------------------------------------------------------------- #
# Corpus invariants
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def loaded_cases() -> list[EvalCase]:
    return load_cases()


def test_loaded_thirty_cases(loaded_cases: list[EvalCase]) -> None:
    assert len(loaded_cases) == 30


def test_corpus_distribution_is_ten_ten_ten(loaded_cases: list[EvalCase]) -> None:
    report = summarise(loaded_cases, [evaluate_case(c) for c in loaded_cases])
    assert report.n_true_positive == 10
    assert report.n_near_threshold == 10
    assert report.n_null == 10


def test_case_ids_unique(loaded_cases: list[EvalCase]) -> None:
    ids = [c.case_id for c in loaded_cases]
    assert len(set(ids)) == len(ids)


def test_hero_clusters_reference_v_cont_001_bundles(
    loaded_cases: list[EvalCase],
) -> None:
    heroes = {c.case_id[:5]: c for c in loaded_cases if c.case_id[:5] in HERO_CASE_PREFIXES}
    assert set(heroes.keys()) == set(HERO_CASE_PREFIXES)
    expected_bundle_dirs = {
        "c_001": "patient-cluster-1",
        "c_002": "patient-cluster-2",
        "c_003": "patient-cluster-3",
        "c_004": "patient-cluster-4",
    }
    for prefix, case in heroes.items():
        cited = case.source_bundles or []
        assert any(
            expected_bundle_dirs[prefix] in s for s in cited
        ), f"{case.case_id} must cite {expected_bundle_dirs[prefix]}"
        # And the cited directory exists in the worktree (V-CONT-001 deliverable).
        assert (HERO_BUNDLE_ROOT / expected_bundle_dirs[prefix]).is_dir()


def test_assert_corpus_shape_passes(loaded_cases: list[EvalCase]) -> None:
    report = summarise(loaded_cases, [evaluate_case(c) for c in loaded_cases])
    assert_corpus_shape(report)
    assert report.expected_fdr <= MAX_EXPECTED_FDR


# --------------------------------------------------------------------------- #
# Schema validation
# --------------------------------------------------------------------------- #


def _minimal_true_positive_payload() -> dict:
    return {
        "case_id": "c_999_synthetic_tp",
        "category": "true_positive",
        "description": "synthetic in-memory TP for schema test",
        "source_bundles": ["vigil/fhir-bundles/patient-cluster-1/"],
        "cohort_snapshot": {
            "n_patients": 10,
            "stratum": {
                "drug_combination": ["11289", "703"],
                "condition_combination": ["49436004"],
                "age_band": "65-plus",
                "sex": None,
                "event_condition": "74474003",
            },
            "window_days": 30,
            "observed_events": 4,
            "baseline_expected": 0.5,
            "baseline_source": "faers_prior",
        },
        "expected": {
            "flag": True,
            "z_score": {"min": 4.5, "max": 6.0},
            "bocpd_posterior": {"min": 0.96, "max": 0.999},
            "cusum_alarmed": True,
            "agreeing_methods": ["poisson_z", "bocpd", "cusum"],
            "bh_q_value": {"max": 0.05},
        },
    }


def test_minimal_tp_payload_validates() -> None:
    case = EvalCase.model_validate(_minimal_true_positive_payload())
    assert case.expected.flag is True
    assert case.expected.bh_q_value is not None
    assert case.expected.bh_q_value.contains(0.04)
    assert not case.expected.bh_q_value.contains(0.06)


def test_tp_without_bh_q_value_rejected() -> None:
    payload = _minimal_true_positive_payload()
    del payload["expected"]["bh_q_value"]
    with pytest.raises(ValidationError):
        EvalCase.model_validate(payload)


def test_tp_with_partial_agreement_rejected() -> None:
    payload = _minimal_true_positive_payload()
    payload["expected"]["agreeing_methods"] = ["poisson_z", "bocpd"]
    with pytest.raises(ValidationError):
        EvalCase.model_validate(payload)


def test_negative_with_flag_true_rejected() -> None:
    payload = _minimal_true_positive_payload()
    payload["case_id"] = "c_999_bad_null"
    payload["category"] = "null"
    payload["source_bundles"] = None
    # leaves flag=True, which is invalid for category=null
    with pytest.raises(ValidationError):
        EvalCase.model_validate(payload)


def test_negative_with_all_three_methods_rejected() -> None:
    payload = _minimal_true_positive_payload()
    payload["case_id"] = "c_999_bad_near"
    payload["category"] = "near_threshold"
    payload["source_bundles"] = None
    payload["expected"]["flag"] = False
    # still has all three methods agreeing — would have flagged
    with pytest.raises(ValidationError):
        EvalCase.model_validate(payload)


def test_hero_case_without_source_bundles_rejected() -> None:
    payload = _minimal_true_positive_payload()
    payload["case_id"] = "c_001_imposter"
    payload["source_bundles"] = None
    with pytest.raises(ValidationError):
        EvalCase.model_validate(payload)


def test_range_spec_requires_at_least_one_bound() -> None:
    with pytest.raises(ValidationError):
        RangeSpec.model_validate({})


def test_range_spec_rejects_inverted_bounds() -> None:
    with pytest.raises(ValidationError):
        RangeSpec.model_validate({"min": 5.0, "max": 1.0})


def test_range_spec_contains_unbounded_min() -> None:
    spec = RangeSpec.model_validate({"max": 1.0})
    assert spec.contains(-100.0)
    assert spec.contains(1.0)
    assert not spec.contains(1.01)


def test_range_spec_contains_unbounded_max() -> None:
    spec = RangeSpec.model_validate({"min": 0.0})
    assert spec.contains(0.0)
    assert spec.contains(1e9)
    assert not spec.contains(-0.01)


# --------------------------------------------------------------------------- #
# Loader edge cases
# --------------------------------------------------------------------------- #


def test_load_cases_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_cases(tmp_path / "does-not-exist")


def test_load_cases_empty_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_cases(tmp_path)


def test_load_cases_filename_mismatch(tmp_path: Path) -> None:
    payload = _minimal_true_positive_payload()
    payload["case_id"] = "c_999_real_id"
    (tmp_path / "c_111_wrong_id.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="does not match filename stem"):
        load_cases(tmp_path)


# --------------------------------------------------------------------------- #
# Evaluator stub + CLI
# --------------------------------------------------------------------------- #


def test_evaluate_case_returns_pass_or_fail(loaded_cases: list[EvalCase]) -> None:
    """Post V-CODE-204 swap: every case lands as PASS or FAIL, never PENDING."""
    for c in loaded_cases:
        result = evaluate_case(c)
        assert result.status in (CaseStatus.PASS, CaseStatus.FAIL)
        assert result.status != CaseStatus.PENDING_DETECT_ENGINE
        assert result.case_id == c.case_id


def test_evaluate_case_negatives_pass_no_false_positives(
    loaded_cases: list[EvalCase],
) -> None:
    """All 20 negatives (near_threshold + null) must PASS — FDR guardrail.

    A FAIL on a negative case = unexpected flag = false positive. Corpus
    design + ensemble defaults must hold FDR = 0.0 on submission-v1.
    """
    for c in loaded_cases:
        if c.category in ("near_threshold", "null"):
            result = evaluate_case(c)
            assert result.status == CaseStatus.PASS, (
                f"{c.case_id}: false-positive flag = FDR guardrail violation"
            )


def test_cli_frozen_submission_v1_runs_full_corpus(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Frozen submission-v1 now evaluates all 30 cases green."""
    rc = main(["--frozen", "submission-v1"])
    out = capsys.readouterr().out
    assert "V-EVAL-C30 corpus: 30 cases" in out
    assert "10 TP / 10 near / 10 null" in out
    assert "pass:                    30" in out
    assert rc == 0


def test_cli_rejects_unknown_frozen_tag() -> None:
    with pytest.raises(SystemExit):
        main(["--frozen", "submission-v2"])


def test_cli_returns_two_on_missing_cases_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["--frozen", "submission-v1", "--cases-dir", str(tmp_path / "missing")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ERROR loading cases" in err


def test_cli_returns_three_on_truncated_corpus(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # One TP case is not 30/10/10/10 — corpus invariant must fail.
    payload = _minimal_true_positive_payload()
    (tmp_path / "c_999_synthetic_tp.json").write_text(json.dumps(payload))
    payload["case_id"] = "c_999_synthetic_tp"  # already correct
    rc = main(["--frozen", "submission-v1", "--cases-dir", str(tmp_path)])
    assert rc == 3
    err = capsys.readouterr().err
    assert "CORPUS INVARIANT FAILED" in err


def test_supported_frozen_tags_contains_submission_v1() -> None:
    assert "submission-v1" in runner.SUPPORTED_FROZEN_TAGS


# --------------------------------------------------------------------------- #
# Corpus content checks (the 30 case JSON files themselves)
# --------------------------------------------------------------------------- #


def test_every_tp_has_bh_q_value(loaded_cases: list[EvalCase]) -> None:
    for c in loaded_cases:
        if c.category == "true_positive":
            assert c.expected.bh_q_value is not None, c.case_id
            assert c.expected.bh_q_value.max is not None
            assert c.expected.bh_q_value.max <= 0.05


def test_negatives_never_flag(loaded_cases: list[EvalCase]) -> None:
    for c in loaded_cases:
        if c.category in ("near_threshold", "null"):
            assert c.expected.flag is False, c.case_id
            assert len(c.expected.agreeing_methods) < 3


def test_near_threshold_cases_agree_on_at_least_one_method(
    loaded_cases: list[EvalCase],
) -> None:
    for c in loaded_cases:
        if c.category == "near_threshold":
            # The point of near_threshold is *partial* agreement.
            assert len(c.expected.agreeing_methods) >= 1, c.case_id


def test_null_cases_have_no_agreeing_methods(loaded_cases: list[EvalCase]) -> None:
    for c in loaded_cases:
        if c.category == "null":
            assert c.expected.agreeing_methods == [], c.case_id
            assert c.expected.cusum_alarmed is False

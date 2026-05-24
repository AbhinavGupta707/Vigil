"""V-EVAL-T15 — corpus integrity tests for the temporal-specificity eval.

These tests are the gate that fires before the detection engines (BOCPD,
CUSUM) ever consume the corpus. They guarantee:

1. **Set integrity** — exactly 15 ``t_NNN_<slug>.json`` files exist with
   monotonic IDs ``t_001..t_015``.
2. **Schema integrity** — every file validates against the Pydantic schema
   in ``_validate.py`` (covers shape, cross-field length constraints, range
   bounds, scenario-specific invariants).
3. **Scenario mix** — the orchestrator's required mix is present:
   5 sharp rate-doubling, 5 gradual rate-increase, 3 rate-decrease,
   2 edge cases.
4. **Spec §9.3 latency aggregate** — across the 15 cases,
   ``expected.bocpd_detect_within_days`` satisfies median ≤ 5d and p95 ≤ 7d.
5. **Filename ↔ ID discipline** — ``case_id`` starts with the filename's
   ``t_NNN`` prefix so the runner can index cases by either key.

The validator module is loaded by file path (``importlib.util``) so the
test stays decoupled from package layout — ``vigil/evals/cases/`` does not
require ``__init__.py`` files, leaving sibling directory ownership clean
for P3b (cluster_detection corpus).
"""

from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CASES_DIR = REPO_ROOT / "evals" / "cases" / "temporal_specificity"
VALIDATOR_PATH = CASES_DIR / "_validate.py"
_VALIDATOR_MODULE_NAME = "vigil_t15_validate"


def _load_validator() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        _VALIDATOR_MODULE_NAME, VALIDATOR_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load validator from {VALIDATOR_PATH}")
    module = importlib.util.module_from_spec(spec)
    # Register in sys.modules so Pydantic can resolve forward refs (e.g. the
    # ScenarioType alias) via the module's __globals__ at model_validate time.
    sys.modules[_VALIDATOR_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def validator() -> ModuleType:
    return _load_validator()


def test_cases_dir_exists() -> None:
    assert CASES_DIR.is_dir(), f"missing corpus directory: {CASES_DIR}"
    assert VALIDATOR_PATH.is_file(), f"missing validator: {VALIDATOR_PATH}"


def test_fifteen_cases_with_monotonic_ids(validator: ModuleType) -> None:
    files = validator.case_files(CASES_DIR)
    assert len(files) == 15, (
        f"expected 15 t_*.json cases, found {len(files)}: "
        f"{[f.name for f in files]}"
    )
    seqs = [f.name[:5] for f in files]  # 't_001', 't_002', ...
    expected = [f"t_{i:03d}" for i in range(1, 16)]
    assert seqs == expected, f"non-monotonic case IDs: {seqs}"


def test_every_case_validates_against_schema(validator: ModuleType) -> None:
    cases = validator.validate_corpus(CASES_DIR)
    assert len(cases) == 15


def test_case_id_starts_with_filename_prefix(validator: ModuleType) -> None:
    for path in validator.case_files(CASES_DIR):
        case = validator.validate_case_file(path)
        prefix = path.name[:5]
        assert case.case_id.startswith(prefix + "_"), (
            f"case_id {case.case_id!r} in file {path.name!r} must start "
            f"with {prefix!r}_"
        )


def test_scenario_mix_matches_orchestrator_spec(validator: ModuleType) -> None:
    cases = validator.validate_corpus(CASES_DIR)
    counts = Counter(c.scenario_type for c in cases)
    assert counts["sharp_rate_doubling"] == 5, (
        f"expected 5 sharp_rate_doubling, got {counts['sharp_rate_doubling']}"
    )
    assert counts["gradual_rate_increase"] == 5, (
        f"expected 5 gradual_rate_increase, got {counts['gradual_rate_increase']}"
    )
    assert counts["rate_decrease"] == 3, (
        f"expected 3 rate_decrease, got {counts['rate_decrease']}"
    )
    assert counts["edge_change_point_start"] == 1, (
        f"expected 1 edge_change_point_start, got "
        f"{counts['edge_change_point_start']}"
    )
    assert counts["edge_change_point_end"] == 1, (
        f"expected 1 edge_change_point_end, got "
        f"{counts['edge_change_point_end']}"
    )


def test_sharp_rate_doubling_change_points_cover_window(
    validator: ModuleType,
) -> None:
    cases = validator.validate_corpus(CASES_DIR)
    sharp_cps = sorted(
        c.time_series.true_change_point_day
        for c in cases
        if c.scenario_type == "sharp_rate_doubling"
    )
    assert sharp_cps == [30, 50, 70, 90, 110], (
        f"sharp_rate_doubling change-points must be 30/50/70/90/110, "
        f"got {sharp_cps}"
    )


def test_gradual_cases_carry_ramp_duration(validator: ModuleType) -> None:
    cases = validator.validate_corpus(CASES_DIR)
    for c in cases:
        if c.scenario_type == "gradual_rate_increase":
            assert c.time_series.ramp_duration_days == 14, (
                f"{c.case_id}: gradual cases should specify a 14-day ramp, "
                f"got {c.time_series.ramp_duration_days}"
            )
        else:
            assert c.time_series.ramp_duration_days is None, (
                f"{c.case_id}: non-gradual case must not carry "
                f"ramp_duration_days"
            )


def test_rate_decrease_cases_have_negative_z_bound(
    validator: ModuleType,
) -> None:
    cases = validator.validate_corpus(CASES_DIR)
    for c in cases:
        if c.scenario_type == "rate_decrease":
            z = c.expected.z_score_post_change
            assert z.max is not None and z.max < 0, (
                f"{c.case_id}: rate_decrease must bound z_score_post_change.max "
                f"with a negative number, got {z}"
            )
            pre = c.time_series.assumed_baseline_rate_per_day
            post_values = c.time_series.events_per_day_post_change
            assert all(v < pre for v in post_values), (
                f"{c.case_id}: rate_decrease post-change rates must all be "
                f"< baseline {pre}"
            )


def test_assumptions_are_named_per_guardrail(validator: ModuleType) -> None:
    """Hard guardrail: every case names its hazard_rate and baseline rate."""
    cases = validator.validate_corpus(CASES_DIR)
    for c in cases:
        assert c.time_series.assumed_hazard_rate > 0
        assert c.time_series.assumed_baseline_rate_per_day > 0


def test_aggregate_bocpd_latency_meets_spec_9_3(validator: ModuleType) -> None:
    """Spec §9.3 T15 corpus: median ≤ 5d, p95 ≤ 7d."""
    cases = validator.validate_corpus(CASES_DIR)
    latencies = sorted(c.expected.bocpd_detect_within_days for c in cases)
    median = latencies[len(latencies) // 2]
    idx = 0.95 * (len(latencies) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(latencies) - 1)
    p95 = latencies[lo] + (idx - lo) * (latencies[hi] - latencies[lo])
    assert median <= validator.T15_TARGET_MEDIAN_DAYS, (
        f"median bocpd_detect_within_days {median}d > target "
        f"{validator.T15_TARGET_MEDIAN_DAYS}d (latencies: {latencies})"
    )
    assert p95 <= validator.T15_TARGET_P95_DAYS, (
        f"p95 bocpd_detect_within_days {p95}d > target "
        f"{validator.T15_TARGET_P95_DAYS}d (latencies: {latencies})"
    )


# --------------------------------------------------------------------------- #
# Validator coverage — exercise the rejection paths.
# --------------------------------------------------------------------------- #


def _minimal_valid_payload() -> dict[str, object]:
    return {
        "case_id": "t_001_test_sharp_rate_doubling_d10",
        "description": "Minimal valid case for validator coverage tests.",
        "scenario_type": "sharp_rate_doubling",
        "time_series": {
            "window_days": 30,
            "true_change_point_day": 10,
            "assumed_baseline_rate_per_day": 1.0,
            "assumed_hazard_rate": 0.01,
            "events_per_day_pre_change": [1.0] * 10,
            "events_per_day_post_change": [2.0] * 20,
        },
        "stratum": {
            "drug_combination": ["11289", "703"],
            "event_condition": "131148009",
        },
        "expected": {
            "bocpd_detect_within_days": 3,
            "expected_posterior_at_detect": {"min": 0.95, "max": 0.999},
            "cusum_alarm_within_days": 5,
            "z_score_post_change": {"min": 3.0},
        },
    }


def test_validator_rejects_pre_array_length_mismatch(
    validator: ModuleType,
) -> None:
    payload = _minimal_valid_payload()
    payload["time_series"]["events_per_day_pre_change"] = [1.0] * 9  # type: ignore[index]
    with pytest.raises(Exception):  # noqa: B017 — pydantic.ValidationError
        validator.TemporalSpecificityCase.model_validate(payload)


def test_validator_rejects_post_array_length_mismatch(
    validator: ModuleType,
) -> None:
    payload = _minimal_valid_payload()
    payload["time_series"]["events_per_day_post_change"] = [2.0] * 19  # type: ignore[index]
    with pytest.raises(Exception):  # noqa: B017
        validator.TemporalSpecificityCase.model_validate(payload)


def test_validator_rejects_negative_event_count(validator: ModuleType) -> None:
    payload = _minimal_valid_payload()
    payload["time_series"]["events_per_day_post_change"] = [-1.0] + [2.0] * 19  # type: ignore[index]
    with pytest.raises(Exception):  # noqa: B017
        validator.TemporalSpecificityCase.model_validate(payload)


def test_validator_rejects_change_point_beyond_window(
    validator: ModuleType,
) -> None:
    payload = _minimal_valid_payload()
    payload["time_series"]["window_days"] = 30  # type: ignore[index]
    payload["time_series"]["true_change_point_day"] = 30  # type: ignore[index]
    payload["time_series"]["events_per_day_pre_change"] = [1.0] * 30  # type: ignore[index]
    payload["time_series"]["events_per_day_post_change"] = []  # type: ignore[index]
    with pytest.raises(Exception):  # noqa: B017
        validator.TemporalSpecificityCase.model_validate(payload)


def test_validator_rejects_unknown_top_level_key(validator: ModuleType) -> None:
    payload = _minimal_valid_payload()
    payload["extra_unknown_field"] = "not allowed"
    with pytest.raises(Exception):  # noqa: B017
        validator.TemporalSpecificityCase.model_validate(payload)


def test_validator_rejects_gradual_without_ramp_duration(
    validator: ModuleType,
) -> None:
    payload = _minimal_valid_payload()
    payload["scenario_type"] = "gradual_rate_increase"
    # ramp_duration_days intentionally absent
    with pytest.raises(Exception):  # noqa: B017
        validator.TemporalSpecificityCase.model_validate(payload)


def test_validator_rejects_sharp_with_ramp_duration(
    validator: ModuleType,
) -> None:
    payload = _minimal_valid_payload()
    payload["time_series"]["ramp_duration_days"] = 14  # type: ignore[index]
    with pytest.raises(Exception):  # noqa: B017
        validator.TemporalSpecificityCase.model_validate(payload)


def test_validator_rejects_edge_start_with_late_change_point(
    validator: ModuleType,
) -> None:
    payload = _minimal_valid_payload()
    payload["scenario_type"] = "edge_change_point_start"
    # change_point=10 inside the boundary tolerance is allowed; bump past
    payload["time_series"]["true_change_point_day"] = 15  # type: ignore[index]
    payload["time_series"]["events_per_day_pre_change"] = [1.0] * 15  # type: ignore[index]
    payload["time_series"]["events_per_day_post_change"] = [2.0] * 15  # type: ignore[index]
    with pytest.raises(Exception):  # noqa: B017
        validator.TemporalSpecificityCase.model_validate(payload)


def test_validator_rejects_posterior_min_gt_max(validator: ModuleType) -> None:
    payload = _minimal_valid_payload()
    payload["expected"]["expected_posterior_at_detect"] = {  # type: ignore[index]
        "min": 0.99,
        "max": 0.95,
    }
    with pytest.raises(Exception):  # noqa: B017
        validator.TemporalSpecificityCase.model_validate(payload)


def test_validator_rejects_z_score_without_any_bound(
    validator: ModuleType,
) -> None:
    payload = _minimal_valid_payload()
    payload["expected"]["z_score_post_change"] = {}  # type: ignore[index]
    with pytest.raises(Exception):  # noqa: B017
        validator.TemporalSpecificityCase.model_validate(payload)


def test_validate_case_file_rejects_bad_filename(
    validator: ModuleType, tmp_path: Path
) -> None:
    bad = tmp_path / "not_a_t_case.json"
    bad.write_text("{}")
    with pytest.raises(ValueError, match="does not match"):
        validator.validate_case_file(bad)


def test_validate_case_file_rejects_prefix_mismatch(
    validator: ModuleType, tmp_path: Path
) -> None:
    import json as _json

    payload = _minimal_valid_payload()
    payload["case_id"] = "t_999_some_other_id"  # mismatches filename prefix
    target = tmp_path / "t_001_filename_says_001.json"
    target.write_text(_json.dumps(payload))
    with pytest.raises(ValueError, match="does not start with filename prefix"):
        validator.validate_case_file(target)

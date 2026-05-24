"""V-EVAL-T15 — schema validator for the temporal-specificity eval corpus.

15 hand-authored time-series cases live alongside this file as
``t_NNN_<slug>.json``. Each case engineers a known change-point at a known
time and asserts the expected detection latency from Vigil's BOCPD + CUSUM
engines (V-CODE-202 / V-CODE-203). The runner (vigil/evals/runner.py, P3b)
will later consume these cases, run them through the detection engines, and
compare observed latency against the per-case ``expected`` block.

This module is the schema source of truth. It defines a Pydantic v2 contract
covering every field shape, cross-field constraint, and acceptance gate.
Tests at ``vigil/tests/test_eval_t15_cases.py`` load each case file through
``TemporalSpecificityCase.model_validate`` to guarantee corpus integrity
before any detection engine ever touches the data.

Hard guardrails encoded here (orchestrator):
  - Stat primitives carry assumptions in metadata: every case names its
    ``assumed_hazard_rate`` (BOCPD prior) and ``assumed_baseline_rate_per_day``
    (Poisson rate). Without these, the runner cannot replay a case.
  - Spec §9.3 latency targets (median ≤5d, p95 ≤7d) drive
    ``expected.bocpd_detect_within_days``; the test asserts the aggregate
    across the 15 cases satisfies the spec.
  - Strict mode + ``extra="forbid"`` rejects unknown keys so the schema
    cannot silently drift as the corpus evolves.

CLI:
    python vigil/evals/cases/temporal_specificity/_validate.py

Exits 0 on success, non-zero with a per-file failure summary on the first
schema or filename-prefix violation.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# --------------------------------------------------------------------------- #
# Constants — spec §9.3 acceptance thresholds.
# --------------------------------------------------------------------------- #

T15_TARGET_MEDIAN_DAYS: float = 5.0
T15_TARGET_P95_DAYS: float = 7.0

# Filename → case_id prefix discipline. t_001_*.json → case_id startswith "t_001_".
_FILENAME_RE = re.compile(r"^(t_\d{3})_[a-z0-9_]+\.json$")

ScenarioType = Literal[
    "sharp_rate_doubling",
    "gradual_rate_increase",
    "rate_decrease",
    "edge_change_point_start",
    "edge_change_point_end",
]

_STRICT = ConfigDict(strict=True, extra="forbid")


# --------------------------------------------------------------------------- #
# Time-series payload — the engineered change-point itself.
# --------------------------------------------------------------------------- #


class TimeSeries(BaseModel):
    """Engineered observation window with a known change-point.

    ``events_per_day_pre_change`` and ``events_per_day_post_change`` carry the
    per-day event RATE (events / day). They are floats, not raw counts, so
    gradual ramps can express sub-integer transition rates without
    quantisation. The downstream engine treats each entry as the underlying
    Poisson rate λ_t for day t.

    Cross-field invariants enforced:
      * ``true_change_point_day`` lies strictly inside the window.
      * ``len(events_per_day_pre_change) == true_change_point_day``.
      * ``len(events_per_day_post_change) == window_days - true_change_point_day``.
      * All per-day values are non-negative.
      * ``ramp_duration_days`` is present iff this is a ``gradual_*`` scenario
        (enforced at the case level, not here).
    """

    model_config = _STRICT

    window_days: int = Field(ge=20, le=400)
    true_change_point_day: int = Field(ge=1)
    assumed_baseline_rate_per_day: float = Field(gt=0.0)
    assumed_hazard_rate: float = Field(gt=0.0, lt=1.0)
    events_per_day_pre_change: list[float]
    events_per_day_post_change: list[float]
    ramp_duration_days: int | None = None

    @model_validator(mode="after")
    def _check_lengths_and_nonneg(self) -> TimeSeries:
        if self.true_change_point_day >= self.window_days:
            raise ValueError(
                f"true_change_point_day ({self.true_change_point_day}) must be < "
                f"window_days ({self.window_days})"
            )
        pre_len = len(self.events_per_day_pre_change)
        if pre_len != self.true_change_point_day:
            raise ValueError(
                f"events_per_day_pre_change length {pre_len} != "
                f"true_change_point_day {self.true_change_point_day}"
            )
        expected_post = self.window_days - self.true_change_point_day
        post_len = len(self.events_per_day_post_change)
        if post_len != expected_post:
            raise ValueError(
                f"events_per_day_post_change length {post_len} != "
                f"window_days - true_change_point_day ({expected_post})"
            )
        for v in self.events_per_day_pre_change:
            if v < 0:
                raise ValueError(
                    f"events_per_day_pre_change has negative value {v}"
                )
        for v in self.events_per_day_post_change:
            if v < 0:
                raise ValueError(
                    f"events_per_day_post_change has negative value {v}"
                )
        if self.ramp_duration_days is not None and self.ramp_duration_days < 1:
            raise ValueError(
                f"ramp_duration_days must be >= 1 when present, got "
                f"{self.ramp_duration_days}"
            )
        if (
            self.ramp_duration_days is not None
            and self.ramp_duration_days > expected_post
        ):
            raise ValueError(
                f"ramp_duration_days {self.ramp_duration_days} exceeds post-change "
                f"window length {expected_post}"
            )
        return self


# --------------------------------------------------------------------------- #
# Stratum — the (drugs × event) bucket the case lives in.
# --------------------------------------------------------------------------- #


class CaseStratum(BaseModel):
    """Minimal stratum descriptor referenced by the case.

    Mirrors the shape of ``vigil.vigil_core.types.Stratum`` but drops the
    optional demographic fields, since temporal-specificity cases are
    pure time-series and not patient-stratified. The runner reconciles
    these to a full ``Stratum`` at evaluation time.
    """

    model_config = _STRICT

    drug_combination: list[str] = Field(min_length=1)
    event_condition: str = Field(min_length=1)


# --------------------------------------------------------------------------- #
# Expected detection assertions.
# --------------------------------------------------------------------------- #


class PosteriorRange(BaseModel):
    """Closed interval over the BOCPD posterior at the moment of detection."""

    model_config = _STRICT

    min: float = Field(ge=0.0, le=1.0)
    max: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_min_le_max(self) -> PosteriorRange:
        if self.min > self.max:
            raise ValueError(
                f"PosteriorRange min ({self.min}) > max ({self.max})"
            )
        return self


class ZScoreExpectation(BaseModel):
    """Signed bound(s) on the post-change Poisson z-score.

    Increase cases set ``min`` (e.g. ``{"min": 3.0}`` → z ≥ 3.0).
    Decrease cases set ``max`` (e.g. ``{"max": -2.5}`` → z ≤ -2.5).
    At least one bound must be present so the case carries a real
    falsification target.
    """

    model_config = _STRICT

    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def _at_least_one_bound(self) -> ZScoreExpectation:
        if self.min is None and self.max is None:
            raise ValueError(
                "ZScoreExpectation requires at least one of min or max"
            )
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(
                f"ZScoreExpectation min ({self.min}) > max ({self.max})"
            )
        return self


class ExpectedDetection(BaseModel):
    """What the detection engines must produce on this case."""

    model_config = _STRICT

    bocpd_detect_within_days: int = Field(ge=1, le=30)
    expected_posterior_at_detect: PosteriorRange
    cusum_alarm_within_days: int = Field(ge=1, le=30)
    z_score_post_change: ZScoreExpectation


# --------------------------------------------------------------------------- #
# Top-level case schema.
# --------------------------------------------------------------------------- #


class TemporalSpecificityCase(BaseModel):
    """One T15 case file (``t_NNN_<slug>.json``)."""

    model_config = _STRICT

    case_id: str = Field(min_length=8)
    description: str = Field(min_length=10)
    scenario_type: ScenarioType
    time_series: TimeSeries
    stratum: CaseStratum
    expected: ExpectedDetection

    @model_validator(mode="after")
    def _check_scenario_invariants(self) -> TemporalSpecificityCase:
        ts = self.time_series
        # Gradual scenarios require ramp_duration_days; others must not set it.
        if self.scenario_type == "gradual_rate_increase":
            if ts.ramp_duration_days is None:
                raise ValueError(
                    "gradual_rate_increase scenarios require "
                    "time_series.ramp_duration_days"
                )
        else:
            if ts.ramp_duration_days is not None:
                raise ValueError(
                    f"scenario_type={self.scenario_type!r} must NOT set "
                    f"time_series.ramp_duration_days"
                )
        # Edge scenarios pin the change-point to the named boundary.
        if self.scenario_type == "edge_change_point_start":
            if ts.true_change_point_day > 10:
                raise ValueError(
                    f"edge_change_point_start requires true_change_point_day "
                    f"<= 10, got {ts.true_change_point_day}"
                )
        if self.scenario_type == "edge_change_point_end":
            if ts.true_change_point_day < ts.window_days - 10:
                raise ValueError(
                    f"edge_change_point_end requires true_change_point_day "
                    f">= window_days - 10 ({ts.window_days - 10}), "
                    f"got {ts.true_change_point_day}"
                )
        return self


# --------------------------------------------------------------------------- #
# Public functions — used by tests and by the CLI entrypoint.
# --------------------------------------------------------------------------- #


def case_files(cases_dir: Path) -> list[Path]:
    """Return the sorted list of ``t_*.json`` case files in ``cases_dir``."""
    return sorted(cases_dir.glob("t_*.json"))


def validate_case_file(path: Path) -> TemporalSpecificityCase:
    """Load and validate one case file.

    Raises ``ValueError`` if the filename does not match ``t_NNN_<slug>.json``
    or if the JSON payload fails schema validation. Pydantic's own
    ``ValidationError`` is re-raised as-is so callers see the field path.
    """
    m = _FILENAME_RE.match(path.name)
    if not m:
        raise ValueError(
            f"filename {path.name!r} does not match t_NNN_<slug>.json pattern"
        )
    expected_prefix = m.group(1)
    with path.open() as fp:
        payload = json.load(fp)
    case = TemporalSpecificityCase.model_validate(payload)
    if not case.case_id.startswith(expected_prefix + "_"):
        raise ValueError(
            f"case_id {case.case_id!r} does not start with filename prefix "
            f"{expected_prefix!r}"
        )
    return case


def validate_corpus(cases_dir: Path) -> list[TemporalSpecificityCase]:
    """Validate every ``t_*.json`` under ``cases_dir`` and return the cases.

    Raises on the first failure so the CLI surfaces the offending file
    immediately. Callers that need a soft scan can iterate ``case_files``
    and call ``validate_case_file`` per-file with their own try/except.
    """
    cases: list[TemporalSpecificityCase] = []
    for path in case_files(cases_dir):
        cases.append(validate_case_file(path))
    return cases


def main() -> int:
    cases_dir = Path(__file__).resolve().parent
    files = case_files(cases_dir)
    if not files:
        print(f"FAIL: no t_*.json cases found under {cases_dir}", file=sys.stderr)
        return 1
    failures: list[tuple[Path, Exception]] = []
    for path in files:
        try:
            validate_case_file(path)
            print(f"OK: {path.name}")
        except Exception as exc:  # noqa: BLE001 — surface every failure
            failures.append((path, exc))
            print(f"FAIL: {path.name}: {exc}", file=sys.stderr)
    if failures:
        print(
            f"\n{len(failures)} of {len(files)} case files failed validation.",
            file=sys.stderr,
        )
        return 1
    print(f"\nAll {len(files)} case files validate.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

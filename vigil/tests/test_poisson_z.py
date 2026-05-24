"""V-CODE-201 — Tests for vigil/vigil_core/detect/poisson_z.py.

TDD spec for the Poisson z-score detection primitive (VIGIL_SPEC.md §7.1,
VIGIL_IMPLEMENTATION_PLAN.md V-CODE-201). Tests written before
implementation; every assertion encodes one acceptance-criterion clause.

Coverage targets:
  - compute_z_score: reference values against scipy (≤1e-9 match), the
    zero-baseline guard (expected < 0.01 → inf), the upper-tail branch
    (observed > expected, exact Poisson), the lower-tail branch
    (observed < expected, exact Poisson), and the normal-approximation
    branch (expected ≥ 10).
  - Z_THRESHOLD_DEFAULT == 3.0 (CDC EARS / FDA Sentinel convention).
  - Warfarin+amiodarone hero cluster (observed=4, expected=0.8) clears
    the z > 3.0 gate at z ≈ 3.58.
  - to_signal: round-trips through JSON; missing window_days raises at
    Signal construction (mandatory assumption — statistical-primitives
    hard guardrail).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.stats import norm, poisson

from vigil.vigil_core.detect.poisson_z import (
    Z_THRESHOLD_DEFAULT,
    compute_z_score,
    to_signal,
)
from vigil.vigil_core.types import Signal, Stratum

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _stratum() -> Stratum:
    return Stratum(
        drug_combination=["warfarin", "amiodarone"],
        condition_combination=None,
        age_band="65-74",
        sex="female",
        event_condition="major_bleeding",
    )


# --------------------------------------------------------------------------- #
# Module-level constants
# --------------------------------------------------------------------------- #


class TestThresholdConstant:
    def test_threshold_default_is_three(self) -> None:
        # CDC EARS / FDA Sentinel: z > 3 ≈ p < 0.0013 (two-sided normal).
        assert Z_THRESHOLD_DEFAULT == 3.0


# --------------------------------------------------------------------------- #
# compute_z_score — reference values
# --------------------------------------------------------------------------- #


class TestComputeZScore:
    def test_reference_z_matches_formula_within_1e9(self) -> None:
        # (observed, expected) → z = (o - e) / sqrt(e)
        cases = [
            (4, 0.8),
            (10, 5.0),
            (1, 0.5),
            (100, 50.0),
        ]
        for observed, expected in cases:
            z, _p = compute_z_score(observed, expected)
            ref_z = (observed - expected) / math.sqrt(expected)
            assert abs(z - ref_z) < 1e-9, (
                f"z mismatch for (o={observed}, e={expected}): "
                f"got {z}, expected {ref_z}"
            )

    def test_exact_p_value_upper_tail_matches_scipy(self) -> None:
        # observed >= expected: two-sided exact upper tail.
        observed, expected = 4, 0.8
        _z, p = compute_z_score(observed, expected)
        ref_p = 2.0 * (1.0 - poisson.cdf(observed - 1, expected))
        ref_p = min(ref_p, 1.0)
        assert abs(p - ref_p) < 1e-9

    def test_exact_p_value_lower_tail_matches_scipy(self) -> None:
        # observed < expected: two-sided exact lower tail.
        observed, expected = 1, 5.0
        _z, p = compute_z_score(observed, expected)
        ref_p = 2.0 * poisson.cdf(observed, expected)
        ref_p = min(ref_p, 1.0)
        assert abs(p - ref_p) < 1e-9

    def test_normal_approximation_when_expected_ge_10(self) -> None:
        # Spec §7.1: expected ≥ 10 → normal approximation for p-value.
        observed, expected = 25, 10.0
        z, p = compute_z_score(observed, expected)
        ref_z = (observed - expected) / math.sqrt(expected)
        ref_p = 2.0 * float(norm.sf(abs(ref_z)))
        assert abs(z - ref_z) < 1e-9
        assert abs(p - ref_p) < 1e-9

    def test_p_value_clipped_at_one(self) -> None:
        # When observed sits squarely at the mean, the two-sided exact
        # formula can exceed 1.0 without clipping.
        observed, expected = 5, 5.0
        _z, p = compute_z_score(observed, expected)
        assert 0.0 <= p <= 1.0


# --------------------------------------------------------------------------- #
# compute_z_score — edge cases
# --------------------------------------------------------------------------- #


class TestComputeZScoreEdgeCases:
    def test_zero_baseline_returns_inf_without_raising(self) -> None:
        # expected < 0.01 protects against divide-by-zero in tiny strata.
        z, p = compute_z_score(observed=1, expected=0.005)
        assert math.isinf(z)
        assert p == 0.0

    def test_exact_zero_baseline_returns_inf(self) -> None:
        z, p = compute_z_score(observed=1, expected=0.0)
        assert math.isinf(z)
        assert p == 0.0

    def test_hero_cluster_clears_threshold(self) -> None:
        # Warfarin+amiodarone, major_bleeding. Plan §10: observed=4,
        # expected=0.8 must clear the z > 3.0 gate; orchestrator
        # acceptance demands z ≥ 3.5.
        z, _p = compute_z_score(observed=4, expected=0.8)
        assert z > Z_THRESHOLD_DEFAULT
        assert z >= 3.5
        # Exact value: (4 - 0.8) / sqrt(0.8) ≈ 3.5777.
        assert abs(z - 3.5777087639996634) < 1e-9


# --------------------------------------------------------------------------- #
# to_signal — Signal adapter
# --------------------------------------------------------------------------- #


class TestToSignal:
    def _kwargs(self) -> dict:
        return {
            "stratum": _stratum(),
            "observed": 4,
            "expected": 0.8,
            "patient_ids": ["p1", "p2", "p3", "p4"],
            "baseline_source": "workspace",
            "baseline_version": "2026-05-10",
            "window_days": 30,
        }

    def test_returns_fully_populated_signal(self) -> None:
        sig = to_signal(**self._kwargs())
        assert isinstance(sig, Signal)
        assert sig.method == "poisson_z"
        assert sig.z_score is not None
        assert sig.z_score > 3.5
        assert sig.posterior is None
        assert sig.cusum_stat is None
        assert sig.observed_count == 4
        assert sig.expected_count == 0.8
        assert sig.baseline_source == "workspace"
        assert sig.baseline_version == "2026-05-10"
        assert sig.assumptions == {"window_days": "30"}

    def test_round_trips_through_json(self) -> None:
        sig = to_signal(**self._kwargs())
        blob = sig.model_dump_json()
        restored = Signal.model_validate_json(blob)
        assert restored.z_score == sig.z_score
        assert restored.stratum.stratum_hash == sig.stratum.stratum_hash
        assert restored.assumptions == sig.assumptions

    def test_missing_window_days_raises(self) -> None:
        # window_days is a *required* kwarg of to_signal; Python rejects
        # the call before Pydantic gets involved. The assumptions-key
        # guardrail is exercised via a direct Signal construction below.
        kw = self._kwargs()
        del kw["window_days"]
        with pytest.raises(TypeError):
            to_signal(**kw)

    def test_signal_without_window_days_assumption_rejected(self) -> None:
        # If to_signal ever forgets to populate the assumption (regression
        # guard), Signal's per-method validator must reject it.
        import uuid

        with pytest.raises(ValidationError):
            Signal(
                signal_id=uuid.uuid4(),
                stratum=_stratum(),
                method="poisson_z",
                z_score=3.6,
                posterior=None,
                cusum_stat=None,
                observed_count=4,
                expected_count=0.8,
                patient_ids=["p1"],
                baseline_source="workspace",
                baseline_version="2026-05-10",
                assumptions={},  # missing window_days
            )

    def test_to_signal_handles_zero_baseline(self) -> None:
        # When expected ≈ 0, z is inf but the Signal must still be
        # constructible — downstream BH/ensemble logic decides what to
        # do with inf z. We assert it does not crash here.
        kw = self._kwargs()
        kw["observed"] = 1
        kw["expected"] = 0.0
        sig = to_signal(**kw)
        assert sig.z_score is not None
        assert math.isinf(sig.z_score)

    def test_window_days_str_coercion(self) -> None:
        # assumptions is dict[str, str]; to_signal stringifies the int.
        sig = to_signal(**self._kwargs())
        assert sig.assumptions["window_days"] == "30"
        assert isinstance(sig.assumptions["window_days"], str)


# --------------------------------------------------------------------------- #
# Sanity: numpy/scipy availability (avoid silent dep regression)
# --------------------------------------------------------------------------- #


def test_dependencies_available() -> None:
    assert np is not None
    assert poisson is not None
    assert norm is not None

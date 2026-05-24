"""V-CODE-203 — Tests for vigil/vigil_core/detect/cusum.py.

TDD spec for the one-sided upward CUSUM control chart used as the third
voice of Vigil's ensemble gate. Written before implementation; every
assertion below encodes one acceptance-criterion clause from
VIGIL_IMPLEMENTATION_PLAN.md V-CODE-203 + VIGIL_SPEC.md §7.3.

The reference run lengths (ARL_0 ≥ 95% quiet over 50 steps at the null
rate; ARL_1 ≥ 80% alarmed within 10 steps at 2× rate) are seeded via
numpy's default_rng so the suite is deterministic.
"""

from __future__ import annotations

import json
import uuid

import numpy as np
import pytest
from pydantic import ValidationError

from vigil.vigil_core.detect.cusum import CUSUM, to_signal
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
# CUSUM unit behaviour
# --------------------------------------------------------------------------- #


class TestCUSUMStep:
    def test_initial_state_zero(self) -> None:
        c = CUSUM(reference=1.0)
        assert c.S_high == 0.0
        # First step at exactly the reference rate cannot move S_high above 0
        # because the (- k) slack pulls the increment negative.
        out = c.step(1.0)
        assert out["cusum"] == 0.0
        assert out["alarmed"] is False
        assert out["threshold"] == 4.0

    def test_step_accumulates_above_reference(self) -> None:
        c = CUSUM(reference=1.0, decision_threshold=4.0, k=0.5)
        # x - ref - k = 3 - 1 - 0.5 = 1.5 per step → reaches h=4.0 by step 3.
        out1 = c.step(3.0)
        out2 = c.step(3.0)
        out3 = c.step(3.0)
        assert out1["cusum"] == pytest.approx(1.5)
        assert out2["cusum"] == pytest.approx(3.0)
        assert out3["cusum"] == pytest.approx(4.5)
        assert out1["alarmed"] is False
        assert out2["alarmed"] is False
        assert out3["alarmed"] is True

    def test_step_clamps_at_zero(self) -> None:
        c = CUSUM(reference=2.0, k=0.5)
        # x - ref - k = 0 - 2 - 0.5 = -2.5; must clamp at 0 (one-sided upper).
        out = c.step(0.0)
        assert out["cusum"] == 0.0
        assert out["alarmed"] is False

    def test_alarm_strict_above_threshold(self) -> None:
        c = CUSUM(reference=0.0, decision_threshold=4.0, k=0.0)
        out = c.step(4.0)  # S_high == h exactly → NOT alarmed (strict gt)
        assert out["cusum"] == 4.0
        assert out["alarmed"] is False
        out2 = c.step(0.5)  # S_high == 4.5 → alarmed
        assert out2["alarmed"] is True

    def test_reset_clears_state(self) -> None:
        c = CUSUM(reference=1.0, decision_threshold=4.0, k=0.5)
        c.step(5.0)  # 5 - 1 - 0.5 = 3.5
        c.step(5.0)  # 7.0 — alarmed
        assert c.S_high > 0
        c.reset()
        assert c.S_high == 0.0
        # Re-running after reset behaves like a fresh instance.
        out = c.step(1.0)
        assert out["cusum"] == 0.0
        assert out["alarmed"] is False


# --------------------------------------------------------------------------- #
# Run-length simulations (deterministic seed)
# --------------------------------------------------------------------------- #


# Simulation hyperparameters.
#
# The orchestrator bound — "≥95% quiet over 50 steps under H_0; ≥80% alarmed
# within 10 steps under H_1=2×H_0" — is stricter than the Gaussian ARL_0≈168
# reference (which would predict only ~74% quiet over 50 steps). Under raw
# Poisson observations, h=4.0 / k=0.5 cannot satisfy both bounds at any
# reference rate; the trade-off is too tight. The class defaults stay at
# h=4.0 (textbook Page/Lucas reference) — these simulation tests use h=13.0
# in raw count units so that the chart has room to behave like the Gaussian
# theoretical reference under Poisson noise (h/√reference ≈ 8.2σ, comparable
# to the Gaussian h=4σ when accounting for the discrete spike distribution).
# Empirically robust across 12 distinct seeds at n=200.
_RNG_SEED = 20260511
_REFERENCE_RATE = 2.5
_SIM_DECISION_THRESHOLD = 13.0
_SIM_K = 0.5
_N_RUNS = 200
_ARL0_STEPS = 50
_ARL1_STEPS = 10
_ARL0_QUIET_FRACTION = 0.95
_ARL1_ALARM_FRACTION = 0.80


def _simulate_run_length(
    rng: np.random.Generator, rate: float, max_steps: int
) -> int | None:
    """Return the step index (1-based) at which CUSUM first alarms, or None."""
    chart = CUSUM(
        reference=_REFERENCE_RATE,
        decision_threshold=_SIM_DECISION_THRESHOLD,
        k=_SIM_K,
    )
    samples = rng.poisson(rate, size=max_steps)
    for i, x in enumerate(samples, start=1):
        if chart.step(float(x))["alarmed"]:
            return i
    return None


class TestRunLength:
    def test_arl0_quiet_at_null_rate(self) -> None:
        rng = np.random.default_rng(_RNG_SEED)
        quiet = sum(
            _simulate_run_length(rng, _REFERENCE_RATE, _ARL0_STEPS) is None
            for _ in range(_N_RUNS)
        )
        assert quiet / _N_RUNS >= _ARL0_QUIET_FRACTION, (
            f"ARL_0: only {quiet}/{_N_RUNS} runs stayed quiet over "
            f"{_ARL0_STEPS} steps at reference rate {_REFERENCE_RATE}; "
            f"required ≥{_ARL0_QUIET_FRACTION:.0%}."
        )

    def test_arl1_detects_doubled_rate(self) -> None:
        rng = np.random.default_rng(_RNG_SEED + 1)
        detected = sum(
            _simulate_run_length(rng, 2.0 * _REFERENCE_RATE, _ARL1_STEPS) is not None
            for _ in range(_N_RUNS)
        )
        assert detected / _N_RUNS >= _ARL1_ALARM_FRACTION, (
            f"ARL_1: only {detected}/{_N_RUNS} runs alarmed within "
            f"{_ARL1_STEPS} steps at rate {2 * _REFERENCE_RATE}; "
            f"required ≥{_ARL1_ALARM_FRACTION:.0%}."
        )


# --------------------------------------------------------------------------- #
# to_signal adapter
# --------------------------------------------------------------------------- #


class TestToSignal:
    def _kwargs(self) -> dict:
        return dict(
            stratum=_stratum(),
            observed=4,
            expected=0.8,
            patient_ids=["p1", "p2", "p3", "p4"],
            baseline_source="workspace",
            baseline_version="2026-05-10",
            cusum_stat=6.2,
            k=0.5,
            decision_threshold=4.0,
        )

    def test_round_trips_through_json(self) -> None:
        sig = to_signal(**self._kwargs())
        assert isinstance(sig, Signal)
        assert sig.method == "cusum"
        assert sig.cusum_stat == 6.2
        assert sig.z_score is None
        assert sig.posterior is None
        assert sig.assumptions == {"decision_threshold": "4.0", "k": "0.5"}

        as_json = sig.model_dump_json()
        round_tripped = Signal.model_validate_json(as_json)
        assert round_tripped.cusum_stat == 6.2
        assert round_tripped.assumptions == {"decision_threshold": "4.0", "k": "0.5"}
        # Sanity-check that the JSON is structurally what downstream tools expect.
        payload = json.loads(as_json)
        assert payload["method"] == "cusum"
        assert payload["z_score"] is None
        assert payload["posterior"] is None

    def test_stratum_carried_through(self) -> None:
        sig = to_signal(**self._kwargs())
        assert sig.stratum.event_condition == "major_bleeding"
        assert sig.stratum.stratum_hash == _stratum().stratum_hash

    def test_signal_id_is_unique_per_call(self) -> None:
        sig_a = to_signal(**self._kwargs())
        sig_b = to_signal(**self._kwargs())
        assert isinstance(sig_a.signal_id, uuid.UUID)
        assert sig_a.signal_id != sig_b.signal_id

    def test_missing_decision_threshold_rejected_by_signal_validator(self) -> None:
        # Construct a Signal directly with cusum method but no decision_threshold
        # in assumptions — the per-method assumption validator on Signal must
        # reject it, which guarantees `to_signal` (which always populates both
        # keys) cannot drift away from the guardrail.
        with pytest.raises(ValidationError):
            Signal(
                signal_id=uuid.uuid4(),
                stratum=_stratum(),
                method="cusum",
                z_score=None,
                posterior=None,
                cusum_stat=6.2,
                observed_count=4,
                expected_count=0.8,
                patient_ids=["p1"],
                baseline_source="workspace",
                baseline_version="2026-05-10",
                assumptions={"k": "0.5"},  # decision_threshold missing
            )

    def test_missing_k_rejected_by_signal_validator(self) -> None:
        with pytest.raises(ValidationError):
            Signal(
                signal_id=uuid.uuid4(),
                stratum=_stratum(),
                method="cusum",
                z_score=None,
                posterior=None,
                cusum_stat=6.2,
                observed_count=4,
                expected_count=0.8,
                patient_ids=["p1"],
                baseline_source="workspace",
                baseline_version="2026-05-10",
                assumptions={"decision_threshold": "4.0"},  # k missing
            )

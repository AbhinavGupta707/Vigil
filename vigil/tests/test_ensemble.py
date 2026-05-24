"""V-CODE-204 — Tests for vigil/vigil_core/detect/ensemble.py.

TDD spec for the three-method ensemble gate + Benjamini-Hochberg FDR
(VIGIL_SPEC.md §7.4). Covers: threshold defaults + ``from_env`` overrides;
per-stratum AND-gate (all-three-cross); confidence formula clamped [0,1]
with min-of-three semantics; BH step-up across the full stratum grid
matching a reference implementation to 1e-9; stratum/method mismatch
raises; JSON round-trip.
"""

from __future__ import annotations

import uuid

import pytest
from pydantic import ValidationError

from vigil.vigil_core.detect.ensemble import (
    EnsembleThresholds,
    compute_ensemble_signals,
)
from vigil.vigil_core.types import EnsembleSignal, Signal, Stratum

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _stratum(event_condition: str = "major_bleeding") -> Stratum:
    return Stratum(
        drug_combination=["warfarin", "amiodarone"],
        condition_combination=None,
        age_band="65-74",
        sex="female",
        event_condition=event_condition,
    )


def _z_signal(
    stratum: Stratum,
    z_score: float,
    observed: int = 4,
    expected: float = 0.8,
) -> Signal:
    return Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum,
        method="poisson_z",
        z_score=z_score,
        posterior=None,
        cusum_stat=None,
        observed_count=observed,
        expected_count=expected,
        patient_ids=["p1", "p2"],
        baseline_source="faers_prior",
        baseline_version="2025-01",
        assumptions={"window_days": "30"},
    )


def _bocpd_signal(
    stratum: Stratum,
    posterior: float,
    observed: int = 4,
    expected: float = 0.8,
) -> Signal:
    return Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum,
        method="bocpd",
        z_score=None,
        posterior=posterior,
        cusum_stat=None,
        observed_count=observed,
        expected_count=expected,
        patient_ids=["p1", "p2"],
        baseline_source="faers_prior",
        baseline_version="2025-01",
        assumptions={"hazard_rate": "0.004"},
    )


def _cusum_signal(
    stratum: Stratum,
    cusum_stat: float,
    observed: int = 4,
    expected: float = 0.8,
) -> Signal:
    return Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum,
        method="cusum",
        z_score=None,
        posterior=None,
        cusum_stat=cusum_stat,
        observed_count=observed,
        expected_count=expected,
        patient_ids=["p1", "p2"],
        baseline_source="faers_prior",
        baseline_version="2025-01",
        assumptions={"decision_threshold": "4.0", "k": "0.5"},
    )


def _triple(
    stratum: Stratum,
    z: float,
    bocpd: float,
    cusum: float,
) -> tuple[Signal, Signal, Signal]:
    return (
        _z_signal(stratum, z),
        _bocpd_signal(stratum, bocpd),
        _cusum_signal(stratum, cusum),
    )


# --------------------------------------------------------------------------- #
# EnsembleThresholds
# --------------------------------------------------------------------------- #


def test_thresholds_default_values() -> None:
    t = EnsembleThresholds()
    assert t.z_threshold == 3.0
    assert t.bocpd_threshold == 0.95
    assert t.cusum_decision_threshold == 4.0
    assert t.cusum_k == 0.5


def test_thresholds_from_env_reads_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIGIL_Z_THRESHOLD", "2.5")
    monkeypatch.setenv("VIGIL_BOCPD_THRESHOLD", "0.90")
    monkeypatch.setenv("VIGIL_CUSUM_THRESHOLD", "5.0")
    monkeypatch.setenv("VIGIL_CUSUM_K", "0.25")
    t = EnsembleThresholds.from_env()
    assert t.z_threshold == 2.5
    assert t.bocpd_threshold == 0.90
    assert t.cusum_decision_threshold == 5.0
    assert t.cusum_k == 0.25


def test_thresholds_from_env_no_envvars_returns_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for k in (
        "VIGIL_Z_THRESHOLD",
        "VIGIL_BOCPD_THRESHOLD",
        "VIGIL_CUSUM_THRESHOLD",
        "VIGIL_CUSUM_K",
    ):
        monkeypatch.delenv(k, raising=False)
    t = EnsembleThresholds.from_env()
    assert t.z_threshold == 3.0
    assert t.bocpd_threshold == 0.95
    assert t.cusum_decision_threshold == 4.0
    assert t.cusum_k == 0.5


def test_thresholds_strict_rejects_extra_field() -> None:
    with pytest.raises(ValidationError):
        EnsembleThresholds(z_threshold=3.0, bogus=1)  # type: ignore[call-arg]


# --------------------------------------------------------------------------- #
# Per-stratum gate
# --------------------------------------------------------------------------- #


def test_three_strata_one_passes_two_fail() -> None:
    s_pass = _stratum("major_bleeding")
    s_fail_z = _stratum("aki")
    s_fail_bocpd = _stratum("hyperkalemia")
    triples = [
        _triple(s_pass, z=5.0, bocpd=0.98, cusum=5.5),
        _triple(s_fail_z, z=2.0, bocpd=0.98, cusum=5.5),
        _triple(s_fail_bocpd, z=5.0, bocpd=0.50, cusum=5.5),
    ]
    out = compute_ensemble_signals(triples, EnsembleThresholds())
    assert len(out) == 3
    by_id = {sig.z_signal.stratum.event_condition: sig for sig in out}
    assert by_id["major_bleeding"].flag is True
    assert by_id["major_bleeding"].disagreement_reason is None
    assert by_id["major_bleeding"].agreeing_methods == ["poisson_z", "bocpd", "cusum"]
    assert by_id["aki"].flag is False
    assert by_id["aki"].disagreement_reason is not None
    assert "poisson_z" in by_id["aki"].disagreement_reason
    assert by_id["hyperkalemia"].flag is False
    assert by_id["hyperkalemia"].disagreement_reason is not None
    assert "bocpd" in by_id["hyperkalemia"].disagreement_reason


def test_failing_cusum_only_lists_cusum_in_disagreement_reason() -> None:
    s = _stratum("solo_cusum_fail")
    out = compute_ensemble_signals(
        [_triple(s, z=5.0, bocpd=0.98, cusum=2.0)],
        EnsembleThresholds(),
    )
    assert out[0].flag is False
    assert out[0].disagreement_reason is not None
    assert "cusum" in out[0].disagreement_reason
    # Failing methods listed; passing methods not name-cited.
    assert "poisson_z" not in out[0].disagreement_reason
    assert "bocpd" not in out[0].disagreement_reason


def test_flag_false_forces_confidence_zero() -> None:
    s = _stratum("fail")
    out = compute_ensemble_signals(
        [_triple(s, z=2.0, bocpd=0.98, cusum=5.5)],
        EnsembleThresholds(),
    )
    assert out[0].flag is False
    assert out[0].ensemble_confidence == 0.0


def test_confidence_clamped_to_one() -> None:
    s = _stratum("clamped")
    # All values far above thresholds — formula would yield > 1 without clamp.
    out = compute_ensemble_signals(
        [_triple(s, z=100.0, bocpd=0.999, cusum=50.0)],
        EnsembleThresholds(),
    )
    assert out[0].flag is True
    assert 0.0 <= out[0].ensemble_confidence <= 1.0
    assert out[0].ensemble_confidence == pytest.approx(0.999)


def test_confidence_formula_min_of_three() -> None:
    s = _stratum("min_check")
    t = EnsembleThresholds()
    z = 4.5
    bocpd = 0.97
    cusum = 5.0
    out = compute_ensemble_signals(
        [_triple(s, z=z, bocpd=bocpd, cusum=cusum)],
        t,
    )
    # z/(z_threshold*4/3) = 4.5 / 4.0 = 1.125 (clamped to 1.0)
    # bocpd posterior = 0.97
    # cusum/h = 5.0 / 4.0 = 1.25 (clamped to 1.0)
    # min(...) = 0.97
    assert out[0].flag is True
    assert out[0].ensemble_confidence == pytest.approx(0.97, abs=1e-9)


# --------------------------------------------------------------------------- #
# BH q-value across the FULL stratum grid
# --------------------------------------------------------------------------- #


def _bh_reference(pvalues: list[float]) -> list[float]:
    """Reference Benjamini-Hochberg step-up adjusted q-values.

    Standard textbook implementation:
      sort p ascending → q_i = p_i * m / rank → take running min from the
      largest rank down → restore to original index order. Match-to-1e-9
      tests the production code against this oracle.
    """
    m = len(pvalues)
    idx = sorted(range(m), key=lambda i: pvalues[i])
    sorted_p = [pvalues[i] for i in idx]
    raw = [(sorted_p[k] * m) / (k + 1) for k in range(m)]
    # Running min from the right.
    qs = list(raw)
    for k in range(m - 2, -1, -1):
        qs[k] = min(qs[k], qs[k + 1])
    qs = [min(q, 1.0) for q in qs]
    out = [0.0] * m
    for rank, original_i in enumerate(idx):
        out[original_i] = qs[rank]
    return out


def _z_to_two_sided_p(z: float) -> float:
    from scipy.stats import norm as _n

    return 2.0 * float(_n.sf(abs(z)))


def test_bh_q_value_matches_reference_on_ten_strata() -> None:
    # Construct ten strata with a spread of z-scores → spread of p-values.
    z_grid = [5.5, 4.8, 4.2, 3.7, 3.2, 2.8, 2.5, 2.0, 1.5, 1.0]
    triples = []
    for i, z in enumerate(z_grid):
        s = _stratum(f"cond_{i:02d}")
        triples.append(_triple(s, z=z, bocpd=0.97, cusum=5.0))
    out = compute_ensemble_signals(triples, EnsembleThresholds())
    pvals = [_z_to_two_sided_p(z) for z in z_grid]
    expected_qs = _bh_reference(pvals)
    actual_qs = [sig.bh_q_value for sig in out]
    # `out` preserves input order.
    for actual, expected in zip(actual_qs, expected_qs, strict=True):
        assert actual == pytest.approx(expected, abs=1e-9)


def test_bh_q_value_monotone_in_rank() -> None:
    z_grid = [5.5, 4.8, 4.2, 3.7, 3.2, 2.8, 2.5, 2.0, 1.5, 1.0]
    triples = [
        _triple(_stratum(f"c_{i}"), z=z, bocpd=0.97, cusum=5.0)
        for i, z in enumerate(z_grid)
    ]
    out = compute_ensemble_signals(triples, EnsembleThresholds())
    # Sort by p-value (here proxied by |z| descending) and check
    # q-values are non-decreasing.
    sorted_signals = sorted(out, key=lambda s: -abs(s.z_signal.z_score or 0.0))
    qs = [s.bh_q_value for s in sorted_signals]
    for a, b in zip(qs, qs[1:], strict=False):
        assert a <= b + 1e-12


def test_bh_q_value_bounded_zero_to_one() -> None:
    z_grid = [10.0, 6.0, 1.0, 0.5, -1.0]
    triples = [
        _triple(_stratum(f"c_{i}"), z=z, bocpd=0.97, cusum=5.0)
        for i, z in enumerate(z_grid)
    ]
    out = compute_ensemble_signals(triples, EnsembleThresholds())
    for sig in out:
        assert 0.0 <= sig.bh_q_value <= 1.0


def test_expected_fdr_under_ten_percent_when_all_significant() -> None:
    # All ten strata genuinely significant (all flagged) → corpus FDR=0
    # by construction, well under the 0.10 gate.
    triples = [
        _triple(_stratum(f"sig_{i}"), z=6.0, bocpd=0.98, cusum=10.0)
        for i in range(10)
    ]
    out = compute_ensemble_signals(triples, EnsembleThresholds())
    flagged = [s for s in out if s.flag]
    assert flagged, "construction should yield ≥1 flagged"
    max_q = max(s.bh_q_value for s in flagged)
    assert max_q <= 0.10


# --------------------------------------------------------------------------- #
# Error paths
# --------------------------------------------------------------------------- #


def test_stratum_mismatch_within_triple_raises() -> None:
    s_a = _stratum("a")
    s_b = _stratum("b")
    bad_triple = (
        _z_signal(s_a, 5.0),
        _bocpd_signal(s_b, 0.97),
        _cusum_signal(s_a, 5.0),
    )
    with pytest.raises((ValueError, ValidationError)):
        compute_ensemble_signals([bad_triple], EnsembleThresholds())


def test_method_mismatch_within_triple_raises() -> None:
    s = _stratum("x")
    bad_triple = (
        _bocpd_signal(s, 0.97),  # WRONG slot
        _bocpd_signal(s, 0.97),
        _cusum_signal(s, 5.0),
    )
    with pytest.raises((ValueError, ValidationError)):
        compute_ensemble_signals([bad_triple], EnsembleThresholds())


def test_empty_input_returns_empty_list() -> None:
    out = compute_ensemble_signals([], EnsembleThresholds())
    assert out == []


# --------------------------------------------------------------------------- #
# JSON round-trip
# --------------------------------------------------------------------------- #


def test_ensemble_signal_json_round_trip() -> None:
    s = _stratum("rt")
    out = compute_ensemble_signals(
        [_triple(s, z=5.0, bocpd=0.97, cusum=6.0)],
        EnsembleThresholds(),
    )
    payload = out[0].model_dump_json()
    restored = EnsembleSignal.model_validate_json(payload)
    assert restored.flag == out[0].flag
    assert restored.bh_q_value == pytest.approx(out[0].bh_q_value, abs=1e-12)
    assert restored.ensemble_confidence == pytest.approx(
        out[0].ensemble_confidence, abs=1e-12
    )


def test_thresholds_json_round_trip() -> None:
    t = EnsembleThresholds(
        z_threshold=2.7,
        bocpd_threshold=0.92,
        cusum_decision_threshold=3.5,
        cusum_k=0.4,
    )
    raw = t.model_dump_json()
    restored = EnsembleThresholds.model_validate_json(raw)
    assert restored == t

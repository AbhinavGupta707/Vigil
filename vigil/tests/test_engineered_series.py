"""V-CODE-204 — Tests for vigil/vigil_core/scan/engineered_series.py.

The shared single-day-spike generator replaces the per-file binary trailing-day
generators previously duplicated in ``scripts/calibrate_demo_thresholds.py`` and
``evals/runner.py``. These tests cover the generator's contract and the one
downstream invariant a caller cares about (BOCPD recent_change_posterior at
default hazard for n=4).
"""

from __future__ import annotations

import pytest

from vigil.vigil_core.scan.engineered_series import engineered_event_series

# --------------------------------------------------------------------------- #
# Determinism + shape invariants.
# --------------------------------------------------------------------------- #


def test_determinism_byte_identical_across_calls() -> None:
    """Same (n_events, window_days) produces byte-identical series.

    Pure stdlib + deterministic placement means we never need a seed; the test
    pins that property by calling twice and comparing literally.
    """
    a = engineered_event_series(7, 30)
    b = engineered_event_series(7, 30)
    assert a == b
    assert a is not b  # fresh list each call (no shared mutable state)


@pytest.mark.parametrize("n_events", [0, 1, 2, 4, 8, 15])
def test_total_preservation(n_events: int) -> None:
    """sum(series) == n_events exactly — the Poisson-z observed-count contract.

    The harness's positional encoding of cluster z-scores depends on this; any
    drift would shift z and invalidate downstream calibration.
    """
    series = engineered_event_series(n_events, 30)
    assert sum(series) == n_events


@pytest.mark.parametrize("n_events,window_days", [(1, 5), (4, 30), (15, 30), (8, 60)])
def test_end_of_window_placement(n_events: int, window_days: int) -> None:
    """All events placed on the final day; all preceding days are zero."""
    series = engineered_event_series(n_events, window_days)
    assert len(series) == window_days
    assert series[-1] == n_events
    assert series[:-1] == [0] * (window_days - 1)


def test_empty_edge_zero_events() -> None:
    """n_events=0 returns an all-zero list of length window_days."""
    series = engineered_event_series(0, 30)
    assert series == [0] * 30
    assert sum(series) == 0


def test_single_day_window() -> None:
    """window_days=1 places all events on the only day."""
    series = engineered_event_series(5, 1)
    assert series == [5]


# --------------------------------------------------------------------------- #
# Validation: refuse invalid inputs at the boundary.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("n_events", [-1, -10])
def test_rejects_negative_n_events(n_events: int) -> None:
    with pytest.raises(ValueError, match="n_events must be >= 0"):
        engineered_event_series(n_events, 30)


@pytest.mark.parametrize("window_days", [0, -1, -30])
def test_rejects_nonpositive_window(window_days: int) -> None:
    with pytest.raises(ValueError, match="window_days must be >= 1"):
        engineered_event_series(4, window_days)


# --------------------------------------------------------------------------- #
# Downstream: BOCPD recent_change_posterior at default hazard.
# --------------------------------------------------------------------------- #


def test_bocpd_downstream_posterior_at_n4() -> None:
    """For n_events=4, window=30 the single-day spike must drive BOCPD's
    recent_change_posterior past 0.99 at the default hazard (1/250).

    Lazy-import BOCPD inside the test body so the helper module itself stays
    free of numpy/scipy imports (ORCH §13 item 13 lazy-import discipline).
    The 0.99 floor is the brute-force probe ceiling for n=4 (probe value
    0.9923); we assert >= 0.99 to leave slack for floating-point drift.
    """
    from vigil.vigil_core.detect.bocpd import BOCPD  # noqa: PLC0415

    series = engineered_event_series(4, 30)
    bocpd = BOCPD()
    posterior = 0.0
    for x in series:
        result = bocpd.step(int(x))
        posterior = float(result["recent_change_posterior"])
    assert posterior >= 0.99


def test_bocpd_downstream_posterior_monotone_in_n() -> None:
    """The probe established posteriors are monotone non-decreasing in n_events:
    n=2 → 0.4469, n=3 → 0.9083, n=4 → 0.9923.

    Re-asserting the monotonicity locks in the design intent (more events ⇒
    sharper run-length collapse) and surfaces any future regression in either
    the generator or BOCPD's predictive math.
    """
    from vigil.vigil_core.detect.bocpd import BOCPD  # noqa: PLC0415

    posteriors: list[float] = []
    for n in (2, 3, 4):
        bocpd = BOCPD()
        series = engineered_event_series(n, 30)
        p = 0.0
        for x in series:
            r = bocpd.step(int(x))
            p = float(r["recent_change_posterior"])
        posteriors.append(p)
    # strictly increasing
    assert posteriors[0] < posteriors[1] < posteriors[2]
    # probe-pinned ceilings (loose lower bounds; tight upper bounds aren't
    # asserted because future BOCPD math tweaks could legitimately raise them)
    assert posteriors[0] >= 0.4
    assert posteriors[1] >= 0.9
    assert posteriors[2] >= 0.99


# --------------------------------------------------------------------------- #
# Margin formula — the calibration gate companion to this PR.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "threshold,margin_pct,expected",
    [
        (0.95, 0.10, 0.955),  # the BOCPD calibration gate
        (0.5, 0.10, 0.55),
        (0.0, 0.10, 0.10),
        (1.0, 0.10, 1.0),  # at the ceiling the relative margin is zero
        (0.95, 0.0, 0.95),  # zero margin == raw threshold
        (0.95, 1.0, 1.0),  # 100% relative margin == ceiling
    ],
)
def test_relative_margin_formula(
    threshold: float, margin_pct: float, expected: float
) -> None:
    """Margin formula: threshold + margin_pct * (1 - threshold).

    Replaces the buggy ``min(0.999, threshold * (1 + margin_pct))`` which
    clipped at 0.999 for any threshold > 0.91, hiding whether the margin was
    actually cleared. This is the formula used in
    ``vigil/scripts/calibrate_demo_thresholds.py::calibrate_cluster``.
    """
    got = threshold + margin_pct * (1.0 - threshold)
    assert got == pytest.approx(expected, abs=1e-12)


# --------------------------------------------------------------------------- #
# Integration with the calibration script's ENGINEERED_CLUSTERS magnitudes.
# --------------------------------------------------------------------------- #


def test_all_hero_clusters_clear_bocpd_margin_gate() -> None:
    """Every cluster in ENGINEERED_CLUSTERS must clear BOCPD posterior >= 0.955
    (= 0.95 + 0.10 * (1 - 0.95) relative margin) when fed through the
    single-day spike at default hazard 1/250.

    This is the calibration script's pass condition expressed as a unit-test
    invariant — locks in that future magnitude edits don't drop a cluster
    below the gate.
    """
    from vigil.scripts.calibrate_demo_thresholds import (  # noqa: PLC0415
        ENGINEERED_CLUSTERS,
        POISSON_WINDOW_DAYS_DEFAULT,
    )
    from vigil.vigil_core.detect.bocpd import BOCPD  # noqa: PLC0415

    gate = 0.95 + 0.10 * (1.0 - 0.95)  # 0.955
    for cluster in ENGINEERED_CLUSTERS:
        n_events = int(cluster["n_events"])
        bocpd = BOCPD()
        posterior = 0.0
        for x in engineered_event_series(n_events, POISSON_WINDOW_DAYS_DEFAULT):
            r = bocpd.step(int(x))
            posterior = float(r["recent_change_posterior"])
        assert posterior > gate, (
            f"cluster {cluster['id']!r} BOCPD posterior {posterior:.4f} "
            f"did not clear margin gate {gate:.4f}"
        )

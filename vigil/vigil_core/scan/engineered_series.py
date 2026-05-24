"""V-CODE-204 — Engineered event-series generator for calibration + eval.

Single source of truth for the deterministic daily event-count series used by
``vigil/scripts/calibrate_demo_thresholds.py`` and ``vigil/evals/runner.py``.
Both modules import :func:`engineered_event_series` from here; neither carries
its own copy.

Shape: single-day spike at end of window
----------------------------------------
For ``n_events`` events in ``window_days``, the series is::

    [0, 0, ..., 0, n_events]   # length = window_days; last element = n_events

The 2026-05-11 brute-force probe (recorded in
``docs/standups/cross-product-2026-05-11.md``) established this is the
BOCPD-optimal shape for a fixed total of events distributed across
``window_days``. BOCPD's ``recent_change_posterior`` peaks when the run-length
posterior collapses to ``r=0`` after a single high-magnitude step — exactly
what a one-day spike from rate 0 to rate ``n_events`` produces under a
Gamma-Poisson predictive.

Probe results at default hazard 1/250 (``DEFAULT_HAZARD_RATE`` in
``vigil/vigil_core/detect/bocpd.py``):

============  =====================
n_events      BOCPD posterior
============  =====================
2             0.4469
3             0.9083
4             0.9923
8             ~1.0000
============  =====================

Spreading the same events across multiple post-change days via Poisson draws
(an earlier design attempt) dilutes the per-step magnitude and the posterior
collapses; see the W1 probe + STOP-flag in the standup.

Invariants
----------
- ``sum(series) == n_events`` exactly (the Poisson-z observed-count contract
  on top of which the harness encodes cluster positions).
- ``series[:-1]`` is all zeros; ``series[-1] == n_events``.
- Pure stdlib — no numpy, no random, no time. Deterministic by definition;
  no seed needed.
- Module imports nothing from numpy/scipy at module level, so it is safe to
  include in the pytest-cov source list without engaging the V-CODE-407
  numpy lazy-import dance (ORCH §13 item 13).
"""

from __future__ import annotations


def engineered_event_series(n_events: int, window_days: int) -> list[int]:
    """Return a daily event-count series with all events concentrated on day -1.

    Parameters
    ----------
    n_events
        Total events to place. Must be ``>= 0``.
    window_days
        Length of the returned list. Must be ``>= 1``.

    Returns
    -------
    list[int]
        A list of length ``window_days`` whose elements sum to ``n_events``,
        with the spike on the final day (index ``window_days - 1``).

    Raises
    ------
    ValueError
        If ``window_days < 1`` or ``n_events < 0``.
    """
    if window_days < 1:
        raise ValueError(f"window_days must be >= 1; got {window_days!r}.")
    if n_events < 0:
        raise ValueError(f"n_events must be >= 0; got {n_events!r}.")

    series = [0] * window_days
    if n_events > 0:
        series[-1] = n_events
    return series


__all__ = ["engineered_event_series"]

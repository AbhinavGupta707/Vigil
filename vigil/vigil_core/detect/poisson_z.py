"""V-CODE-201 — Poisson z-score detection primitive (VIGIL_SPEC.md §7.1).

The cheapest and most interpretable of Vigil's three statistical channels.
For each (drug × condition × demographic) stratum we have:
  * observed: integer count of qualifying events in the window
  * expected: float baseline (from FAERS prior or workspace history)

The test statistic is the standard Poisson z-score::

    z = (observed - expected) / sqrt(expected)

with a two-sided p-value computed two ways depending on the expected
count:

  * expected < 10  → exact Poisson tail via scipy.stats.poisson
  * expected ≥ 10 → normal approximation (Poisson → Normal as λ grows)

Threshold default Z_THRESHOLD_DEFAULT = 3.0 corresponds to p < 0.0027
two-sided under the normal approximation (closer to 0.0013 one-sided),
matching the convention used by CDC EARS aberration detection and the
FDA Sentinel SCRI methodology for the upper-tail gate.

Edge cases:
  * expected < 0.01 → return (inf, 0.0). Zero-baseline strata are common
    in rare-event surveillance (a brand-new drug; an unseen demographic
    bucket) and would otherwise blow up sqrt(expected). The hard-guarded
    return value lets the ensemble layer decide whether to suppress
    these — Vigil's Poisson channel surfaces them rather than silently
    NaN'ing.

The output adapter `to_signal` constructs a fully-populated Signal with
`assumptions={"window_days": str(window_days)}`. window_days is the
mandatory per-method assumption key (vigil_core/types.py); omitting it
makes Pydantic reject the Signal at construction time, satisfying the
statistical-primitives hard guardrail.
"""

from __future__ import annotations

import math
import uuid

from scipy.stats import norm, poisson

from vigil.vigil_core.types import BaselineSource, Signal, Stratum

# --------------------------------------------------------------------------- #
# Module constants
# --------------------------------------------------------------------------- #

# CDC EARS / FDA Sentinel SCRI convention: z > 3 is the standard
# aberration gate. Exposed so the ensemble layer can reference one
# canonical threshold instead of duplicating the magic number.
Z_THRESHOLD_DEFAULT: float = 3.0

# Below this expected count we treat the stratum as zero-baseline.
# Sqrt instability dominates around expected ~ 1e-3; 0.01 is the
# defensible round-number gate.
_ZERO_BASELINE_GUARD: float = 0.01

# Switch-over for p-value computation. Below this λ, Poisson and Normal
# diverge enough that the exact test is worth the scipy call cost.
_NORMAL_APPROX_THRESHOLD: float = 10.0


# --------------------------------------------------------------------------- #
# compute_z_score
# --------------------------------------------------------------------------- #


def compute_z_score(observed: int, expected: float) -> tuple[float, float]:
    """Return (z_score, two_sided_p_value) for a Poisson(observed | expected).

    Parameters
    ----------
    observed : int
        Number of events observed in the surveillance window.
    expected : float
        Baseline expectation for the same window (e.g. workspace prior
        rate × window length × stratum size).

    Returns
    -------
    (z, p) : tuple[float, float]
        ``z`` is the standard Poisson z-score. ``p`` is the two-sided
        p-value, exact under scipy.stats.poisson when expected < 10,
        normal-approximated otherwise. When ``expected`` is below the
        zero-baseline guard, returns ``(inf, 0.0)``.

    Notes
    -----
    Reference: VIGIL_SPEC.md §7.1; CDC EARS aberration detection;
    FDA Sentinel SCRI methodology.
    """
    if expected < _ZERO_BASELINE_GUARD:
        return math.inf, 0.0

    z = (observed - expected) / math.sqrt(expected)

    if expected >= _NORMAL_APPROX_THRESHOLD:
        p = 2.0 * float(norm.sf(abs(z)))
    elif observed >= expected:
        # Upper-tail exact: P(X >= observed) = 1 - P(X <= observed - 1).
        p = 2.0 * float(1.0 - poisson.cdf(observed - 1, expected))
    else:
        # Lower-tail exact: P(X <= observed).
        p = 2.0 * float(poisson.cdf(observed, expected))

    # Two-sided doubling can overshoot 1.0 when observed sits at the mean.
    p = min(max(p, 0.0), 1.0)
    return z, p


# --------------------------------------------------------------------------- #
# to_signal — Signal adapter
# --------------------------------------------------------------------------- #


def to_signal(
    *,
    stratum: Stratum,
    observed: int,
    expected: float,
    patient_ids: list[str],
    baseline_source: BaselineSource,
    baseline_version: str,
    window_days: int,
) -> Signal:
    """Build a fully-populated `Signal(method="poisson_z")`.

    `window_days` is required: it lands in `assumptions["window_days"]`
    as a string, which Signal's per-method validator enforces. Other
    method-specific fields (``posterior``, ``cusum_stat``) are left None
    so the ensemble layer can populate them when the other channels run.

    Parameters
    ----------
    stratum : Stratum
        The (drug × condition × demographic) bucket being scanned.
    observed : int
        Event count in the window.
    expected : float
        Baseline expectation in the same window.
    patient_ids : list[str]
        Identifiers of patients contributing to ``observed`` — needed
        downstream by the explain layer to compose the narrative.
    baseline_source : BaselineSource
        Provenance of ``expected`` (``workspace`` / ``faers_prior`` /
        ``literature_meta``).
    baseline_version : str
        Version stamp on the baseline row used (date or hash).
    window_days : int
        Surveillance window length. Stored as the mandatory per-method
        assumption — statistical-primitives hard guardrail.
    """
    z, _p = compute_z_score(observed, expected)
    return Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum,
        method="poisson_z",
        z_score=z,
        posterior=None,
        cusum_stat=None,
        observed_count=observed,
        expected_count=expected,
        patient_ids=patient_ids,
        baseline_source=baseline_source,
        baseline_version=baseline_version,
        assumptions={"window_days": str(window_days)},
    )


__all__ = [
    "Z_THRESHOLD_DEFAULT",
    "compute_z_score",
    "to_signal",
]

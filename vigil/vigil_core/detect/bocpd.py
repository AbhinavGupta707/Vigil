"""V-CODE-202 — Bayesian Online Change-Point Detection (BOCPD).

Reference: Adams & MacKay 2007, "Bayesian Online Changepoint Detection",
arXiv:0710.3742. We implement Algorithm 1 with a conjugate Gamma-Poisson
predictive on a daily event-count series — the data shape Vigil's
cohort/strata stage produces (one stratum, one count per day).

Hazard rate
-----------
The hazard parameter encodes the prior probability that the underlying
Poisson rate switches on any given step. The default ``DEFAULT_HAZARD_RATE
= 1/250`` (one expected change-point per 250 days) is pinned by
:doc:`docs/VIGIL_SPEC` §7.2 and reflects the FDA-Sentinel-style
expectation of slow safety-signal drift. Small workspaces (≈30 patients
per stratum) may need a higher hazard (1/50) to converge inside the demo
window — see :doc:`vigil/docs/METHODOLOGY` for the four-row sensitivity
table on the warfarin+amiodarone hero cluster, and
:doc:`docs/VIGIL_ANTIFRAGILITY` §1 item #6 for the rationale. Tunable per
deployment via ``VIGIL_BOCPD_HAZARD_RATE`` (read in the cohort/scan glue,
not here; this module accepts ``hazard_rate`` as a constructor arg).

Numerical stability
-------------------
The run-length posterior is maintained in log space with
``scipy.special.logsumexp`` and the state vector is truncated at
``MAX_RUN_LENGTH = 1000`` so a 1000-step stationary Poisson run cannot
overflow or underflow. The truncation re-normalizes after dropping the
oldest run length.

The predictive distribution under a Gamma(α, β) (rate parameterization)
prior on λ for a single Poisson observation is the negative binomial
NB(r=α, p=β/(β+1)) — we use the closed-form log PMF rather than the
spec sketch's ``poisson.pmf(x, α/β)`` posterior-mean approximation,
because the latter loses calibration at small α.

Output adapter
--------------
:meth:`BOCPD.to_signal` materialises the latest step into a
:class:`vigil.vigil_core.types.Signal` with ``method="bocpd"`` and the
mandatory ``assumptions["hazard_rate"]`` populated — the per-method
assumption-key contract enforced by the Signal validator.
"""

from __future__ import annotations

import math
import uuid
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln, logsumexp

from vigil.vigil_core.types import BaselineSource, Signal, Stratum

# --------------------------------------------------------------------------- #
# Module constants.
# --------------------------------------------------------------------------- #

DEFAULT_HAZARD_RATE: float = 1.0 / 250.0
"""Pinned by VIGIL_SPEC §7.2. Sensitivity analysis in METHODOLOGY.md."""

RECENT_CHANGE_WINDOW: int = 10
"""How many trailing run lengths count as a 'recent change-point'.
Matches the spec sketch's `run_length_dist[:10].sum()` definition.
For ``t < RECENT_CHANGE_WINDOW`` the metric is reported as ``0.0`` —
during warm-up every run length r ∈ [0, t] is trivially "recent" and
returning the literal sum (≡ 1.0) would hand the ensemble gate a
guaranteed false alarm on every stream's first few steps."""

MAX_RUN_LENGTH: int = 1000
"""Cap on the run-length state vector. Prevents 1000-step stationary
Poisson runs from overflowing or thrashing memory.
See VIGIL_SPEC §7.2 risk row + VIGIL_ANTIFRAGILITY checklist item #19."""


class BOCPDStep(TypedDict):
    """Output payload of one :meth:`BOCPD.step` call."""

    run_length_posterior: NDArray[np.float64]
    recent_change_posterior: float
    current_rate_estimate: float


# --------------------------------------------------------------------------- #
# Class.
# --------------------------------------------------------------------------- #


class BOCPD:
    """Bayesian Online Change-Point Detection (Adams & MacKay 2007).

    Maintains the posterior over run length (steps since the last
    change-point) and the per-run-length Gamma-Poisson sufficient
    statistics. ``recent_change_posterior`` — the mass on
    ``run_length < RECENT_CHANGE_WINDOW`` — is the headline detection
    signal exposed to the ensemble gate.

    Parameters
    ----------
    hazard_rate
        Prior probability that the rate switches on any given step.
        Must lie in the open interval (0, 1). Default ``1/250``.
    alpha0, beta0
        Gamma prior hyperparameters (rate parameterization). Both
        must be strictly positive. Default ``Gamma(1, 1)`` —
        weakly-informative, mean rate 1.
    """

    def __init__(
        self,
        hazard_rate: float = DEFAULT_HAZARD_RATE,
        alpha0: float = 1.0,
        beta0: float = 1.0,
    ) -> None:
        if not (0.0 < hazard_rate < 1.0):
            raise ValueError(
                f"hazard_rate must lie in (0, 1); got {hazard_rate!r}."
            )
        if alpha0 <= 0.0:
            raise ValueError(f"alpha0 must be > 0; got {alpha0!r}.")
        if beta0 <= 0.0:
            raise ValueError(f"beta0 must be > 0; got {beta0!r}.")

        self.hazard: float = hazard_rate
        self.alpha0: float = float(alpha0)
        self.beta0: float = float(beta0)

        self._log_hazard: float = math.log(hazard_rate)
        self._log_one_minus_hazard: float = math.log1p(-hazard_rate)

        # State indexed by run length r ∈ {0, 1, ...}.
        self.log_pi: NDArray[np.float64] = np.array([0.0], dtype=np.float64)
        self.alpha: NDArray[np.float64] = np.array([self.alpha0], dtype=np.float64)
        self.beta: NDArray[np.float64] = np.array([self.beta0], dtype=np.float64)
        self.t: int = 0
        self._latest: BOCPDStep | None = None

    # --------------------------------------------------------------------- #
    # Predictive log-PMF for one observation under Gamma(α, β) prior.
    # --------------------------------------------------------------------- #

    @staticmethod
    def _log_predictive(
        x: int, alpha: NDArray[np.float64], beta: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Negative-binomial log-PMF NB(x | r=alpha, p=beta/(beta+1)).

        Vectorised over `alpha` and `beta`; returns an array of the same
        shape. The closed form avoids both ``scipy.stats.nbinom.logpmf``
        overhead and the calibration loss of the
        ``poisson.pmf(x, alpha/beta)`` approximation.
        """
        log_beta = np.log(beta)
        log_beta_plus_one = np.log1p(beta)
        result: NDArray[np.float64] = (
            gammaln(x + alpha)
            - gammaln(alpha)
            - gammaln(x + 1)
            + alpha * (log_beta - log_beta_plus_one)
            - x * log_beta_plus_one
        )
        return result

    # --------------------------------------------------------------------- #
    # The single-step Adams & MacKay update (Algorithm 1, log-space).
    # --------------------------------------------------------------------- #

    def step(self, x: int) -> BOCPDStep:
        """Process one new observation and return the updated posterior."""
        if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
            raise TypeError(
                f"BOCPD.step expects an integer count; got {type(x).__name__}."
            )
        if x < 0:
            raise ValueError(f"observation must be >= 0; got {x}.")

        log_p = self._log_predictive(int(x), self.alpha, self.beta)
        log_joint = self.log_pi + log_p

        # Growth: r -> r+1 with probability (1 - hazard).
        log_growth = log_joint + self._log_one_minus_hazard
        # Change-point: collapse to r=0 with probability hazard.
        log_cp = float(logsumexp(log_joint + self._log_hazard))

        log_pi_new = np.concatenate(([log_cp], log_growth))
        # Re-normalize. Predictive marginal P(x_t) is the normalizer.
        log_pi_new = log_pi_new - logsumexp(log_pi_new)

        alpha_new = np.concatenate(([self.alpha0], self.alpha + float(x)))
        beta_new = np.concatenate(([self.beta0], self.beta + 1.0))

        # Cap the state vector. We retain the *youngest* MAX_RUN_LENGTH
        # entries — older run lengths carry vanishing mass on a stable
        # series and dropping them still leaves a valid distribution
        # after re-normalization.
        if log_pi_new.size > MAX_RUN_LENGTH:
            log_pi_new = log_pi_new[:MAX_RUN_LENGTH]
            alpha_new = alpha_new[:MAX_RUN_LENGTH]
            beta_new = beta_new[:MAX_RUN_LENGTH]
            log_pi_new = log_pi_new - logsumexp(log_pi_new)

        self.log_pi = log_pi_new
        self.alpha = alpha_new
        self.beta = beta_new
        self.t += 1

        pi = np.exp(self.log_pi)
        # Floating-point drift correction: re-normalize linear-space
        # vector so callers see sum == 1.0 to within 1e-9.
        pi_sum = float(pi.sum())
        if pi_sum > 0.0:
            pi = pi / pi_sum
        if self.t < RECENT_CHANGE_WINDOW:
            # Warm-up: every existing run length is trivially "recent"
            # and the literal window sum collapses to 1.0; suppress to 0
            # so the ensemble gate doesn't get a guaranteed alarm
            # before the model has seen K observations.
            recent_change_posterior = 0.0
        else:
            recent_change_posterior = float(pi[:RECENT_CHANGE_WINDOW].sum())
        rate_per_run = self.alpha / self.beta
        current_rate_estimate = float((rate_per_run * pi).sum())

        result: BOCPDStep = {
            "run_length_posterior": pi,
            "recent_change_posterior": recent_change_posterior,
            "current_rate_estimate": current_rate_estimate,
        }
        self._latest = result
        return result

    # --------------------------------------------------------------------- #
    # Output adapter — materialise into the per-method Signal contract.
    # --------------------------------------------------------------------- #

    def to_signal(
        self,
        stratum: Stratum,
        baseline_source: BaselineSource,
        baseline_version: str,
        observed_count: int,
        expected_count: float,
        patient_ids: list[str],
    ) -> Signal:
        """Wrap the most recent step into a validated :class:`Signal`.

        Populates ``assumptions["hazard_rate"]`` with the per-instance
        hazard so each emitted signal carries its own calibration —
        the antifragility-mandated audit trail (VIGIL_ANTIFRAGILITY §1
        item #6 + the per-method assumption-key validator in types.py).
        """
        if self._latest is None:
            raise RuntimeError(
                "BOCPD.to_signal called before any step(); the prior point "
                "mass on r=0 would always look like a recent change-point. "
                "Feed the daily event-count series first."
            )
        return Signal(
            signal_id=uuid.uuid4(),
            stratum=stratum,
            method="bocpd",
            z_score=None,
            posterior=float(self._latest["recent_change_posterior"]),
            cusum_stat=None,
            observed_count=observed_count,
            expected_count=expected_count,
            patient_ids=list(patient_ids),
            baseline_source=baseline_source,
            baseline_version=baseline_version,
            assumptions={"hazard_rate": str(self.hazard)},
        )


__all__: list[str] = [
    "BOCPD",
    "BOCPDStep",
    "DEFAULT_HAZARD_RATE",
    "MAX_RUN_LENGTH",
    "RECENT_CHANGE_WINDOW",
]


def _module_self_check() -> dict[str, Any]:  # pragma: no cover - smoke only
    """Tiny self-check executable as ``python -m vigil.vigil_core.detect.bocpd``.

    Not part of the public API; lets a developer eyeball the rate-doubling
    detection without spinning pytest.
    """
    rng = np.random.default_rng(0)
    series = np.concatenate(
        [rng.poisson(1.0, size=50), rng.poisson(2.0, size=50)]
    )
    det = BOCPD()
    last: BOCPDStep | None = None
    for x in series:
        last = det.step(int(x))
    assert last is not None
    return {
        "final_recent_change_posterior": last["recent_change_posterior"],
        "current_rate_estimate": last["current_rate_estimate"],
    }


if __name__ == "__main__":  # pragma: no cover
    print(_module_self_check())

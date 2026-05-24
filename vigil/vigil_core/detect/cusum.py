"""V-CODE-203 — One-sided upward CUSUM control chart (VIGIL_SPEC.md §7.3).

Third voice in Vigil's deterministic three-method ensemble gate. Where the
Poisson z-score catches step-changes against a baseline and BOCPD catches
abrupt change-points, CUSUM catches *gradual drift* — a cumulative-sum
chart that accumulates per-step excess above (reference + slack) and
alarms when the sum crosses the decision threshold.

Standard Page (1954) one-sided upward formulation:

    S_high[t] = max(0, S_high[t-1] + (x[t] - reference - k))

Where ``reference`` is the baseline rate, ``k`` is the slack/allowance
(typical default 0.5 for half-sigma drift), and the alarm fires strictly
above the decision threshold ``h`` (typical default 4.0, giving ARL_0
≈ 168 on Gaussian inputs — Poisson inputs at similar rates behave
comparably and are simulated end-to-end in tests).

Hard guardrail enforcement: every Signal emitted via ``to_signal`` carries
``decision_threshold`` AND ``k`` in its ``assumptions`` dict; the
per-method validator on ``Signal`` rejects either omission so no downstream
caller can strip the chart's hyperparameters off the wire.
"""

from __future__ import annotations

import uuid
from typing import TypedDict

from vigil.vigil_core.types import BaselineSource, Signal, Stratum


class CUSUMStepResult(TypedDict):
    """Single-step CUSUM output. Stable wire shape — downstream tools key on it."""

    cusum: float
    alarmed: bool
    threshold: float


class CUSUM:
    """One-sided upward CUSUM control chart.

    Stateful: each ``step`` advances the cumulative sum; ``reset`` zeroes it.
    The class is intentionally small and dependency-free so the ensemble
    gate (V-CODE-204) can instantiate one per stratum without overhead.
    """

    def __init__(
        self,
        reference: float,
        decision_threshold: float = 4.0,
        k: float = 0.5,
    ) -> None:
        self.ref: float = reference
        self.h: float = decision_threshold
        self.k: float = k
        self.S_high: float = 0.0

    def step(self, x: float) -> CUSUMStepResult:
        """Advance the chart by one observation and return the current state.

        Alarm semantics are *strict* greater-than the threshold: hitting h
        exactly does not alarm, matching Page's original formulation and
        the ARL tables that pair with default (k=0.5, h=4.0).
        """
        self.S_high = max(0.0, self.S_high + (x - self.ref - self.k))
        return {
            "cusum": self.S_high,
            "alarmed": self.S_high > self.h,
            "threshold": self.h,
        }

    def reset(self) -> None:
        """Zero the cumulative sum. Reference / threshold / k are preserved."""
        self.S_high = 0.0


def to_signal(
    stratum: Stratum,
    observed: int,
    expected: float,
    patient_ids: list[str],
    baseline_source: BaselineSource,
    baseline_version: str,
    cusum_stat: float,
    k: float,
    decision_threshold: float,
) -> Signal:
    """Build a method='cusum' Signal from a CUSUM run's terminal state.

    ``cusum_stat`` is the terminal S_high value after the chart consumed
    the stratum's observation sequence. ``k`` and ``decision_threshold``
    are echoed into ``assumptions`` to satisfy the stat-primitives
    guardrail; the Signal validator rejects either omission at
    construction time.
    """
    return Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum,
        method="cusum",
        z_score=None,
        posterior=None,
        cusum_stat=cusum_stat,
        observed_count=observed,
        expected_count=expected,
        patient_ids=patient_ids,
        baseline_source=baseline_source,
        baseline_version=baseline_version,
        assumptions={
            "decision_threshold": str(decision_threshold),
            "k": str(k),
        },
    )


__all__ = ["CUSUM", "CUSUMStepResult", "to_signal"]

"""V-CODE-204 — Ensemble gate + Benjamini-Hochberg false-discovery control.

Combines the three detect channels (Poisson z, BOCPD, CUSUM) into a single
verdict per stratum and computes Benjamini-Hochberg adjusted q-values
ACROSS THE FULL STRATUM GRID — the multi-comparison hard guardrail.

Two layers:
  1. ``compute_ensemble_signals`` — per-stratum threshold gate (all three
     channels must individually cross their thresholds), then a one-shot
     BH step-up across every stratum's Poisson z p-value. This satisfies
     the "BH applied ONCE across the full stratum grid at the END"
     guardrail: caller passes the entire scan's per-stratum signals in
     one list, BH is computed on that list, and each returned
     EnsembleSignal carries its slot's q-value.
  2. ``EnsembleThresholds`` — strict Pydantic v2 model holding the four
     hyperparameters (z, BOCPD posterior, CUSUM h, CUSUM k). ``from_env``
     reads the canonical ``VIGIL_*`` env vars defined in VIGIL_SPEC §11.

Confidence formula::

    raw = min(z / (z_threshold * 4/3), bocpd_posterior, cusum_stat / h)
    ensemble_confidence = clamp(raw, 0.0, 1.0)

The 4/3 scaler on the z-channel widens the unit-confidence point past the
threshold so a stratum that just barely crosses doesn't immediately
report 1.0. Failing strata (flag=False) collapse to ``confidence=0.0``
and ``disagreement_reason`` names every channel that failed — the audit
trail the explain layer renders in the workspace report.
"""

from __future__ import annotations

import math
import os

from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import norm

from vigil.vigil_core.types import EnsembleSignal, Signal

_STRICT = ConfigDict(strict=True, extra="forbid")

# Pinning per VIGIL_SPEC §7.4 — kept here too so importers don't reach into
# the per-method modules just to find these defaults.
Z_THRESHOLD_DEFAULT: float = 3.0
BOCPD_THRESHOLD_DEFAULT: float = 0.95
CUSUM_DECISION_THRESHOLD_DEFAULT: float = 4.0
CUSUM_K_DEFAULT: float = 0.5

# Confidence-formula widening factor; documented in module docstring.
_Z_CONFIDENCE_SCALE: float = 4.0 / 3.0


class EnsembleThresholds(BaseModel):
    """Four hyperparameters that govern the three-method gate.

    ``z_threshold`` and ``bocpd_threshold`` are crossed when the per-stratum
    statistic strictly exceeds them. ``cusum_decision_threshold`` is the
    standard Page (1954) ``h``; CUSUM alarms strictly above ``h`` (matches
    the chart in ``detect/cusum.py``). ``cusum_k`` is echoed here so
    callers running the ensemble can build a matching :class:`CUSUM`
    without two sources of truth.
    """

    model_config = _STRICT

    z_threshold: float = Field(default=Z_THRESHOLD_DEFAULT, gt=0.0)
    bocpd_threshold: float = Field(default=BOCPD_THRESHOLD_DEFAULT, gt=0.0, le=1.0)
    cusum_decision_threshold: float = Field(
        default=CUSUM_DECISION_THRESHOLD_DEFAULT, gt=0.0
    )
    cusum_k: float = Field(default=CUSUM_K_DEFAULT, ge=0.0)

    @classmethod
    def from_env(cls) -> EnsembleThresholds:
        """Read ``VIGIL_*`` overrides; fall back to spec defaults.

        Each variable is parsed as a float; missing/empty values keep the
        constructor default. Invalid floats fail loudly via ValueError —
        we don't want a typoed env var silently demoting the gate.
        """
        return cls(
            z_threshold=_env_float("VIGIL_Z_THRESHOLD", Z_THRESHOLD_DEFAULT),
            bocpd_threshold=_env_float(
                "VIGIL_BOCPD_THRESHOLD", BOCPD_THRESHOLD_DEFAULT
            ),
            cusum_decision_threshold=_env_float(
                "VIGIL_CUSUM_THRESHOLD", CUSUM_DECISION_THRESHOLD_DEFAULT
            ),
            cusum_k=_env_float("VIGIL_CUSUM_K", CUSUM_K_DEFAULT),
        )


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _z_to_two_sided_p(z: float) -> float:
    """Two-sided normal p-value used as the BH input.

    Mirrors :mod:`vigil.vigil_core.detect.poisson_z`'s normal-approximation
    branch. We use the *normal* tail here uniformly (not the exact
    Poisson tail) because BH only needs a calibrated p-value ordering and
    the normal tail is monotonic in z. Keeping one tail definition here
    lets ``test_bh_q_value_matches_reference`` use the same formula.
    """
    if math.isinf(z):
        return 0.0
    return 2.0 * float(norm.sf(abs(z)))


def _benjamini_hochberg(pvalues: list[float]) -> list[float]:
    """Standard BH step-up adjusted q-values in original input order.

    Algorithm (Benjamini & Hochberg 1995):
      1. Sort p-values ascending: p_(1) ≤ p_(2) ≤ ... ≤ p_(m).
      2. Compute raw q_(k) = p_(k) * m / k.
      3. Enforce monotonicity right-to-left: q_(k) ← min(q_(k), q_(k+1)).
      4. Clip at 1.0; restore to original index order.
    """
    m = len(pvalues)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvalues[i])
    sorted_p = [pvalues[i] for i in order]
    raw = [(sorted_p[k] * m) / (k + 1) for k in range(m)]
    for k in range(m - 2, -1, -1):
        if raw[k] > raw[k + 1]:
            raw[k] = raw[k + 1]
    raw = [min(q, 1.0) for q in raw]
    out = [0.0] * m
    for rank, original_index in enumerate(order):
        out[original_index] = raw[rank]
    return out


def _gate_one(
    triple: tuple[Signal, Signal, Signal], thresholds: EnsembleThresholds
) -> tuple[bool, list[str], list[str], float]:
    """Per-stratum gate. Returns (flag, agreeing, failing, confidence).

    Confidence is the clamped min over the three normalized channels.
    Failing-channel list is empty when flag=True.
    """
    z_sig, bocpd_sig, cusum_sig = triple

    z = float(z_sig.z_score) if z_sig.z_score is not None else float("-inf")
    bocpd = float(bocpd_sig.posterior) if bocpd_sig.posterior is not None else 0.0
    cusum_stat = (
        float(cusum_sig.cusum_stat) if cusum_sig.cusum_stat is not None else 0.0
    )

    z_pass = z > thresholds.z_threshold
    bocpd_pass = bocpd > thresholds.bocpd_threshold
    cusum_pass = cusum_stat > thresholds.cusum_decision_threshold

    agreeing: list[str] = []
    failing: list[str] = []
    for name, passed in (
        ("poisson_z", z_pass),
        ("bocpd", bocpd_pass),
        ("cusum", cusum_pass),
    ):
        (agreeing if passed else failing).append(name)

    flag = not failing
    z_component = z / (thresholds.z_threshold * _Z_CONFIDENCE_SCALE)
    cusum_component = cusum_stat / thresholds.cusum_decision_threshold
    raw_confidence = min(z_component, bocpd, cusum_component)
    confidence = max(0.0, min(1.0, raw_confidence)) if flag else 0.0
    return flag, agreeing, failing, confidence


def compute_ensemble_signals(
    per_stratum_signals: list[tuple[Signal, Signal, Signal]],
    thresholds: EnsembleThresholds,
) -> list[EnsembleSignal]:
    """Apply the three-method gate + BH FDR across the full stratum grid.

    Parameters
    ----------
    per_stratum_signals
        One tuple of (poisson_z, bocpd, cusum) Signals per stratum, in
        whichever scan order the caller chose. Order is preserved in the
        output.
    thresholds
        :class:`EnsembleThresholds` to apply uniformly.

    Returns
    -------
    list[EnsembleSignal]
        One EnsembleSignal per input tuple. Each carries its slot's BH
        adjusted q-value, computed in a single step-up across the full
        list.

    Raises
    ------
    ValueError
        If any tuple's three Signals disagree on stratum or method (the
        :class:`EnsembleSignal` validator catches both, but we surface
        the failure as a plain ValueError so callers don't depend on
        Pydantic-specific exception types).
    """
    if not per_stratum_signals:
        return []

    gated = [_gate_one(t, thresholds) for t in per_stratum_signals]
    pvalues = [
        _z_to_two_sided_p(t[0].z_score if t[0].z_score is not None else 0.0)
        for t in per_stratum_signals
    ]
    q_values = _benjamini_hochberg(pvalues)

    out: list[EnsembleSignal] = []
    for (z_sig, bocpd_sig, cusum_sig), (flag, agreeing, failing, conf), q in zip(
        per_stratum_signals, gated, q_values, strict=True
    ):
        disagreement_reason = (
            None if flag else f"failed_methods: {', '.join(failing)}"
        )
        out.append(
            EnsembleSignal(
                z_signal=z_sig,
                bocpd_signal=bocpd_sig,
                cusum_signal=cusum_sig,
                flag=flag,
                ensemble_confidence=conf,
                agreeing_methods=agreeing,
                bh_q_value=float(q),
                disagreement_reason=disagreement_reason,
            )
        )
    return out


__all__ = [
    "BOCPD_THRESHOLD_DEFAULT",
    "CUSUM_DECISION_THRESHOLD_DEFAULT",
    "CUSUM_K_DEFAULT",
    "EnsembleThresholds",
    "Z_THRESHOLD_DEFAULT",
    "compute_ensemble_signals",
]

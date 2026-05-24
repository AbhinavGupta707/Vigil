"""V-CODE-208 — ``detect/run_cusum_chart`` MCP tool (VIGIL_SPEC §5).

Streams an event-count series through a one-sided upward CUSUM chart
(:class:`vigil.vigil_core.detect.cusum.CUSUM`) and emits the terminal-state
Signal envelope. ``decision_threshold`` and ``k`` are echoed into
``Signal.assumptions`` per the per-method statistical-primitives guardrail.

Brief defaults (``reference=2.5``, ``decision_threshold=13.0``, ``k=0.5``) are
the demo-calibrated values from V-CODE-204; the underlying engine's own
defaults (h=4.0, k=0.5) ARL-tune for Gaussian-like inputs and would alarm
prematurely on the hero workspace at scale. The decorator surfaces these as
overridable kwargs so calibration testing can vary them per call.

Synthetic-Stratum convention matches the two sibling method tools so the
trio shares one Stratum hash for the ensemble step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from vigil.vigil_core.types import BaselineSource, Stratum
from vigil.vigil_mcp.server import app as mcp

if TYPE_CHECKING:
    from vigil.vigil_core.types import Signal

_STRICT = ConfigDict(strict=True, extra="forbid")

_BASELINE_SOURCE_DEFAULT: BaselineSource = "workspace"
_BASELINE_VERSION_DEFAULT = "mcp-v1"

_REFERENCE_DEFAULT = 2.5
_DECISION_THRESHOLD_DEFAULT = 13.0
_K_DEFAULT = 0.5


class _RunCusumChartInput(BaseModel):
    """Strict input contract — non-negative reals where the chart math expects them."""

    model_config = _STRICT

    stratum_hash: str = Field(min_length=1)
    event_series: list[int] = Field(min_length=1)
    reference: float = Field(ge=0.0)
    decision_threshold: float = Field(gt=0.0)
    k: float = Field(ge=0.0)


def _synthetic_stratum(stratum_hash: str) -> Stratum:
    """See :mod:`vigil.vigil_mcp.tools.detect.compute_z_score._synthetic_stratum`."""
    return Stratum(
        drug_combination=None,
        condition_combination=None,
        age_band=None,
        sex=None,
        event_condition=stratum_hash,
    )


def _compute(
    stratum_hash: str,
    event_series: list[int],
    reference: float,
    decision_threshold: float,
    k: float,
) -> dict[str, Any]:
    """Run CUSUM over the series and emit the terminal-state Signal envelope."""
    # Lazy import: numpy/scipy chain deferred past pytest-cov pre-import.
    from vigil.vigil_core.detect.cusum import CUSUM, to_signal

    payload = _RunCusumChartInput.model_validate(
        {
            "stratum_hash": stratum_hash,
            "event_series": event_series,
            "reference": reference,
            "decision_threshold": decision_threshold,
            "k": k,
        }
    )
    for x in payload.event_series:
        if x < 0:
            raise ValueError(f"event_series entries must be >= 0; got {x}.")

    stratum = _synthetic_stratum(payload.stratum_hash)
    chart = CUSUM(
        reference=payload.reference,
        decision_threshold=payload.decision_threshold,
        k=payload.k,
    )
    terminal_sum = 0.0
    for count in payload.event_series:
        state = chart.step(float(count))
        terminal_sum = state["cusum"]

    observed_total = int(sum(payload.event_series))
    # Echo the reference rate * window length as the comparable expected_count.
    # The Signal contract requires expected_count >= 0; the reference is
    # already constrained ge=0 by the strict input model.
    expected_total = payload.reference * float(len(payload.event_series))

    signal: Signal = to_signal(
        stratum=stratum,
        observed=observed_total,
        expected=expected_total,
        patient_ids=[],
        baseline_source=_BASELINE_SOURCE_DEFAULT,
        baseline_version=_BASELINE_VERSION_DEFAULT,
        cusum_stat=terminal_sum,
        k=payload.k,
        decision_threshold=payload.decision_threshold,
    )
    return signal.model_dump(mode="json")


@mcp.tool(
    name="run_cusum_chart",
    description=(
        "V-CODE-208 — One-sided upward CUSUM control chart (Page 1954). Returns "
        "a Signal (method='cusum') with cusum_stat = terminal S_high and "
        "assumptions={'decision_threshold': ..., 'k': ...}."
    ),
)
async def run_cusum_chart(
    stratum_hash: str,
    event_series: list[int],
    reference: float = _REFERENCE_DEFAULT,
    decision_threshold: float = _DECISION_THRESHOLD_DEFAULT,
    k: float = _K_DEFAULT,
) -> dict[str, Any]:
    """Run a CUSUM chart over the event-count series.

    Args:
        stratum_hash: caller's index into its scan grid.
        event_series: per-step non-negative event counts. Must be non-empty.
        reference: baseline rate the chart's slack/excess is computed against.
        decision_threshold: chart alarms strictly above this (Page's ``h``).
        k: per-step slack/allowance (Page's ``k``; half-sigma default).

    Returns:
        ``Signal.model_dump(mode='json')`` with ``method='cusum'``.

    Raises:
        ValidationError: malformed input.
        ValueError: negative event in ``event_series``.
    """
    return _compute(stratum_hash, event_series, reference, decision_threshold, k)


__all__ = ["run_cusum_chart"]

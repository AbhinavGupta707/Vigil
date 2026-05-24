"""V-CODE-207 — ``detect/detect_change_point`` MCP tool (VIGIL_SPEC §5).

Drives :class:`vigil.vigil_core.detect.bocpd.BOCPD` over a per-day event-count
series and emits the final-step Signal envelope. BOCPD's
``recent_change_posterior`` (mass on run-length < 10) becomes the
``Signal.posterior`` field; the spec-pinned ``hazard_rate`` lands in
``Signal.assumptions`` per the per-method validator contract.

The detect engine module exposes ``BOCPD`` (not ``BOCPDDetector.fit_predict``
as the brief sketched). We call ``step`` once per integer in ``event_series``
and adapt the latest step into a :class:`vigil.vigil_core.types.Signal` via
``BOCPD.to_signal``.

The synthetic-Stratum convention mirrors
:mod:`vigil.vigil_mcp.tools.detect.compute_z_score` so an ensemble of three
method-tool calls against the same ``stratum_hash`` produces three Signals
whose Stratum hashes match (the ``EnsembleSignal`` validator's hard check).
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


class _DetectChangePointInput(BaseModel):
    """Strict input contract — ``event_series`` must be a list of ``int >= 0``."""

    model_config = _STRICT

    stratum_hash: str = Field(min_length=1)
    event_series: list[int] = Field(min_length=1)


def _synthetic_stratum(stratum_hash: str) -> Stratum:
    """See :mod:`vigil.vigil_mcp.tools.detect.compute_z_score._synthetic_stratum`."""
    return Stratum(
        drug_combination=None,
        condition_combination=None,
        age_band=None,
        sex=None,
        event_condition=stratum_hash,
    )


def _compute(stratum_hash: str, event_series: list[int]) -> dict[str, Any]:
    """Run BOCPD over the series and emit the final-step Signal envelope."""
    # Lazy import: numpy/scipy chain deferred past pytest-cov pre-import.
    # See docs/VIGIL_ORCH_MASTER.md §13 item 10 (V-CODE-104 finding).
    from vigil.vigil_core.detect.bocpd import BOCPD

    payload = _DetectChangePointInput.model_validate(
        {"stratum_hash": stratum_hash, "event_series": event_series}
    )
    # Pydantic v2 strict accepts list[int] but doesn't enforce per-element
    # non-negativity. Surface the constraint loudly here — BOCPD.step itself
    # raises on negative inputs and we'd rather fail at the boundary.
    for x in payload.event_series:
        if x < 0:
            raise ValueError(
                f"event_series entries must be >= 0; got {x}."
            )

    stratum = _synthetic_stratum(payload.stratum_hash)
    detector = BOCPD()
    last_rate_estimate = 0.0
    for count in payload.event_series:
        step = detector.step(int(count))
        last_rate_estimate = float(step["current_rate_estimate"])

    observed_total = int(sum(payload.event_series))
    # BOCPD doesn't expose a baseline rate of its own; surface the detector's
    # final ``current_rate_estimate × window_length`` as the comparable
    # expectation. Keeps the Signal contract (expected_count >= 0.0)
    # satisfied without inventing a fake baseline.
    expected_total = max(last_rate_estimate * len(payload.event_series), 0.0)

    signal: Signal = detector.to_signal(
        stratum=stratum,
        baseline_source=_BASELINE_SOURCE_DEFAULT,
        baseline_version=_BASELINE_VERSION_DEFAULT,
        observed_count=observed_total,
        expected_count=expected_total,
        patient_ids=[],
    )
    return signal.model_dump(mode="json")


@mcp.tool(
    name="detect_change_point",
    description=(
        "V-CODE-207 — Bayesian Online Change-Point Detection (BOCPD). Streams "
        "the event-count series through Adams & MacKay 2007 Algorithm 1 and "
        "returns a Signal (method='bocpd') with posterior = mass on "
        "run_length<10, plus assumptions={'hazard_rate': ...}."
    ),
)
async def detect_change_point(
    stratum_hash: str, event_series: list[int]
) -> dict[str, Any]:
    """Run BOCPD over ``event_series`` and emit the final-step Signal.

    Args:
        stratum_hash: caller's index into its scan grid.
        event_series: per-day non-negative event counts. Must be non-empty.

    Returns:
        ``Signal.model_dump(mode='json')`` with ``method='bocpd'``.

    Raises:
        ValidationError: malformed input (wrong types, missing fields).
        ValueError: negative count anywhere in ``event_series``.
    """
    return _compute(stratum_hash, event_series)


__all__ = ["detect_change_point"]

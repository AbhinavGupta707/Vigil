"""V-CODE-209 — ``detect/ensemble_signal`` MCP tool (VIGIL_SPEC §5).

Re-hydrates three method Signals (from
:mod:`vigil.vigil_mcp.tools.detect.compute_z_score`,
:mod:`vigil.vigil_mcp.tools.detect.detect_change_point`,
:mod:`vigil.vigil_mcp.tools.detect.run_cusum_chart`) and applies the
deterministic three-method ensemble gate +
Benjamini-Hochberg FDR step from
:func:`vigil.vigil_core.detect.ensemble.compute_ensemble_signals`.

Single-stratum case
-------------------
BH across a length-1 list collapses to ``q = p`` (no multiple-comparison
penalty applies when there's only one test). The brief explicitly endorses
this: "BH q-value over one stratum is just the raw p — still well-defined."

The tool surfaces the full :class:`vigil.vigil_core.types.EnsembleSignal`
envelope, including ``flag``, ``ensemble_confidence``, ``agreeing_methods``,
``bh_q_value``, and ``disagreement_reason`` so the caller can render the
clinician-facing verdict without re-running the math.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from vigil.vigil_mcp.server import app as mcp

if TYPE_CHECKING:
    from vigil.vigil_core.types import EnsembleSignal

_STRICT = ConfigDict(strict=True, extra="forbid")


class _EnsembleSignalInput(BaseModel):
    """Strict input contract — three Signal-shaped dicts, each method-tagged.

    We don't re-validate Signal here (that's :class:`Signal`'s own
    responsibility on ``model_validate``). The input model exists so the
    boundary rejects extra keys before we touch the engine.
    """

    model_config = _STRICT

    z_signal: dict[str, Any] = Field(...)
    bocpd_signal: dict[str, Any] = Field(...)
    cusum_signal: dict[str, Any] = Field(...)


def _compute(
    z_signal: dict[str, Any],
    bocpd_signal: dict[str, Any],
    cusum_signal: dict[str, Any],
) -> dict[str, Any]:
    """Rehydrate, run the ensemble engine, emit EnsembleSignal model_dump."""
    # Lazy import: numpy/scipy chain deferred past pytest-cov pre-import.
    from vigil.vigil_core.detect.ensemble import (
        EnsembleThresholds,
        compute_ensemble_signals,
    )
    from vigil.vigil_core.types import Signal

    payload = _EnsembleSignalInput.model_validate(
        {
            "z_signal": z_signal,
            "bocpd_signal": bocpd_signal,
            "cusum_signal": cusum_signal,
        }
    )

    # ``strict=False`` lets string-encoded UUIDs round-trip from the JSON
    # form ``Signal.model_dump(mode='json')`` emits. The Signal model's
    # internal validators (per-method assumption keys, stat-field
    # discipline) still fire — only the cross-cutting "string -> UUID"
    # coercion is permitted at this boundary.
    z = Signal.model_validate(payload.z_signal, strict=False)
    b = Signal.model_validate(payload.bocpd_signal, strict=False)
    c = Signal.model_validate(payload.cusum_signal, strict=False)

    thresholds = EnsembleThresholds.from_env()
    results: list[EnsembleSignal] = compute_ensemble_signals(
        [(z, b, c)], thresholds
    )
    # ``compute_ensemble_signals`` returns one EnsembleSignal per input tuple;
    # we passed exactly one tuple.
    return results[0].model_dump(mode="json")


@mcp.tool(
    name="ensemble_signal",
    description=(
        "V-CODE-209 — Combine Poisson-z + BOCPD + CUSUM Signals into a single "
        "EnsembleSignal verdict. Applies the all-three-agree gate and BH "
        "false-discovery control (q == p in the single-stratum case)."
    ),
)
async def ensemble_signal(
    z_signal: dict[str, Any],
    bocpd_signal: dict[str, Any],
    cusum_signal: dict[str, Any],
) -> dict[str, Any]:
    """Apply the three-method ensemble gate + BH q-value to one stratum.

    Args:
        z_signal: ``Signal.model_dump()`` with ``method='poisson_z'``.
        bocpd_signal: ``Signal.model_dump()`` with ``method='bocpd'``.
        cusum_signal: ``Signal.model_dump()`` with ``method='cusum'``.

    Returns:
        ``EnsembleSignal.model_dump(mode='json')``. ``flag=True`` only when
        every channel crosses its threshold; ``disagreement_reason`` names
        the failing methods otherwise.

    Raises:
        ValidationError: missing keys or wrong Signal method.
        ValueError: the three Signals don't share a Stratum hash.
    """
    return _compute(z_signal, bocpd_signal, cusum_signal)


__all__ = ["ensemble_signal"]

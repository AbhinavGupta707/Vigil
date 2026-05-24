"""V-CODE-206 — ``detect/compute_z_score`` MCP tool (VIGIL_SPEC §5).

Wraps :func:`vigil.vigil_core.detect.poisson_z.compute_z_score` + ``to_signal``
behind a stateless FastMCP tool. The MCP boundary is the surface the
PromptOpinion / external orchestrator LLMs call; this module owns the
Pydantic-strict input schema, the synthesized :class:`Stratum`, and the
``Signal.model_dump`` envelope that comes back over the wire.

Inputs (per session brief):
  * ``stratum_hash`` — the caller's index into its scan grid. Stored verbatim
    on the Signal envelope (under ``stratum.event_condition`` of the synthetic
    Stratum) so the ensemble step can confirm the three method-tools share an
    identical Stratum hash.
  * ``observed_count`` — integer count of qualifying events in the window.
  * ``expected_count`` — float baseline expectation (caller-supplied in v1;
    the BaselineStore-fallback extension is deferred per the brief).

The synthetic-Stratum convention (``drug_combination=None, sex=None,
condition_combination=None, age_band=None, event_condition=stratum_hash``)
keeps the three method tools producing matching :class:`Stratum`es without
forcing the caller to re-shape every stratum field on each call. The brief's
``ensemble_signal`` validator hashes Stratum the same way across the three
inputs, so the equality holds.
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
_WINDOW_DAYS_DEFAULT = 30


class _ComputeZScoreInput(BaseModel):
    """Strict input contract — rejects extra keys, enforces native ints/floats.

    Pydantic v2 ``strict=True`` keeps ``"3"`` from coercing into ``3``; the
    SDK's auto-generated JSON-RPC schema declares the same primitives, so
    a well-behaved client sees identical types on both surfaces.
    """

    model_config = _STRICT

    stratum_hash: str = Field(min_length=1)
    observed_count: int = Field(ge=0)
    expected_count: float = Field(ge=0.0)


def _synthetic_stratum(stratum_hash: str) -> Stratum:
    """Build the canonical synthetic Stratum the three method tools share.

    The event_condition field carries the caller's opaque ``stratum_hash`` so
    the downstream ensemble's Stratum-equality check is purely a string
    compare on this single field. Drug / condition / demographic axes are
    left ``None`` — the MCP boundary doesn't know them and the Signal
    contract still validates.
    """
    return Stratum(
        drug_combination=None,
        condition_combination=None,
        age_band=None,
        sex=None,
        event_condition=stratum_hash,
    )


def _compute(
    stratum_hash: str, observed_count: int, expected_count: float
) -> dict[str, Any]:
    """Pure-Python core. Validates, computes, emits Signal model_dump."""
    # Lazy import: numpy/scipy chain deferred past pytest-cov pre-import. See
    # docs/VIGIL_ORCH_MASTER.md §13 item 10 (V-CODE-104 finding) — the same
    # discipline V-CODE-407 uses in its composer helpers.
    from vigil.vigil_core.detect import poisson_z

    payload = _ComputeZScoreInput.model_validate(
        {
            "stratum_hash": stratum_hash,
            "observed_count": observed_count,
            "expected_count": expected_count,
        }
    )
    stratum = _synthetic_stratum(payload.stratum_hash)
    signal: Signal = poisson_z.to_signal(
        stratum=stratum,
        observed=payload.observed_count,
        expected=payload.expected_count,
        patient_ids=[],
        baseline_source=_BASELINE_SOURCE_DEFAULT,
        baseline_version=_BASELINE_VERSION_DEFAULT,
        window_days=_WINDOW_DAYS_DEFAULT,
    )
    return signal.model_dump(mode="json")


@mcp.tool(
    name="compute_z_score",
    description=(
        "V-CODE-206 — Poisson z-score detection primitive. Returns a Signal "
        "(method='poisson_z') with z_score, observed/expected counts, and the "
        "mandatory assumptions={'window_days': ...} block."
    ),
)
async def compute_z_score(
    stratum_hash: str, observed_count: int, expected_count: float
) -> dict[str, Any]:
    """Compute the standard Poisson z-score for one stratum.

    Args:
        stratum_hash: caller's index into its scan grid. Echoed on the
            Signal's synthetic ``Stratum.event_condition`` so ensemble can
            confirm cross-method Stratum equality.
        observed_count: events observed in the window. Must be ``>= 0``.
        expected_count: baseline expectation in the same window. Must be
            ``>= 0``. ``< 0.01`` triggers the zero-baseline guard inside
            :func:`vigil.vigil_core.detect.poisson_z.compute_z_score`,
            returning ``(inf, 0.0)``.

    Returns:
        ``Signal.model_dump(mode='json')`` with ``method='poisson_z'``.
    """
    return _compute(stratum_hash, observed_count, expected_count)


__all__ = ["compute_z_score"]

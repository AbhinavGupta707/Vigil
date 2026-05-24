"""V-CODE-305 — ``explain/explain_cluster_for_clinician`` MCP wrapper.

Thin FastMCP surface over :func:`vigil.vigil_core.explain.llm_narrative.explain_cluster`,
which is THE only Vigil-side LLM call site (per VIGIL_SPEC §5.3 and the
``.github/workflows/ci.yml::enforce-llm-pinning`` allow-list of
``lumen/lumen_mcp/tools/adversary/|vigil/vigil_core/explain/|shared/llm/``).

This module does NOT import :mod:`shared.llm` directly — the wrapper delegates
the LLM round-trip into ``vigil_core/explain/`` where the call site is allowed.
That preserves the single-LLM-call-site guardrail while keeping the MCP tool
file out of the CI grep allow-list.

The wrapper:

  1. Re-hydrates the input ``ensemble_signal`` dict into a strict-Pydantic
     :class:`vigil.vigil_core.types.EnsembleSignal`. Pydantic v2's
     ``model_validate`` raises ``ValidationError`` on shape drift; that error
     propagates to the MCP transport (FastMCP serialises it as a tool error)
     so callers see the schema violation immediately.
  2. Calls ``explain_cluster(ensemble_signal=..., patient_count=...,
     drug_event_pair=...)``. No ``model=`` / ``llm_provider=`` kwarg is
     forwarded from the MCP surface — provider resolution stays in
     ``shared/llm/`` via env (``LITELLM_PROVIDER`` / ``LITELLM_MODEL``).
  3. Returns ``ClinicalNarrative.model_dump()`` so the MCP transport hands
     the orchestrator a JSON-native dict (no Pydantic instance).

Determinism on the return path:

  * ``confidence_level`` is overridden inside ``explain_cluster`` to be a
    deterministic function of ``EnsembleSignal.ensemble_confidence`` — the
    LLM does not get to vote on it.
  * ``bh_q_value`` is copied verbatim from the input ``EnsembleSignal``;
    this wrapper's tests assert that propagation explicitly.
"""

from __future__ import annotations

from typing import Any

from vigil.vigil_core.explain.llm_narrative import explain_cluster
from vigil.vigil_core.types import EnsembleSignal
from vigil.vigil_mcp.server import app as mcp


@mcp.tool(
    name="explain_cluster_for_clinician",
    description=(
        "Generate a Pydantic-bounded ClinicalNarrative for a confirmed "
        "ensemble signal. The only Vigil-side LLM call site — delegates to "
        "vigil_core.explain.llm_narrative.explain_cluster, which falls back "
        "to a deterministic template when the LLM is unavailable. "
        "confidence_level is derived from ensemble_confidence; bh_q_value is "
        "copied verbatim from the input signal."
    ),
)
async def explain_cluster_for_clinician(
    ensemble_signal: dict[str, Any],
    patient_count: int,
    drug_event_pair: str,
) -> dict[str, Any]:
    """Generate a ClinicalNarrative for a confirmed ensemble signal.

    Args:
        ensemble_signal: JSON-shaped EnsembleSignal (z_signal, bocpd_signal,
            cusum_signal, flag, ensemble_confidence, agreeing_methods,
            bh_q_value, disagreement_reason). Re-hydrated via Pydantic v2
            strict ``model_validate``.
        patient_count: Number of distinct patients in the cluster.
        drug_event_pair: Human-readable pair, e.g.
            ``"warfarin+amiodarone → bleeding"``.

    Returns:
        ``ClinicalNarrative.model_dump()`` — a JSON-native dict with keys
        ``signal_summary``, ``mechanism``, ``recommended_clinician_action``,
        ``guideline_citations``, ``confidence_level``, ``bh_q_value``.

    Raises:
        pydantic.ValidationError: if ``ensemble_signal`` does not conform
            to :class:`EnsembleSignal`. FastMCP surfaces this as a tool
            error.
    """
    # ``strict=False`` overrides the model's strict ConfigDict for re-hydration:
    # JSON callers send UUIDs as strings (``model_dump(mode="json")`` shape), and
    # those must coerce back to ``uuid.UUID`` rather than rejecting as wrong type.
    # Other Pydantic invariants (``extra="forbid"``, model_validators, Literal
    # membership, BH q-value in unit interval) remain enforced.
    signal = EnsembleSignal.model_validate(ensemble_signal, strict=False)
    narrative = explain_cluster(
        signal,
        patient_count=patient_count,
        drug_event_pair=drug_event_pair,
    )
    return narrative.model_dump()


__all__ = ["explain_cluster_for_clinician"]

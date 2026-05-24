"""V-CODE-302 — LLM narrative explainer for confirmed Vigil clusters.

THE only Vigil-side LLM call site (per VIGIL_SPEC §5.3 and the cross-product
hard guardrail "no LLM model strings outside shared/llm/" enforced by
`.github/workflows/ci.yml::enforce-llm-pinning`). Every Vigil tool that
needs an LLM-generated narrative goes through `explain_cluster()` here, and
this module imports `complete` from `shared.llm` — never references a model
string itself.

What it does:
  - Takes a confirmed `EnsembleSignal` plus patient count + drug-event pair.
  - Calls `shared.llm.complete()` with a Pydantic-bounded prompt asking for
    a `ClinicalNarrative`-shaped JSON response.
  - Two values are NOT trusted from the LLM and are overridden post-hoc:
      * `confidence_level` — derived deterministically from
        `EnsembleSignal.ensemble_confidence` (<0.6 low, <0.85 medium, ≥0.85 high)
        per the BH-q-value-on-every-signal hard guardrail.
      * `bh_q_value` — copied from `EnsembleSignal.bh_q_value` verbatim. The
        false-discovery-control number is a fact about the scan, not the LLM.

Template fallback:
  If `shared.llm.complete()` raises OR if env `LITELLM_MOCK_FALLBACK=1`, we
  build a deterministic `ClinicalNarrative` from the `EnsembleSignal` alone
  with no LLM call. This covers offline judging, CI, and provider-down cases
  per VIGIL_IMPLEMENTATION_PLAN V-CODE-302 acceptance ("no infinite hang").

`draft_alert_narrative()` composes the per-patient handoff sentence that
sits inside each `DetectedIssue.detail` (V-CODE-401 wires it in).
"""

from __future__ import annotations

import json
import os
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from shared.llm import complete
from vigil.vigil_core.types import EnsembleSignal

# --------------------------------------------------------------------------- #
# ClinicalNarrative — Pydantic-bounded LLM output schema
# --------------------------------------------------------------------------- #


_STRICT = ConfigDict(strict=True, extra="forbid")

ConfidenceLevel = Literal["low", "medium", "high"]


class ClinicalNarrative(BaseModel):
    """Bounded LLM output for a confirmed cluster signal.

    `bh_q_value` is mandatory and copied from the input `EnsembleSignal`
    (BH-q-value-on-every-signal hard guardrail). `confidence_level` is a
    deterministic function of `EnsembleSignal.ensemble_confidence`, NOT
    whatever the LLM returns.
    """

    model_config = _STRICT

    signal_summary: str
    mechanism: str
    recommended_clinician_action: str
    guideline_citations: list[str]
    confidence_level: ConfidenceLevel
    bh_q_value: float = Field(ge=0.0, le=1.0)


# --------------------------------------------------------------------------- #
# Confidence-level derivation (deterministic; LLM output discarded)
# --------------------------------------------------------------------------- #


def _derive_confidence_level(ensemble_confidence: float) -> ConfidenceLevel:
    """Map ensemble_confidence ∈ [0,1] → confidence_level Literal."""
    if ensemble_confidence < 0.6:
        return "low"
    if ensemble_confidence < 0.85:
        return "medium"
    return "high"


# --------------------------------------------------------------------------- #
# Prompt construction — single source of truth so the test can assert shape
# --------------------------------------------------------------------------- #


_SYSTEM_PROMPT = (
    "You are Vigil, a clinical adverse-event surveillance assistant. "
    "Given an ensemble signal from a workspace-scale scan, write a concise "
    "clinical narrative for a clinician handoff. Reply with a single JSON "
    "object that conforms exactly to the ClinicalNarrative schema. Do not "
    "wrap it in markdown fences. Cite known mechanisms from FDA labels, "
    "NICE guidance, or Beers Criteria when applicable. Do not invent "
    "patient details."
)


def _build_messages(
    ensemble_signal: EnsembleSignal,
    *,
    patient_count: int,
    drug_event_pair: str,
) -> list[dict[str, str]]:
    """Build the chat messages for the LLM call. Pydantic-bounded prompt."""
    schema_blob = json.dumps(
        ClinicalNarrative.model_json_schema(), separators=(",", ":")
    )
    user = (
        f"Drug-event pair: {drug_event_pair}\n"
        f"Patients in cluster: {patient_count}\n"
        f"Observed count: {ensemble_signal.z_signal.observed_count}\n"
        f"Expected count: {ensemble_signal.z_signal.expected_count:.3f}\n"
        f"Methods agreeing: {', '.join(ensemble_signal.agreeing_methods)}\n"
        f"Ensemble confidence: {ensemble_signal.ensemble_confidence:.3f}\n"
        f"BH q-value: {ensemble_signal.bh_q_value:.4f}\n"
        f"Z-score: {ensemble_signal.z_signal.z_score}\n"
        f"BOCPD posterior: {ensemble_signal.bocpd_signal.posterior}\n"
        f"CUSUM stat: {ensemble_signal.cusum_signal.cusum_stat}\n\n"
        "Reply with one JSON object matching the ClinicalNarrative schema:\n"
        f"{schema_blob}"
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# --------------------------------------------------------------------------- #
# Template fallback — deterministic, no LLM
# --------------------------------------------------------------------------- #


def _template_fallback(
    ensemble_signal: EnsembleSignal, *, drug_event_pair: str
) -> ClinicalNarrative:
    """Deterministic ClinicalNarrative from the EnsembleSignal alone.

    Fires when `shared.llm.complete()` raises OR env LITELLM_MOCK_FALLBACK=1.
    Pattern enforced by tests:
      "Cluster signal detected. Methods agreed: {agreeing_methods}.
       BH q={bh_q_value:.4f}. See Provenance for methodology."
    """
    agreeing = ", ".join(ensemble_signal.agreeing_methods) or "none"
    summary = (
        f"Cluster signal detected for {drug_event_pair}. "
        f"Methods agreed: {agreeing}. "
        f"BH q={ensemble_signal.bh_q_value:.4f}. "
        "See Provenance for methodology."
    )
    return ClinicalNarrative(
        signal_summary=summary,
        mechanism=(
            "Mechanism not generated (LLM unavailable). Refer to FDA labels "
            "and clinical guidance for the implicated drugs."
        ),
        recommended_clinician_action=(
            "Review patients in this cluster individually and consult the "
            "linked guideline citations before action."
        ),
        guideline_citations=[],
        confidence_level=_derive_confidence_level(
            ensemble_signal.ensemble_confidence
        ),
        bh_q_value=ensemble_signal.bh_q_value,
    )


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def _mock_fallback_active() -> bool:
    """Return True iff LITELLM_MOCK_FALLBACK env is set to a truthy value."""
    raw = os.environ.get("LITELLM_MOCK_FALLBACK", "")
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def explain_cluster(
    ensemble_signal: EnsembleSignal,
    *,
    patient_count: int,
    drug_event_pair: str,
    llm_provider: str | None = None,
) -> ClinicalNarrative:
    """Generate a ClinicalNarrative for a confirmed ensemble signal.

    Args:
      ensemble_signal: The three-method-agreement signal from the scan.
      patient_count: Number of distinct patients in the cluster.
      drug_event_pair: Human-readable pair, e.g. "warfarin+amiodarone → bleeding".
      llm_provider: Optional explicit provider-qualified model id forwarded
        verbatim to ``shared.llm.complete`` as the ``model=`` kwarg. When
        omitted, ``shared.llm.complete`` resolves provider/model from env
        (LITELLM_PROVIDER + LITELLM_MODEL). Model strings live in
        ``shared/llm/`` only — never inline here.

    Returns:
      A `ClinicalNarrative` whose `confidence_level` is deterministically
      derived from `ensemble_signal.ensemble_confidence` and whose
      `bh_q_value` is copied verbatim from `ensemble_signal.bh_q_value`.

    Fallback:
      Returns the template fallback if the LLM call raises OR the LLM
      returns an unparseable / non-conforming payload OR env
      `LITELLM_MOCK_FALLBACK=1`.
    """
    if _mock_fallback_active():
        return _template_fallback(
            ensemble_signal, drug_event_pair=drug_event_pair
        )

    messages = _build_messages(
        ensemble_signal,
        patient_count=patient_count,
        drug_event_pair=drug_event_pair,
    )
    try:
        raw = complete(messages, model=llm_provider)
        parsed = json.loads(raw)
        candidate = ClinicalNarrative.model_validate(parsed)
    except Exception:  # noqa: BLE001 — boundary catch by design
        return _template_fallback(
            ensemble_signal, drug_event_pair=drug_event_pair
        )

    # Two fields are NEVER trusted from the LLM:
    return candidate.model_copy(
        update={
            "confidence_level": _derive_confidence_level(
                ensemble_signal.ensemble_confidence
            ),
            "bh_q_value": ensemble_signal.bh_q_value,
        }
    )


def draft_alert_narrative(
    detected_issue: dict[str, Any], narrative: ClinicalNarrative
) -> str:
    """Compose a clinician-handoff sentence for one patient in a cluster.

    The output goes into `DetectedIssue.detail` (V-CODE-401). Keeps the
    sentence-level shape stable so a clinician can scan a list of alerts.

    Args:
      detected_issue: Dict with at least `patient_id`; optional
        `drug_combination`, `since_date`, `event_summary`.
      narrative: The cluster-level `ClinicalNarrative` from
        `explain_cluster`.
    """
    patient_id = detected_issue.get("patient_id", "<unknown>")
    drugs_raw = detected_issue.get("drug_combination") or []
    drugs = " + ".join(str(d) for d in drugs_raw)
    since = detected_issue.get("since_date")
    event = detected_issue.get("event_summary")

    parts: list[str] = []
    if drugs:
        head = f"Patient {patient_id} on {drugs}"
        if since:
            head += f" since {since}"
        parts.append(head + ".")
    else:
        parts.append(f"Patient {patient_id}.")
    if event:
        parts.append(f"{event}.")
    parts.append(narrative.recommended_clinician_action)
    parts.append(
        f"BH q={narrative.bh_q_value:.4f}; confidence={narrative.confidence_level}."
    )
    return " ".join(parts)


__all__ = [
    "ClinicalNarrative",
    "ConfidenceLevel",
    "draft_alert_narrative",
    "explain_cluster",
]

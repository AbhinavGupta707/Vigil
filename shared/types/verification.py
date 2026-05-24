"""Lumen verification / simulation / VOI contracts.

Outputs of the four engines (verify, simulate, VOI, adversary) cross the
MCP boundary as these types. Importing module is `shared.types.verification`
because every engine result is consumed by `compose_lumen_brief` next door.

Field shapes are pinned to LUMEN_SPEC.md §5; deviations must be documented
in shared/INTERFACE_CONTRACTS.md.
"""

from __future__ import annotations

from enum import Enum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

# --------------------------------------------------------------------------- #
# Verification engine — Z3 verdicts
# --------------------------------------------------------------------------- #


class Verdict(str, Enum):
    """Three-valued verification outcome.

    Per LUMEN_SPEC.md §5 — Lumen never returns a yes/no; UNDETERMINED is a
    first-class verdict that drives the VOI engine.
    """

    PROVEN_SAFE = "PROVEN_SAFE"
    PROVEN_UNSAFE = "PROVEN_UNSAFE"
    UNDETERMINED = "UNDETERMINED"


class UndeterminedReason(str, Enum):
    """Why a verification result is UNDETERMINED.

    Drives downstream UX: `data_insufficient` → VOI tools propose new labs;
    `solver_timeout` → orchestrator retries with reduced theorem corpus;
    `guideline_gap` / `decidability_gap` → flagged for human review.
    """

    DATA_INSUFFICIENT = "data_insufficient"
    GUIDELINE_GAP = "guideline_gap"
    SOLVER_TIMEOUT = "solver_timeout"
    DECIDABILITY_GAP = "decidability_gap"


class TheoremSeverity(str, Enum):
    """Severity bucket attached to a violated or supporting theorem."""

    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"


class TheoremCitation(BaseModel):
    """Reference to a named SMT theorem in the Lumen Garden.

    Citations are surfaced in `LumenBrief.template.cited_rationale` and on
    the Provenance attached to the FHIR transaction (CODE-005).
    """

    model_config = ConfigDict(frozen=True)

    guideline_id: str = Field(
        ...,
        description="Stable Garden id, e.g. 'NICE/NG203', 'AGS-Beers-2023'.",
    )
    section: str = Field(
        ...,
        description="Section anchor inside the guideline (e.g. '§1.4.7').",
    )
    theorem_name: str = Field(
        ...,
        description="Garden-DSL theorem identifier (e.g. 'NSAID_contraindicated_in_triple_whammy').",
    )
    severity: TheoremSeverity = Field(
        ...,
        description="Severity bucket — high blocks, moderate warns, low informs.",
    )


class VerificationResult(BaseModel):
    """Output of `verify/verify_recommendation` — the headline tool.

    `counter_model_id` is populated only when `verdict=PROVEN_UNSAFE`; it
    keys an in-process cache that `verify/extract_counter_example` reads to
    render the violating state diff.
    """

    model_config = ConfigDict(frozen=True)

    verdict: Verdict = Field(
        ...,
        description="Three-valued verdict — PROVEN_SAFE, PROVEN_UNSAFE, or UNDETERMINED.",
    )
    violated_theorems: list[TheoremCitation] = Field(
        default_factory=list,
        description="Theorems whose negation was witnessed; empty unless UNSAFE.",
    )
    supporting_theorems: list[TheoremCitation] = Field(
        default_factory=list,
        description="Theorems that fired in support of the recommendation.",
    )
    counter_model_id: UUID | None = Field(
        default=None,
        description="Cache key for the Z3 counter-model; set iff verdict=PROVEN_UNSAFE.",
    )
    undetermined_reason: UndeterminedReason | None = Field(
        default=None,
        description="Reason for UNDETERMINED; None when verdict is determined.",
    )
    proof_tree: str = Field(
        ...,
        description="Human-readable proof or refutation summary; SMT-LIB-flavoured.",
    )
    verification_latency_ms: int = Field(
        ...,
        description="Wall-clock latency of the Z3 solve in milliseconds.",
    )


# --------------------------------------------------------------------------- #
# Simulation engine — trajectory bands
# --------------------------------------------------------------------------- #


class TrajectoryBand(BaseModel):
    """Monte Carlo trajectory point for one biomarker at one horizon.

    Emitted by `simulate/project_trajectory`; rendered into PNG by
    `simulate/render_trajectory_atlas`.
    """

    model_config = ConfigDict(frozen=True)

    biomarker: str = Field(
        ...,
        description="Biomarker name (e.g. 'eGFR', 'serum_potassium').",
    )
    days_ahead: int = Field(
        ...,
        description="Horizon in days (typically 30, 90, or 365).",
    )
    mean: float = Field(..., description="Posterior mean at the horizon.")
    ci_lower: float = Field(
        ...,
        description="Lower bound of the 95% credible interval.",
    )
    ci_upper: float = Field(
        ...,
        description="Upper bound of the 95% credible interval.",
    )


# --------------------------------------------------------------------------- #
# VOI engine — ranked information actions
# --------------------------------------------------------------------------- #


class InformationAction(BaseModel):
    """One candidate next-data-acquisition action with its expected impact.

    Returned by `voi/rank_information_actions`. The scalar fields combine
    multiplicatively to produce the headline VOI ranking the orchestrator
    surfaces in `LumenBrief.table.voi_rankings`.
    """

    model_config = ConfigDict(frozen=True)

    action: str = Field(
        ...,
        description="Action description (e.g. 'order serum creatinine').",
    )
    predicted_decision_change_prob: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="P(verify verdict changes | action completed); in [0, 1].",
    )
    expected_entropy_reduction: float = Field(
        ...,
        ge=0.0,
        description="Expected bits of posterior entropy reduction; ≥ 0.",
    )

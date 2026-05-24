"""LumenBrief — five-section composition emitted by `compose_lumen_brief`.

Spec §5.5 fixes the shape: talk / template / table / task / transaction.
This is the artifact the orchestrator returns to the platform and signs into
the audit chain.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from shared.types.verification import Verdict


class BriefTemplate(BaseModel):
    """The structured rationale section of the LumenBrief.

    Both clinician-facing (`cited_rationale`) and patient-facing
    (`patient_facing_summary`, Grade-8 plain English per spec §5.5).
    """

    model_config = ConfigDict(frozen=True)

    verdict: Verdict = Field(
        ...,
        description="Headline verdict for the recommendation under review.",
    )
    cited_rationale: str = Field(
        ...,
        description="Single sentence with explicit guideline citation.",
    )
    counter_example_summary: str | None = Field(
        default=None,
        description="One-paragraph plain-English counter-example; None if SAFE.",
    )
    patient_facing_summary: str = Field(
        ...,
        description="Grade-8 plain-English summary suitable for patient handout.",
    )


class VoiRanking(BaseModel):
    """A single entry of the VOI ranking surfaced in the LumenBrief table."""

    model_config = ConfigDict(frozen=True)

    action: str = Field(..., description="VOI action description.")
    predicted_decision_change_prob: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="P(verify verdict changes | action completed).",
    )


class AdversarialAlternative(BaseModel):
    """A single alternative recommendation produced by the adversary engine."""

    model_config = ConfigDict(frozen=True)

    alternative: str = Field(
        ...,
        description="Alternative recommendation as free text.",
    )
    verdict: Verdict = Field(
        ...,
        description="Verdict the alternative received under verify+simulate.",
    )


class BriefTable(BaseModel):
    """The trajectory + VOI + adversarial-alternatives section."""

    model_config = ConfigDict(frozen=True)

    trajectory_atlas_png_b64: str = Field(
        ...,
        description="Base64-encoded PNG of the Plotly trajectory atlas (Kaleido export).",
    )
    voi_rankings: list[VoiRanking] = Field(
        default_factory=list,
        description="Top-K VOI actions ranked by predicted decision-change probability.",
    )
    adversarial_alternatives: list[AdversarialAlternative] = Field(
        default_factory=list,
        description="Counter-recommendations produced by the adversary engine.",
    )


class BriefTask(BaseModel):
    """Drafted FHIR Task resources (e.g. lab orders) the orchestrator stages."""

    model_config = ConfigDict(frozen=True)

    drafted_fhir_tasks: list[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "List of `{resource: <FHIR Task JSON>}` entries; passed through "
            "verbatim to the FHIR transaction Bundle."
        ),
    )


class BriefTransaction(BaseModel):
    """Status of the FHIR transaction Bundle write."""

    model_config = ConfigDict(frozen=True)

    bundle_id: str = Field(
        ...,
        description="Logical id of the FHIR transaction Bundle that was POSTed.",
    )
    wrote_to_fhir: bool = Field(
        ...,
        description="Whether the Bundle was actually committed to the FHIR server.",
    )
    fallback_reason: str | None = Field(
        default=None,
        description="Reason the write was skipped or failed; None on success.",
    )


class LumenBrief(BaseModel):
    """Five-section composition returned by `compose_lumen_brief`.

    The orchestrator signs `LumenBrief.model_dump_json()` into the forward
    hash chain (CODE-005) and attaches the signature to a FHIR Provenance
    inside the same transaction Bundle.
    """

    model_config = ConfigDict(frozen=True)

    talk: str = Field(
        ...,
        description="One-paragraph clinician-facing narrative; lead with the verdict.",
    )
    template: BriefTemplate = Field(
        ...,
        description="Structured rationale section — verdict + citations + summaries.",
    )
    table: BriefTable = Field(
        ...,
        description="Trajectory atlas + VOI rankings + adversarial alternatives.",
    )
    task: BriefTask = Field(
        ...,
        description="Drafted FHIR Task resources (e.g. lab orders).",
    )
    transaction: BriefTransaction = Field(
        ...,
        description="Status of the FHIR transaction Bundle write.",
    )

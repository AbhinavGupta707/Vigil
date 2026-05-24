"""Lumen clinical contracts — FHIR context, patient state, recommendation.

Single source of truth for every clinical primitive that crosses the
MCP / A2A boundary or the engine-to-engine boundary. Imported by both
`lumen/lumen_mcp/` and `lumen/lumen_orchestrator/`; the cross-surface
schema-diff test (LUMEN_ANTIFRAGILITY §2 #5) verifies the two surfaces
never drift.

Field shapes pinned to LUMEN_SPEC.md §5 tool I/O schemas; deviations
must be documented in shared/INTERFACE_CONTRACTS.md decision log.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

# --------------------------------------------------------------------------- #
# FHIR-side primitives
# --------------------------------------------------------------------------- #


class FHIRContext(BaseModel):
    """FHIR access context provided by the platform (Pharmacovigil pattern).

    Carried through the request via a ContextVar (CODE-003). Token rotation
    fields are optional — SHARP-style platforms hand them out, raw HAPI does
    not.
    """

    model_config = ConfigDict(frozen=True)

    fhir_url: str = Field(
        ...,
        description="Base URL of the FHIR R4 server (e.g. https://hapi.example.org/baseR4).",
    )
    fhir_token: str = Field(
        ...,
        description="Bearer access token; injected by middleware, never logged.",
    )
    patient_id: str | None = Field(
        default=None,
        description="FHIR Patient.id resolved from platform context; None if system-scope.",
    )
    refresh_token: str | None = Field(
        default=None,
        description="OAuth refresh token (optional; platform-dependent).",
    )
    refresh_url: str | None = Field(
        default=None,
        description="Endpoint to exchange the refresh token (optional).",
    )


class CodedConcept(BaseModel):
    """FHIR-style coded concept — system + code + display.

    Used for `PatientState.active_conditions` and any tool I/O that emits a
    coded clinical concept (SNOMED, ICD-10, LOINC, RxNorm).
    """

    model_config = ConfigDict(frozen=True)

    system: str = Field(
        ...,
        description="Code system URI (e.g. http://snomed.info/sct).",
    )
    code: str = Field(..., description="Code within the system.")
    display: str = Field(..., description="Human-readable display name.")


class MedicationExposure(BaseModel):
    """Active medication entry on a patient state.

    Drug classes are pre-resolved server-side so rule engines (Beers,
    STOPP/START, Garden theorems) match without re-normalisation in the tool.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., description="Trade or generic name as recorded in FHIR.")
    rxnorm_code: str | None = Field(
        default=None,
        description="RxNorm RXCUI, when resolved by the normalizer.",
    )
    drug_classes: list[str] = Field(
        default_factory=list,
        description=(
            "Pre-resolved drug class labels (e.g. 'ACE inhibitor', 'thiazide "
            "diuretic'). Empty when classification was not possible."
        ),
    )
    dose_amount: float | None = Field(default=None, description="Numeric dose, e.g. 5.0.")
    dose_unit: str | None = Field(default=None, description="Dose unit, e.g. 'mg'.")
    frequency: str | None = Field(
        default=None,
        description="Free-text frequency, e.g. 'once daily'.",
    )
    started_at: date | None = Field(
        default=None,
        description="Date the exposure started, if known.",
    )


class Observation(BaseModel):
    """Lab or vital observation snapshot used for Z3 typed state.

    LOINC codes are preferred for cross-workspace consistency, but the field
    is optional because some FHIR servers serve unmapped observations.
    """

    model_config = ConfigDict(frozen=True)

    loinc_code: str | None = Field(
        default=None,
        description="LOINC code (e.g. 33914-3 for eGFR), if mapped.",
    )
    name: str = Field(..., description="Human-readable observation name.")
    value: float = Field(..., description="Numeric value normalised to canonical unit.")
    unit: str = Field(
        ...,
        description="UCUM unit string for the value (e.g. mL/min/1.73m2).",
    )
    effective_date: date = Field(
        ...,
        description="When the observation was taken (issued/effective in FHIR).",
    )


class AllergySeverity(str, Enum):
    """Clinical severity bucket for AllergyIntolerance."""

    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"


class Allergy(BaseModel):
    """Patient-recorded allergy / intolerance.

    Severity drives whether contraindication theorems fire as PROVEN_UNSAFE
    vs informational warnings.
    """

    model_config = ConfigDict(frozen=True)

    substance: str = Field(..., description="Substance name (free-text or coded).")
    severity: AllergySeverity = Field(
        ...,
        description="Severity bucket — high/moderate/low.",
    )
    reaction: str | None = Field(
        default=None,
        description="Documented reaction text (e.g. 'Anaphylaxis').",
    )


class DataCompleteness(BaseModel):
    """Per-state freshness summary surfaced into the build_patient_state output.

    Drives `UNDETERMINED` decisions: if eGFR or potassium are too stale, the
    verifier emits `data_insufficient` and the VOI engine ranks fresh labs as
    the highest-value next data action.
    """

    model_config = ConfigDict(frozen=True)

    egfr_age_days: int | None = Field(
        default=None,
        description="Age in days of the most recent eGFR observation; None if absent.",
    )
    k_age_days: int | None = Field(
        default=None,
        description="Age in days of the most recent serum potassium; None if absent.",
    )
    lft_age_days: int | None = Field(
        default=None,
        description="Age in days of the most recent LFT panel; None if absent.",
    )
    missing_required: list[str] = Field(
        default_factory=list,
        description=(
            "Names of data elements the active Garden theorems require but the "
            "FHIR record does not yet provide (e.g. 'urine_acr')."
        ),
    )


# --------------------------------------------------------------------------- #
# Recommendation — the thing Lumen verifies
# --------------------------------------------------------------------------- #


class RecommendationAction(str, Enum):
    """Verb describing what the recommendation is doing to a therapy.

    Mirrors the spec §5 `verify_recommendation.recommendation.action` enum.
    """

    START = "start"
    STOP = "stop"
    CONTINUE = "continue"
    INCREASE = "increase"
    DECREASE = "decrease"
    MONITOR = "monitor"


class Recommendation(BaseModel):
    """A single clinical recommendation submitted for verification.

    Required fields mirror spec §5; everything else is optional and may be
    absent from upstream tool output. Dose granularity is split into amount
    and unit (spec §5) instead of a free-text 'dose' string so the Z3 encoder
    can compare against guideline thresholds without re-parsing.
    """

    model_config = ConfigDict(frozen=True)

    action: RecommendationAction = Field(
        ...,
        description="What the recommendation does (start/stop/continue/…).",
    )
    drug_or_intervention: str = Field(
        ...,
        description="Drug name or intervention text (e.g. 'Ibuprofen 400mg PO').",
    )
    dose_amount: float | None = Field(
        default=None,
        description="Numeric dose amount; None when not applicable (stop, monitor).",
    )
    dose_unit: str | None = Field(
        default=None,
        description="Dose unit (e.g. 'mg', 'IU'); paired with dose_amount.",
    )
    frequency: str | None = Field(
        default=None,
        description="Dosing frequency as free text (e.g. 'three times daily').",
    )
    duration_days: int | None = Field(
        default=None,
        description="Planned duration in days; None for indefinite therapy.",
    )
    indication: str | None = Field(
        default=None,
        description="Clinical indication; used by adversarial review for alternatives.",
    )
    rxnorm_code: str | None = Field(
        default=None,
        description="RxNorm RXCUI, when known.",
    )
    snomed_code: str | None = Field(
        default=None,
        description="SNOMED CT code, when known.",
    )


# --------------------------------------------------------------------------- #
# Patient state — the input to verification, simulation, VOI
# --------------------------------------------------------------------------- #


class PatientState(BaseModel):
    """Z3-encodable patient snapshot returned by `verify/build_patient_state`.

    `state_id` is a UUID that downstream verify tools dereference to fetch the
    SMT representation; the in-process session cache stores the full state.
    Multi-worker servers split this cache → SESSION_EXPIRED, which is why
    the workers=1 hard rule exists.
    """

    model_config = ConfigDict(frozen=True)

    state_id: UUID = Field(
        default_factory=uuid4,
        description="Opaque handle for the in-process state cache; UUIDv4.",
    )
    patient_summary: str = Field(
        ...,
        description="One-sentence clinician-facing summary (age, sex, key diagnoses).",
    )
    active_conditions: list[CodedConcept] = Field(
        default_factory=list,
        description="Active diagnoses as coded concepts.",
    )
    active_medications: list[MedicationExposure] = Field(
        default_factory=list,
        description="Current medication exposures with resolved drug classes.",
    )
    recent_observations: list[Observation] = Field(
        default_factory=list,
        description="Recent labs / vitals normalised to canonical units.",
    )
    allergies: list[Allergy] = Field(
        default_factory=list,
        description="Documented allergies/intolerances.",
    )
    smt_state_snippet: str = Field(
        ...,
        description="SMT-LIB state assertions (Z3-ready) for the verifier.",
    )
    data_completeness: DataCompleteness = Field(
        default_factory=DataCompleteness,
        description="Per-element freshness summary; drives UNDETERMINED → VOI flow.",
    )


# --------------------------------------------------------------------------- #
# FHIR resource envelope (used by emit_proof_certificate output)
# --------------------------------------------------------------------------- #


class FhirResource(BaseModel):
    """Minimal envelope around a FHIR resource emitted by Lumen tools.

    `resource` is the raw FHIR JSON; the typed envelope keeps `resource_type`
    and `id` discoverable without re-parsing.
    """

    model_config = ConfigDict(frozen=True)

    resource_type: str = Field(
        ...,
        description="FHIR resource type (e.g. 'Provenance', 'Bundle', 'Task').",
    )
    id: str = Field(..., description="FHIR logical id assigned by the server.")
    resource: dict[str, Any] = Field(
        ...,
        description="Full FHIR JSON for the resource.",
    )

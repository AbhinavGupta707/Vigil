"""V-CODE-002 — Pydantic v2 contracts backing the Vigil MCP tool schemas.

These types are the source of truth for every payload that crosses an MCP
tool boundary (docs/VIGIL_SPEC.md §5) and for every persisted artefact
(baseline rows, workspace signal reports). Every model is strict-mode and
forbids extra fields so downstream tools fail loudly on schema drift.

Hard guardrails encoded here (orchestrator):
  - All statistical primitives carry their assumptions in metadata.
    Signal.assumptions enforces per-method required keys:
      * poisson_z → "window_days"
      * bocpd     → "hazard_rate"
      * cusum     → "decision_threshold" and "k"
  - False-discovery control: EnsembleSignal.bh_q_value is mandatory.
  - Tz-aware datetimes only (pydantic.AwareDatetime).
  - Stratum is frozen + hash-stable so it can key the baseline SQLite store.

We chose optional per-method stat fields on a single Signal model (plus a
mode="after" validator) over a discriminated union. Rationale: a single
Signal type lets downstream tools pattern-match on `method` without
juggling three subclasses, keeps JSON shape uniform, and the validator
still rejects mismatched stat populations at construction time. The
trade-off — `z_score`, `posterior`, `cusum_stat` all appear as Optional —
is documented and tests cover the rejection paths.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

# --------------------------------------------------------------------------- #
# Aliases — keep MCP tool authors honest about which enum is which.
# --------------------------------------------------------------------------- #

BaselineSource = Literal["workspace", "faers_prior", "literature_meta"]
DetectionMethod = Literal["poisson_z", "bocpd", "cusum"]
Sex = Literal["male", "female", "unknown"]

_REQUIRED_ASSUMPTION_KEYS: dict[DetectionMethod, tuple[str, ...]] = {
    "poisson_z": ("window_days",),
    "bocpd": ("hazard_rate",),
    "cusum": ("decision_threshold", "k"),
}


_STRICT = ConfigDict(strict=True, extra="forbid")


# --------------------------------------------------------------------------- #
# Cohort
# --------------------------------------------------------------------------- #


class CohortDataCompleteness(BaseModel):
    """Cohort-level (workspace-scope) data-quality summary; surfaced in
    scan/build_workspace_cohort.

    Disambiguated from ``shared.types.clinical.DataCompleteness`` (Lumen
    CODE-002) which carries patient-scope freshness fields
    (egfr_age_days, k_age_days, lft_age_days). Both coexist by design:
    Vigil reports aggregate workspace data quality; Lumen reports
    per-patient lab freshness driving UNDETERMINED → VOI flow.
    """

    model_config = _STRICT

    patients_with_medications: float = Field(ge=0.0, le=1.0)
    patients_with_recent_labs: float = Field(ge=0.0, le=1.0)
    median_chart_age_days: int = Field(ge=0)


class WorkspaceCohort(BaseModel):
    """Full workspace cohort snapshot, returned by scan/build_workspace_cohort."""

    model_config = _STRICT

    cohort_id: uuid.UUID
    n_patients: int = Field(ge=0)
    n_active_medications: int = Field(ge=0)
    n_conditions: int = Field(ge=0)
    n_observations: int = Field(ge=0)
    snapshot_timestamp: AwareDatetime
    cohort_summary_text: str
    data_completeness: CohortDataCompleteness
    polars_path: Path | None = None


class CohortSummary(BaseModel):
    """Lightweight cohort header for embedding in WorkspaceSignalReport.

    Intentionally a separate type from WorkspaceCohort: reports are persisted
    and re-served via FHIR Composition, and they should not pin a filesystem
    path or repeat the full data-completeness breakdown.
    """

    model_config = _STRICT

    cohort_id: uuid.UUID
    n_patients: int = Field(ge=0)
    snapshot_timestamp: AwareDatetime


# --------------------------------------------------------------------------- #
# Stratum — hash-stable so it can key the baseline SQLite store
# --------------------------------------------------------------------------- #


class Stratum(BaseModel):
    """One (drug × condition × demographic) bucket the scan engine evaluates.

    Frozen + hashable. Drug and condition combinations are treated as sets:
    `[warfarin, amiodarone]` and `[amiodarone, warfarin]` collapse to the
    same stratum hash so baseline lookups don't double-count.
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    drug_combination: list[str] | None
    condition_combination: list[str] | None
    age_band: str | None
    sex: Sex | None
    event_condition: str

    @property
    def stratum_hash(self) -> str:
        """SHA-1 hex of the canonical (sorted) field tuple. SQLite-key safe."""
        canonical = json.dumps(
            {
                "drug_combination": sorted(self.drug_combination)
                if self.drug_combination is not None
                else None,
                "condition_combination": sorted(self.condition_combination)
                if self.condition_combination is not None
                else None,
                "age_band": self.age_band,
                "sex": self.sex,
                "event_condition": self.event_condition,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha1(canonical.encode("utf-8")).hexdigest()  # noqa: S324

    def __hash__(self) -> int:
        return int(self.stratum_hash[:15], 16)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Stratum):
            return NotImplemented
        return self.stratum_hash == other.stratum_hash


# --------------------------------------------------------------------------- #
# Signal — per-method statistical result
# --------------------------------------------------------------------------- #


class Signal(BaseModel):
    """One method's statistical result for one stratum.

    Exactly one of z_score / posterior / cusum_stat is populated, determined
    by `method`. `assumptions` carries the method-specific hyperparameters
    (hazard_rate, window_days, decision_threshold, k) per the
    statistical-primitives hard guardrail.
    """

    model_config = _STRICT

    signal_id: uuid.UUID
    stratum: Stratum
    method: DetectionMethod
    z_score: float | None
    posterior: float | None = Field(default=None, ge=0.0, le=1.0)
    cusum_stat: float | None
    observed_count: int = Field(ge=0)
    expected_count: float = Field(ge=0.0)
    patient_ids: list[str]
    baseline_source: BaselineSource
    baseline_version: str
    assumptions: dict[str, str]

    @model_validator(mode="after")
    def _enforce_method_invariants(self) -> Signal:
        method_to_stat: dict[DetectionMethod, str] = {
            "poisson_z": "z_score",
            "bocpd": "posterior",
            "cusum": "cusum_stat",
        }
        active = method_to_stat[self.method]
        if getattr(self, active) is None:
            raise ValueError(
                f"Signal(method={self.method!r}) requires non-null {active}."
            )
        for other_method, other_field in method_to_stat.items():
            if other_method == self.method:
                continue
            if getattr(self, other_field) is not None:
                raise ValueError(
                    f"Signal(method={self.method!r}) must not populate "
                    f"{other_field}; that field belongs to method={other_method!r}."
                )
        missing = [
            k
            for k in _REQUIRED_ASSUMPTION_KEYS[self.method]
            if k not in self.assumptions
        ]
        if missing:
            raise ValueError(
                f"Signal(method={self.method!r}) assumptions missing required "
                f"keys: {missing}. Statistical-primitives guardrail."
            )
        return self


# --------------------------------------------------------------------------- #
# EnsembleSignal — three-method gate + BH q-value
# --------------------------------------------------------------------------- #


class EnsembleSignal(BaseModel):
    """Combined verdict from Poisson z + BOCPD + CUSUM, gated by BH q-value.

    The `flag` boolean is the all-three-agree gate. `bh_q_value` is the
    Benjamini-Hochberg adjusted q-value across the strata scanned in one
    report — Pydantic rejects construction without it, satisfying the
    false-discovery-control hard guardrail.
    """

    model_config = _STRICT

    z_signal: Signal
    bocpd_signal: Signal
    cusum_signal: Signal
    flag: bool
    ensemble_confidence: float = Field(ge=0.0, le=1.0)
    agreeing_methods: list[str]
    bh_q_value: float = Field(ge=0.0, le=1.0)
    disagreement_reason: str | None = None

    @model_validator(mode="after")
    def _enforce_ensemble_invariants(self) -> EnsembleSignal:
        if self.z_signal.method != "poisson_z":
            raise ValueError(
                f"z_signal.method must be 'poisson_z' (got {self.z_signal.method!r})."
            )
        if self.bocpd_signal.method != "bocpd":
            raise ValueError(
                f"bocpd_signal.method must be 'bocpd' (got {self.bocpd_signal.method!r})."
            )
        if self.cusum_signal.method != "cusum":
            raise ValueError(
                f"cusum_signal.method must be 'cusum' (got {self.cusum_signal.method!r})."
            )
        hashes = {
            self.z_signal.stratum.stratum_hash,
            self.bocpd_signal.stratum.stratum_hash,
            self.cusum_signal.stratum.stratum_hash,
        }
        if len(hashes) != 1:
            raise ValueError(
                "EnsembleSignal: z_signal, bocpd_signal, cusum_signal must "
                "share the same Stratum."
            )
        if not self.flag and not self.disagreement_reason:
            raise ValueError(
                "EnsembleSignal(flag=False) requires disagreement_reason "
                "explaining which method failed its threshold."
            )
        return self


# --------------------------------------------------------------------------- #
# Baseline store entry
# --------------------------------------------------------------------------- #


class BaselineEntry(BaseModel):
    """One row of the persistent baseline-rate table (baseline_store/)."""

    model_config = _STRICT

    stratum_hash: str
    drug_combination_json: str
    event_condition: str
    expected_rate_per_1000_patient_days: float = Field(ge=0.0)
    source: BaselineSource
    last_updated: AwareDatetime
    n_observations: int = Field(ge=0)
    baseline_version: str


# --------------------------------------------------------------------------- #
# Workspace signal report — the headline write/compose_workspace_signal payload
# --------------------------------------------------------------------------- #


class WorkspaceSignalReport(BaseModel):
    """Workspace-level summary, becomes a FHIR Composition downstream."""

    model_config = _STRICT

    report_id: uuid.UUID
    workspace_id: str | None
    cohort_summary: CohortSummary
    signals: list[EnsembleSignal]
    n_strata_scanned: int = Field(ge=0)
    n_strata_flagged: int = Field(ge=0)
    provenance_resource_id: str
    audit_chain_index: int = Field(ge=0)
    submission_timestamp: AwareDatetime
    assumptions_summary: dict[str, str]


__all__ = [
    "BaselineEntry",
    "BaselineSource",
    "CohortSummary",
    "CohortDataCompleteness",
    "DetectionMethod",
    "EnsembleSignal",
    "Sex",
    "Signal",
    "Stratum",
    "WorkspaceCohort",
    "WorkspaceSignalReport",
]

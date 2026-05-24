"""Shared Lumen contracts — single source of truth for cross-surface types.

Re-exports every Pydantic v2 model that crosses the MCP / A2A boundary or
the engine-to-engine boundary, plus the legacy carryover helpers (`Settings`
etc.) that older tools still import. The cross-surface schema-diff test
(LUMEN_ANTIFRAGILITY §2 #5) imports from here to verify drift never happens.
"""

from shared.types.audit import AuditEntry
from shared.types.brief import (
    AdversarialAlternative,
    BriefTable,
    BriefTask,
    BriefTemplate,
    BriefTransaction,
    LumenBrief,
    VoiRanking,
)
from shared.types.clinical import (
    Allergy,
    AllergySeverity,
    CodedConcept,
    DataCompleteness,
    FHIRContext,
    FhirResource,
    MedicationExposure,
    Observation,
    PatientState,
    Recommendation,
    RecommendationAction,
)
from shared.types.config import Settings, settings
from shared.types.helpers import (
    coerce_due_date,
    collect_patient_classes,
    compute_due_date_from_timing,
)
from shared.types.verification import (
    InformationAction,
    TheoremCitation,
    TheoremSeverity,
    TrajectoryBand,
    UndeterminedReason,
    Verdict,
    VerificationResult,
)

__all__ = [
    # audit
    "AuditEntry",
    # brief
    "AdversarialAlternative",
    "BriefTable",
    "BriefTask",
    "BriefTemplate",
    "BriefTransaction",
    "LumenBrief",
    "VoiRanking",
    # clinical
    "Allergy",
    "AllergySeverity",
    "CodedConcept",
    "DataCompleteness",
    "FhirResource",
    "FHIRContext",
    "MedicationExposure",
    "Observation",
    "PatientState",
    "Recommendation",
    "RecommendationAction",
    # config (carryover)
    "Settings",
    "settings",
    # helpers (carryover)
    "coerce_due_date",
    "collect_patient_classes",
    "compute_due_date_from_timing",
    # verification / simulate / VOI
    "InformationAction",
    "TheoremCitation",
    "TheoremSeverity",
    "TrajectoryBand",
    "UndeterminedReason",
    "VerificationResult",
    "Verdict",
]

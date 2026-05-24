"""CODE-002 acceptance — round-trip every shared Lumen contract.

Each Pydantic v2 model must survive `model_dump_json() → model_validate_json()`
losslessly (LUMEN_IMPLEMENTATION_PLAN.md §3.0 CODE-002 acceptance #2).

Fixtures are Margaret-flavoured (NICE NG203 §1.4.7 PROVEN_UNSAFE scenario) so
later eval-corpus tests can re-use them without re-deriving.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from typing import Any
from uuid import UUID

import pytest
from pydantic import BaseModel

from shared.types import (
    AdversarialAlternative,
    Allergy,
    AllergySeverity,
    AuditEntry,
    BriefTable,
    BriefTask,
    BriefTemplate,
    BriefTransaction,
    CodedConcept,
    DataCompleteness,
    FHIRContext,
    FhirResource,
    InformationAction,
    LumenBrief,
    MedicationExposure,
    Observation,
    PatientState,
    Recommendation,
    RecommendationAction,
    TheoremCitation,
    TheoremSeverity,
    TrajectoryBand,
    UndeterminedReason,
    Verdict,
    VerificationResult,
    VoiRanking,
)

# --------------------------------------------------------------------------- #
# Fixtures — Margaret Henderson NSAID-on-CKD-triple-whammy scenario.
# --------------------------------------------------------------------------- #


def _margaret_patient_state() -> PatientState:
    return PatientState(
        state_id=UUID("12345678-1234-5678-1234-567812345678"),
        patient_summary=(
            "82F with stage-3b CKD on ramipril + bendroflumethiazide; eGFR 38."
        ),
        active_conditions=[
            CodedConcept(
                system="http://snomed.info/sct",
                code="431857002",
                display="Chronic kidney disease stage 3B",
            ),
            CodedConcept(
                system="http://snomed.info/sct",
                code="38341003",
                display="Hypertensive disorder",
            ),
        ],
        active_medications=[
            MedicationExposure(
                name="Ramipril 5mg tablet",
                rxnorm_code="35296",
                drug_classes=["ACE inhibitor"],
                dose_amount=5.0,
                dose_unit="mg",
                frequency="once daily",
                started_at=date(2023, 6, 1),
            ),
            MedicationExposure(
                name="Bendroflumethiazide 2.5mg tablet",
                rxnorm_code="1232",
                drug_classes=["thiazide diuretic"],
                dose_amount=2.5,
                dose_unit="mg",
                frequency="once daily",
                started_at=date(2023, 6, 1),
            ),
        ],
        recent_observations=[
            Observation(
                loinc_code="33914-3",
                name="eGFR",
                value=38.0,
                unit="mL/min/1.73m2",
                effective_date=date(2026, 4, 8),
            ),
            Observation(
                loinc_code="2823-3",
                name="Serum potassium",
                value=4.7,
                unit="mmol/L",
                effective_date=date(2026, 4, 8),
            ),
        ],
        allergies=[
            Allergy(
                substance="Penicillin",
                severity=AllergySeverity.HIGH,
                reaction="Anaphylaxis",
            ),
        ],
        smt_state_snippet="(assert has_ckd)\n(assert on_ace_or_arb)\n(assert on_diuretic)",
        data_completeness=DataCompleteness(
            egfr_age_days=32,
            k_age_days=32,
            lft_age_days=None,
            missing_required=["urine_acr"],
        ),
    )


def _nsaid_recommendation() -> Recommendation:
    return Recommendation(
        action=RecommendationAction.START,
        drug_or_intervention="Ibuprofen 400mg PO",
        dose_amount=400.0,
        dose_unit="mg",
        frequency="three times daily",
        duration_days=14,
        indication="Knee osteoarthritis pain",
        rxnorm_code="5640",
        snomed_code="387207008",
    )


def _proven_unsafe_result() -> VerificationResult:
    return VerificationResult(
        verdict=Verdict.PROVEN_UNSAFE,
        violated_theorems=[
            TheoremCitation(
                guideline_id="NICE/NG203",
                section="§1.4.7",
                theorem_name="NSAID_contraindicated_in_triple_whammy",
                severity=TheoremSeverity.HIGH,
            ),
        ],
        supporting_theorems=[],
        counter_model_id=UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
        undetermined_reason=None,
        proof_tree="has_ckd ∧ on_ace_or_arb ∧ on_diuretic ⇒ ¬prescribe(nsaid)",
        verification_latency_ms=42,
    )


def _lumen_brief() -> LumenBrief:
    return LumenBrief(
        talk=(
            "Starting ibuprofen would complete a NICE NG203 §1.4.7 'triple whammy' "
            "(CKD + ACEi + diuretic) and predict an AKI within 14 days."
        ),
        template=BriefTemplate(
            verdict=Verdict.PROVEN_UNSAFE,
            cited_rationale="NICE NG203 §1.4.7: NSAID contraindicated under triple whammy.",
            counter_example_summary=(
                "Counter-model: eGFR=38, on ramipril + bendroflumethiazide → "
                "predicted AKI risk 23%."
            ),
            patient_facing_summary=(
                "Adding ibuprofen on top of your blood-pressure and water tablets "
                "could damage your kidneys. We will look at a paracetamol-based plan."
            ),
        ),
        table=BriefTable(
            trajectory_atlas_png_b64="iVBORw0KGgoAAAANSUhEUgAA",
            voi_rankings=[
                VoiRanking(action="order serum creatinine", predicted_decision_change_prob=0.42),
                VoiRanking(action="order urine ACR", predicted_decision_change_prob=0.21),
            ],
            adversarial_alternatives=[
                AdversarialAlternative(
                    alternative="Paracetamol 1g QDS + topical NSAID",
                    verdict=Verdict.PROVEN_SAFE,
                ),
            ],
        ),
        task=BriefTask(
            drafted_fhir_tasks=[
                {
                    "resource": {
                        "resourceType": "Task",
                        "status": "draft",
                        "intent": "order",
                        "code": {"text": "Order serum creatinine"},
                    }
                }
            ],
        ),
        transaction=BriefTransaction(
            bundle_id="bundle-margaret-2026-05-10",
            wrote_to_fhir=True,
            fallback_reason=None,
        ),
    )


def _audit_entry() -> AuditEntry:
    return AuditEntry(
        index=42,
        prev_hash="0" * 64,
        this_hash="a" * 64,
        signature="ZmFrZS1lZDI1NTE5LXNpZw==",
        timestamp=datetime(2026, 5, 10, 12, 30, 0, tzinfo=timezone.utc),
        payload={"verdict": "PROVEN_UNSAFE", "patient_id": "margaret-henderson"},
    )


# --------------------------------------------------------------------------- #
# Parametrized round-trip test — every contract must be lossless.
# --------------------------------------------------------------------------- #


def _fhir_context() -> FHIRContext:
    return FHIRContext(
        fhir_url="https://hapi.example.org/baseR4",
        fhir_token="sk_test_REDACTED",
        patient_id="margaret-henderson",
        refresh_token=None,
        refresh_url=None,
    )


def _trajectory_band() -> TrajectoryBand:
    return TrajectoryBand(
        biomarker="eGFR",
        days_ahead=30,
        mean=34.0,
        ci_lower=28.0,
        ci_upper=40.0,
    )


def _information_action() -> InformationAction:
    return InformationAction(
        action="Order urine ACR",
        predicted_decision_change_prob=0.32,
        expected_entropy_reduction=0.71,
    )


def _fhir_resource() -> FhirResource:
    return FhirResource(
        resource_type="Provenance",
        id="prov-12345",
        resource={"resourceType": "Provenance", "id": "prov-12345"},
    )


_CONTRACTS: list[tuple[str, BaseModel]] = [
    ("FHIRContext", _fhir_context()),
    ("Recommendation", _nsaid_recommendation()),
    ("PatientState", _margaret_patient_state()),
    ("TheoremCitation", _proven_unsafe_result().violated_theorems[0]),
    ("VerificationResult", _proven_unsafe_result()),
    ("TrajectoryBand", _trajectory_band()),
    ("InformationAction", _information_action()),
    ("LumenBrief", _lumen_brief()),
    ("AuditEntry", _audit_entry()),
    ("FhirResource", _fhir_resource()),
]


@pytest.mark.parametrize("name,instance", _CONTRACTS, ids=[c[0] for c in _CONTRACTS])
def test_roundtrip_json_lossless(name: str, instance: BaseModel) -> None:
    """model_dump_json → model_validate_json must be the identity."""
    cls = type(instance)
    serialized = instance.model_dump_json()
    rehydrated = cls.model_validate_json(serialized)
    assert rehydrated == instance, f"{name} did not round-trip losslessly"


@pytest.mark.parametrize("name,instance", _CONTRACTS, ids=[c[0] for c in _CONTRACTS])
def test_roundtrip_dump_dict(name: str, instance: BaseModel) -> None:
    """model_dump() → model_validate() must also be lossless (dict path)."""
    cls = type(instance)
    rehydrated = cls.model_validate(instance.model_dump())
    assert rehydrated == instance, f"{name} did not round-trip via dump_dict"


# --------------------------------------------------------------------------- #
# Enum invariants — value sets are part of the cross-surface contract.
# --------------------------------------------------------------------------- #


def test_verdict_has_exactly_three_values() -> None:
    assert {v.value for v in Verdict} == {"PROVEN_SAFE", "PROVEN_UNSAFE", "UNDETERMINED"}


def test_recommendation_action_has_six_values() -> None:
    assert {a.value for a in RecommendationAction} == {
        "start", "stop", "continue", "increase", "decrease", "monitor",
    }


def test_undetermined_reason_values() -> None:
    assert {r.value for r in UndeterminedReason} == {
        "data_insufficient",
        "guideline_gap",
        "solver_timeout",
        "decidability_gap",
    }


def test_theorem_severity_values() -> None:
    assert {s.value for s in TheoremSeverity} == {"high", "moderate", "low"}


def test_allergy_severity_values() -> None:
    assert {s.value for s in AllergySeverity} == {"high", "moderate", "low"}


# --------------------------------------------------------------------------- #
# Field invariants — guard against silent contract drift.
# --------------------------------------------------------------------------- #


def test_recommendation_requires_action_and_drug() -> None:
    """spec §5 verify_recommendation.recommendation.required = [action, drug_or_intervention]"""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Recommendation.model_validate({"drug_or_intervention": "Ibuprofen"})

    with pytest.raises(ValidationError):
        Recommendation.model_validate({"action": "start"})


def test_patient_state_id_is_uuid() -> None:
    state = _margaret_patient_state()
    assert isinstance(state.state_id, UUID)


def test_undetermined_reason_is_optional_on_verdict_result() -> None:
    """PROVEN_UNSAFE results have undetermined_reason=None (verdict was determined)."""
    result = _proven_unsafe_result()
    assert result.undetermined_reason is None


def test_undetermined_reason_attaches_when_undetermined() -> None:
    """UNDETERMINED results must carry a reason — spec §5 enumerates four."""
    result = VerificationResult(
        verdict=Verdict.UNDETERMINED,
        violated_theorems=[],
        supporting_theorems=[],
        counter_model_id=None,
        undetermined_reason=UndeterminedReason.DATA_INSUFFICIENT,
        proof_tree="state under-specified; eGFR missing",
        verification_latency_ms=12,
    )
    assert result.undetermined_reason == UndeterminedReason.DATA_INSUFFICIENT


def test_verification_result_counter_model_set_when_unsafe() -> None:
    result = _proven_unsafe_result()
    assert result.verdict == Verdict.PROVEN_UNSAFE
    assert result.counter_model_id is not None


def test_audit_entry_timestamp_serializes_iso() -> None:
    """Forward-chain JSONL store reads timestamps as ISO strings (CODE-005)."""
    entry = _audit_entry()
    dumped: dict[str, Any] = json.loads(entry.model_dump_json())
    assert dumped["timestamp"].startswith("2026-05-10T12:30:00")


def test_audit_entry_hashes_are_64_hex_chars() -> None:
    """SHA-256 hex = 64 chars; chain primitives expect canonical width."""
    entry = _audit_entry()
    assert len(entry.prev_hash) == 64
    assert len(entry.this_hash) == 64


def test_lumen_brief_has_all_five_sections() -> None:
    """Spec §5.5 fixes the five-section LumenBrief shape: talk/template/table/task/transaction."""
    brief = _lumen_brief()
    dumped = brief.model_dump()
    for section in ("talk", "template", "table", "task", "transaction"):
        assert section in dumped, f"LumenBrief missing section: {section}"


def test_lumen_brief_template_carries_grade8_summary() -> None:
    brief = _lumen_brief()
    assert "kidneys" in brief.template.patient_facing_summary.lower()


def test_trajectory_band_ci_widens_around_mean() -> None:
    band = _trajectory_band()
    assert band.ci_lower <= band.mean <= band.ci_upper

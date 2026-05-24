"""V-CODE-401 — Tests for ``vigil/vigil_core/write/detected_issue.py``.

TDD spec for the per-patient FHIR DetectedIssue writer. Every assertion
encodes one acceptance-criterion clause from VIGIL_IMPLEMENTATION_PLAN.md
V-CODE-401 and from the §5.4 schema in VIGIL_SPEC.md:

  - Resource type / status / DRG coding constants
  - Severity gradient across confidence ranges
  - Patient + Provenance references resolve
  - ``detail`` carries z / posterior / cusum / BH-q-value / patient count
  - ``id`` is a v4 UUID (HAPI ``urn:uuid:`` invariant — memory-locked)
  - Each hero cluster yields a valid DetectedIssue dict
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from vigil.vigil_core.types import EnsembleSignal, Signal, Stratum
from vigil.vigil_core.write.detected_issue import emit_detected_issue

# --------------------------------------------------------------------------- #
# Fixtures — one stratum per hero cluster from VIGIL_IMPLEMENTATION_PLAN
# --------------------------------------------------------------------------- #


def _stratum(
    drugs: list[str] | None = None,
    event: str = "major_bleeding",
) -> Stratum:
    return Stratum(
        drug_combination=drugs if drugs is not None else ["warfarin", "amiodarone"],
        condition_combination=None,
        age_band="65-74",
        sex="female",
        event_condition=event,
    )


def _signals(
    stratum: Stratum, *, observed: int = 4, expected: float = 0.8
) -> tuple[Signal, Signal, Signal]:
    common = {
        "stratum": stratum,
        "observed_count": observed,
        "expected_count": expected,
        "patient_ids": [f"p{i}" for i in range(observed)],
        "baseline_source": "workspace",
        "baseline_version": "2026-05-10",
    }
    z = Signal(
        signal_id=uuid.uuid4(),
        method="poisson_z",
        z_score=5.1,
        posterior=None,
        cusum_stat=None,
        assumptions={"window_days": "30"},
        **common,
    )
    b = Signal(
        signal_id=uuid.uuid4(),
        method="bocpd",
        z_score=None,
        posterior=0.99,
        cusum_stat=None,
        assumptions={"hazard_rate": "0.01"},
        **common,
    )
    c = Signal(
        signal_id=uuid.uuid4(),
        method="cusum",
        z_score=None,
        posterior=None,
        cusum_stat=6.2,
        assumptions={"decision_threshold": "5.0", "k": "0.5"},
        **common,
    )
    return z, b, c


def _ensemble(
    *,
    confidence: float = 0.95,
    bh_q: float = 0.001,
    drugs: list[str] | None = None,
    event: str = "major_bleeding",
    observed: int = 4,
    expected: float = 0.8,
) -> EnsembleSignal:
    stratum = _stratum(drugs=drugs, event=event)
    z, b, c = _signals(stratum, observed=observed, expected=expected)
    return EnsembleSignal(
        z_signal=z,
        bocpd_signal=b,
        cusum_signal=c,
        flag=True,
        ensemble_confidence=confidence,
        agreeing_methods=["poisson_z", "bocpd", "cusum"],
        bh_q_value=bh_q,
    )


@pytest.fixture
def warfarin_amiodarone() -> EnsembleSignal:
    return _ensemble(drugs=["warfarin", "amiodarone"], event="major_bleeding")


@pytest.fixture
def aki_combo() -> EnsembleSignal:
    return _ensemble(
        drugs=["lisinopril", "ibuprofen"],
        event="acute_kidney_injury",
        observed=6,
        expected=1.5,
    )


@pytest.fixture
def hyperkalemia_combo() -> EnsembleSignal:
    return _ensemble(
        drugs=["spironolactone", "lisinopril"],
        event="hyperkalemia",
        observed=5,
        expected=1.2,
        confidence=0.70,
    )


@pytest.fixture
def serotonin_combo() -> EnsembleSignal:
    return _ensemble(
        drugs=["sertraline", "linezolid"],
        event="serotonin_syndrome",
        observed=3,
        expected=0.4,
        confidence=0.55,
        bh_q=0.04,
    )


# --------------------------------------------------------------------------- #
# Core schema
# --------------------------------------------------------------------------- #


class TestSchemaShape:
    def test_resource_type_and_status(
        self, warfarin_amiodarone: EnsembleSignal
    ) -> None:
        di = emit_detected_issue(
            warfarin_amiodarone,
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        assert di["resourceType"] == "DetectedIssue"
        assert di["status"] == "preliminary"

    def test_drg_coding(self, warfarin_amiodarone: EnsembleSignal) -> None:
        di = emit_detected_issue(
            warfarin_amiodarone,
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        coding = di["code"]["coding"]
        assert len(coding) == 1
        assert coding[0]["system"] == "http://terminology.hl7.org/CodeSystem/v3-ActCode"
        assert coding[0]["code"] == "DRG"
        assert coding[0]["display"] == "Drug Interaction Alert"

    def test_author_display(self, warfarin_amiodarone: EnsembleSignal) -> None:
        di = emit_detected_issue(
            warfarin_amiodarone,
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        assert di["author"]["display"] == "Vigil"

    def test_patient_reference(self, warfarin_amiodarone: EnsembleSignal) -> None:
        di = emit_detected_issue(
            warfarin_amiodarone,
            patient_id="abc-123",
            provenance_resource_id=str(uuid.uuid4()),
        )
        assert di["patient"]["reference"] == "Patient/abc-123"

    def test_provenance_reference(self, warfarin_amiodarone: EnsembleSignal) -> None:
        prov_id = str(uuid.uuid4())
        di = emit_detected_issue(
            warfarin_amiodarone,
            patient_id="p1",
            provenance_resource_id=prov_id,
        )
        assert di["reference"] == f"Provenance/{prov_id}"

    def test_identified_datetime_iso_z(
        self, warfarin_amiodarone: EnsembleSignal
    ) -> None:
        di = emit_detected_issue(
            warfarin_amiodarone,
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        ts = di["identifiedDateTime"]
        # ISO 8601 in UTC, suffix "Z" not "+00:00".
        assert isinstance(ts, str)
        assert ts.endswith("Z")
        assert "T" in ts

    def test_id_is_v4_uuid(self, warfarin_amiodarone: EnsembleSignal) -> None:
        di = emit_detected_issue(
            warfarin_amiodarone,
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        parsed = uuid.UUID(di["id"])
        assert parsed.version == 4

    def test_each_call_generates_fresh_id(
        self, warfarin_amiodarone: EnsembleSignal
    ) -> None:
        a = emit_detected_issue(
            warfarin_amiodarone,
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        b = emit_detected_issue(
            warfarin_amiodarone,
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        assert a["id"] != b["id"]


# --------------------------------------------------------------------------- #
# Severity gradient
# --------------------------------------------------------------------------- #


class TestSeverity:
    @pytest.mark.parametrize(
        "confidence,expected",
        [
            (0.10, "low"),
            (0.50, "low"),
            (0.599, "low"),
            (0.60, "moderate"),
            (0.70, "moderate"),
            (0.849, "moderate"),
            (0.85, "high"),
            (0.95, "high"),
            (1.00, "high"),
        ],
    )
    def test_severity_mapping(self, confidence: float, expected: str) -> None:
        es = _ensemble(confidence=confidence)
        di = emit_detected_issue(
            es,
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        assert di["severity"] == expected


# --------------------------------------------------------------------------- #
# Detail text — all four statistics surfaced
# --------------------------------------------------------------------------- #


class TestDetailText:
    def test_detail_cites_all_four_statistics(
        self, warfarin_amiodarone: EnsembleSignal
    ) -> None:
        di = emit_detected_issue(
            warfarin_amiodarone,
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        detail = di["detail"]
        # All four stats must appear so a downstream reader sees the full
        # confidence picture, satisfying the BH-q-value surfacing requirement.
        assert "Z = 5.10" in detail
        assert "BOCPD posterior 0.99" in detail
        assert "CUSUM stat 6.20" in detail
        assert "q-value = 0.0010" in detail

    def test_detail_includes_patient_count(
        self, warfarin_amiodarone: EnsembleSignal
    ) -> None:
        di = emit_detected_issue(
            warfarin_amiodarone,
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        # warfarin_amiodarone fixture has observed=4 → patient_ids has 4 entries
        assert "4 patients" in di["detail"]

    def test_detail_references_provenance(
        self, warfarin_amiodarone: EnsembleSignal
    ) -> None:
        di = emit_detected_issue(
            warfarin_amiodarone,
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        assert "Provenance" in di["detail"]

    def test_detail_names_drugs_and_event(
        self, warfarin_amiodarone: EnsembleSignal
    ) -> None:
        di = emit_detected_issue(
            warfarin_amiodarone,
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        assert "warfarin" in di["detail"]
        assert "amiodarone" in di["detail"]
        assert "major_bleeding" in di["detail"]


# --------------------------------------------------------------------------- #
# Implicated MedicationRequest references
# --------------------------------------------------------------------------- #


class TestImplicated:
    def test_one_implicated_per_drug(
        self, warfarin_amiodarone: EnsembleSignal
    ) -> None:
        di = emit_detected_issue(
            warfarin_amiodarone,
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        assert len(di["implicated"]) == 2
        displays = {ref["display"] for ref in di["implicated"]}
        assert displays == {"warfarin", "amiodarone"}

    def test_implicated_type_is_medication_request(
        self, warfarin_amiodarone: EnsembleSignal
    ) -> None:
        di = emit_detected_issue(
            warfarin_amiodarone,
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        for ref in di["implicated"]:
            assert ref["type"] == "MedicationRequest"

    def test_no_drugs_yields_empty_implicated(self) -> None:
        stratum = Stratum(
            drug_combination=None,
            condition_combination=None,
            age_band=None,
            sex=None,
            event_condition="hyperkalemia",
        )
        z, b, c = _signals(stratum)
        es = EnsembleSignal(
            z_signal=z,
            bocpd_signal=b,
            cusum_signal=c,
            flag=True,
            ensemble_confidence=0.9,
            agreeing_methods=["poisson_z", "bocpd", "cusum"],
            bh_q_value=0.001,
        )
        di = emit_detected_issue(
            es,
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        assert di["implicated"] == []


# --------------------------------------------------------------------------- #
# FHIR shape — minimal validator (no dangling refs, all required fields)
# --------------------------------------------------------------------------- #


_REQUIRED_TOP_LEVEL = {
    "resourceType",
    "id",
    "status",
    "code",
    "severity",
    "patient",
    "identifiedDateTime",
    "author",
    "implicated",
    "detail",
    "reference",
}


def _validate_detected_issue(di: dict[str, Any]) -> None:
    """Minimal FHIR R4 DetectedIssue validator — required fields + reference shape."""
    missing = _REQUIRED_TOP_LEVEL - di.keys()
    assert not missing, f"DetectedIssue missing required fields: {missing}"
    assert di["resourceType"] == "DetectedIssue"
    assert di["status"] in {"preliminary", "final", "registered", "amended"}
    assert di["severity"] in {"high", "moderate", "low"}
    assert di["patient"]["reference"].startswith("Patient/")
    # FHIR R4 DetectedIssue.reference is a uri, not a Reference object.
    assert isinstance(di["reference"], str) and di["reference"].startswith(
        "Provenance/"
    )
    for ref in di["implicated"]:
        assert "display" in ref or "reference" in ref


class TestHeroClusters:
    """Each hero cluster from the implementation plan yields a valid DI."""

    def test_warfarin_amiodarone(self, warfarin_amiodarone: EnsembleSignal) -> None:
        di = emit_detected_issue(
            warfarin_amiodarone,
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        _validate_detected_issue(di)
        assert di["severity"] == "high"

    def test_lisinopril_ibuprofen(self, aki_combo: EnsembleSignal) -> None:
        di = emit_detected_issue(
            aki_combo,
            patient_id="p2",
            provenance_resource_id=str(uuid.uuid4()),
        )
        _validate_detected_issue(di)
        assert "acute_kidney_injury" in di["detail"]

    def test_spironolactone_lisinopril(
        self, hyperkalemia_combo: EnsembleSignal
    ) -> None:
        di = emit_detected_issue(
            hyperkalemia_combo,
            patient_id="p3",
            provenance_resource_id=str(uuid.uuid4()),
        )
        _validate_detected_issue(di)
        # Confidence=0.70 → moderate
        assert di["severity"] == "moderate"

    def test_sertraline_linezolid(self, serotonin_combo: EnsembleSignal) -> None:
        di = emit_detected_issue(
            serotonin_combo,
            patient_id="p4",
            provenance_resource_id=str(uuid.uuid4()),
        )
        _validate_detected_issue(di)
        # Confidence=0.55 → low
        assert di["severity"] == "low"

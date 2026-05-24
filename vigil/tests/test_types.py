"""V-CODE-002 — Tests for vigil/vigil_core/types.py.

TDD spec for the six Pydantic v2 contracts that back the 14 MCP tool schemas
in docs/VIGIL_SPEC.md §5. Written before implementation; every assertion below
encodes one acceptance-criterion clause from VIGIL_IMPLEMENTATION_PLAN.md
V-CODE-002 (and the hard guardrails from the Vigil orchestrator).

Coverage targets every model: construct-valid, construct-invalid (missing
required + wrong type), JSON round-trip, hash stability (Stratum), per-method
assumption-key enforcement (Signal), and the BH-q-value rejection path that
enforces the false-discovery-control hard guardrail (EnsembleSignal).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from vigil.vigil_core.types import (
    BaselineEntry,
    CohortDataCompleteness,
    CohortSummary,
    EnsembleSignal,
    Signal,
    Stratum,
    WorkspaceCohort,
    WorkspaceSignalReport,
)

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _ts() -> datetime:
    return datetime(2026, 5, 10, 14, 23, 0, tzinfo=timezone.utc)


def _stratum() -> Stratum:
    return Stratum(
        drug_combination=["warfarin", "amiodarone"],
        condition_combination=None,
        age_band="65-74",
        sex="female",
        event_condition="major_bleeding",
    )


def _poisson_signal(stratum: Stratum | None = None) -> Signal:
    return Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum or _stratum(),
        method="poisson_z",
        z_score=5.1,
        posterior=None,
        cusum_stat=None,
        observed_count=4,
        expected_count=0.8,
        patient_ids=["p1", "p2", "p3", "p4"],
        baseline_source="workspace",
        baseline_version="2026-05-10",
        assumptions={"window_days": "30"},
    )


def _bocpd_signal(stratum: Stratum | None = None) -> Signal:
    return Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum or _stratum(),
        method="bocpd",
        z_score=None,
        posterior=0.99,
        cusum_stat=None,
        observed_count=4,
        expected_count=0.8,
        patient_ids=["p1", "p2", "p3", "p4"],
        baseline_source="workspace",
        baseline_version="2026-05-10",
        assumptions={"hazard_rate": "0.01"},
    )


def _cusum_signal(stratum: Stratum | None = None) -> Signal:
    return Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum or _stratum(),
        method="cusum",
        z_score=None,
        posterior=None,
        cusum_stat=6.2,
        observed_count=4,
        expected_count=0.8,
        patient_ids=["p1", "p2", "p3", "p4"],
        baseline_source="workspace",
        baseline_version="2026-05-10",
        assumptions={"decision_threshold": "5.0", "k": "0.5"},
    )


# --------------------------------------------------------------------------- #
# WorkspaceCohort
# --------------------------------------------------------------------------- #


class TestWorkspaceCohort:
    def _kwargs(self) -> dict:
        return {
            "cohort_id": uuid.uuid4(),
            "n_patients": 30,
            "n_active_medications": 122,
            "n_conditions": 88,
            "n_observations": 410,
            "snapshot_timestamp": _ts(),
            "cohort_summary_text": "30 patients, 18 on anticoagulants",
            "data_completeness": CohortDataCompleteness(
                patients_with_medications=0.97,
                patients_with_recent_labs=0.80,
                median_chart_age_days=42,
            ),
            "polars_path": None,
        }

    def test_construct_valid(self) -> None:
        wc = WorkspaceCohort(**self._kwargs())
        assert wc.n_patients == 30
        assert wc.polars_path is None

    def test_construct_with_polars_path(self) -> None:
        kw = self._kwargs()
        kw["polars_path"] = Path("/data/cohort_cache.parquet")
        wc = WorkspaceCohort(**kw)
        assert wc.polars_path == Path("/data/cohort_cache.parquet")

    def test_missing_required_field_rejected(self) -> None:
        kw = self._kwargs()
        del kw["n_patients"]
        with pytest.raises(ValidationError):
            WorkspaceCohort(**kw)

    def test_wrong_type_rejected_in_strict_mode(self) -> None:
        kw = self._kwargs()
        kw["n_patients"] = "thirty"
        with pytest.raises(ValidationError):
            WorkspaceCohort(**kw)

    def test_extra_field_rejected(self) -> None:
        kw = self._kwargs()
        kw["unexpected_field"] = "boom"
        with pytest.raises(ValidationError):
            WorkspaceCohort(**kw)

    def test_naive_datetime_rejected(self) -> None:
        kw = self._kwargs()
        kw["snapshot_timestamp"] = datetime(2026, 5, 10, 14, 23, 0)  # naive
        with pytest.raises(ValidationError):
            WorkspaceCohort(**kw)

    def test_json_round_trip(self) -> None:
        wc = WorkspaceCohort(**self._kwargs())
        recovered = WorkspaceCohort.model_validate_json(wc.model_dump_json())
        assert recovered == wc


# --------------------------------------------------------------------------- #
# Stratum
# --------------------------------------------------------------------------- #


class TestStratum:
    def test_construct_valid(self) -> None:
        s = _stratum()
        assert s.drug_combination == ["warfarin", "amiodarone"]
        assert s.sex == "female"

    def test_construct_all_optionals_none(self) -> None:
        s = Stratum(
            drug_combination=None,
            condition_combination=None,
            age_band=None,
            sex=None,
            event_condition="hyperkalemia",
        )
        assert s.event_condition == "hyperkalemia"

    def test_invalid_sex_literal_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Stratum(
                drug_combination=None,
                condition_combination=None,
                age_band=None,
                sex="other",  # not in Literal
                event_condition="x",
            )

    def test_frozen_mutation_rejected(self) -> None:
        s = _stratum()
        with pytest.raises(ValidationError):
            s.event_condition = "stroke"  # type: ignore[misc]

    def test_hash_stable_across_equivalent_construction(self) -> None:
        a = _stratum()
        b = _stratum()
        assert hash(a) == hash(b)
        assert a.stratum_hash == b.stratum_hash

    def test_hash_changes_with_field_change(self) -> None:
        a = _stratum()
        b = Stratum(
            drug_combination=["warfarin", "amiodarone"],
            condition_combination=None,
            age_band="65-74",
            sex="male",  # changed
            event_condition="major_bleeding",
        )
        assert a.stratum_hash != b.stratum_hash

    def test_hash_independent_of_drug_combination_order(self) -> None:
        a = Stratum(
            drug_combination=["warfarin", "amiodarone"],
            condition_combination=None,
            age_band=None,
            sex=None,
            event_condition="x",
        )
        b = Stratum(
            drug_combination=["amiodarone", "warfarin"],
            condition_combination=None,
            age_band=None,
            sex=None,
            event_condition="x",
        )
        # Drug combinations are sets — order must not matter for the hash.
        assert a.stratum_hash == b.stratum_hash

    def test_usable_as_dict_key(self) -> None:
        d = {_stratum(): "signal_record"}
        assert d[_stratum()] == "signal_record"

    def test_equality_with_non_stratum_returns_not_implemented(self) -> None:
        # __eq__ must return NotImplemented (surfaced as `!=`) for unknown types
        # so Python can fall back to the other operand's reflected comparison.
        assert (_stratum() == "not a stratum") is False
        assert (_stratum() == 42) is False

    def test_json_round_trip(self) -> None:
        s = _stratum()
        recovered = Stratum.model_validate_json(s.model_dump_json())
        assert recovered == s
        assert recovered.stratum_hash == s.stratum_hash


# --------------------------------------------------------------------------- #
# Signal
# --------------------------------------------------------------------------- #


class TestSignal:
    def test_poisson_signal_construct(self) -> None:
        s = _poisson_signal()
        assert s.z_score == 5.1
        assert s.posterior is None

    def test_bocpd_signal_construct(self) -> None:
        s = _bocpd_signal()
        assert s.posterior == 0.99

    def test_cusum_signal_construct(self) -> None:
        s = _cusum_signal()
        assert s.cusum_stat == 6.2

    def test_invalid_method_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Signal(
                signal_id=uuid.uuid4(),
                stratum=_stratum(),
                method="random_forest",  # not in Literal
                z_score=1.0,
                posterior=None,
                cusum_stat=None,
                observed_count=1,
                expected_count=0.5,
                patient_ids=["p1"],
                baseline_source="workspace",
                baseline_version="v1",
                assumptions={"window_days": "30"},
            )

    def test_poisson_missing_z_score_rejected(self) -> None:
        kw = _poisson_signal().model_dump()
        kw["z_score"] = None
        with pytest.raises(ValidationError):
            Signal(**kw)

    def test_poisson_missing_window_days_assumption_rejected(self) -> None:
        kw = _poisson_signal().model_dump()
        kw["assumptions"] = {}  # no window_days
        with pytest.raises(ValidationError):
            Signal(**kw)

    def test_bocpd_missing_posterior_rejected(self) -> None:
        kw = _bocpd_signal().model_dump()
        kw["posterior"] = None
        with pytest.raises(ValidationError):
            Signal(**kw)

    def test_bocpd_missing_hazard_rate_assumption_rejected(self) -> None:
        kw = _bocpd_signal().model_dump()
        kw["assumptions"] = {}
        with pytest.raises(ValidationError):
            Signal(**kw)

    def test_cusum_missing_cusum_stat_rejected(self) -> None:
        kw = _cusum_signal().model_dump()
        kw["cusum_stat"] = None
        with pytest.raises(ValidationError):
            Signal(**kw)

    def test_cusum_missing_decision_threshold_rejected(self) -> None:
        kw = _cusum_signal().model_dump()
        kw["assumptions"] = {"k": "0.5"}
        with pytest.raises(ValidationError):
            Signal(**kw)

    def test_cusum_missing_k_rejected(self) -> None:
        kw = _cusum_signal().model_dump()
        kw["assumptions"] = {"decision_threshold": "5.0"}
        with pytest.raises(ValidationError):
            Signal(**kw)

    def test_poisson_wrong_method_stat_set_rejected(self) -> None:
        """Poisson signal must NOT carry a posterior or cusum_stat."""
        kw = _poisson_signal().model_dump()
        kw["posterior"] = 0.9
        with pytest.raises(ValidationError):
            Signal(**kw)

    def test_invalid_baseline_source_rejected(self) -> None:
        kw = _poisson_signal().model_dump()
        kw["baseline_source"] = "internet_rumor"
        with pytest.raises(ValidationError):
            Signal(**kw)

    def test_signal_json_round_trip(self) -> None:
        for sig in (_poisson_signal(), _bocpd_signal(), _cusum_signal()):
            recovered = Signal.model_validate_json(sig.model_dump_json())
            assert recovered == sig


# --------------------------------------------------------------------------- #
# EnsembleSignal
# --------------------------------------------------------------------------- #


class TestEnsembleSignal:
    def _ensemble_kwargs(self, flag: bool = True) -> dict:
        stratum = _stratum()
        return {
            "z_signal": _poisson_signal(stratum),
            "bocpd_signal": _bocpd_signal(stratum),
            "cusum_signal": _cusum_signal(stratum),
            "flag": flag,
            "ensemble_confidence": 0.97,
            "agreeing_methods": ["poisson_z", "bocpd", "cusum"],
            "bh_q_value": 0.012,
            "disagreement_reason": None,
        }

    def test_construct_valid_flagged(self) -> None:
        e = EnsembleSignal(**self._ensemble_kwargs(flag=True))
        assert e.flag is True
        assert e.bh_q_value == 0.012

    def test_missing_bh_q_value_rejected(self) -> None:
        """BH q-value is mandatory — false-discovery-control hard guardrail."""
        kw = self._ensemble_kwargs()
        del kw["bh_q_value"]
        with pytest.raises(ValidationError) as exc:
            EnsembleSignal(**kw)
        assert "bh_q_value" in str(exc.value)

    def test_bh_q_value_out_of_range_rejected(self) -> None:
        kw = self._ensemble_kwargs()
        kw["bh_q_value"] = 1.5  # q-values must lie in [0,1]
        with pytest.raises(ValidationError):
            EnsembleSignal(**kw)

    def test_ensemble_confidence_out_of_range_rejected(self) -> None:
        kw = self._ensemble_kwargs()
        kw["ensemble_confidence"] = 1.2
        with pytest.raises(ValidationError):
            EnsembleSignal(**kw)

    def test_unflagged_requires_disagreement_reason(self) -> None:
        kw = self._ensemble_kwargs(flag=False)
        kw["agreeing_methods"] = ["poisson_z"]
        kw["disagreement_reason"] = None
        with pytest.raises(ValidationError):
            EnsembleSignal(**kw)

    def test_unflagged_with_reason_accepted(self) -> None:
        kw = self._ensemble_kwargs(flag=False)
        kw["agreeing_methods"] = ["poisson_z"]
        kw["disagreement_reason"] = "BOCPD posterior 0.62 below 0.95 threshold"
        e = EnsembleSignal(**kw)
        assert e.flag is False

    def test_signals_must_share_stratum(self) -> None:
        """All three method-signals must agree on the underlying stratum."""
        kw = self._ensemble_kwargs()
        kw["bocpd_signal"] = _bocpd_signal(
            stratum=Stratum(
                drug_combination=["different_drug"],
                condition_combination=None,
                age_band=None,
                sex=None,
                event_condition="different_event",
            )
        )
        with pytest.raises(ValidationError):
            EnsembleSignal(**kw)

    def test_per_method_signals_typed_by_method(self) -> None:
        kw = self._ensemble_kwargs()
        kw["z_signal"] = _bocpd_signal()  # wrong method for the z-slot
        with pytest.raises(ValidationError):
            EnsembleSignal(**kw)

    def test_bocpd_slot_must_carry_bocpd_method(self) -> None:
        kw = self._ensemble_kwargs()
        kw["bocpd_signal"] = _cusum_signal()  # wrong method for the bocpd-slot
        with pytest.raises(ValidationError):
            EnsembleSignal(**kw)

    def test_cusum_slot_must_carry_cusum_method(self) -> None:
        kw = self._ensemble_kwargs()
        kw["cusum_signal"] = _poisson_signal()  # wrong method for the cusum-slot
        with pytest.raises(ValidationError):
            EnsembleSignal(**kw)

    def test_json_round_trip(self) -> None:
        e = EnsembleSignal(**self._ensemble_kwargs())
        recovered = EnsembleSignal.model_validate_json(e.model_dump_json())
        assert recovered == e


# --------------------------------------------------------------------------- #
# BaselineEntry
# --------------------------------------------------------------------------- #


class TestBaselineEntry:
    def _kwargs(self) -> dict:
        return {
            "stratum_hash": "abc123",
            "drug_combination_json": '["warfarin","amiodarone"]',
            "event_condition": "major_bleeding",
            "expected_rate_per_1000_patient_days": 0.27,
            "source": "faers_prior",
            "last_updated": _ts(),
            "n_observations": 14823,
            "baseline_version": "2026-Q2",
        }

    def test_construct_valid(self) -> None:
        b = BaselineEntry(**self._kwargs())
        assert b.source == "faers_prior"

    def test_invalid_source_rejected(self) -> None:
        kw = self._kwargs()
        kw["source"] = "twitter"
        with pytest.raises(ValidationError):
            BaselineEntry(**kw)

    def test_negative_rate_rejected(self) -> None:
        kw = self._kwargs()
        kw["expected_rate_per_1000_patient_days"] = -1.0
        with pytest.raises(ValidationError):
            BaselineEntry(**kw)

    def test_json_round_trip(self) -> None:
        b = BaselineEntry(**self._kwargs())
        recovered = BaselineEntry.model_validate_json(b.model_dump_json())
        assert recovered == b


# --------------------------------------------------------------------------- #
# WorkspaceSignalReport
# --------------------------------------------------------------------------- #


class TestWorkspaceSignalReport:
    def _kwargs(self) -> dict:
        stratum = _stratum()
        ensemble = EnsembleSignal(
            z_signal=_poisson_signal(stratum),
            bocpd_signal=_bocpd_signal(stratum),
            cusum_signal=_cusum_signal(stratum),
            flag=True,
            ensemble_confidence=0.97,
            agreeing_methods=["poisson_z", "bocpd", "cusum"],
            bh_q_value=0.012,
            disagreement_reason=None,
        )
        return {
            "report_id": uuid.uuid4(),
            "workspace_id": "demo-workspace-001",
            "cohort_summary": CohortSummary(
                cohort_id=uuid.uuid4(),
                n_patients=30,
                snapshot_timestamp=_ts(),
            ),
            "signals": [ensemble],
            "n_strata_scanned": 27,
            "n_strata_flagged": 1,
            "provenance_resource_id": "Provenance/abc-123",
            "audit_chain_index": 42,
            "submission_timestamp": _ts(),
            "assumptions_summary": {
                "bocpd_hazard_rate": "0.01",
                "poisson_window_days": "30",
                "cusum_decision_threshold": "5.0",
                "cusum_k": "0.5",
                "bh_alpha": "0.05",
            },
        }

    def test_construct_valid(self) -> None:
        r = WorkspaceSignalReport(**self._kwargs())
        assert r.n_strata_flagged == 1
        assert len(r.signals) == 1

    def test_workspace_id_optional(self) -> None:
        kw = self._kwargs()
        kw["workspace_id"] = None
        r = WorkspaceSignalReport(**kw)
        assert r.workspace_id is None

    def test_json_round_trip(self) -> None:
        r = WorkspaceSignalReport(**self._kwargs())
        recovered = WorkspaceSignalReport.model_validate_json(r.model_dump_json())
        assert recovered == r

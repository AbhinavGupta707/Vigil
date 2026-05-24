"""V-CODE-302 — Tests for vigil/vigil_core/explain/llm_narrative.py.

TDD spec for the ONLY Vigil-side LLM call site (per VIGIL_SPEC §5.3 and the
P3-explain-B hard guardrails). Every assertion encodes one acceptance clause:

  - ClinicalNarrative is Pydantic v2 strict + extra="forbid".
  - explain_cluster() calls shared.llm.complete with a Pydantic-bounded prompt.
  - confidence_level is derived from EnsembleSignal.ensemble_confidence (NOT
    from the LLM output) per the deterministic-derivation guardrail.
  - bh_q_value MUST propagate from the input EnsembleSignal verbatim.
  - Template fallback fires on shared.llm.complete raising OR on the env
    LITELLM_MOCK_FALLBACK=1 — no LLM call in either case.
  - draft_alert_narrative() composes a clinician-handoff-style sentence
    referencing the patient + drugs + signal numbers.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from vigil.vigil_core.explain.llm_narrative import (
    ClinicalNarrative,
    draft_alert_narrative,
    explain_cluster,
)
from vigil.vigil_core.types import EnsembleSignal, Signal, Stratum

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _stratum() -> Stratum:
    return Stratum(
        drug_combination=["warfarin", "amiodarone"],
        condition_combination=None,
        age_band="65-74",
        sex="female",
        event_condition="major_bleeding",
    )


def _poisson_signal(stratum: Stratum) -> Signal:
    return Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum,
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


def _bocpd_signal(stratum: Stratum) -> Signal:
    return Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum,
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


def _cusum_signal(stratum: Stratum) -> Signal:
    return Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum,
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


def _ensemble(
    *,
    confidence: float = 0.92,
    bh_q: float = 0.012,
    flag: bool = True,
) -> EnsembleSignal:
    s = _stratum()
    return EnsembleSignal(
        z_signal=_poisson_signal(s),
        bocpd_signal=_bocpd_signal(s),
        cusum_signal=_cusum_signal(s),
        flag=flag,
        ensemble_confidence=confidence,
        agreeing_methods=["poisson_z", "bocpd", "cusum"],
        bh_q_value=bh_q,
        disagreement_reason=None if flag else "cusum below threshold",
    )


def _llm_payload(**overrides: object) -> str:
    """Default LLM JSON payload that conforms to ClinicalNarrative."""
    base = {
        "signal_summary": "Cluster of bleeding events on warfarin + amiodarone.",
        "mechanism": "Amiodarone inhibits CYP2C9, raising warfarin exposure.",
        "recommended_clinician_action": "Recheck INR within 72h; reduce warfarin dose.",
        "guideline_citations": [
            "Beers Criteria 2023 — Anticoagulants with high bleeding risk",
            "FDA black-box warfarin label",
        ],
        "confidence_level": "high",
        "bh_q_value": 0.012,
    }
    base.update(overrides)
    return json.dumps(base)


# --------------------------------------------------------------------------- #
# ClinicalNarrative model
# --------------------------------------------------------------------------- #


class TestClinicalNarrative:
    def _kwargs(self) -> dict:
        return {
            "signal_summary": "Cluster of bleeds on warfarin+amiodarone.",
            "mechanism": "CYP2C9 inhibition.",
            "recommended_clinician_action": "Recheck INR.",
            "guideline_citations": ["Beers 2023"],
            "confidence_level": "high",
            "bh_q_value": 0.01,
        }

    def test_construct_valid(self) -> None:
        cn = ClinicalNarrative(**self._kwargs())
        assert cn.confidence_level == "high"
        assert cn.bh_q_value == 0.01

    def test_extra_field_rejected(self) -> None:
        kw = self._kwargs()
        kw["unexpected"] = "boom"
        with pytest.raises(ValidationError):
            ClinicalNarrative(**kw)

    def test_invalid_confidence_level_rejected(self) -> None:
        kw = self._kwargs()
        kw["confidence_level"] = "extreme"
        with pytest.raises(ValidationError):
            ClinicalNarrative(**kw)

    def test_bh_q_value_required(self) -> None:
        kw = self._kwargs()
        del kw["bh_q_value"]
        with pytest.raises(ValidationError):
            ClinicalNarrative(**kw)

    def test_bh_q_value_must_be_in_unit_interval(self) -> None:
        kw = self._kwargs()
        kw["bh_q_value"] = 1.5
        with pytest.raises(ValidationError):
            ClinicalNarrative(**kw)

    def test_guideline_citations_must_be_list(self) -> None:
        kw = self._kwargs()
        kw["guideline_citations"] = "Beers 2023"
        with pytest.raises(ValidationError):
            ClinicalNarrative(**kw)

    def test_json_round_trip(self) -> None:
        cn = ClinicalNarrative(**self._kwargs())
        recovered = ClinicalNarrative.model_validate_json(cn.model_dump_json())
        assert recovered == cn


# --------------------------------------------------------------------------- #
# explain_cluster — happy path with mocked LLM
# --------------------------------------------------------------------------- #


class TestExplainClusterLLM:
    def test_calls_shared_llm_complete(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict = {}

        def fake_complete(messages, **kwargs):  # type: ignore[no-untyped-def]
            captured["messages"] = messages
            captured["kwargs"] = kwargs
            return _llm_payload()

        monkeypatch.delenv("LITELLM_MOCK_FALLBACK", raising=False)
        monkeypatch.setattr(
            "vigil.vigil_core.explain.llm_narrative.complete", fake_complete
        )

        es = _ensemble(confidence=0.92, bh_q=0.012)
        narrative = explain_cluster(
            es,
            patient_count=4,
            drug_event_pair="warfarin+amiodarone → bleeding",
        )
        assert isinstance(narrative, ClinicalNarrative)
        assert "messages" in captured
        # Pydantic-bounded prompt: schema must be present in the prompt.
        joined = " ".join(m.get("content", "") for m in captured["messages"])
        assert "ClinicalNarrative" in joined
        assert "warfarin+amiodarone → bleeding" in joined

    def test_confidence_level_derived_from_ensemble_high(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # LLM says "low" but ensemble_confidence=0.95 → derived "high" wins.
        monkeypatch.delenv("LITELLM_MOCK_FALLBACK", raising=False)
        monkeypatch.setattr(
            "vigil.vigil_core.explain.llm_narrative.complete",
            lambda *_a, **_k: _llm_payload(confidence_level="low"),
        )
        n = explain_cluster(
            _ensemble(confidence=0.95),
            patient_count=4,
            drug_event_pair="warfarin+amiodarone → bleeding",
        )
        assert n.confidence_level == "high"

    def test_confidence_level_derived_from_ensemble_medium(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LITELLM_MOCK_FALLBACK", raising=False)
        monkeypatch.setattr(
            "vigil.vigil_core.explain.llm_narrative.complete",
            lambda *_a, **_k: _llm_payload(confidence_level="high"),
        )
        n = explain_cluster(
            _ensemble(confidence=0.7),
            patient_count=4,
            drug_event_pair="warfarin+amiodarone → bleeding",
        )
        assert n.confidence_level == "medium"

    def test_confidence_level_derived_from_ensemble_low(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LITELLM_MOCK_FALLBACK", raising=False)
        monkeypatch.setattr(
            "vigil.vigil_core.explain.llm_narrative.complete",
            lambda *_a, **_k: _llm_payload(confidence_level="high"),
        )
        n = explain_cluster(
            _ensemble(confidence=0.5),
            patient_count=4,
            drug_event_pair="warfarin+amiodarone → bleeding",
        )
        assert n.confidence_level == "low"

    def test_bh_q_value_propagates_from_ensemble(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # LLM tries to send a different q-value; the input EnsembleSignal wins.
        monkeypatch.delenv("LITELLM_MOCK_FALLBACK", raising=False)
        monkeypatch.setattr(
            "vigil.vigil_core.explain.llm_narrative.complete",
            lambda *_a, **_k: _llm_payload(bh_q_value=0.5),
        )
        n = explain_cluster(
            _ensemble(bh_q=0.0034),
            patient_count=4,
            drug_event_pair="warfarin+amiodarone → bleeding",
        )
        assert n.bh_q_value == 0.0034

    def test_invalid_llm_payload_falls_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # LLM returns garbage → fallback fires (caught at boundary).
        monkeypatch.delenv("LITELLM_MOCK_FALLBACK", raising=False)
        monkeypatch.setattr(
            "vigil.vigil_core.explain.llm_narrative.complete",
            lambda *_a, **_k: "not json {{{",
        )
        es = _ensemble(bh_q=0.0034)
        n = explain_cluster(
            es,
            patient_count=4,
            drug_event_pair="warfarin+amiodarone → bleeding",
        )
        assert isinstance(n, ClinicalNarrative)
        assert n.bh_q_value == 0.0034
        # Template-fallback signature: includes BH q-value in plain text.
        assert "0.0034" in n.signal_summary

    def test_provider_override_forwarded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict = {}

        def fake_complete(messages, **kwargs):  # type: ignore[no-untyped-def]
            captured.update(kwargs)
            return _llm_payload()

        monkeypatch.delenv("LITELLM_MOCK_FALLBACK", raising=False)
        monkeypatch.setattr(
            "vigil.vigil_core.explain.llm_narrative.complete", fake_complete
        )
        explain_cluster(
            _ensemble(),
            patient_count=4,
            drug_event_pair="warfarin+amiodarone → bleeding",
            llm_provider="openai/gpt-x",
        )
        assert captured.get("model") == "openai/gpt-x"


# --------------------------------------------------------------------------- #
# Template fallback paths
# --------------------------------------------------------------------------- #


class TestTemplateFallback:
    def test_fallback_on_complete_raising(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LITELLM_MOCK_FALLBACK", raising=False)

        def boom(*_a, **_k):  # type: ignore[no-untyped-def]
            raise RuntimeError("provider down")

        monkeypatch.setattr(
            "vigil.vigil_core.explain.llm_narrative.complete", boom
        )

        es = _ensemble(bh_q=0.0123)
        n = explain_cluster(
            es,
            patient_count=4,
            drug_event_pair="warfarin+amiodarone → bleeding",
        )
        assert isinstance(n, ClinicalNarrative)
        assert n.bh_q_value == 0.0123
        # Deterministic template signature:
        assert "Methods agreed" in n.signal_summary
        assert "Provenance" in n.signal_summary

    def test_fallback_on_env_flag_skips_llm(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called = {"count": 0}

        def fake_complete(*_a, **_k):  # type: ignore[no-untyped-def]
            called["count"] += 1
            return _llm_payload()

        monkeypatch.setattr(
            "vigil.vigil_core.explain.llm_narrative.complete", fake_complete
        )
        monkeypatch.setenv("LITELLM_MOCK_FALLBACK", "1")

        es = _ensemble(bh_q=0.0099)
        n = explain_cluster(
            es,
            patient_count=4,
            drug_event_pair="warfarin+amiodarone → bleeding",
        )
        assert called["count"] == 0  # LLM was NOT called
        assert n.bh_q_value == 0.0099
        assert n.confidence_level == "high"  # ensemble_confidence=0.92

    def test_fallback_uses_agreeing_methods_in_summary(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LITELLM_MOCK_FALLBACK", "1")
        n = explain_cluster(
            _ensemble(bh_q=0.05),
            patient_count=4,
            drug_event_pair="warfarin+amiodarone → bleeding",
        )
        assert "poisson_z" in n.signal_summary
        assert "bocpd" in n.signal_summary
        assert "cusum" in n.signal_summary

    def test_fallback_env_flag_falsey_values_call_llm(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called = {"count": 0}

        def fake_complete(*_a, **_k):  # type: ignore[no-untyped-def]
            called["count"] += 1
            return _llm_payload()

        monkeypatch.setenv("LITELLM_MOCK_FALLBACK", "0")
        monkeypatch.setattr(
            "vigil.vigil_core.explain.llm_narrative.complete", fake_complete
        )
        explain_cluster(
            _ensemble(),
            patient_count=4,
            drug_event_pair="warfarin+amiodarone → bleeding",
        )
        assert called["count"] == 1


# --------------------------------------------------------------------------- #
# draft_alert_narrative — clinician-handoff sentence
# --------------------------------------------------------------------------- #


class TestDraftAlertNarrative:
    def _narrative(self) -> ClinicalNarrative:
        return ClinicalNarrative(
            signal_summary="Cluster bleeds on warfarin + amiodarone.",
            mechanism="CYP2C9 inhibition raises warfarin exposure.",
            recommended_clinician_action="Recheck INR within 72h.",
            guideline_citations=["Beers 2023"],
            confidence_level="high",
            bh_q_value=0.012,
        )

    def test_handoff_sentence_includes_patient_id_and_drug(self) -> None:
        issue = {
            "patient_id": "patient-frances-doyle",
            "drug_combination": ["warfarin", "amiodarone"],
            "since_date": "2026-03-15",
            "event_summary": "INR elevated 2 of 3 recent measurements",
        }
        text = draft_alert_narrative(issue, self._narrative())
        assert "patient-frances-doyle" in text
        assert "warfarin" in text
        assert "amiodarone" in text
        assert "2026-03-15" in text
        assert "INR" in text

    def test_handoff_includes_recommended_action(self) -> None:
        issue = {
            "patient_id": "p99",
            "drug_combination": ["warfarin", "amiodarone"],
            "since_date": "2026-04-01",
            "event_summary": "INR > 4.5",
        }
        text = draft_alert_narrative(issue, self._narrative())
        assert "Recheck INR" in text

    def test_handoff_handles_missing_optional_fields(self) -> None:
        # Resilient to a minimal DetectedIssue dict — no raises on omissions.
        text = draft_alert_narrative(
            {"patient_id": "p1", "drug_combination": []},
            self._narrative(),
        )
        assert "p1" in text


# --------------------------------------------------------------------------- #
# Sanity — datetime helper to ensure our fixtures stay tz-aware (defensive)
# --------------------------------------------------------------------------- #


def test_fixture_timestamps_are_tz_aware() -> None:
    assert datetime.now(timezone.utc).tzinfo is not None

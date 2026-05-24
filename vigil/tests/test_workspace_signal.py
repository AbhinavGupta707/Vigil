"""V-CODE-402 — Tests for ``vigil/vigil_core/write/workspace_signal.py``.

TDD spec for the workspace transaction Bundle composer. Every assertion
encodes one acceptance-criterion clause from VIGIL_IMPLEMENTATION_PLAN.md
V-CODE-402 + VIGIL_SPEC.md §5.4:

  - 4-hero-cluster synthetic input yields a valid TransactionBundle.
  - All fullUrls match the ``urn:uuid:<v4>`` pattern.
  - DetectedIssue refs resolve to URLs *within the same Bundle*
    (memory-locked: cross-bundle ``urn:uuid:`` refs break HAPI).
  - Provenance attachment contains all 6 methodology citations.
  - AuditEvent links to Provenance.
  - Chain corruption / signing failures propagate (FINAL_DECISIONS §1.5).
"""

from __future__ import annotations

import base64
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from shared.audit import ForwardHashChain, Signer, gen_keypair
from shared.audit.forward_chain import ChainIntegrityError
from vigil.vigil_core.types import (
    CohortSummary,
    EnsembleSignal,
    Signal,
    Stratum,
    WorkspaceSignalReport,
)
from vigil.vigil_core.write.detected_issue import emit_detected_issue
from vigil.vigil_core.write.workspace_signal import (
    METHODOLOGY_CITATIONS,
    compose_workspace_signal_bundle,
)

_URN_UUID_RE = re.compile(
    r"^urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)


# --------------------------------------------------------------------------- #
# Fixtures — four hero clusters
# --------------------------------------------------------------------------- #


def _ts() -> datetime:
    return datetime(2026, 5, 10, 14, 23, 0, tzinfo=timezone.utc)


def _ensemble(
    *,
    drugs: list[str],
    event: str,
    patient_ids: list[str],
    confidence: float = 0.95,
    bh_q: float = 0.001,
    expected: float = 0.8,
) -> EnsembleSignal:
    stratum = Stratum(
        drug_combination=drugs,
        condition_combination=None,
        age_band="65-74",
        sex="female",
        event_condition=event,
    )
    common = {
        "stratum": stratum,
        "observed_count": len(patient_ids),
        "expected_count": expected,
        "patient_ids": patient_ids,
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
    return EnsembleSignal(
        z_signal=z,
        bocpd_signal=b,
        cusum_signal=c,
        flag=True,
        ensemble_confidence=confidence,
        agreeing_methods=["poisson_z", "bocpd", "cusum"],
        bh_q_value=bh_q,
    )


def _four_hero_signals() -> list[EnsembleSignal]:
    return [
        _ensemble(
            drugs=["warfarin", "amiodarone"],
            event="major_bleeding",
            patient_ids=["p1", "p2", "p3", "p4"],
        ),
        _ensemble(
            drugs=["lisinopril", "ibuprofen"],
            event="acute_kidney_injury",
            patient_ids=["p5", "p6", "p7"],
            expected=1.5,
        ),
        _ensemble(
            drugs=["spironolactone", "lisinopril"],
            event="hyperkalemia",
            patient_ids=["p8", "p9"],
            confidence=0.70,
            expected=1.2,
        ),
        _ensemble(
            drugs=["sertraline", "linezolid"],
            event="serotonin_syndrome",
            patient_ids=["p10"],
            confidence=0.55,
            expected=0.4,
        ),
    ]


def _make_report(signals: list[EnsembleSignal]) -> WorkspaceSignalReport:
    return WorkspaceSignalReport(
        report_id=uuid.uuid4(),
        workspace_id="ws-alpha",
        cohort_summary=CohortSummary(
            cohort_id=uuid.uuid4(),
            n_patients=30,
            snapshot_timestamp=_ts(),
        ),
        signals=signals,
        n_strata_scanned=120,
        n_strata_flagged=len(signals),
        provenance_resource_id=str(uuid.uuid4()),
        audit_chain_index=0,
        submission_timestamp=_ts(),
        assumptions_summary={
            "z_threshold": "3.0",
            "bocpd_posterior_threshold": "0.95",
            "cusum_threshold": "5.0",
        },
    )


def _make_detected_issues(
    signals: list[EnsembleSignal], *, provenance_id: str
) -> list[dict[str, Any]]:
    """Build DetectedIssues for every patient in every signal."""
    return [
        emit_detected_issue(
            signal,
            patient_id=pid,
            provenance_resource_id=provenance_id,
        )
        for signal in signals
        for pid in signal.z_signal.patient_ids
    ]


@pytest.fixture
def signer_chain(tmp_path: Path) -> tuple[Signer, ForwardHashChain]:
    private_path, _ = gen_keypair(tmp_path / "keys")
    chain = ForwardHashChain(tmp_path / "chain.jsonl")
    signer = Signer(private_path)
    return signer, chain


@pytest.fixture
def hero_inputs() -> tuple[WorkspaceSignalReport, list[dict[str, Any]], str]:
    """Convenience: pre-built report + DIs all stamped with one Provenance id."""
    signals = _four_hero_signals()
    report = _make_report(signals)
    provenance_id = str(uuid.uuid4())
    dis = _make_detected_issues(signals, provenance_id=provenance_id)
    return report, dis, provenance_id


# --------------------------------------------------------------------------- #
# Top-level bundle shape
# --------------------------------------------------------------------------- #


class TestBundleShape:
    def test_bundle_is_transaction(
        self,
        hero_inputs: tuple[WorkspaceSignalReport, list[dict[str, Any]], str],
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        report, dis, _ = hero_inputs
        signer, chain = signer_chain
        tb = compose_workspace_signal_bundle(
            report, dis, signer=signer, chain=chain
        )
        bundle = tb.to_dict()
        assert bundle["resourceType"] == "Bundle"
        assert bundle["type"] == "transaction"

    def test_bundle_contains_all_artefacts(
        self,
        hero_inputs: tuple[WorkspaceSignalReport, list[dict[str, Any]], str],
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        report, dis, _ = hero_inputs
        signer, chain = signer_chain
        tb = compose_workspace_signal_bundle(
            report, dis, signer=signer, chain=chain
        )
        types_by_count: dict[str, int] = {}
        for entry in tb.to_dict()["entry"]:
            t = entry["resource"]["resourceType"]
            types_by_count[t] = types_by_count.get(t, 0) + 1
        assert types_by_count["DetectedIssue"] == len(dis)
        assert types_by_count["Provenance"] == 1
        assert types_by_count["AuditEvent"] == 1
        assert types_by_count["Composition"] == 1

    def test_every_fullurl_is_urn_uuid_v4(
        self,
        hero_inputs: tuple[WorkspaceSignalReport, list[dict[str, Any]], str],
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        report, dis, _ = hero_inputs
        signer, chain = signer_chain
        tb = compose_workspace_signal_bundle(
            report, dis, signer=signer, chain=chain
        )
        for entry in tb.to_dict()["entry"]:
            assert _URN_UUID_RE.match(entry["fullUrl"]), entry["fullUrl"]

    def test_composition_relates_to_provenance(
        self,
        hero_inputs: tuple[WorkspaceSignalReport, list[dict[str, Any]], str],
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        report, dis, _ = hero_inputs
        signer, chain = signer_chain
        tb = compose_workspace_signal_bundle(
            report, dis, signer=signer, chain=chain
        )
        entries = tb.to_dict()["entry"]
        prov_entry = next(
            e for e in entries if e["resource"]["resourceType"] == "Provenance"
        )
        comp_entry = next(
            e for e in entries if e["resource"]["resourceType"] == "Composition"
        )
        prov_url = prov_entry["fullUrl"]
        relates = comp_entry["resource"]["relatesTo"]
        assert any(r["targetReference"]["reference"] == prov_url for r in relates)


# --------------------------------------------------------------------------- #
# Cross-reference resolution — every reference must live in this Bundle
# --------------------------------------------------------------------------- #


class TestIntraBundleRefs:
    def test_composition_section_entries_resolve(
        self,
        hero_inputs: tuple[WorkspaceSignalReport, list[dict[str, Any]], str],
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        report, dis, _ = hero_inputs
        signer, chain = signer_chain
        tb = compose_workspace_signal_bundle(
            report, dis, signer=signer, chain=chain
        )
        bundle = tb.to_dict()
        urls = {e["fullUrl"] for e in bundle["entry"]}
        comp = next(
            e["resource"]
            for e in bundle["entry"]
            if e["resource"]["resourceType"] == "Composition"
        )
        # One section per confirmed cluster, each entry must be inside the bundle.
        for section in comp["section"]:
            for entry_ref in section["entry"]:
                assert entry_ref["reference"] in urls

    def test_one_composition_section_per_cluster(
        self,
        hero_inputs: tuple[WorkspaceSignalReport, list[dict[str, Any]], str],
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        report, dis, _ = hero_inputs
        signer, chain = signer_chain
        tb = compose_workspace_signal_bundle(
            report, dis, signer=signer, chain=chain
        )
        comp = next(
            e["resource"]
            for e in tb.to_dict()["entry"]
            if e["resource"]["resourceType"] == "Composition"
        )
        assert len(comp["section"]) == 4

    def test_audit_event_links_provenance(
        self,
        hero_inputs: tuple[WorkspaceSignalReport, list[dict[str, Any]], str],
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        report, dis, _ = hero_inputs
        signer, chain = signer_chain
        tb = compose_workspace_signal_bundle(
            report, dis, signer=signer, chain=chain
        )
        entries = tb.to_dict()["entry"]
        prov_url = next(
            e["fullUrl"]
            for e in entries
            if e["resource"]["resourceType"] == "Provenance"
        )
        audit = next(
            e["resource"]
            for e in entries
            if e["resource"]["resourceType"] == "AuditEvent"
        )
        assert audit["entity"][0]["what"]["reference"] == prov_url

    def test_detected_issue_provenance_ref_id_matches_bundle(
        self,
        hero_inputs: tuple[WorkspaceSignalReport, list[dict[str, Any]], str],
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        report, dis, prov_id = hero_inputs
        signer, chain = signer_chain
        tb = compose_workspace_signal_bundle(
            report, dis, signer=signer, chain=chain
        )
        prov = next(
            e["resource"]
            for e in tb.to_dict()["entry"]
            if e["resource"]["resourceType"] == "Provenance"
        )
        # Coordinated id from V-CODE-401 must be stamped on the Provenance.
        assert prov["id"] == prov_id
        for di in dis:
            assert di["reference"] == f"Provenance/{prov_id}"


# --------------------------------------------------------------------------- #
# Methodology attachment
# --------------------------------------------------------------------------- #


_EXPECTED_CITATIONS = [
    "Adams & MacKay 2007",
    "CDC EARS",
    "FDA Sentinel",
    "Benjamini & Hochberg 1995",
    "KDIGO 2023",
    "Beers",
]


class TestMethodology:
    def test_constant_includes_all_six(self) -> None:
        for citation in _EXPECTED_CITATIONS:
            assert citation in METHODOLOGY_CITATIONS, citation

    def test_provenance_attachment_contains_all_six(
        self,
        hero_inputs: tuple[WorkspaceSignalReport, list[dict[str, Any]], str],
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        report, dis, _ = hero_inputs
        signer, chain = signer_chain
        tb = compose_workspace_signal_bundle(
            report, dis, signer=signer, chain=chain
        )
        prov = next(
            e["resource"]
            for e in tb.to_dict()["entry"]
            if e["resource"]["resourceType"] == "Provenance"
        )
        # The proof-tree attachment is one of the extensions appended by
        # compose_provenance.
        ext = next(
            e
            for e in prov["extension"]
            if e["url"] == "urn:lumen:proof-tree"
        )
        decoded = base64.b64decode(ext["valueAttachment"]["data"]).decode()
        for citation in _EXPECTED_CITATIONS:
            assert citation in decoded, citation


# --------------------------------------------------------------------------- #
# Chain semantics — append happens, failure propagates
# --------------------------------------------------------------------------- #


class TestChainSemantics:
    def test_chain_grows_by_one(
        self,
        hero_inputs: tuple[WorkspaceSignalReport, list[dict[str, Any]], str],
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        report, dis, _ = hero_inputs
        signer, chain = signer_chain
        before = len(chain.path.read_text().splitlines()) if chain.path.exists() else 0
        compose_workspace_signal_bundle(report, dis, signer=signer, chain=chain)
        after = len(chain.path.read_text().splitlines())
        assert after == before + 1

    def test_chain_remains_intact_after_compose(
        self,
        hero_inputs: tuple[WorkspaceSignalReport, list[dict[str, Any]], str],
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        report, dis, _ = hero_inputs
        signer, chain = signer_chain
        compose_workspace_signal_bundle(report, dis, signer=signer, chain=chain)
        intact, idx = chain.verify()
        assert intact, f"chain corrupt at index {idx}"

    def test_chain_corruption_propagates(
        self,
        hero_inputs: tuple[WorkspaceSignalReport, list[dict[str, Any]], str],
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        report, dis, _ = hero_inputs
        signer, chain = signer_chain
        # Corrupt the chain file before append — _last() will raise.
        chain.path.write_text("not-a-valid-jsonl-entry\n")
        with pytest.raises(ChainIntegrityError):
            compose_workspace_signal_bundle(
                report, dis, signer=signer, chain=chain
            )

    def test_signer_failure_propagates(
        self,
        hero_inputs: tuple[WorkspaceSignalReport, list[dict[str, Any]], str],
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        report, dis, _ = hero_inputs
        signer, chain = signer_chain
        with patch.object(signer, "sign", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError, match="boom"):
                compose_workspace_signal_bundle(
                    report, dis, signer=signer, chain=chain
                )


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #


class TestInputValidation:
    def test_empty_detected_issues_rejected(
        self,
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        signer, chain = signer_chain
        report = _make_report(_four_hero_signals())
        with pytest.raises(ValueError, match="at least one DetectedIssue"):
            compose_workspace_signal_bundle(report, [], signer=signer, chain=chain)

    def test_mismatched_provenance_ids_rejected(
        self,
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        signer, chain = signer_chain
        signals = _four_hero_signals()
        report = _make_report(signals)
        prov_a = str(uuid.uuid4())
        prov_b = str(uuid.uuid4())
        di_a = emit_detected_issue(
            signals[0], patient_id="p1", provenance_resource_id=prov_a
        )
        di_b = emit_detected_issue(
            signals[0], patient_id="p2", provenance_resource_id=prov_b
        )
        with pytest.raises(ValueError, match="same Provenance id"):
            compose_workspace_signal_bundle(
                report, [di_a, di_b], signer=signer, chain=chain
            )

    def test_missing_provenance_ref_rejected(
        self,
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        signer, chain = signer_chain
        signals = _four_hero_signals()
        report = _make_report(signals)
        di = emit_detected_issue(
            signals[0],
            patient_id="p1",
            provenance_resource_id=str(uuid.uuid4()),
        )
        di["reference"] = "Patient/wrong-thing"  # not a Provenance reference
        with pytest.raises(ValueError, match="Provenance/"):
            compose_workspace_signal_bundle(
                report, [di], signer=signer, chain=chain
            )


# --------------------------------------------------------------------------- #
# Section coverage edge case — patients without a DI yield no section
# --------------------------------------------------------------------------- #


class TestSectionEdgeCases:
    def test_signals_without_dis_drop_out(
        self,
        signer_chain: tuple[Signer, ForwardHashChain],
    ) -> None:
        signer, chain = signer_chain
        signals = _four_hero_signals()
        report = _make_report(signals)
        provenance_id = str(uuid.uuid4())
        # Build DIs only for the first two clusters.
        partial_dis = _make_detected_issues(
            signals[:2], provenance_id=provenance_id
        )
        tb = compose_workspace_signal_bundle(
            report, partial_dis, signer=signer, chain=chain
        )
        comp = next(
            e["resource"]
            for e in tb.to_dict()["entry"]
            if e["resource"]["resourceType"] == "Composition"
        )
        # Only the two clusters whose patients have DIs should have sections.
        assert len(comp["section"]) == 2

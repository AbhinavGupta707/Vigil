"""Bundle-backed Vigil demo smoke tests.

These tests exercise the real V-CONT-001 FHIR files through the primary
compose path, not the calibration harness. They exist to prevent the
calibration/live-pipeline drift that V-CODE-204 exposed.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from shared.audit import AuditLogger, ForwardHashChain, Signer, gen_keypair
from shared.fhir.client import FhirClient
from vigil.vigil_core.baseline_store.sqlite_baseline import BaselineStore
from vigil.vigil_core.detect.ensemble import EnsembleThresholds
from vigil.vigil_core.types import BaselineEntry, Stratum
from vigil.vigil_mcp.tools.compose_workspace_signal_report import (
    compose_workspace_signal_report_impl,
)

_BUNDLES_DIR = Path(__file__).resolve().parents[1] / "fhir-bundles"
_WINDOW_DAYS = 30


def _search_bundle(resources: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "resourceType": "Bundle",
        "type": "searchset",
        "total": len(resources),
        "entry": [{"resource": resource} for resource in resources],
    }


def _demo_transport() -> httpx.MockTransport:
    manifest = json.loads((_BUNDLES_DIR / "workspace-demo.json").read_text())
    files: list[str] = []
    for cluster in manifest["clusters"]:
        files.extend(cluster["files"])
    files.extend(manifest["controls"]["files"])

    patients: list[dict[str, Any]] = []
    by_patient: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for rel in files:
        bundle = json.loads((_BUNDLES_DIR / rel).read_text())
        resources = [entry["resource"] for entry in bundle["entry"]]
        patient = next(r for r in resources if r["resourceType"] == "Patient")
        pid = str(patient["id"])
        patients.append(patient)
        by_type: dict[str, list[dict[str, Any]]] = {}
        for resource in resources:
            by_type.setdefault(str(resource["resourceType"]), []).append(resource)
        by_patient[pid] = by_type

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        pid = request.url.params.get("patient", "")
        if path.endswith("/Patient"):
            return httpx.Response(200, json=_search_bundle(patients))
        for rtype in ("MedicationRequest", "Condition", "Observation", "DetectedIssue"):
            if path.endswith(f"/{rtype}"):
                return httpx.Response(200, json=_search_bundle(by_patient.get(pid, {}).get(rtype, [])))
        return httpx.Response(404, json={"resourceType": "OperationOutcome"})

    return httpx.MockTransport(handler)


def _fhir_client() -> FhirClient:
    return FhirClient(
        "http://demo-fhir.test",
        bearer_token="demo",
        min_delay_s=0.0,
        transport=_demo_transport(),
    )


def _put_baseline(
    store: BaselineStore, stratum: Stratum, expected_events: float, n_patients: int
) -> None:
    store.put(
        BaselineEntry(
            stratum_hash=stratum.stratum_hash,
            drug_combination_json=json.dumps(stratum.drug_combination or []),
            event_condition=stratum.event_condition,
            expected_rate_per_1000_patient_days=(
                expected_events * 1000.0 / (n_patients * _WINDOW_DAYS)
            ),
            source="faers_prior",
            last_updated=datetime.now(timezone.utc),
            n_observations=1000,
            baseline_version="demo-live-v1",
        )
    )


def _demo_baseline_store(tmp_path: Path) -> BaselineStore:
    store = BaselineStore(db_path=tmp_path / "demo-baselines.sqlite")
    store.init_schema()
    specs = [
        (
            Stratum(
                drug_combination=["11289", "703"],
                condition_combination=None,
                age_band=None,
                sex=None,
                event_condition="131148009",
            ),
            0.8,
            15,
        ),
        (
            Stratum(
                drug_combination=["5640", "29046", "4603"],
                condition_combination=None,
                age_band=None,
                sex=None,
                event_condition="AKI",
            ),
            0.5,
            12,
        ),
        (
            Stratum(
                drug_combination=["25789"],
                condition_combination=None,
                age_band="≥75",
                sex=None,
                event_condition="hypoglycaemia",
            ),
            0.3,
            10,
        ),
        (
            Stratum(
                drug_combination=["6851"],
                condition_combination=None,
                age_band=None,
                sex=None,
                event_condition="LFT_elevation",
            ),
            0.4,
            8,
        ),
    ]
    for stratum, expected, n_patients in specs:
        _put_baseline(store, stratum, expected, n_patients)
    return store


@pytest.mark.asyncio
async def test_demo_bundles_fire_all_four_live_workspace_clusters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_MOCK_FALLBACK", "1")
    priv, _pub = gen_keypair(tmp_path / "keys")
    signer = Signer(priv)
    chain = ForwardHashChain(tmp_path / "chain.jsonl")
    audit_logger = AuditLogger(chain=chain, signer=signer)

    payload = await compose_workspace_signal_report_impl(
        lookback_days=180,
        thresholds=EnsembleThresholds(),
        seal_audit=False,
        workspace_id="demo-live",
        fhir_client=_fhir_client(),
        baseline_store=_demo_baseline_store(tmp_path),
        signer=signer,
        chain=chain,
        audit_logger=audit_logger,
        cache_path=tmp_path / "cohort.parquet",
    )

    assert payload["cohort_summary"]["n_patients"] == 65
    assert payload["n_strata_flagged"] == 4
    assert len(payload["signals"]) == 4
    assert payload["signed_bundle"]["resourceType"] == "Bundle"

    by_event = {
        signal["z_signal"]["stratum"]["event_condition"]: signal
        for signal in payload["signals"]
    }
    expected_counts = {
        "131148009": 15,
        "AKI": 12,
        "hypoglycaemia": 10,
        "LFT_elevation": 8,
    }
    for event, observed_count in expected_counts.items():
        signal = by_event[event]
        assert signal["flag"] is True
        assert signal["z_signal"]["observed_count"] == observed_count
        assert signal["z_signal"]["z_score"] > 3.0
        assert signal["bocpd_signal"]["posterior"] > 0.95
        assert signal["cusum_signal"]["cusum_stat"] > 4.0
        assert signal["bh_q_value"] <= 0.05

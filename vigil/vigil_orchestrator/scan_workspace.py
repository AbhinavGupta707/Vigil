"""A2A scan-workspace skill implementation.

The A2A primary skill is live when Prompt Opinion attaches workspace FHIR
context. Without that context, it returns the committed hero catalog so the
agent card remains explorable during marketplace onboarding.
"""

from __future__ import annotations

from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

_STRICT = ConfigDict(strict=True, extra="forbid")


class ScanWorkspaceInput(BaseModel):
    model_config = _STRICT

    workspace_id: str | None = None
    drug_event_pair: str | None = None
    lookback_days: int = Field(default=180, ge=1)
    z_threshold: float = Field(default=3.0, ge=0.0)
    bocpd_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    cusum_decision_threshold: float = Field(default=4.0, ge=0.0)
    seal_audit: bool = True


class HeroCluster(BaseModel):
    model_config = _STRICT

    cluster_id: str
    drug_combination: list[str]
    event_condition: str
    n_patients: int = Field(ge=0)
    expected_methods: list[str]
    summary: str


class ScanWorkspaceOutput(BaseModel):
    model_config = _STRICT

    workspace_id: str | None
    mode: Literal["live_report", "hero_catalog"]
    n_clusters: int = Field(ge=0)
    clusters: list[HeroCluster]
    live_report: dict[str, Any] | None = None
    note: str


_HERO_SCENARIOS: Final[tuple[HeroCluster, ...]] = (
    HeroCluster(
        cluster_id="cluster-1-warfarin-amiodarone",
        drug_combination=["warfarin", "amiodarone"],
        event_condition="bleeding",
        n_patients=15,
        expected_methods=["poisson_z", "bocpd", "cusum"],
        summary="Warfarin + amiodarone cohort: 15 bleeding events in 30 days.",
    ),
    HeroCluster(
        cluster_id="cluster-2-nsaid-ace-i-diuretic",
        drug_combination=["nsaid", "ace-i", "diuretic"],
        event_condition="aki",
        n_patients=12,
        expected_methods=["poisson_z", "bocpd", "cusum"],
        summary="Triple-whammy nephrotoxic combination. KDIGO 2023 risk.",
    ),
    HeroCluster(
        cluster_id="cluster-3-sulfonylurea-elderly",
        drug_combination=["sulfonylurea"],
        event_condition="hypoglycemia",
        n_patients=10,
        expected_methods=["poisson_z", "bocpd", "cusum"],
        summary="Sulfonylurea in patients 75+. Beers Criteria 2023 flagged.",
    ),
    HeroCluster(
        cluster_id="cluster-4-methotrexate-lft",
        drug_combination=["methotrexate"],
        event_condition="lft_elevation",
        n_patients=8,
        expected_methods=["poisson_z", "bocpd", "cusum"],
        summary="Long-term methotrexate. FDA label hepatotoxicity warning.",
    ),
)


async def run_scan_workspace(inp: ScanWorkspaceInput) -> ScanWorkspaceOutput:
    from shared.fhir.context import FHIR_CONTEXT

    if FHIR_CONTEXT.get() is not None:
        import vigil.vigil_mcp.tools.compose_workspace_signal_report as composer

        live_report = await composer.compose_workspace_signal_report(
            lookback_days=inp.lookback_days,
            z_threshold=inp.z_threshold,
            bocpd_threshold=inp.bocpd_threshold,
            cusum_decision_threshold=inp.cusum_decision_threshold,
            seal_audit=inp.seal_audit,
            workspace_id=inp.workspace_id,
        )
        return ScanWorkspaceOutput(
            workspace_id=inp.workspace_id,
            mode="live_report",
            n_clusters=int(live_report.get("n_strata_flagged", 0)),
            clusters=_clusters_from_live_report(live_report),
            live_report=live_report,
            note=(
                "Live workspace scan completed through "
                "compose_workspace_signal_report."
            ),
        )

    clusters = list(_HERO_SCENARIOS)
    if inp.drug_event_pair is not None:
        needle = inp.drug_event_pair.lower()
        clusters = [
            c
            for c in clusters
            if needle in c.event_condition.lower()
            or any(needle in d.lower() for d in c.drug_combination)
        ]
    return ScanWorkspaceOutput(
        workspace_id=inp.workspace_id,
        mode="hero_catalog",
        n_clusters=len(clusters),
        clusters=clusters,
        live_report=None,
        note=(
            "No Prompt Opinion FHIR context was attached, so Vigil returned "
            "the V-CONT-001 hero catalog. Attach x-fhir-server-url to run "
            "the live compose_workspace_signal_report path."
        ),
    )


def list_hero_scenarios() -> list[HeroCluster]:
    return list(_HERO_SCENARIOS)


def _clusters_from_live_report(payload: dict[str, Any]) -> list[HeroCluster]:
    clusters: list[HeroCluster] = []
    signals = payload.get("signals")
    if not isinstance(signals, list):
        return clusters
    for i, signal in enumerate(signals, start=1):
        cluster = _cluster_from_signal(i, signal)
        if cluster is not None:
            clusters.append(cluster)
    return clusters


def _cluster_from_signal(i: int, signal: Any) -> HeroCluster | None:
    if not isinstance(signal, dict):
        return None
    z_signal = signal.get("z_signal")
    if not isinstance(z_signal, dict):
        return None
    stratum = z_signal.get("stratum")
    if not isinstance(stratum, dict):
        return None
    drugs = stratum.get("drug_combination") or []
    patient_ids = z_signal.get("patient_ids") or []
    methods = signal.get("agreeing_methods") or []
    if not isinstance(drugs, list) or not isinstance(patient_ids, list):
        return None
    if not isinstance(methods, list):
        methods = []
    event = str(stratum.get("event_condition") or "unknown")
    return HeroCluster(
        cluster_id=f"live-cluster-{i}",
        drug_combination=[str(d) for d in drugs],
        event_condition=event,
        n_patients=len(patient_ids),
        expected_methods=[str(m) for m in methods],
        summary=f"Live workspace signal for {event}.",
    )


__all__ = [
    "HeroCluster",
    "ScanWorkspaceInput",
    "ScanWorkspaceOutput",
    "list_hero_scenarios",
    "run_scan_workspace",
]

"""V-CODE-409 — Vigil A2A skill registry.

Five workspace-scope skills. Each skill:

  * has a strict Pydantic v2 input model (extra="forbid"),
  * has a strict Pydantic v2 output model,
  * is invoked through `run_skill` under a 60-second `asyncio.wait_for`.

Skills MUST NOT call an LLM directly — narrative generation flows through
`vigil.vigil_core.explain.llm_narrative.explain_cluster` (VIGIL_ORCH_MASTER §4).

The hero-scenario catalog is pinned to the V-CONT-001 workspace bundle so
the marketplace teaser stays stable across runs.
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Awaitable, Callable
from typing import Any, Final

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key
from pydantic import BaseModel, ConfigDict, Field

from shared.audit import verify_signature
from vigil.vigil_core.baseline_store.sqlite_baseline import BaselineStore
from vigil.vigil_core.explain.llm_narrative import (
    ClinicalNarrative,
    explain_cluster,
)
from vigil.vigil_core.types import (
    BaselineSource,
    EnsembleSignal,
    Sex,
    Stratum,
)
from vigil.vigil_orchestrator.scan_workspace import (
    HeroCluster,
    ScanWorkspaceInput,
    ScanWorkspaceOutput,
    list_hero_scenarios,
    run_scan_workspace,
)

SKILL_SCAN_WORKSPACE: Final[str] = "scan_workspace_for_emerging_clusters"
SKILL_EXPLAIN_CLUSTER: Final[str] = "explain_cluster_narrative"
SKILL_LOOKUP_BASELINE: Final[str] = "lookup_baseline"
SKILL_VERIFY_SIGNED_REPORT: Final[str] = "verify_signed_report"
SKILL_LIST_HERO_SCENARIOS: Final[str] = "list_hero_scenarios"

SKILL_TIMEOUT_SECONDS: Final[float] = 60.0

_STRICT = ConfigDict(strict=True, extra="forbid")


class ExplainClusterInput(BaseModel):
    model_config = _STRICT

    ensemble_signal: EnsembleSignal
    patient_count: int = Field(ge=0)
    drug_event_pair: str


class ExplainClusterOutput(BaseModel):
    model_config = _STRICT

    narrative: ClinicalNarrative


class LookupBaselineInput(BaseModel):
    model_config = _STRICT

    drug_combination: list[str] | None = None
    condition_combination: list[str] | None = None
    age_band: str | None = None
    sex: Sex | None = None
    event_condition: str


class BaselineHit(BaseModel):
    model_config = _STRICT

    stratum_hash: str
    event_condition: str
    expected_rate_per_1000_patient_days: float = Field(ge=0.0)
    source: BaselineSource
    n_observations: int = Field(ge=0)
    baseline_version: str


class LookupBaselineOutput(BaseModel):
    model_config = _STRICT

    stratum_hash: str
    found: bool
    entry: BaselineHit | None


class VerifySignedReportInput(BaseModel):
    model_config = _STRICT

    provenance: dict[str, Any]
    public_key_pem: str


class VerifySignedReportOutput(BaseModel):
    model_config = _STRICT

    valid: bool
    reason: str


class ListHeroScenariosInput(BaseModel):
    model_config = _STRICT


class ListHeroScenariosOutput(BaseModel):
    model_config = _STRICT

    scenarios: list[HeroCluster]


# Dependency injection — tests swap the BaselineStore factory.
SkillCallable = Callable[[BaseModel], Awaitable[BaseModel]]

_BASELINE_STORE_FACTORY: Callable[[], BaselineStore] = BaselineStore


def set_baseline_store_factory(factory: Callable[[], BaselineStore]) -> None:
    """Test hook: override the BaselineStore factory used by lookup_baseline."""
    global _BASELINE_STORE_FACTORY
    _BASELINE_STORE_FACTORY = factory


async def _skill_explain_cluster(
    inp: ExplainClusterInput,
) -> ExplainClusterOutput:
    # The synchronous explain_cluster engine runs in a worker thread.
    # LITELLM_MOCK_FALLBACK=1 triggers the deterministic template path.
    narrative = await asyncio.to_thread(
        explain_cluster,
        inp.ensemble_signal,
        patient_count=inp.patient_count,
        drug_event_pair=inp.drug_event_pair,
    )
    return ExplainClusterOutput(narrative=narrative)


async def _skill_lookup_baseline(
    inp: LookupBaselineInput,
) -> LookupBaselineOutput:
    stratum = Stratum(
        drug_combination=inp.drug_combination,
        condition_combination=inp.condition_combination,
        age_band=inp.age_band,
        sex=inp.sex,
        event_condition=inp.event_condition,
    )
    store = _BASELINE_STORE_FACTORY()
    entry = await asyncio.to_thread(store.get, stratum)
    if entry is None:
        return LookupBaselineOutput(
            stratum_hash=stratum.stratum_hash, found=False, entry=None
        )
    hit = BaselineHit(
        stratum_hash=entry.stratum_hash,
        event_condition=entry.event_condition,
        expected_rate_per_1000_patient_days=entry.expected_rate_per_1000_patient_days,
        source=entry.source,
        n_observations=entry.n_observations,
        baseline_version=entry.baseline_version,
    )
    return LookupBaselineOutput(
        stratum_hash=stratum.stratum_hash, found=True, entry=hit
    )


async def _skill_verify_signed_report(
    inp: VerifySignedReportInput,
) -> VerifySignedReportOutput:
    # Re-verify the ed25519 signature on a Vigil FHIR Provenance. Bad
    # payloads return a structured verdict (swallowed TypeError/ValueError)
    # instead of crashing the dispatcher.
    try:
        signatures = inp.provenance.get("signature") or []
        if not isinstance(signatures, list) or not signatures:
            return VerifySignedReportOutput(
                valid=False, reason="provenance_missing_signature"
            )
        sig_block = signatures[0]
        if not isinstance(sig_block, dict):
            return VerifySignedReportOutput(
                valid=False, reason="signature_entry_not_object"
            )
        signature_b64 = sig_block.get("data")
        if not isinstance(signature_b64, str) or not signature_b64:
            return VerifySignedReportOutput(
                valid=False, reason="signature_data_missing"
            )
        proof_b64 = _extract_proof_tree(inp.provenance)
        message = base64.b64decode(proof_b64) if proof_b64 else b""
        pubkey = load_pem_public_key(inp.public_key_pem.encode())
        if not isinstance(pubkey, Ed25519PublicKey):
            return VerifySignedReportOutput(
                valid=False, reason="public_key_not_ed25519"
            )
        ok = verify_signature(pubkey, message, signature_b64)
        return VerifySignedReportOutput(
            valid=ok,
            reason="signature_valid" if ok else "signature_mismatch",
        )
    except (ValueError, TypeError) as exc:
        return VerifySignedReportOutput(
            valid=False, reason=f"verify_error: {type(exc).__name__}"
        )


def _extract_proof_tree(provenance: dict[str, Any]) -> str | None:
    for ext in provenance.get("extension", []) or []:
        if not isinstance(ext, dict):
            continue
        if ext.get("url") != "urn:lumen:proof-tree":
            continue
        attachment = ext.get("valueAttachment")
        if isinstance(attachment, dict):
            data = attachment.get("data")
            if isinstance(data, str):
                return data
    return None


async def _skill_list_hero_scenarios(
    _inp: ListHeroScenariosInput,
) -> ListHeroScenariosOutput:
    return ListHeroScenariosOutput(scenarios=list_hero_scenarios())


class SkillSpec(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    id: str
    input_model: type[BaseModel]
    runner: SkillCallable


def _spec(
    skill_id: str,
    model: type[BaseModel],
    fn: Callable[[Any], Awaitable[BaseModel]],
) -> SkillSpec:
    async def _run(payload: BaseModel) -> BaseModel:
        return await fn(payload)

    return SkillSpec(id=skill_id, input_model=model, runner=_run)


SKILL_REGISTRY: Final[dict[str, SkillSpec]] = {
    SKILL_SCAN_WORKSPACE: _spec(
        SKILL_SCAN_WORKSPACE, ScanWorkspaceInput, run_scan_workspace
    ),
    SKILL_EXPLAIN_CLUSTER: _spec(
        SKILL_EXPLAIN_CLUSTER, ExplainClusterInput, _skill_explain_cluster
    ),
    SKILL_LOOKUP_BASELINE: _spec(
        SKILL_LOOKUP_BASELINE, LookupBaselineInput, _skill_lookup_baseline
    ),
    SKILL_VERIFY_SIGNED_REPORT: _spec(
        SKILL_VERIFY_SIGNED_REPORT,
        VerifySignedReportInput,
        _skill_verify_signed_report,
    ),
    SKILL_LIST_HERO_SCENARIOS: _spec(
        SKILL_LIST_HERO_SCENARIOS,
        ListHeroScenariosInput,
        _skill_list_hero_scenarios,
    ),
}


def list_skill_ids() -> list[str]:
    return list(SKILL_REGISTRY)


async def run_skill(skill_id: str, raw_input: dict[str, Any]) -> BaseModel:
    """Validate input + execute the named skill under a 60-second timeout.

    Validation goes through `model_validate_json` rather than
    `model_validate` so JSON-typed fields (UUID, datetime, etc.) get
    coerced from their wire representation even under strict mode —
    matches how the marketplace serializes nested Pydantic models.

    Raises:
      KeyError on unknown skill_id.
      pydantic.ValidationError on invalid input.
      asyncio.TimeoutError when the skill exceeds SKILL_TIMEOUT_SECONDS.
    """
    spec = SKILL_REGISTRY[skill_id]
    validated = spec.input_model.model_validate_json(json.dumps(raw_input))
    return await asyncio.wait_for(
        spec.runner(validated), timeout=SKILL_TIMEOUT_SECONDS
    )


__all__ = [
    "BaselineHit", "ExplainClusterInput", "ExplainClusterOutput", "HeroCluster",
    "ListHeroScenariosInput", "ListHeroScenariosOutput", "LookupBaselineInput",
    "LookupBaselineOutput", "SKILL_EXPLAIN_CLUSTER", "SKILL_LIST_HERO_SCENARIOS",
    "SKILL_LOOKUP_BASELINE", "SKILL_REGISTRY", "SKILL_SCAN_WORKSPACE",
    "SKILL_TIMEOUT_SECONDS", "SKILL_VERIFY_SIGNED_REPORT", "ScanWorkspaceInput",
    "ScanWorkspaceOutput", "SkillCallable", "SkillSpec", "VerifySignedReportInput",
    "VerifySignedReportOutput", "list_skill_ids", "run_skill",
    "set_baseline_store_factory",
]

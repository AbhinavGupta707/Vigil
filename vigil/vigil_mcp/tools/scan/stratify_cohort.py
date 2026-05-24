"""V-CODE-106 — ``scan/stratify_cohort`` MCP tool wrapper.

Stateless wrapper around
:func:`vigil.vigil_core.scan.strata.enumerate_strata`. The tool re-builds
the cohort in-tool from the request's :data:`shared.fhir.FHIR_CONTEXT`
rather than caching state across MCP calls — simpler contract, no hidden
dependence on a prior tool invocation.

Returns a list of :class:`Stratum` payloads (each via ``.model_dump()``)
plus the ``stratum_hash`` so downstream callers can reference one stratum
in :func:`vigil.vigil_mcp.tools.scan.extract_recent_events`.

Input model:
    :class:`StratifyCohortInput` — strict Pydantic v2 with
    ``extra="forbid"``, bounded ``min_patients``.

Output model:
    :class:`StratifyCohortOutput` — strict Pydantic v2 with
    ``extra="forbid"``. Carries cohort identity + per-stratum payloads.
"""

from __future__ import annotations

from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from vigil.vigil_core.scan.cohort_builder import PatientFilter
from vigil.vigil_core.scan.cohort_builder import (
    build_workspace_cohort as _engine_build_workspace_cohort,
)
from vigil.vigil_core.scan.strata import StratifierConfig, enumerate_strata
from vigil.vigil_core.types import Stratum
from vigil.vigil_mcp.server import app as _mcp
from vigil.vigil_mcp.tools.scan._client import make_scan_fhir_client

# Default lookback for the stateless re-build inside the stratify tool.
# Matches the V-CODE-105 default; if a caller wanted a non-default
# horizon they would have already invoked build_workspace_cohort with
# a chosen lookback and the parquet cache supplies it.
_REBUILD_LOOKBACK_DAYS: int = 180


class StratifyCohortInput(BaseModel):
    """Inputs accepted by ``scan/stratify_cohort``."""

    model_config = ConfigDict(strict=True, extra="forbid")

    min_patients: int = Field(
        default=5,
        ge=1,
        le=10_000,
        description=(
            "Minimum patients per stratum. Defaults to 5, the lower "
            "bound on Poisson z-score / BOCPD / CUSUM scoreability."
        ),
    )


class StratumPayload(BaseModel):
    """One stratum + its identifying hash, returned to callers."""

    model_config = ConfigDict(strict=True, extra="forbid")

    stratum_hash: str
    stratum: dict[str, Any]


class StratifyCohortOutput(BaseModel):
    """List of strata + cohort identity."""

    model_config = ConfigDict(strict=True, extra="forbid")

    cohort_id: str
    n_patients: int = Field(ge=0)
    n_strata: int = Field(ge=0)
    strata: list[StratumPayload]


def _stratum_payload(stratum: Stratum) -> StratumPayload:
    """Wrap one :class:`Stratum` with its hash for downstream reference."""
    return StratumPayload(
        stratum_hash=stratum.stratum_hash,
        stratum=stratum.model_dump(mode="json"),
    )


@_mcp.tool(
    name="stratify_cohort",
    description=(
        "Stateless: re-build the workspace cohort from the request's "
        "FHIR context, then enumerate the candidate Stratum set the "
        "detect engines will scan (single drug, drug-drug combos up to "
        "k=3, drug+condition, drug+age-band). Drops strata with N below "
        "min_patients (default 5 — Poisson z / BOCPD / CUSUM scoreable "
        "lower bound). Returns each stratum + its stratum_hash for "
        "follow-up calls to scan/extract_recent_events."
    ),
)
async def stratify_cohort(min_patients: int = 5) -> dict[str, Any]:
    """Re-build the cohort and return the enumerated strata.

    Args:
        min_patients: minimum patients per stratum (default 5).

    Returns:
        A JSON-serializable dict matching :class:`StratifyCohortOutput`.
    """
    args = StratifyCohortInput(min_patients=min_patients)
    fhir_client = make_scan_fhir_client()
    cohort = await _engine_build_workspace_cohort(
        lookback_days=_REBUILD_LOOKBACK_DAYS,
        patient_filter=PatientFilter(),
        use_cached=True,
        fhir_client=fhir_client,
    )
    if cohort.polars_path is None or not cohort.polars_path.exists():
        df = pl.DataFrame()
    else:
        df = pl.read_parquet(cohort.polars_path)

    config = StratifierConfig(min_patients_per_stratum=args.min_patients)
    strata = enumerate_strata(cohort, df, config=config)
    payloads = [_stratum_payload(s) for s in strata]
    output = StratifyCohortOutput(
        cohort_id=str(cohort.cohort_id),
        n_patients=cohort.n_patients,
        n_strata=len(payloads),
        strata=payloads,
    )
    return output.model_dump(mode="json")


__all__ = [
    "StratifyCohortInput",
    "StratifyCohortOutput",
    "StratumPayload",
    "stratify_cohort",
]

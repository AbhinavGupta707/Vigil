"""V-CODE-105 — ``scan/build_workspace_cohort`` MCP tool wrapper.

Thin wrapper around
:func:`vigil.vigil_core.scan.cohort_builder.build_workspace_cohort` for
external A2A / marketplace consumers.

Returns the cohort header (``CohortDataCompleteness``, counts,
``cohort_summary_text``) and a small dataframe preview rather than the
full Polars frame — the full frame is too large for an MCP response and
is already cached on disk at :attr:`WorkspaceCohort.polars_path`. The
preview gives external consumers enough shape to validate column names
and inspect a handful of representative rows without paying the wire
cost of the full cohort.

Input model:
    :class:`BuildWorkspaceCohortInput` — strict Pydantic v2 with
    ``extra="forbid"``, bounded ``lookback_days``.

Output model:
    :class:`BuildWorkspaceCohortOutput` — strict Pydantic v2 with
    ``extra="forbid"``. Embeds :class:`CohortPreview` (row count, column
    names, first ``_PREVIEW_ROW_LIMIT`` rows in JSON-friendly form).
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from vigil.vigil_core.scan.cohort_builder import PatientFilter
from vigil.vigil_core.scan.cohort_builder import (
    build_workspace_cohort as _engine_build_workspace_cohort,
)
from vigil.vigil_core.types import CohortDataCompleteness
from vigil.vigil_mcp.server import app as _mcp
from vigil.vigil_mcp.tools.scan._client import make_scan_fhir_client

_PREVIEW_ROW_LIMIT: int = 3


class BuildWorkspaceCohortInput(BaseModel):
    """Inputs accepted by ``scan/build_workspace_cohort``."""

    model_config = ConfigDict(strict=True, extra="forbid")

    lookback_days: int = Field(
        default=180,
        ge=1,
        le=3650,
        description=(
            "How far back (in days) to pull recent observations for the "
            "cohort. Bounded [1, 3650] — 10 years is the upper bound on "
            "any clinically motivated horizon scan."
        ),
    )


class CohortPreview(BaseModel):
    """JSON-safe excerpt of the Polars cohort dataframe."""

    model_config = ConfigDict(strict=True, extra="forbid")

    row_count: int = Field(ge=0)
    column_names: list[str]
    rows: list[dict[str, Any]]


class BuildWorkspaceCohortOutput(BaseModel):
    """Workspace cohort header + preview returned by the tool."""

    model_config = ConfigDict(strict=True, extra="forbid")

    cohort_id: str
    n_patients: int = Field(ge=0)
    n_active_medications: int = Field(ge=0)
    n_conditions: int = Field(ge=0)
    n_observations: int = Field(ge=0)
    snapshot_timestamp: str
    cohort_summary_text: str
    data_completeness: CohortDataCompleteness
    polars_path: str | None
    preview: CohortPreview


def _serialize_value(value: Any) -> Any:
    """Coerce Polars list / struct / date scalars into JSON-safe primitives."""
    if isinstance(value, list):
        return [_serialize_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _serialize_value(v) for k, v in value.items()}
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return value


def _df_preview(path: Path | None) -> CohortPreview:
    """Build the JSON-friendly preview from the on-disk parquet cache.

    Returns an empty preview if the cohort builder did not write a path
    (cohort with zero rows can still emit a valid cache; the bounded
    branch is purely defensive against an upstream contract change).
    """
    if path is None or not path.exists():
        return CohortPreview(row_count=0, column_names=[], rows=[])
    df = pl.read_parquet(path)
    head_rows = df.head(_PREVIEW_ROW_LIMIT).to_dicts()
    serialized = [{k: _serialize_value(v) for k, v in row.items()} for row in head_rows]
    return CohortPreview(
        row_count=df.height,
        column_names=list(df.columns),
        rows=serialized,
    )


@_mcp.tool(
    name="build_workspace_cohort",
    description=(
        "Build (or load from the 60-min cache) the workspace cohort by "
        "paging the workspace FHIR server. Returns the cohort header "
        "(counts + CohortDataCompleteness + cohort_summary_text) plus a "
        "bounded dataframe preview (row count, column names, first three "
        "rows). The full Polars frame stays cached on disk; downstream "
        "scan/* tools read it from polars_path. Workspace-scope: no "
        "patient_id required."
    ),
)
async def build_workspace_cohort(lookback_days: int = 180) -> dict[str, Any]:
    """Build the workspace cohort and return its header + a preview.

    Args:
        lookback_days: how far back (in days) to pull recent observations.

    Returns:
        A JSON-serializable dict matching :class:`BuildWorkspaceCohortOutput`.
    """
    args = BuildWorkspaceCohortInput(lookback_days=lookback_days)
    fhir_client = make_scan_fhir_client()
    cohort = await _engine_build_workspace_cohort(
        lookback_days=args.lookback_days,
        patient_filter=PatientFilter(),
        use_cached=True,
        fhir_client=fhir_client,
    )
    output = BuildWorkspaceCohortOutput(
        cohort_id=str(cohort.cohort_id),
        n_patients=cohort.n_patients,
        n_active_medications=cohort.n_active_medications,
        n_conditions=cohort.n_conditions,
        n_observations=cohort.n_observations,
        snapshot_timestamp=cohort.snapshot_timestamp.isoformat(),
        cohort_summary_text=cohort.cohort_summary_text,
        data_completeness=cohort.data_completeness,
        polars_path=str(cohort.polars_path) if cohort.polars_path else None,
        preview=_df_preview(cohort.polars_path),
    )
    return output.model_dump(mode="json")


__all__ = [
    "BuildWorkspaceCohortInput",
    "BuildWorkspaceCohortOutput",
    "CohortPreview",
    "build_workspace_cohort",
]

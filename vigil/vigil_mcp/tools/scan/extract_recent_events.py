"""V-CODE-107 — ``scan/extract_recent_events`` MCP tool wrapper.

Wraps :func:`vigil.vigil_core.scan.events.extract_events` for one
:class:`Stratum`, identified by its ``stratum_hash``. Stateless: the tool
re-builds the cohort, re-stratifies, and looks up the matching stratum.

Schema bridge:
    :func:`vigil.vigil_core.scan.events.extract_events` expects a richer
    cohort frame than V-CODE-101's builder retains — exposure timestamps
    on :class:`MedicationRequest`, onset timestamps on :class:`Condition`,
    and a :class:`DetectedIssue` channel that the cohort builder does
    not page. This wrapper does a focused per-patient FHIR fetch (only
    for the patients that match the target stratum) to assemble the
    extractor-compatible frame; it does NOT enrich the underlying cohort
    cache. The bounded fetch keeps the wrapper from re-paging the entire
    workspace and fits the per-stratum scope of V-CODE-107.

Input model:
    :class:`ExtractRecentEventsInput` — strict Pydantic v2 with
    ``extra="forbid"``, bounded ``lookback_days``.

Output model:
    :class:`ExtractRecentEventsOutput` — strict Pydantic v2 with
    ``extra="forbid"``. Carries the identifying ``stratum_hash`` plus
    the per-patient event time-series.
"""

from __future__ import annotations

from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from vigil.vigil_core.scan.cohort_builder import PatientFilter
from vigil.vigil_core.scan.cohort_builder import (
    build_workspace_cohort as _engine_build_workspace_cohort,
)
from vigil.vigil_core.scan.event_frame import build_event_frame_for_patients
from vigil.vigil_core.scan.events import extract_events
from vigil.vigil_core.scan.strata import (
    StratifierConfig,
    enumerate_strata,
    patient_ids_in_stratum,
)
from vigil.vigil_core.types import Stratum
from vigil.vigil_mcp.server import app as _mcp
from vigil.vigil_mcp.tools.scan._client import make_scan_fhir_client


class ExtractRecentEventsInput(BaseModel):
    """Inputs accepted by ``scan/extract_recent_events``."""

    model_config = ConfigDict(strict=True, extra="forbid")

    stratum_hash: str = Field(
        min_length=1,
        description=(
            "SHA-1 stratum identifier as returned by scan/stratify_cohort."
        ),
    )
    lookback_days: int = Field(
        default=180,
        ge=1,
        le=3650,
        description=(
            "Length of the post-exposure event window. Bounded [1, 3650]."
        ),
    )


class EventRow(BaseModel):
    """One per-patient event row, JSON-safe."""

    model_config = ConfigDict(strict=True, extra="forbid")

    patient_id: str
    event_type: str
    event_date: str
    severity: str
    source_resource_type: str


class ExtractRecentEventsOutput(BaseModel):
    """Per-stratum event time-series + identifying metadata."""

    model_config = ConfigDict(strict=True, extra="forbid")

    stratum_hash: str
    cohort_id: str
    n_matching_patients: int = Field(ge=0)
    n_events: int = Field(ge=0)
    events: list[EventRow]


def _find_stratum(strata: list[Stratum], stratum_hash: str) -> Stratum | None:
    for s in strata:
        if s.stratum_hash == stratum_hash:
            return s
    return None


def _events_to_rows(events_df: pl.DataFrame) -> list[EventRow]:
    out: list[EventRow] = []
    for record in events_df.iter_rows(named=True):
        out.append(
            EventRow(
                patient_id=str(record["patient_id"]),
                event_type=str(record["event_type"]),
                event_date=record["event_date"].isoformat(),
                severity=str(record["severity"]),
                source_resource_type=str(record["source_resource_type"]),
            )
        )
    return out


@_mcp.tool(
    name="extract_recent_events",
    description=(
        "Per-stratum event extractor. Re-builds the workspace cohort, "
        "re-stratifies, finds the stratum identified by stratum_hash, "
        "fetches event-bearing FHIR resources (MedicationRequest with "
        "authoredOn, Condition with onsetDateTime, DetectedIssue with "
        "identifiedDateTime) for the matching patients, and returns the "
        "per-patient event time-series produced by "
        "vigil.vigil_core.scan.events.extract_events. The 404-equivalent "
        "(no stratum matches the supplied hash) returns an empty events "
        "list with n_matching_patients=0."
    ),
)
async def extract_recent_events(
    stratum_hash: str, lookback_days: int = 180
) -> dict[str, Any]:
    """Extract events for one stratum, identified by its hash.

    Args:
        stratum_hash: SHA-1 hex from scan/stratify_cohort.
        lookback_days: post-exposure event-window length (days).

    Returns:
        A JSON-serializable dict matching :class:`ExtractRecentEventsOutput`.
    """
    args = ExtractRecentEventsInput(
        stratum_hash=stratum_hash, lookback_days=lookback_days
    )
    fhir_client = make_scan_fhir_client()
    cohort = await _engine_build_workspace_cohort(
        lookback_days=args.lookback_days,
        patient_filter=PatientFilter(),
        use_cached=True,
        fhir_client=fhir_client,
    )
    cohort_df = (
        pl.read_parquet(cohort.polars_path)
        if cohort.polars_path is not None and cohort.polars_path.exists()
        else pl.DataFrame()
    )
    # Enumerate with min_patients_per_stratum=1 so any stratum a caller may
    # have obtained from a permissive scan/stratify_cohort invocation is
    # discoverable here. Without this, a hash from
    # stratify_cohort(min_patients=2) would be invisible to the default
    # detect-engine threshold of 5.
    strata = enumerate_strata(
        cohort,
        cohort_df,
        config=StratifierConfig(min_patients_per_stratum=1),
    )
    target = _find_stratum(strata, args.stratum_hash)
    if target is None or cohort_df.height == 0:
        return ExtractRecentEventsOutput(
            stratum_hash=args.stratum_hash,
            cohort_id=str(cohort.cohort_id),
            n_matching_patients=0,
            n_events=0,
            events=[],
        ).model_dump(mode="json")

    matching_pids = set(patient_ids_in_stratum(target, cohort_df))
    event_df = await build_event_frame_for_patients(
        cohort_df, matching_pids, fhir_client
    )
    events = extract_events(event_df, target, window_days=args.lookback_days)
    output = ExtractRecentEventsOutput(
        stratum_hash=args.stratum_hash,
        cohort_id=str(cohort.cohort_id),
        n_matching_patients=len(matching_pids),
        n_events=events.height,
        events=_events_to_rows(events),
    )
    return output.model_dump(mode="json")


__all__ = [
    "EventRow",
    "ExtractRecentEventsInput",
    "ExtractRecentEventsOutput",
    "extract_recent_events",
]

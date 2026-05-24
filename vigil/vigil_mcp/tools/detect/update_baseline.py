"""V-CODE-210 — ``detect/update_baseline`` MCP tool (VIGIL_SPEC §5).

Persistence tool for the three-tier baseline store (workspace → faers_prior →
literature_meta, see :mod:`vigil.vigil_core.baseline_store.sqlite_baseline`).
Accepts a rolling-window observation and UPSERTs a :class:`BaselineEntry`
keyed on ``(stratum_hash, source)``.

The new rate is computed as::

    new_rate_per_1000_patient_days = (observed_count / patient_days) * 1000

Returned envelope::

    {"updated": True, "stratum_hash": "...", "new_rate_per_1000_patient_days": ...}

The brief specifies a fixed ``source`` enum default of ``"workspace"`` — the
lookup precedence put workspace first, so callers writing new local
observations don't need to override.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from vigil.vigil_core.baseline_store.sqlite_baseline import BaselineStore
from vigil.vigil_core.types import BaselineEntry
from vigil.vigil_mcp.server import app as mcp

_STRICT = ConfigDict(strict=True, extra="forbid")

_BASELINE_VERSION_DEFAULT = "mcp-v1"


class _UpdateBaselineInput(BaseModel):
    """Strict input contract."""

    model_config = _STRICT

    stratum_hash: str = Field(min_length=1)
    drug_combination: list[str] = Field(min_length=1)
    event_condition: str = Field(min_length=1)
    observed_count: int = Field(ge=0)
    patient_days: int = Field(gt=0)
    source: Literal["workspace", "faers_prior", "literature_meta"] = "workspace"


def _rate_per_1000(observed_count: int, patient_days: int) -> float:
    """Standard rate-per-1000-patient-days computation. Caller has validated > 0."""
    return (observed_count / patient_days) * 1000.0


def _compute(
    stratum_hash: str,
    drug_combination: list[str],
    event_condition: str,
    observed_count: int,
    patient_days: int,
    source: Literal["workspace", "faers_prior", "literature_meta"],
    store: BaselineStore | None,
) -> dict[str, Any]:
    """Validate, UPSERT, return the rate echo. ``store`` lets tests inject."""
    payload = _UpdateBaselineInput.model_validate(
        {
            "stratum_hash": stratum_hash,
            "drug_combination": drug_combination,
            "event_condition": event_condition,
            "observed_count": observed_count,
            "patient_days": patient_days,
            "source": source,
        }
    )

    rate = _rate_per_1000(payload.observed_count, payload.patient_days)
    drug_combination_json = json.dumps(sorted(payload.drug_combination))
    entry = BaselineEntry(
        stratum_hash=payload.stratum_hash,
        drug_combination_json=drug_combination_json,
        event_condition=payload.event_condition,
        expected_rate_per_1000_patient_days=rate,
        source=payload.source,
        last_updated=datetime.now(timezone.utc),
        n_observations=payload.observed_count,
        baseline_version=_BASELINE_VERSION_DEFAULT,
    )

    use_store = store if store is not None else BaselineStore()
    use_store.init_schema()
    use_store.put(entry)

    return {
        "updated": True,
        "stratum_hash": payload.stratum_hash,
        "new_rate_per_1000_patient_days": rate,
    }


@mcp.tool(
    name="update_baseline",
    description=(
        "V-CODE-210 — UPSERT one rolling-window observation into the persistent "
        "baseline store. Returns the new rate per 1000 patient-days."
    ),
)
async def update_baseline(
    stratum_hash: str,
    drug_combination: list[str],
    event_condition: str,
    observed_count: int,
    patient_days: int,
    source: Literal["workspace", "faers_prior", "literature_meta"] = "workspace",
) -> dict[str, Any]:
    """Persist one workspace observation into the baseline store.

    Args:
        stratum_hash: opaque caller-side identifier; stored verbatim and used
            as the (stratum_hash, source) UPSERT key.
        drug_combination: sorted-by-write list of drug names. Stored as
            canonical JSON inside ``BaselineEntry``.
        event_condition: condition / event identifier (e.g. ``"bleed"``).
        observed_count: events observed in the rolling window.
        patient_days: total patient-days observed (must be ``> 0`` to avoid
            divide-by-zero on the rate computation).
        source: which precedence tier this row belongs to. Defaults to
            ``"workspace"`` — local observations.

    Returns:
        ``{"updated": True, "stratum_hash": ..., "new_rate_per_1000_patient_days": ...}``.
    """
    return _compute(
        stratum_hash,
        drug_combination,
        event_condition,
        observed_count,
        patient_days,
        source,
        store=None,
    )


__all__ = ["update_baseline"]

"""V-CODE-306 — ``explain/link_to_guideline`` MCP wrapper.

FastMCP surface over :func:`vigil.vigil_core.explain.guideline_cite.link_guideline`
+ :func:`vigil.vigil_core.explain.confounders.check_confounders`. Pure-code
mappings on both sides — this tool does NOT invoke an LLM and is independent
of ``shared.llm``.

Cohort source:
  Confounder analysis needs a cohort dataframe filtered to in-stratum
  patients. We try to load the parquet cache produced by
  :mod:`vigil.vigil_core.scan.cohort_builder` (path: ``$VIGIL_COHORT_CACHE``
  or :data:`DEFAULT_CACHE_PATH`). If the cache is present and fresh (mtime
  within :data:`COHORT_CACHE_TTL_S`), we run the confounder checks against
  it. If the cache is missing, stale, or unreadable, we return citations
  only with an empty ``confounders`` list and a ``note`` explaining why
  — per the V-CODE-306 brief.

Returned shape::

    {
        "citations":  [ GuidelineCitation.model_dump(), ... ],
        "confounders": [ Confounder.model_dump(), ... ],
        "note":       str | None,   # cohort-cache rationale when relevant
    }
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import polars as pl

from vigil.vigil_core.explain.confounders import check_confounders
from vigil.vigil_core.explain.guideline_cite import link_guideline
from vigil.vigil_core.scan.cohort_builder import (
    COHORT_CACHE_TTL_S,
    DEFAULT_CACHE_PATH,
)
from vigil.vigil_core.types import Stratum
from vigil.vigil_mcp.server import app as mcp

logger = logging.getLogger(__name__)

# Environment override for the cohort cache path. Matches the contract in
# ``vigil/vigil_core/scan/cohort_builder.py::_resolve_cache_path`` so the MCP
# tool reads exactly what the scan-side build_workspace_cohort wrote.
_COHORT_CACHE_ENV = "VIGIL_COHORT_CACHE"


def _resolve_cohort_cache_path() -> Path:
    """Resolve the cohort-cache path with the same precedence as the scan side."""
    import os  # noqa: PLC0415 — local import keeps the module-top deps minimal

    env_path = os.environ.get(_COHORT_CACHE_ENV)
    return Path(env_path) if env_path else DEFAULT_CACHE_PATH


def _load_fresh_cohort_df() -> tuple[pl.DataFrame | None, str | None]:
    """Return (cohort_df, note). ``cohort_df`` is None iff cache unusable.

    Note text categories (single source of truth so the test asserts on
    the substring without coupling to wording):

      * ``"missing"``   — no parquet file at the resolved path.
      * ``"stale"``     — file exists but mtime older than TTL.
      * ``"unreadable"``— file exists but read_parquet raised.
    """
    cache_path = _resolve_cohort_cache_path()
    if not cache_path.exists():
        return None, (
            f"cohort cache missing at {cache_path}; "
            "confounder analysis skipped (citations only)."
        )
    age_s = time.time() - cache_path.stat().st_mtime
    if age_s >= COHORT_CACHE_TTL_S:
        return None, (
            f"cohort cache stale at {cache_path} "
            f"(age={int(age_s)}s ≥ TTL {COHORT_CACHE_TTL_S}s); "
            "confounder analysis skipped (citations only)."
        )
    try:
        return pl.read_parquet(cache_path), None
    except Exception as exc:  # noqa: BLE001 — boundary catch by design
        logger.warning("cohort cache unreadable at %s: %s", cache_path, exc)
        return None, (
            f"cohort cache unreadable at {cache_path}; "
            "confounder analysis skipped (citations only)."
        )


def _build_stratum(
    *,
    drug_combination: list[str],
    event_condition: str,
    patient_age_band: str | None,
) -> Stratum:
    """Build the Stratum used for both citation lookup and confounder check.

    The MCP surface intentionally exposes only the three discriminative
    fields the explain pipeline needs (drug set, event code, optional age
    band). condition_combination + sex are not passed through because
    neither side of the explain pipeline uses them for matching.
    """
    return Stratum(
        drug_combination=drug_combination or None,
        condition_combination=None,
        age_band=patient_age_band,
        sex=None,
        event_condition=event_condition,
    )


@mcp.tool(
    name="link_to_guideline",
    description=(
        "Return the deterministic guideline citations (Beers, NICE, "
        "STOPP/START, FDA black-box) for a drug-combination × event-condition "
        "pair, plus the confounder analysis if a fresh workspace cohort "
        "cache is available. Pure-code, no LLM."
    ),
)
async def link_to_guideline(
    drug_combination: list[str],
    event_condition: str,
    patient_age_band: str | None = None,
) -> dict[str, Any]:
    """Look up guideline citations + (optional) confounders for a cluster.

    Args:
        drug_combination: RxNorm codes (e.g. ``["RxNorm:11289", "RxNorm:703"]``
            for warfarin + amiodarone). Order does not matter — both
            citation and confounder lookups treat it as a set.
        event_condition: Terminology code for the event being explained
            (e.g. ``"SNOMED:131148009"`` for major bleeding).
        patient_age_band: Optional age band (``"65-74"``, ``"75-84"``, …)
            used by the sulfonylurea-hypoglycaemia rule and as a filter on
            in-stratum rows in the confounder check.

    Returns:
        ``{"citations": [...], "confounders": [...], "note": str | None}``.
        ``citations`` is a list of ``GuidelineCitation`` dicts. ``confounders``
        is a list of ``Confounder`` dicts when a fresh cohort cache exists,
        otherwise ``[]``. ``note`` carries the rationale when ``confounders``
        is empty due to the cohort cache being unavailable; ``None`` when
        the confounder analysis ran (regardless of whether it found any
        confounders).
    """
    stratum = _build_stratum(
        drug_combination=drug_combination,
        event_condition=event_condition,
        patient_age_band=patient_age_band,
    )
    citations = [c.model_dump() for c in link_guideline(stratum, event_condition)]

    cohort_df, note = _load_fresh_cohort_df()
    if cohort_df is None:
        return {"citations": citations, "confounders": [], "note": note}

    confounders = [
        c.model_dump() for c in check_confounders(stratum, cohort_df)
    ]
    return {"citations": citations, "confounders": confounders, "note": None}


__all__ = ["link_to_guideline"]

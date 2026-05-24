"""explain/ — V-CODE-305..306 narrative + guideline MCP wrappers.

Two FastMCP tools that surface Vigil's explain-engine pipeline over MCP:

  * ``explain_cluster_for_clinician`` (V-CODE-305) — wraps the SINGULAR
    Vigil-side LLM call site at :mod:`vigil.vigil_core.explain.llm_narrative`.
    No ``shared.llm`` import lives in this package; the wrapper delegates to
    :func:`vigil.vigil_core.explain.llm_narrative.explain_cluster` which keeps
    Vigil compliant with ``.github/workflows/ci.yml::enforce-llm-pinning``
    (allow-list: ``vigil/vigil_core/explain/`` + ``shared/llm/``).

  * ``link_to_guideline`` (V-CODE-306) — wraps
    :func:`vigil.vigil_core.explain.guideline_cite.link_guideline` plus
    :func:`vigil.vigil_core.explain.confounders.check_confounders`. Reads
    the cohort dataframe from the on-disk parquet cache populated by
    :mod:`vigil.vigil_core.scan.cohort_builder` when available; when the
    cache is missing or stale, returns citations with an empty confounder
    list and an explanatory ``note``.

Side-effect imports below register each tool against the FastMCP server
instance at :mod:`vigil.vigil_mcp.server` — mirrors the Lumen verify/
package's registration pattern so server.py stays untouched.
"""

from __future__ import annotations

from vigil.vigil_mcp.tools.explain import (  # noqa: F401
    explain_cluster_for_clinician,
    link_to_guideline,
)

__all__: list[str] = []

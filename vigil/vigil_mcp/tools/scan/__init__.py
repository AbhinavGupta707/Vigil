"""V-CODE-105..107 — Vigil scan MCP tool wrappers.

Three tools for external A2A / marketplace consumers, each a thin wrapper
around a :mod:`vigil.vigil_core.scan` engine module:

  * ``build_workspace_cohort`` (V-CODE-105) wraps
    :func:`vigil.vigil_core.scan.cohort_builder.build_workspace_cohort`.
    Returns the cohort header + :class:`CohortDataCompleteness` + a
    bounded dataframe preview (row count, columns, first 3 rows). The
    full Polars frame is too large for an MCP response and stays cached
    on disk at :attr:`WorkspaceCohort.polars_path`.

  * ``stratify_cohort`` (V-CODE-106) wraps
    :func:`vigil.vigil_core.scan.strata.enumerate_strata`. Stateless:
    re-builds the cohort in-tool from the FHIR_CONTEXT bound to this
    request, then enumerates the candidate :class:`Stratum` set. Returns
    each stratum as a ``model_dump()`` dict.

  * ``extract_recent_events`` (V-CODE-107) wraps
    :func:`vigil.vigil_core.scan.events.extract_events`. Re-builds the
    cohort, re-stratifies, finds the stratum matching ``stratum_hash``,
    fetches event-bearing FHIR resources (with timestamps the cohort
    builder does not retain) for the matching patients, and returns the
    per-patient event time-series.

Importing this package fires the ``@app.tool`` decorator on each tool so
:mod:`vigil.vigil_mcp.server` registers them via its single side-effect
import. No edits to ``server.py`` are required when new tools land here.

We use ``from . import <submodule>`` rather than ``from .<submodule> import *``
because the latter would shadow each submodule with the like-named function
it exports — ``vigil.vigil_mcp.tools.scan.build_workspace_cohort`` would
resolve to the function rather than the module, breaking direct submodule
imports. Either form drives the @app.tool decorator side-effect; only the
``from . import`` form preserves submodule attribute access.
"""

from __future__ import annotations

from vigil.vigil_mcp.tools.scan import (
    build_workspace_cohort,  # noqa: F401
    extract_recent_events,  # noqa: F401
    stratify_cohort,  # noqa: F401
)

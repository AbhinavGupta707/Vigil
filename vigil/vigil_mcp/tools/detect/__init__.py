"""detect/ — V-CODE-206..210 detect-engine MCP tools.

Importing this package fires the ``@mcp.tool`` decorator inside each module,
which registers the tool against the singleton FastMCP instance defined in
:mod:`vigil.vigil_mcp.server`. Wave 2 sessions wired this stub; later waves
can extend the registry by adding new sibling modules and listing them here.
"""

from __future__ import annotations

from vigil.vigil_mcp.tools.detect import (  # noqa: F401
    compute_z_score,
    detect_change_point,
    ensemble_signal,
    run_cusum_chart,
    update_baseline,
)

__all__: list[str] = []

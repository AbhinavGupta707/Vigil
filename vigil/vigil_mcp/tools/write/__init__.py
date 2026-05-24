"""write/ — V-CODE-404..406 FHIR-write MCP tool wrappers.

Importing this package fires the ``@app.tool`` decorator on each tool module
so the Vigil FastMCP transport registers them. Tool-registry pattern: each
sub-module owns its registration against ``vigil.vigil_mcp.server.app``;
this ``__init__`` is the only file ``server.py`` imports for the verb.
"""

from __future__ import annotations

from vigil.vigil_mcp.tools.write import (  # noqa: F401
    compose_workspace_signal,
    emit_detected_issues,
    log_audit,
)

__all__: list[str] = []

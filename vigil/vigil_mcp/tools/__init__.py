"""Vigil MCP tools registry — side-effect imports fire @mcp.tool decorators.

``vigil/vigil_mcp/server.py`` imports each subpackage (scan, detect, explain,
write) which transitively imports this ``__init__`` first. The
side-effect-import of ``compose_workspace_signal_report`` below therefore
fires the @mcp.tool decorator on the V-CODE-407 orchestrator tool before
any JSON-RPC request lands.

Wave 2 subpackages (scan/, detect/, explain/, write/) will add their MCP
tool registrations alongside — they live in those subpackages, NOT here.
"""

from __future__ import annotations

from vigil.vigil_mcp.tools import compose_workspace_signal_report  # noqa: F401

__all__: list[str] = []

"""Vigil MCP server package.

Re-exports the FastMCP instance so callers can do `from vigil.vigil_mcp import app`.
The FastAPI ASGI entry point lives in `vigil.vigil_mcp.main:app` (loaded by uvicorn
via `vigil/Dockerfile.mcp`).
"""

from vigil.vigil_mcp.server import app

__all__ = ["app"]

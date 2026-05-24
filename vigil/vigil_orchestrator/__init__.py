"""Vigil A2A orchestrator package.

Workspace-scope A2A FastAPI app that exposes the 5 Vigil skills declared
in VIGIL_SPEC §6. See `main.py` for the entrypoint, `card.py` for the
agent-card builder, `skills.py` for the skill registry (V-CODE-409), and
`jsonrpc.py` for the JSONRPC envelope dispatcher (V-CODE-410).
"""

from __future__ import annotations

__all__: list[str] = []

"""Canonical LLM access for the Lumen + Vigil monorepo.

Single allowed location for any LLM model string in the project. Every call
site (e.g. `lumen/lumen_mcp/tools/adversary/`, `vigil/vigil_core/explain/`)
imports `complete` / `complete_with_tools` from here.

Provider/model selection via env (`LITELLM_PROVIDER`, `LITELLM_MODEL`); see
`client.py` and `docs/LUMEN_SPEC.md` §11.1 for the operational defaults.
"""

from shared.llm.client import (
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    ToolLoopResult,
    complete,
    complete_with_tools,
)

__all__ = [
    "DEFAULT_MODEL",
    "DEFAULT_PROVIDER",
    "ToolLoopResult",
    "complete",
    "complete_with_tools",
]

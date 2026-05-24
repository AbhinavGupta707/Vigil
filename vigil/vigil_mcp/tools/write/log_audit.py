"""V-CODE-406 — ``write/log_audit`` MCP wrapper.

Thin wrapper exposing the two audit paths from
:mod:`vigil.vigil_core.write.audit` over JSON-RPC:

  * ``seal=False`` → :func:`log_scan_run` via :class:`AuditLogger`. The
    logger swallows internal failures per FINAL_DECISIONS.md §1.5 —
    misconfigured key + corrupt chain MUST NOT crash a tool call.
  * ``seal=True``  → :func:`seal_scan_run`. Both ``chain.append`` and
    ``signer.sign`` propagate; that's the integrity-critical seal.

Returned envelope tells the caller which path ran and surfaces the
chain head + ed25519 signature where applicable.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from shared.audit import AuditLogger, ForwardHashChain, Signer
from vigil.vigil_core.types import WorkspaceSignalReport
from vigil.vigil_core.write.audit import log_scan_run, seal_scan_run
from vigil.vigil_mcp.server import app

_ENV_SIGNING_KEY = "VIGIL_SIGNING_KEY_PATH"
_ENV_SIGNING_KEY_LEGACY = "VIGIL_SIGNING_KEY_PRIVATE"
_ENV_CHAIN_PATH = "VIGIL_AUDIT_CHAIN_PATH"
_DEFAULT_CHAIN_PATH = Path("audit/chain.jsonl")


def _resolve_signing_path() -> Path:
    """Return the ed25519 private-key path from env vars.

    Same resolution order as :mod:`.compose_workspace_signal` — keep the
    two write tools reading the same env contract.
    """
    raw = os.environ.get(_ENV_SIGNING_KEY) or os.environ.get(_ENV_SIGNING_KEY_LEGACY)
    if not raw:
        raise RuntimeError(
            f"signing key path not set. Set ${_ENV_SIGNING_KEY} or "
            f"${_ENV_SIGNING_KEY_LEGACY} to the PEM-encoded ed25519 private key."
        )
    return Path(raw)


def _resolve_chain_path() -> Path:
    """Forward-hash chain location; default ``audit/chain.jsonl``."""
    raw = os.environ.get(_ENV_CHAIN_PATH)
    return Path(raw) if raw else _DEFAULT_CHAIN_PATH


def _chain_head(chain: ForwardHashChain) -> str:
    """Read the tail row's ``this_hash`` directly off the JSONL file.

    Cheaper than re-parsing the whole chain through ``_iter_entries`` and
    avoids touching the private accessor on the chain object.
    """
    if not chain.path.exists():
        return ""
    text = chain.path.read_text()
    if not text:
        return ""
    last_line = ""
    for line in text.splitlines():
        if line.strip():
            last_line = line
    if not last_line:
        return ""

    try:
        entry = json.loads(last_line)
    except ValueError:
        return ""
    head = entry.get("this_hash")
    return head if isinstance(head, str) else ""


@app.tool(
    name="log_audit",
    description=(
        "Append a Vigil scan-run record to the forward-hash audit chain. "
        "seal=False uses the swallowing AuditLogger (telemetry); "
        "seal=True uses seal_scan_run (chain + signer propagate)."
    ),
)
async def log_audit(
    workspace_signal_report: dict[str, Any],
    *,
    seal: bool = False,
) -> dict[str, Any]:
    """Log (telemetry) or seal (integrity) a workspace-signal scan run.

    Args:
        workspace_signal_report: ``WorkspaceSignalReport.model_dump()``
            payload — re-validated on entry so a malformed report fails
            loudly before touching the chain.
        seal: when False (default) the swallowing telemetry path runs;
            when True the integrity-critical seal path runs and any
            ``chain.append`` or ``signer.sign`` failure propagates.

    Returns:
        ``{"sealed": bool, "chain_head": str, "signature": str | None}``.
        On the swallow path, ``signature`` is ``None`` (the logger may
        have failed silently); ``chain_head`` reflects whatever is at
        the tail of the chain at return time.
    """
    # Re-validate via JSON so wire-shaped strings (UUIDs, datetimes) parse
    # correctly under the Pydantic strict-mode contracts.
    report = WorkspaceSignalReport.model_validate_json(
        json.dumps(workspace_signal_report)
    )
    signer = Signer(_resolve_signing_path())
    chain = ForwardHashChain(_resolve_chain_path())

    if seal:
        entry = seal_scan_run(report, signer=signer, chain=chain)
        return {
            "sealed": True,
            "chain_head": entry.this_hash,
            "signature": entry.signature,
        }

    logger = AuditLogger(chain=chain, signer=signer)
    log_scan_run(report, logger=logger)
    return {
        "sealed": False,
        "chain_head": _chain_head(chain),
        "signature": None,
    }


__all__ = ["log_audit"]

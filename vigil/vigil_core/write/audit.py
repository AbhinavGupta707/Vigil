"""V-CODE-403 — Vigil-side audit logging wrappers.

Thin convenience layer over ``shared/audit/`` that pins down which audit
path is the *integrity-critical* one (chain + signer; failures propagate
per FINAL_DECISIONS.md §1.5) and which is the *non-essential telemetry*
path (logger; failures swallowed).

Two functions; one rule each:

  - ``log_scan_run`` — uses ``AuditLogger.emit_event``. Swallows. Use for
    "scan started", "scan finished in T ms", "n_strata_scanned=120" — the
    sort of dev/ops breadcrumbs a failing chain must NOT crash on.
  - ``seal_scan_run`` — calls ``ForwardHashChain.append`` then
    ``Signer.sign`` directly. Both propagate. Use for the load-bearing
    "this scan happened and here is the proof" record. The returned
    ``AuditEntry.index`` is embedded into ``WorkspaceSignalReport`` so the
    Provenance composed by V-CODE-402 can reference it.

This file deliberately does *not* re-export ``AuditLogger`` — callers
should construct it from ``shared.audit`` so the swallow/propagate
distinction stays visible at the call site.
"""

from __future__ import annotations

from typing import Any

from shared.audit import AuditLogger, ForwardHashChain, Signer
from shared.types import AuditEntry
from vigil.vigil_core.types import WorkspaceSignalReport

_LOG_EVENT_TYPE = "vigil.scan_run.telemetry"
_SEAL_EVENT_TYPE = "vigil.scan_run.seal"


def _scan_payload(report: WorkspaceSignalReport) -> dict[str, Any]:
    """Canonical Vigil scan-run payload — shared by log + seal paths.

    Keeping the payload shape identical for both paths means an operator
    can correlate a swallowed telemetry event with its sealed counterpart
    via ``report_id``.
    """
    return {
        "report_id": str(report.report_id),
        "workspace_id": report.workspace_id,
        "n_strata_scanned": report.n_strata_scanned,
        "n_strata_flagged": report.n_strata_flagged,
        "submission_timestamp": report.submission_timestamp.isoformat(),
    }


def log_scan_run(
    report: WorkspaceSignalReport, *, logger: AuditLogger
) -> None:
    """Non-essential telemetry — failures are swallowed by ``AuditLogger``.

    The logger's ``emit_event`` is itself the swallow boundary
    (``shared/audit/logger.py``). We don't add a redundant try/except here;
    delegating to the logger keeps the swallow semantics in one place.
    """
    logger.emit_event(_LOG_EVENT_TYPE, _scan_payload(report))


def _rewrite_last_signature(chain: ForwardHashChain, signed: AuditEntry) -> None:
    """Replace the last JSONL line so the persisted entry carries the sig.

    ``ForwardHashChain.append`` writes ``signature=""`` because the chain
    hash is computed over ``payload`` (not over ``signature``). Patching
    the last row in place therefore keeps the chain valid while persisting
    the signature beside the row that signed it.

    Lifted verbatim from ``shared.audit.logger.AuditLogger._rewrite_last_signature``;
    the seal path needs the same behavior without the swallow.
    """
    path = chain.path
    lines = path.read_text().splitlines()
    if not lines:
        return
    lines[-1] = signed.model_dump_json()
    path.write_text("\n".join(lines) + "\n")


def seal_scan_run(
    report: WorkspaceSignalReport,
    *,
    signer: Signer,
    chain: ForwardHashChain,
) -> AuditEntry:
    """Integrity-critical seal — both chain and signer propagate failures.

    Order matters: ``chain.append`` must happen first so the signature
    binds to a real chain index. If ``chain.append`` raises (e.g. the
    chain file is corrupted, JSONL unparseable → ``ChainIntegrityError``),
    propagate. If ``Signer.sign`` raises (key missing, crypto failure),
    also propagate. We do NOT catch either; that's V-CODE-402 / orchestrator
    concern, not this primitive's.
    """
    entry = chain.append(_scan_payload(report) | {"event_type": _SEAL_EVENT_TYPE})
    signature = signer.sign(entry.model_dump_json().encode())
    signed = entry.model_copy(update={"signature": signature})
    _rewrite_last_signature(chain, signed)
    return signed


__all__ = [
    "log_scan_run",
    "seal_scan_run",
]

"""Swallowing audit logger — combines ``ForwardHashChain`` + ``Signer``.

Per FINAL_DECISIONS.md §1.5: this is the ONE piece of audit machinery that
swallows exceptions. A failing logger must never crash a clinical tool call.
Swallowed errors surface via structlog so dev sees what was lost; in prod
the loss is silent but the chain stays writable for the next event.

This is intentionally separate from ``ForwardHashChain.append`` /
``Signer.sign``, which are verification primitives and must propagate.
"""

from __future__ import annotations

from typing import Any

import structlog

from shared.audit.certificates import Signer
from shared.audit.forward_chain import ForwardHashChain
from shared.types import AuditEntry

_log = structlog.get_logger(__name__)


class AuditLogger:
    """Wraps the chain + signer with try/except-pass semantics."""

    def __init__(self, *, chain: ForwardHashChain, signer: Signer) -> None:
        self._chain = chain
        self._signer = signer

    def emit_event(
        self, event_type: str, payload: dict[str, Any]
    ) -> AuditEntry | None:
        """Append a signed audit event. Returns the entry on success,
        ``None`` on swallowed failure.

        The body is wrapped in ``try / except Exception: pass`` per the hard
        guardrail. Anything that escapes is a programmer error in the logger
        itself, not in the chain or signer.
        """
        try:
            envelope: dict[str, Any] = {
                "event_type": event_type,
                "data": payload,
            }
            entry = self._chain.append(envelope)
            signature = self._signer.sign(entry.model_dump_json().encode())
            # AuditEntry is frozen — return a copy with the signature filled in.
            signed = entry.model_copy(update={"signature": signature})
            self._rewrite_last_signature(signed)
            return signed
        except Exception as exc:  # noqa: BLE001 — load-bearing swallow
            _log.warning(
                "audit.swallowed",
                event_type=event_type,
                error=str(exc),
                error_type=type(exc).__name__,
            )
            return None

    # ----------------------------------------------------------------- impl
    def _rewrite_last_signature(self, signed: AuditEntry) -> None:
        """Replace the last JSONL line so the persisted entry carries the sig.

        ``ForwardHashChain.append`` writes ``signature=""``; we patch the
        last row in place so the chain hash stays valid (it is computed over
        ``payload``, not ``signature``).
        """
        path = self._chain.path
        lines = path.read_text().splitlines()
        if not lines:
            return
        lines[-1] = signed.model_dump_json()
        path.write_text("\n".join(lines) + "\n")

"""Lumen forward-hash audit chain + ed25519 signing.

Public surface for `shared/audit/` (CODE-005). The primitives are split
across four modules — see `shared/INTERFACE_CONTRACTS.md` for the contract.

Safety summary (FINAL_DECISIONS.md §1.5):

* ``ForwardHashChain.append`` / ``ForwardHashChain.verify``: propagate.
* ``Signer.__init__`` / ``Signer.sign``: propagate.
* ``AuditLogger.emit_event``: swallows everything; logs via structlog.
"""

from shared.audit.certificates import (
    Signer,
    compose_provenance,
    verify_signature,
)
from shared.audit.forward_chain import (
    ChainIntegrityError,
    ForwardHashChain,
)
from shared.audit.keys import (
    gen_keypair,
    load_private_key,
    load_private_key_pem,
    load_public_key,
)
from shared.audit.logger import AuditLogger

__all__ = [
    "AuditLogger",
    "ChainIntegrityError",
    "ForwardHashChain",
    "Signer",
    "compose_provenance",
    "gen_keypair",
    "load_private_key",
    "load_private_key_pem",
    "load_public_key",
    "verify_signature",
]

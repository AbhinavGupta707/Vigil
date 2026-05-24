"""ed25519 Signer + FHIR R4 Provenance certificate emitter.

Per LUMEN_SPEC.md §5.1 ``emit_proof_certificate`` and FINAL_DECISIONS.md §1.4:
the headline "audit-grade" signal we ship to judges is a signed FHIR
Provenance that bundles the verdict, recommendation, proof tree, and the
chain index of the audit-log entry into one resource.

Safety semantics (FINAL_DECISIONS.md §1.5):

* ``Signer.__init__`` raises ``FileNotFoundError``/``OSError``/``ValueError``
  on key-load failure.
* ``Signer.sign`` propagates any cryptographic failure.

The swallowing logger (``shared.audit.logger.AuditLogger``) is a separate
primitive that may catch these; the signing primitive itself never does.
"""

from __future__ import annotations

import base64
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from shared.audit.keys import load_private_key, load_private_key_pem

# FHIR signature-type code for ed25519 (per HL7 standard signature-type
# value-set; falls back on the algorithm name for downstream readers).
_ED25519_SIG_TYPE_SYSTEM = "urn:iso-astm:E1762-95:2013"
_ED25519_SIG_TYPE_CODE = "1.2.840.10065.1.12.1.5"  # "Source Signature"
_ED25519_SIG_TYPE_DISPLAY = "ed25519"

_SIGNING_KEY_ENV = "LUMEN_SIGNING_KEY_PATH"


class Signer:
    """Loads an ed25519 private key and signs arbitrary byte messages.

    If ``private_key_path`` is omitted, the key path is read from the
    ``LUMEN_SIGNING_KEY_PATH`` environment variable. Both load failure modes
    propagate; the swallowing logger handles them.
    """

    def __init__(self, private_key_path: Path | str | None = None) -> None:
        if private_key_path is None:
            private_key_path = os.environ[_SIGNING_KEY_ENV]
        if isinstance(private_key_path, str) and _looks_like_private_pem(
            private_key_path
        ):
            pem = private_key_path.replace("\\n", "\n").encode()
            self._key = load_private_key_pem(pem, source="inline PEM")
        else:
            self._key = load_private_key(Path(private_key_path))

    def sign(self, message: bytes) -> str:
        sig = self._key.sign(message)
        return base64.b64encode(sig).decode()


def _looks_like_private_pem(value: str) -> bool:
    return "-----BEGIN" in value and "PRIVATE KEY-----" in value


def verify_signature(
    public_key: Ed25519PublicKey,
    message: bytes,
    signature_b64: str,
) -> bool:
    """Module-level signature verifier. Returns False on mismatch."""
    try:
        public_key.verify(base64.b64decode(signature_b64), message)
    except InvalidSignature:
        return False
    return True


def compose_provenance(
    *,
    verification_id: str,
    patient_id: str,
    verdict: str,
    recommendation: dict[str, Any],
    proof_tree: str | None,
    signer: Signer,
    chain_index: int,
) -> dict[str, Any]:
    """Emit a FHIR R4 Provenance with the signed proof tree as an attachment.

    The resource is returned as a plain dict ready for ``Bundle.entry.resource``
    composition by CODE-501 (`compose_lumen_brief`). The resource id is a v4
    UUID (HAPI invariant — see memory `feedback_fhir_uuid_spec`).
    """
    proof_bytes = (proof_tree or "").encode()
    signature_b64 = signer.sign(proof_bytes)
    now_iso = datetime.now(timezone.utc).isoformat()

    extensions: list[dict[str, Any]] = [
        {
            "url": "urn:lumen:audit-chain-index",
            "valueInteger": chain_index,
        },
        {
            "url": "urn:lumen:verdict",
            "valueString": verdict,
        },
        {
            "url": "urn:lumen:recommendation",
            "valueString": _safe_json(recommendation),
        },
    ]

    if proof_tree is not None:
        extensions.append(
            {
                "url": "urn:lumen:proof-tree",
                "valueAttachment": {
                    "contentType": "text/plain",
                    "data": base64.b64encode(proof_bytes).decode(),
                    "title": "z3 proof tree",
                },
            }
        )

    return {
        "resourceType": "Provenance",
        "id": str(uuid4()),
        "target": [
            {"reference": f"Patient/{patient_id}"},
            {"reference": f"urn:lumen:verification/{verification_id}"},
        ],
        "recorded": now_iso,
        "agent": [
            {
                "type": {
                    "coding": [
                        {
                            "system": "http://terminology.hl7.org/CodeSystem/provenance-participant-type",
                            "code": "author",
                            "display": "Lumen verifier",
                        }
                    ]
                },
                "who": {"display": "Lumen"},
            }
        ],
        "signature": [
            {
                "type": [
                    {
                        "system": _ED25519_SIG_TYPE_SYSTEM,
                        "code": _ED25519_SIG_TYPE_CODE,
                        "display": _ED25519_SIG_TYPE_DISPLAY,
                    }
                ],
                "when": now_iso,
                "who": {"display": "Lumen"},
                "data": signature_b64,
                "sigFormat": "application/ed25519",
            }
        ],
        "extension": extensions,
    }


def _safe_json(payload: dict[str, Any]) -> str:
    """Canonical-JSON-encoded copy of the recommendation for the extension.

    Lossy on purpose: the full Recommendation lives in the audit chain
    payload; this is the human-readable summary that travels with the
    Provenance.
    """
    import json as _json

    return _json.dumps(payload, sort_keys=True, separators=(",", ":"))

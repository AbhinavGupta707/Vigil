"""CODE-005 acceptance — FHIR R4 Provenance certificate emitter.

Pinned to LUMEN_SPEC.md §5.1 ``emit_proof_certificate``: a Provenance with the
signed proof tree as an attachment and the forward-hash-chain index in
``extension``. Resource ``id`` is a v4 UUID per the HAPI urn:uuid invariant.
"""

from __future__ import annotations

import base64
from pathlib import Path
from uuid import UUID

import pytest

from shared.audit import Signer, compose_provenance, gen_keypair
from shared.audit.certificates import verify_signature
from shared.audit.keys import load_public_key


@pytest.fixture()
def signer_and_pubkey(tmp_path: Path) -> tuple[Signer, object]:
    priv_path, pub_path = gen_keypair(tmp_path)
    return Signer(priv_path), load_public_key(pub_path)


def _recommendation_stub() -> dict[str, object]:
    return {
        "action": "REDUCE_DOSE",
        "drug": "metformin",
        "rationale": "eGFR 38 — NICE NG28 §1.13.3",
    }


def test_compose_provenance_returns_fhir_r4_provenance(
    signer_and_pubkey: tuple[Signer, object],
) -> None:
    signer, _ = signer_and_pubkey
    prov = compose_provenance(
        verification_id="11111111-1111-4111-8111-111111111111",
        patient_id="patient-001",
        verdict="PROVEN_SAFE",
        recommendation=_recommendation_stub(),
        proof_tree="(theorem T1 (and ...))",
        signer=signer,
        chain_index=7,
    )

    assert prov["resourceType"] == "Provenance"
    # id must be a parseable v4 UUID (HAPI invariant)
    parsed = UUID(str(prov["id"]))
    assert parsed.version == 4
    assert "target" in prov and isinstance(prov["target"], list)
    assert "recorded" in prov
    assert "agent" in prov


def test_provenance_attachment_carries_signed_proof_tree(
    signer_and_pubkey: tuple[Signer, object],
) -> None:
    signer, public_key = signer_and_pubkey
    proof_tree = "(theorem NG28-1.13.3 (=> (< eGFR 30) (not (rx metformin))))"
    prov = compose_provenance(
        verification_id="22222222-2222-4222-8222-222222222222",
        patient_id="patient-002",
        verdict="PROVEN_UNSAFE",
        recommendation=_recommendation_stub(),
        proof_tree=proof_tree,
        signer=signer,
        chain_index=12,
    )

    # Attachment: base64 of the proof tree text.
    sigs = prov["signature"]
    assert isinstance(sigs, list) and len(sigs) == 1
    sig_entry = sigs[0]
    sig_b64 = sig_entry["data"]
    assert isinstance(sig_b64, str) and len(sig_b64) > 0

    # The signed bytes are documented as the proof_tree bytes; verify with pub key.
    assert verify_signature(public_key, proof_tree.encode(), sig_b64) is True

    # Inline attachment carries the proof tree itself.
    attachments = prov.get("extension", [])
    proof_attach = next(
        (e for e in attachments if e.get("url") == "urn:lumen:proof-tree"),
        None,
    )
    assert proof_attach is not None
    attached = proof_attach["valueAttachment"]
    assert attached["contentType"] == "text/plain"
    assert base64.b64decode(attached["data"]).decode() == proof_tree


def test_provenance_extension_records_chain_index(
    signer_and_pubkey: tuple[Signer, object],
) -> None:
    signer, _ = signer_and_pubkey
    prov = compose_provenance(
        verification_id="33333333-3333-4333-8333-333333333333",
        patient_id="patient-003",
        verdict="UNDETERMINED",
        recommendation=_recommendation_stub(),
        proof_tree=None,
        signer=signer,
        chain_index=42,
    )
    exts = prov["extension"]
    chain_ext = next(
        (e for e in exts if e.get("url") == "urn:lumen:audit-chain-index"),
        None,
    )
    assert chain_ext is not None
    assert chain_ext["valueInteger"] == 42


def test_provenance_target_references_verification(
    signer_and_pubkey: tuple[Signer, object],
) -> None:
    signer, _ = signer_and_pubkey
    prov = compose_provenance(
        verification_id="44444444-4444-4444-8444-444444444444",
        patient_id="patient-004",
        verdict="PROVEN_SAFE",
        recommendation=_recommendation_stub(),
        proof_tree="(...)",
        signer=signer,
        chain_index=0,
    )
    refs = [t["reference"] for t in prov["target"]]
    assert any("patient-004" in r for r in refs)
    assert any("44444444-4444-4444-8444-444444444444" in r for r in refs)


def test_signature_algorithm_recorded_as_ed25519(
    signer_and_pubkey: tuple[Signer, object],
) -> None:
    signer, _ = signer_and_pubkey
    prov = compose_provenance(
        verification_id="55555555-5555-4555-8555-555555555555",
        patient_id="patient-005",
        verdict="PROVEN_SAFE",
        recommendation=_recommendation_stub(),
        proof_tree="(...)",
        signer=signer,
        chain_index=1,
    )
    sig_entry = prov["signature"][0]
    sig_type_codes = [c["code"] for c in sig_entry["type"]]
    assert any("ed25519" in code.lower() or "1.2.840.10065" in code for code in sig_type_codes)

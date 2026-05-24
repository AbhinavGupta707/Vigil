"""CODE-005 acceptance — ed25519 Signer + key management.

Signer is a verification primitive: ``__init__`` and ``sign`` MUST raise on
failure (FINAL_DECISIONS.md §1.5). No swallowing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from shared.audit import Signer, gen_keypair
from shared.audit.certificates import verify_signature
from shared.audit.keys import load_private_key, load_private_key_pem, load_public_key


def test_gen_keypair_writes_parseable_pem_files(tmp_path: Path) -> None:
    priv_path, pub_path = gen_keypair(tmp_path)

    assert priv_path.exists()
    assert pub_path.exists()
    assert b"BEGIN PRIVATE KEY" in priv_path.read_bytes()
    assert b"BEGIN PUBLIC KEY" in pub_path.read_bytes()

    priv = load_private_key(priv_path)
    pub = load_public_key(pub_path)
    assert priv is not None
    assert pub is not None


def test_signer_signs_and_verifies_round_trip(tmp_path: Path) -> None:
    priv_path, pub_path = gen_keypair(tmp_path)
    signer = Signer(priv_path)
    public_key = load_public_key(pub_path)

    sig_b64 = signer.sign(b"hello lumen")
    assert isinstance(sig_b64, str)
    assert len(sig_b64) > 0

    assert verify_signature(public_key, b"hello lumen", sig_b64) is True
    assert verify_signature(public_key, b"tampered", sig_b64) is False


def test_signer_accepts_inline_private_pem_for_fly_secret(
    tmp_path: Path,
) -> None:
    priv_path, pub_path = gen_keypair(tmp_path)
    signer = Signer(priv_path.read_text(encoding="utf-8"))
    public_key = load_public_key(pub_path)

    sig_b64 = signer.sign(b"fly-secret-msg")
    assert verify_signature(public_key, b"fly-secret-msg", sig_b64) is True


def test_load_private_key_pem_parses_private_key_bytes(tmp_path: Path) -> None:
    priv_path, _ = gen_keypair(tmp_path)
    key = load_private_key_pem(priv_path.read_bytes())
    assert key is not None


def test_signer_raises_on_missing_key_file(tmp_path: Path) -> None:
    with pytest.raises((FileNotFoundError, OSError)):
        Signer(tmp_path / "nonexistent.pem")


def test_signer_raises_on_wrong_format(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pem"
    bad.write_text("not a real PEM key\n")
    with pytest.raises(ValueError):
        Signer(bad)


def test_load_public_key_raises_on_missing(tmp_path: Path) -> None:
    with pytest.raises((FileNotFoundError, OSError)):
        load_public_key(tmp_path / "missing.pem")


def test_load_public_key_raises_on_wrong_format(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pem"
    bad.write_text("garbage")
    with pytest.raises(ValueError):
        load_public_key(bad)


def test_signer_reads_env_var_when_path_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    priv_path, _ = gen_keypair(tmp_path)
    monkeypatch.setenv("LUMEN_SIGNING_KEY_PATH", str(priv_path))
    signer = Signer()
    sig = signer.sign(b"env-key-msg")
    assert isinstance(sig, str) and len(sig) > 0


def test_signer_raises_when_no_path_and_no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LUMEN_SIGNING_KEY_PATH", raising=False)
    with pytest.raises(KeyError):
        Signer()

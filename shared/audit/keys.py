"""ed25519 keypair generation + PEM load helpers.

PKCS8 for private keys, SubjectPublicKeyInfo for public keys (the standard
formats the ``cryptography`` library round-trips). All loaders raise on
missing or malformed input — they are verification primitives.
"""

from __future__ import annotations

from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

_PRIVATE_FILENAME = "lumen_signing_key.pem"
_PUBLIC_FILENAME = "lumen_signing_pub.pem"


def gen_keypair(out_dir: Path) -> tuple[Path, Path]:
    """Generate an ed25519 keypair under ``out_dir``.

    Returns ``(private_path, public_path)``. The OS write may raise
    (``OSError``, ``PermissionError`` etc.); we let that propagate.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    priv = Ed25519PrivateKey.generate()

    private_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    private_path = out_dir / _PRIVATE_FILENAME
    public_path = out_dir / _PUBLIC_FILENAME
    private_path.write_bytes(private_pem)
    public_path.write_bytes(public_pem)
    return private_path, public_path


def load_private_key(path: Path) -> Ed25519PrivateKey:
    raw = path.read_bytes()
    return load_private_key_pem(raw, source=str(path))


def load_private_key_pem(
    raw: bytes,
    *,
    source: str = "<pem>",
) -> Ed25519PrivateKey:
    """Load a PEM-encoded ed25519 private key from bytes.

    Fly.io secrets are exposed as environment variables, not mounted files.
    Keeping this parser separate lets callers accept either a path or PEM
    content while preserving the same wrong-format failure semantics.
    """
    key = serialization.load_pem_private_key(raw, password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError(
            f"expected an ed25519 private key, got {type(key).__name__} at {source}"
        )
    return key


def load_public_key(path: Path) -> Ed25519PublicKey:
    raw = path.read_bytes()
    key = serialization.load_pem_public_key(raw)
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError(
            f"expected an ed25519 public key, got {type(key).__name__} at {path}"
        )
    return key

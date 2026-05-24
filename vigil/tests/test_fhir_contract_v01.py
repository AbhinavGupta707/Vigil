"""shared/fhir/ v0.1 contract preservation tests.

This file is the cross-product contract enforcement gate. The v0.1 surface
was pinned in shared/INTERFACE_CONTRACTS.md (decision log 2026-05-10) from
Vigil's V-CODE-101 stub at commit 15e9530. CODE-003 ships the canonical
v0.2 implementation, and v0.2 MUST be strictly additive: every v0.1 symbol
must remain importable with byte-equivalent semantics so Vigil's cohort
builder can drop its stub without changing a line of import code.

If a test in this file fails, you have a breaking change. Talk to the
Lumen and Vigil orchestrators before touching the surface.
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest


def test_fhir_client_importable_from_shared_fhir() -> None:
    """`from shared.fhir import FhirClient` works."""
    from shared.fhir import FhirClient  # noqa: F401


def test_default_constants_importable() -> None:
    """The four DEFAULT_* operational constants are exported by `shared.fhir`."""
    import shared.fhir as fhir

    assert fhir.DEFAULT_MIN_REQUEST_DELAY_S == 0.1
    assert fhir.DEFAULT_MAX_RETRIES == 3
    assert fhir.DEFAULT_TIMEOUT_S == 10.0
    assert isinstance(fhir.DEFAULT_USER_AGENT, str)
    assert fhir.DEFAULT_USER_AGENT  # non-empty


def test_fhir_client_init_signature_matches_v01_contract() -> None:
    """FhirClient.__init__ must accept the pinned kwargs by name with the
    pinned defaults. Adding kwargs is OK; removing/renaming any of these
    breaks Vigil's V-CODE-101 cohort builder.
    """
    from shared.fhir import FhirClient

    sig = inspect.signature(FhirClient.__init__)
    params = sig.parameters

    # Positional-or-keyword: base_url (required, no default).
    assert "base_url" in params, "FhirClient.__init__ must accept base_url"
    assert params["base_url"].default is inspect.Parameter.empty

    # Keyword-only kwargs with pinned defaults.
    pinned_defaults = {
        "bearer_token": None,
        "min_delay_s": 0.1,
        "max_retries": 3,
        "timeout_s": 10.0,
        "transport": None,
    }
    for name, expected_default in pinned_defaults.items():
        assert name in params, f"FhirClient.__init__ missing pinned kwarg: {name}"
        param = params[name]
        assert param.default == expected_default, (
            f"FhirClient.__init__({name}=...) default drifted from v0.1 contract: "
            f"got {param.default!r}, expected {expected_default!r}"
        )


def test_fhir_client_has_get_iter_search_request_count() -> None:
    """Read-side surface symbols exist on the class."""
    from shared.fhir import FhirClient

    assert hasattr(FhirClient, "get"), "FhirClient.get missing"
    assert hasattr(FhirClient, "iter_search"), "FhirClient.iter_search missing"

    client = FhirClient("https://example.org/fhir")
    assert hasattr(client, "request_count"), "FhirClient.request_count missing"
    assert isinstance(client.request_count, int)
    assert client.request_count == 0


def test_get_signature_accepts_path_and_optional_params() -> None:
    """`await client.get(path, params=None) -> dict[str, Any]`."""
    from shared.fhir import FhirClient

    sig = inspect.signature(FhirClient.get)
    params = sig.parameters
    assert "path" in params
    assert "params" in params
    assert params["params"].default is None


def test_iter_search_signature_accepts_rtype_and_params() -> None:
    """`async def iter_search(self, rtype, params)`."""
    from shared.fhir import FhirClient

    sig = inspect.signature(FhirClient.iter_search)
    params = sig.parameters
    assert "rtype" in params
    assert "params" in params


def test_fhir_client_get_is_coroutine_function() -> None:
    """The v0.1 surface is async; this guards against an accidental sync rewrite."""
    from shared.fhir import FhirClient

    assert inspect.iscoroutinefunction(FhirClient.get), "FhirClient.get must be async"
    assert inspect.isasyncgenfunction(FhirClient.iter_search), (
        "FhirClient.iter_search must be an async generator"
    )


async def test_iter_search_yields_bundle_entries_not_resources() -> None:
    """The v0.1 contract pins `async for entry in client.iter_search(...)`.

    `entry` is the full Bundle entry dict (with `fullUrl`, `resource`, …).
    Callers reach the FHIR resource via `entry["resource"]`. Stripping the
    entry wrapper breaks Vigil's V-CODE-101 cohort builder.
    """
    import httpx

    from shared.fhir import FhirClient

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "resourceType": "Bundle",
                "type": "searchset",
                "entry": [
                    {
                        "fullUrl": "urn:uuid:11111111-1111-4111-8111-111111111111",
                        "resource": {"resourceType": "Patient", "id": "p1"},
                    }
                ],
            },
        )

    client = FhirClient(
        "https://example.org/fhir",
        min_delay_s=0.0,
        transport=httpx.MockTransport(handler),
    )
    seen: list[dict[str, Any]] = []
    async for entry in client.iter_search("Patient", {}):
        seen.append(entry)
    assert len(seen) == 1
    assert "resource" in seen[0], (
        "iter_search must yield the full Bundle entry — Vigil reaches the "
        "resource via entry['resource']."
    )
    assert "fullUrl" in seen[0]
    assert seen[0]["resource"] == {"resourceType": "Patient", "id": "p1"}


def test_no_medsafe_core_fhir_imports_in_active_tree() -> None:
    """After CODE-003 absorption, no active (non-archive) Python file should
    import from `medsafe_core.fhir`. Archive trees are exempt — they are
    snapshot-frozen pre-Lumen references and excluded from packaging, ruff,
    and pytest collection. Updating their imports is a no-op because the
    pre-Lumen FhirClient API is structurally different from v0.1.
    """
    import subprocess
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        ["grep", "-rln", "medsafe_core.fhir", "--include=*.py", "."],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    self_path = "./" + str(Path(__file__).resolve().relative_to(repo_root))
    offenders = [
        line
        for line in proc.stdout.splitlines()
        if line
        and not line.startswith("./archive/")
        # Local-only worktree caches (created by `git worktree add` under
        # ``.claude/worktrees/``) contain snapshots of historical archive
        # paths from before CODE-003. CI doesn't populate this directory.
        and not line.startswith("./.claude/")
        and line != self_path
    ]
    assert not offenders, (
        "Active-tree files still import medsafe_core.fhir (must use shared.fhir):\n"
        + "\n".join(offenders)
    )


@pytest.mark.parametrize(
    "symbol",
    [
        "FhirClient",
        "FHIRContext",
        "TransactionBundle",
        "DEFAULT_MIN_REQUEST_DELAY_S",
        "DEFAULT_MAX_RETRIES",
        "DEFAULT_TIMEOUT_S",
        "DEFAULT_USER_AGENT",
    ],
)
def test_v02_public_symbols_exported(symbol: str) -> None:
    """The combined v0.1 (preserved) + v0.2 (added) public surface."""
    import shared.fhir as fhir

    assert hasattr(fhir, symbol), f"shared.fhir is missing public symbol: {symbol}"

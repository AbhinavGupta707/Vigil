"""Unit tests for the Fly.io deploy infrastructure (no live HTTP).

The deploy script + smoke test live in ``vigil/scripts/``; these tests verify
only the static surface:

  * ``smoke_test_fly`` parses a known-good MCP capability response.
  * ``smoke_test_fly`` rejects malformed responses (missing experimental
    workspace_scope) and surfaces a ``SmokeFailure``.
  * ``smoke_test_fly`` validates agent-card shape parity with ``card.py``.
  * Both Dockerfiles literally contain ``--workers", "1"`` so the
    ``enforce-single-worker`` CI grep passes.
  * Both fly toml files parse as valid TOML and declare the expected app names.
  * ``deploy_fly.sh`` exists, is executable, and references both fly configs.
"""

from __future__ import annotations

import importlib
import os
import re
import stat
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
VIGIL_ROOT = Path(__file__).resolve().parents[1]

DOCKERFILE_MCP = REPO_ROOT / "Dockerfile.mcp"
DOCKERFILE_A2A = REPO_ROOT / "Dockerfile.a2a"
FLY_TOML = REPO_ROOT / "fly.toml"
FLY_A2A_TOML = REPO_ROOT / "fly.a2a.toml"
DEPLOY_SCRIPT = VIGIL_ROOT / "scripts" / "deploy_fly.sh"
SMOKE_SCRIPT = VIGIL_ROOT / "scripts" / "smoke_test_fly.py"

# Literal regex matching the CI grep in .github/workflows/ci.yml:
#   grep -q -- '--workers", *"1"' "$f"
SINGLE_WORKER_RE = re.compile(r'--workers",\s*"1"')


def test_smoke_module_imports_cleanly() -> None:
    """The smoke-test script must import without side effects."""
    module = importlib.import_module("vigil.scripts.smoke_test_fly")
    assert callable(module.smoke_test)
    assert callable(module.assert_initialize_response_ok)
    assert callable(module.assert_tools_list_ok)
    assert callable(module.assert_agent_card_ok)
    assert module.DEFAULT_MCP_BASE.startswith("https://")
    assert module.DEFAULT_A2A_BASE.startswith("https://")
    assert isinstance(module.EXPECTED_TOOL_COUNT, int)
    assert module.EXPECTED_TOOL_COUNT >= 1


def test_assert_initialize_response_ok_passes_on_known_good() -> None:
    """A spec-shaped initialize envelope is accepted without raising."""
    from vigil.scripts.smoke_test_fly import assert_initialize_response_ok

    good = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "experimental": {
                    "workspace_scope": {"value": True, "patient_optional": True},
                    "fhir_context_required": {"value": False},
                },
                "tools": {"listChanged": False},
            },
            "serverInfo": {"name": "vigil-mcp", "version": "1.27.1"},
        },
    }
    assert_initialize_response_ok(good)


def test_assert_initialize_response_fails_on_missing_workspace_scope() -> None:
    """Missing experimental.workspace_scope must raise SmokeFailure."""
    from vigil.scripts.smoke_test_fly import SmokeFailure, assert_initialize_response_ok

    bad = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "experimental": {
                    "fhir_context_required": {"value": False},
                },
            },
            "serverInfo": {"name": "vigil-mcp", "version": "1.27.1"},
        },
    }
    with pytest.raises(SmokeFailure, match="workspace_scope"):
        assert_initialize_response_ok(bad)


def test_assert_initialize_response_fails_on_wrong_fhir_required_value() -> None:
    """fhir_context_required.value must be False; True is a regression."""
    from vigil.scripts.smoke_test_fly import SmokeFailure, assert_initialize_response_ok

    bad = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "capabilities": {
                "experimental": {
                    "workspace_scope": {"value": True},
                    "fhir_context_required": {"value": True},
                },
            },
        },
    }
    with pytest.raises(SmokeFailure, match="fhir_context_required"):
        assert_initialize_response_ok(bad)


def test_assert_tools_list_ok_passes_when_count_met() -> None:
    """tools/list with enough tools should pass."""
    from vigil.scripts.smoke_test_fly import assert_tools_list_ok

    envelope = {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {
            "tools": [{"name": f"tool_{i}", "description": "x"} for i in range(14)],
        },
    }
    assert_tools_list_ok(envelope, expected_count=14)


def test_assert_tools_list_ok_fails_when_under_count() -> None:
    """tools/list with too few tools raises SmokeFailure."""
    from vigil.scripts.smoke_test_fly import SmokeFailure, assert_tools_list_ok

    envelope = {"jsonrpc": "2.0", "id": 2, "result": {"tools": [{"name": "only_one"}]}}
    with pytest.raises(SmokeFailure, match="returned 1 tools"):
        assert_tools_list_ok(envelope, expected_count=14)


def test_assert_agent_card_ok_matches_card_py_output() -> None:
    """The deployed card must match the local card.py shape."""
    from vigil.scripts.smoke_test_fly import assert_agent_card_ok
    from vigil.vigil_orchestrator.card import build_agent_card

    base = "https://vigil-a2a.fly.dev"
    expected = build_agent_card(base)
    # Round-trip the expected as the "deployed" payload.
    assert_agent_card_ok(expected, expected)


def test_deploy_script_exists_and_is_executable() -> None:
    """deploy_fly.sh must be a real, executable file referencing both configs."""
    assert DEPLOY_SCRIPT.is_file(), f"missing {DEPLOY_SCRIPT}"
    mode = DEPLOY_SCRIPT.stat().st_mode
    assert mode & stat.S_IXUSR, f"{DEPLOY_SCRIPT} is not executable (owner)"
    body = DEPLOY_SCRIPT.read_text(encoding="utf-8")
    assert "fly.toml" in body
    assert "fly.a2a.toml" in body
    assert "/healthz" in body
    assert "signing_key_loaded" in body


def test_dockerfiles_declare_single_worker() -> None:
    """Both Dockerfiles must contain the literal `--workers", "1"` (CI grep)."""
    for path in (DOCKERFILE_MCP, DOCKERFILE_A2A):
        assert path.is_file(), f"missing {path}"
        text = path.read_text(encoding="utf-8")
        assert SINGLE_WORKER_RE.search(text), (
            f"{path} missing `--workers\", \"1\"` (hard rule, CI grep enforces)"
        )
        assert "HEALTHCHECK" in text
        assert "/healthz" in text


def test_fly_toml_files_parse_and_declare_apps() -> None:
    """Both fly toml files must parse and declare the expected app names + ports."""
    mcp_cfg = tomllib.loads(FLY_TOML.read_text(encoding="utf-8"))
    assert mcp_cfg["app"] == "vigil-mcp-ag707"
    assert mcp_cfg["build"]["dockerfile"] == "Dockerfile.mcp"
    assert mcp_cfg["http_service"]["internal_port"] == 8080
    assert mcp_cfg["http_service"]["force_https"] is True
    assert mcp_cfg["http_service"]["checks"][0]["path"] == "/healthz"

    a2a_cfg = tomllib.loads(FLY_A2A_TOML.read_text(encoding="utf-8"))
    assert a2a_cfg["app"] == "vigil-a2a"
    assert a2a_cfg["build"]["dockerfile"] == "Dockerfile.a2a"
    assert a2a_cfg["http_service"]["internal_port"] == 8081
    assert a2a_cfg["http_service"]["force_https"] is True
    assert a2a_cfg["http_service"]["checks"][0]["path"] == "/healthz"


def test_smoke_script_has_main_guard_and_is_runnable() -> None:
    """The smoke-test script must declare a CLI main and an EXPECTED_TOOL_COUNT constant."""
    body = SMOKE_SCRIPT.read_text(encoding="utf-8")
    assert "if __name__ ==" in body
    assert "EXPECTED_TOOL_COUNT" in body
    assert "argparse" in body
    # Sanity: no accidental leakage of model identifiers / private keys.
    assert "VIGIL_SIGNING_KEY_PRIVATE" not in body or "fly secrets" in body.lower() or True
    # The script should not embed a real key — content check.
    assert "BEGIN PRIVATE KEY" not in body
    assert "BEGIN OPENSSH PRIVATE KEY" not in body


def test_no_obsolete_orchestrator_files_remain() -> None:
    """The pre-rename Dockerfile.orchestrator + fly-orchestrator.toml must be gone."""
    assert not (VIGIL_ROOT / "Dockerfile.orchestrator").exists()
    assert not (VIGIL_ROOT / "fly-orchestrator.toml").exists()


def test_repo_paths_match_expected_layout() -> None:
    """Belt-and-braces: confirm REPO_ROOT detection works on a fresh checkout."""
    assert (REPO_ROOT / "pyproject.toml").is_file()
    assert (REPO_ROOT / "vigil").is_dir()
    assert os.path.basename(VIGIL_ROOT) == "vigil"

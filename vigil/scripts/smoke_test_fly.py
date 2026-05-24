"""Smoke-test the live Fly.io deploy of vigil-mcp-ag707 + vigil-a2a.

Run after ``bash vigil/scripts/deploy_fly.sh`` succeeds. The script POSTs MCP
JSONRPC envelopes at both ``/`` and ``/mcp`` (the Prompt Opinion platform
routes inconsistently — both must work), GETs the A2A agent card, and asserts
each response conforms to ``VIGIL_SPEC §4`` (MCP capability shape) and the
``card.py`` output shape (A2A).

Exit code 0 means every check passed.

The parsing/assertion helpers (``assert_initialize_response_ok``,
``assert_tools_list_ok``, ``assert_agent_card_ok``) are split out so the unit
test in ``vigil/tests/test_fly_smoke.py`` can exercise them on known-good and
known-bad fixtures without spinning up a server.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_MCP_BASE = "https://vigil-mcp-ag707.fly.dev"
DEFAULT_A2A_BASE = "https://vigil-a2a.fly.dev"

# Expected tool count for the deployed MCP server. Current catalog:
# 3 scan + 5 detect + 2 explain + 3 write + compose_workspace_signal_report.
# Keep this as a lower bound so new tools can land without breaking smoke,
# but never set it above the registry count documented in VIGIL_SPEC.
EXPECTED_TOOL_COUNT = 14

JSONRPC_HEADERS: dict[str, str] = {
    "content-type": "application/json",
    "accept": "application/json, text/event-stream",
}

INITIALIZE_PAYLOAD: dict[str, Any] = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2024-11-05",
        "capabilities": {},
        "clientInfo": {"name": "vigil-fly-smoke", "version": "0.0.0"},
    },
}

TOOLS_LIST_PAYLOAD: dict[str, Any] = {
    "jsonrpc": "2.0",
    "id": 2,
    "method": "tools/list",
    "params": {},
}


class SmokeFailure(Exception):
    """A smoke-test assertion failed. Carries a human-readable reason."""


def _parse_sse_or_json(text: str) -> dict[str, Any]:
    """FastMCP streamable-HTTP returns event-stream framed JSON. Parse either."""
    for raw in text.splitlines():
        if raw.startswith("data:"):
            payload: dict[str, Any] = json.loads(raw[len("data:") :].strip())
            return payload
    parsed: dict[str, Any] = json.loads(text)
    return parsed


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 30.0) -> str:
    body = json.dumps(payload).encode("utf-8")
    req = Request(url, data=body, headers=JSONRPC_HEADERS, method="POST")
    try:
        with urlopen(req, timeout=timeout) as resp:  # noqa: S310 — http(s) only
            raw: bytes = resp.read()
            return raw.decode("utf-8")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SmokeFailure(f"POST {url} -> HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise SmokeFailure(f"POST {url} -> network error: {exc.reason}") from exc


def _http_get_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    req = Request(url, method="GET")
    try:
        with urlopen(req, timeout=timeout) as resp:  # noqa: S310 — http(s) only
            raw: bytes = resp.read()
            parsed: dict[str, Any] = json.loads(raw.decode("utf-8"))
            return parsed
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SmokeFailure(f"GET {url} -> HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise SmokeFailure(f"GET {url} -> network error: {exc.reason}") from exc


def assert_initialize_response_ok(envelope: dict[str, Any]) -> None:
    """Validate an MCP ``initialize`` response conforms to VIGIL_SPEC §4.

    Required structure: ``result.capabilities.experimental.workspace_scope.value == True``
    and ``result.capabilities.experimental.fhir_context_required.value == False``.
    Anything else raises ``SmokeFailure`` with a precise reason.
    """
    if "result" not in envelope:
        raise SmokeFailure(f"initialize envelope missing 'result' key: {envelope}")
    result = envelope["result"]
    caps = result.get("capabilities")
    if not isinstance(caps, dict):
        raise SmokeFailure(f"initialize result missing 'capabilities' dict: {result}")
    experimental = caps.get("experimental")
    if not isinstance(experimental, dict):
        raise SmokeFailure(
            f"initialize capabilities missing 'experimental' dict: {caps}"
        )
    if "workspace_scope" not in experimental:
        raise SmokeFailure(
            f"initialize experimental missing 'workspace_scope': {experimental}"
        )
    if "fhir_context_required" not in experimental:
        raise SmokeFailure(
            f"initialize experimental missing 'fhir_context_required': {experimental}"
        )
    ws = experimental["workspace_scope"]
    fc = experimental["fhir_context_required"]
    if not isinstance(ws, dict) or ws.get("value") is not True:
        raise SmokeFailure(f"workspace_scope.value must be True: {ws}")
    if not isinstance(fc, dict) or fc.get("value") is not False:
        raise SmokeFailure(f"fhir_context_required.value must be False: {fc}")


def assert_tools_list_ok(envelope: dict[str, Any], expected_count: int) -> None:
    """Validate a ``tools/list`` response carries at least ``expected_count`` tools."""
    if "result" not in envelope:
        raise SmokeFailure(f"tools/list envelope missing 'result' key: {envelope}")
    tools = envelope["result"].get("tools")
    if not isinstance(tools, list):
        raise SmokeFailure(f"tools/list result.tools is not a list: {envelope['result']}")
    if len(tools) < expected_count:
        names = sorted(t.get("name", "<unnamed>") for t in tools if isinstance(t, dict))
        raise SmokeFailure(
            f"tools/list returned {len(tools)} tools (want >= {expected_count}); "
            f"got: {names}"
        )


def assert_agent_card_ok(card: dict[str, Any], expected_card: dict[str, Any]) -> None:
    """Validate the deployed agent card matches the ``card.py`` output shape.

    Compares the structural keys + skill ids; the deployed ``url`` may differ
    from the local fixture, so it is not asserted equal — only that it is a
    non-empty string.
    """
    for key in (
        "name",
        "description",
        "version",
        "protocolVersion",
        "supportedInterfaces",
        "capabilities",
        "skills",
    ):
        if key not in card:
            raise SmokeFailure(f"agent card missing required key '{key}': {sorted(card)}")
    if not isinstance(card.get("url"), str) or not card["url"].startswith(("http://", "https://")):
        raise SmokeFailure(f"agent card 'url' must be an http(s) URL: {card.get('url')}")

    expected_skill_ids = sorted(s["id"] for s in expected_card["skills"])
    actual_skill_ids = sorted(s["id"] for s in card["skills"])
    if expected_skill_ids != actual_skill_ids:
        raise SmokeFailure(
            f"agent card skills mismatch: expected={expected_skill_ids} "
            f"actual={actual_skill_ids}"
        )

    expected_ifaces = sorted(i["protocolBinding"] for i in expected_card["supportedInterfaces"])
    actual_ifaces = sorted(i["protocolBinding"] for i in card["supportedInterfaces"])
    if expected_ifaces != actual_ifaces:
        raise SmokeFailure(
            f"agent card supportedInterfaces mismatch: "
            f"expected={expected_ifaces} actual={actual_ifaces}"
        )


def smoke_test(
    mcp_base: str = DEFAULT_MCP_BASE,
    a2a_base: str = DEFAULT_A2A_BASE,
    expected_tool_count: int = EXPECTED_TOOL_COUNT,
) -> None:
    """Run the full smoke battery. Raises ``SmokeFailure`` on first failure."""
    from vigil.vigil_orchestrator.card import build_agent_card  # noqa: PLC0415

    for path in ("/", "/mcp"):
        url = f"{mcp_base.rstrip('/')}{path}"
        init_resp = _parse_sse_or_json(_http_post_json(url, INITIALIZE_PAYLOAD))
        assert_initialize_response_ok(init_resp)
        list_resp = _parse_sse_or_json(_http_post_json(url, TOOLS_LIST_PAYLOAD))
        assert_tools_list_ok(list_resp, expected_tool_count)
        print(f"OK  {url}  initialize + tools/list ({expected_tool_count}+ tools)")

    card_url = f"{a2a_base.rstrip('/')}/.well-known/agent-card.json"
    card = _http_get_json(card_url)
    expected_card = build_agent_card(a2a_base.rstrip("/"))
    assert_agent_card_ok(card, expected_card)
    print(f"OK  {card_url}  agent card matches card.py output")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Vigil Fly.io smoke test.")
    parser.add_argument(
        "--mcp-base",
        default=os.environ.get("VIGIL_MCP_BASE", DEFAULT_MCP_BASE),
        help="Base URL of the deployed vigil-mcp-ag707 app.",
    )
    parser.add_argument(
        "--a2a-base",
        default=os.environ.get("VIGIL_A2A_BASE", DEFAULT_A2A_BASE),
        help="Base URL of the deployed vigil-a2a app.",
    )
    parser.add_argument(
        "--expected-tools",
        type=int,
        default=int(os.environ.get("VIGIL_EXPECTED_TOOLS", EXPECTED_TOOL_COUNT)),
        help="Minimum number of MCP tools the deployed server must advertise.",
    )
    args = parser.parse_args(argv)
    try:
        smoke_test(args.mcp_base, args.a2a_base, args.expected_tools)
    except SmokeFailure as exc:
        print(f"FAIL  {exc}", file=sys.stderr)
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Tests for shared/llm/client.py — litellm wrapper + bounded tool-use loop.

Acceptance gates per LUMEN_IMPLEMENTATION_PLAN.md §3.0 CODE-004:

  1. `complete(messages)` works with `GEMINI_API_KEY` (mocked — no real API).
  2. `LITELLM_PROVIDER=anthropic LITELLM_MODEL=claude-sonnet-4-6` env swap
     does not require code changes (selection wired through env).
  3. `complete_with_tools` with a mock LLM that always returns tool calls
     terminates at exactly `max_iterations` (default 10).

Tests do NOT hit the real LLM API. `litellm.completion` is patched.
"""

from __future__ import annotations

import importlib
import types
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fake_text_response(text: str) -> MagicMock:
    """Build a litellm-shaped response carrying a single text choice."""
    msg = MagicMock()
    msg.content = text
    msg.tool_calls = None
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def _fake_tool_call_response(name: str = "noop", call_id: str = "call_1") -> MagicMock:
    """Build a litellm-shaped response carrying one tool-call request."""
    fn = MagicMock()
    fn.name = name
    fn.arguments = "{}"
    tool_call = MagicMock()
    tool_call.id = call_id
    tool_call.type = "function"
    tool_call.function = fn
    msg = MagicMock()
    msg.content = None
    msg.tool_calls = [tool_call]
    # litellm message objects expose model_dump for round-tripping into the
    # next request payload; the wrapper relies on this.
    msg.model_dump = MagicMock(
        return_value={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": "{}"},
                }
            ],
        }
    )
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------


def test_default_provider_and_model_pinned_to_spec() -> None:
    """LUMEN_SPEC.md §11 default LLM is `gemini/gemini-2.5-flash`."""
    from shared.llm import client as llm

    assert llm.DEFAULT_PROVIDER == "gemini"
    assert llm.DEFAULT_MODEL == "gemini/gemini-2.5-flash"


def test_public_exports() -> None:
    """`shared.llm` exposes the public surface promised in INTERFACE_CONTRACTS."""
    import shared.llm as pkg

    for name in ("complete", "complete_with_tools", "DEFAULT_PROVIDER", "DEFAULT_MODEL"):
        assert hasattr(pkg, name), f"shared.llm missing public export: {name}"


# ---------------------------------------------------------------------------
# `complete()` — thin litellm wrapper
# ---------------------------------------------------------------------------


def test_complete_returns_assistant_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """`complete` returns the assistant message text from the litellm response."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    monkeypatch.delenv("LITELLM_PROVIDER", raising=False)
    monkeypatch.delenv("LITELLM_MODEL", raising=False)

    from shared.llm import client as llm

    with patch("litellm.completion", return_value=_fake_text_response("hello")) as mocked:
        out = llm.complete([{"role": "user", "content": "hi"}])

    assert out == "hello"
    mocked.assert_called_once()
    kwargs = mocked.call_args.kwargs
    # Default model is the spec default.
    assert kwargs["model"] == "gemini/gemini-2.5-flash"
    assert kwargs["messages"] == [{"role": "user", "content": "hi"}]


def test_complete_explicit_model_overrides_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit `model=` argument wins over the env default."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")

    from shared.llm import client as llm

    with patch("litellm.completion", return_value=_fake_text_response("ok")) as mocked:
        llm.complete([{"role": "user", "content": "hi"}], model="anthropic/claude-sonnet-4-6")

    assert mocked.call_args.kwargs["model"] == "anthropic/claude-sonnet-4-6"


def test_provider_and_model_env_swap_requires_no_code_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`LITELLM_PROVIDER=anthropic LITELLM_MODEL=claude-sonnet-4-6` env swap works."""
    monkeypatch.setenv("LITELLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LITELLM_MODEL", "claude-sonnet-4-6")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-test")

    # Re-import to pick up env at module-load time IF the implementation reads
    # env eagerly. Implementation MUST tolerate either lazy or eager env reads.
    import shared.llm.client as llm
    importlib.reload(llm)

    with patch("litellm.completion", return_value=_fake_text_response("ok")) as mocked:
        llm.complete([{"role": "user", "content": "hi"}])

    sent_model = mocked.call_args.kwargs["model"]
    # The env-resolved model is "anthropic/claude-sonnet-4-6" (provider/model).
    assert sent_model == "anthropic/claude-sonnet-4-6"


def test_provider_qualified_litellm_model_passes_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A LITELLM_MODEL already containing `<provider>/` is used verbatim."""
    monkeypatch.setenv("LITELLM_MODEL", "openai/gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key-for-test")

    from shared.llm import client as llm

    with patch("litellm.completion", return_value=_fake_text_response("ok")) as mocked:
        llm.complete([{"role": "user", "content": "hi"}])

    assert mocked.call_args.kwargs["model"] == "openai/gpt-4o-mini"


def test_complete_passes_max_tokens_when_provided(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    from shared.llm import client as llm

    with patch("litellm.completion", return_value=_fake_text_response("ok")) as mocked:
        llm.complete([{"role": "user", "content": "hi"}], max_tokens=64)

    assert mocked.call_args.kwargs.get("max_tokens") == 64


def test_complete_forwards_extra_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    from shared.llm import client as llm

    with patch("litellm.completion", return_value=_fake_text_response("ok")) as mocked:
        llm.complete([{"role": "user", "content": "hi"}], temperature=0.0)

    assert mocked.call_args.kwargs.get("temperature") == 0.0


def test_complete_returns_empty_string_when_content_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the provider returns a null content (some providers do), surface ""."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    from shared.llm import client as llm

    msg = MagicMock()
    msg.content = None
    msg.tool_calls = None
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]

    with patch("litellm.completion", return_value=resp):
        out = llm.complete([{"role": "user", "content": "hi"}])

    assert out == ""


# ---------------------------------------------------------------------------
# `complete_with_tools()` — bounded loop
# ---------------------------------------------------------------------------


def test_complete_with_tools_terminates_at_iteration_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mock LLM that always returns tool calls must terminate at max_iterations."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    from shared.llm import client as llm

    # litellm.completion always returns "please call my tool".
    with patch(
        "litellm.completion",
        side_effect=lambda **kwargs: _fake_tool_call_response(),
    ) as mocked:
        result = llm.complete_with_tools(
            messages=[{"role": "user", "content": "loop forever"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "noop",
                        "description": "does nothing",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            max_iterations=10,
        )

    assert mocked.call_count == 10, (
        f"litellm.completion called {mocked.call_count} times; expected exactly 10"
    )
    assert result.iterations == 10
    assert result.terminated_at_cap is True


def test_complete_with_tools_default_cap_is_ten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default `max_iterations` is 10 per the po-community-a2a pattern."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    from shared.llm import client as llm

    with patch(
        "litellm.completion",
        side_effect=lambda **kwargs: _fake_tool_call_response(),
    ) as mocked:
        result = llm.complete_with_tools(
            messages=[{"role": "user", "content": "loop"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "noop",
                        "description": "does nothing",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        )

    assert mocked.call_count == 10
    assert result.iterations == 10
    assert result.terminated_at_cap is True


def test_complete_with_tools_returns_text_when_llm_stops_calling_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the LLM returns a final text response, the loop exits early with it."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    from shared.llm import client as llm

    responses = [
        _fake_tool_call_response(),
        _fake_tool_call_response(),
        _fake_text_response("done"),
    ]
    with patch("litellm.completion", side_effect=responses) as mocked:
        result = llm.complete_with_tools(
            messages=[{"role": "user", "content": "do work then stop"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "noop",
                        "description": "does nothing",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            max_iterations=10,
        )

    assert mocked.call_count == 3
    assert result.iterations == 3
    assert result.terminated_at_cap is False
    assert result.final_message == "done"


def test_complete_with_tools_tolerates_malformed_json_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed `arguments` JSON is passed through under `_raw` (no crash)."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    from shared.llm import client as llm

    seen: list[dict[str, Any]] = []

    def executor(name: str, args: dict[str, Any]) -> str:
        seen.append(args)
        return "ok"

    bad_tool_response = _fake_tool_call_response(name="noop")
    bad_tool_response.choices[0].message.model_dump = MagicMock(
        return_value={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_x",
                    "type": "function",
                    "function": {"name": "noop", "arguments": "{not-json"},
                }
            ],
        }
    )
    responses = [bad_tool_response, _fake_text_response("done")]
    with patch("litellm.completion", side_effect=responses):
        result = llm.complete_with_tools(
            messages=[{"role": "user", "content": "go"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "noop",
                        "description": "test",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            tool_executor=executor,
            max_iterations=5,
        )

    assert result.final_message == "done"
    assert seen == [{"_raw": "{not-json"}]


def test_complete_with_tools_serializer_fallback_when_no_model_dump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provider responses without `.model_dump()` fall back to manual reconstruction."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    from shared.llm import client as llm

    fn = types.SimpleNamespace(name="noop", arguments='{"k": 1}')
    tool_call = types.SimpleNamespace(id="call_y", type="function", function=fn)
    msg = types.SimpleNamespace(content=None, tool_calls=[tool_call])
    choice = types.SimpleNamespace(message=msg)
    plain_response = types.SimpleNamespace(choices=[choice])

    seen: list[tuple[str, dict[str, Any]]] = []

    def executor(name: str, args: dict[str, Any]) -> str:
        seen.append((name, args))
        return "x"

    responses = [plain_response, _fake_text_response("end")]
    with patch("litellm.completion", side_effect=responses):
        result = llm.complete_with_tools(
            messages=[{"role": "user", "content": "go"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "noop",
                        "description": "test",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            tool_executor=executor,
            max_iterations=5,
        )

    assert result.final_message == "end"
    assert seen == [("noop", {"k": 1})]


def test_complete_with_tools_executes_provided_tool_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`tool_executor` callback receives (name, args) and its return is fed back."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    from shared.llm import client as llm

    calls: list[tuple[str, dict[str, Any]]] = []

    def executor(name: str, args: dict[str, Any]) -> str:
        calls.append((name, args))
        return "tool-output"

    responses = [_fake_tool_call_response(name="noop"), _fake_text_response("final")]
    with patch("litellm.completion", side_effect=responses):
        result = llm.complete_with_tools(
            messages=[{"role": "user", "content": "use the tool"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "noop",
                        "description": "test",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            tool_executor=executor,
            max_iterations=10,
        )

    assert calls == [("noop", {})]
    assert result.final_message == "final"
    assert result.iterations == 2
    assert result.terminated_at_cap is False
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["function"]["name"] == "noop"

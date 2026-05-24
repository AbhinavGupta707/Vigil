"""Canonical LLM client for the Lumen + Vigil monorepo.

Single thin wrapper around litellm. Every LLM call site in the project flows
through `complete()` or `complete_with_tools()`. Provider/model selection
lives entirely here so model strings live in exactly ONE module
(CI greps for `claude-3|gpt-4|o1-|haiku|gemini-` outside `shared/llm/`).

Default provider/model: `gemini` / `gemini/gemini-2.5-flash`
(LUMEN_SPEC.md §11 + §11.1 — PromptOpinion onboarding default; switchable
to Anthropic, OpenAI, or any other litellm-supported provider with two
env vars and zero code changes).

Env vars (read lazily on every call so process-wide overrides work in tests):
  LITELLM_PROVIDER  — provider key (gemini, anthropic, openai, …); default `gemini`
  LITELLM_MODEL     — model id within the provider (`gemini-2.5-flash`,
                      `claude-sonnet-4-6`, `gpt-4o-mini`, …); default `gemini-2.5-flash`
  <PROVIDER>_API_KEY — read by litellm directly (GEMINI_API_KEY, ANTHROPIC_API_KEY, …)

Bounded tool-use loop: `complete_with_tools` runs at most `max_iterations`
LLM round-trips (default 10) so a misbehaving LLM that loops on tool calls
cannot run forever (po-community-a2a `agent.py:129-149` pattern).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable

import litellm

# ---------------------------------------------------------------------------
# Defaults — single source of truth for LLM model strings in the repo.
# Any change here MUST be matched by a Decision-log entry in
# shared/INTERFACE_CONTRACTS.md and CI's enforce-llm-pinning grep stays green
# only as long as model strings live in this directory.
# ---------------------------------------------------------------------------

DEFAULT_PROVIDER: str = "gemini"
DEFAULT_MODEL: str = "gemini/gemini-2.5-flash"


def _resolve_model() -> str:
    """Resolve the active model from env, falling back to the spec default.

    LITELLM_MODEL may be either bare (`claude-sonnet-4-6`) or already
    provider-qualified (`anthropic/claude-sonnet-4-6`). When bare, prepend
    `LITELLM_PROVIDER` (or DEFAULT_PROVIDER).
    """
    env_model = os.environ.get("LITELLM_MODEL")
    if env_model:
        if "/" in env_model:
            return env_model
        provider = os.environ.get("LITELLM_PROVIDER", DEFAULT_PROVIDER)
        return f"{provider}/{env_model}"
    return DEFAULT_MODEL


# ---------------------------------------------------------------------------
# `complete()` — thin synchronous wrapper around litellm.completion.
# ---------------------------------------------------------------------------


def complete(
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    max_tokens: int | None = None,
    **kwargs: Any,
) -> str:
    """Run a single chat completion and return the assistant text.

    Args:
      messages: OpenAI-style chat messages.
      model: Optional explicit model id (e.g. `anthropic/claude-sonnet-4-6`).
        When omitted, resolved from `LITELLM_PROVIDER` / `LITELLM_MODEL` env
        with the spec default fallback.
      max_tokens: Optional max-output-tokens cap.
      **kwargs: Forwarded verbatim to `litellm.completion` (temperature,
        response_format, etc.).

    Returns:
      The assistant message's text content. Returns "" if the provider
      yields a null content (some providers do for tool-only turns).
    """
    chosen_model = model or _resolve_model()
    call_kwargs: dict[str, Any] = {"model": chosen_model, "messages": messages}
    if max_tokens is not None:
        call_kwargs["max_tokens"] = max_tokens
    call_kwargs.update(kwargs)

    response = litellm.completion(**call_kwargs)
    return _extract_text(response)


def _extract_text(response: Any) -> str:
    """Pull the text content out of a litellm response, defensively."""
    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError):
        return ""
    return content if isinstance(content, str) else ""


# ---------------------------------------------------------------------------
# `complete_with_tools()` — bounded tool-use loop.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolLoopResult:
    """Outcome of a bounded tool-use loop.

    Attributes:
      final_message: Final assistant text content. Empty string if the loop
        terminated at the iteration cap without a text response.
      tool_calls: All tool-call requests the LLM emitted across the loop,
        in order. Each entry is the litellm/openai-shaped dict
        `{"id": ..., "type": "function", "function": {"name": ..., "arguments": ...}}`.
      iterations: Number of LLM round-trips actually performed.
      terminated_at_cap: True iff the loop exited because `max_iterations`
        was reached (rather than because the LLM stopped requesting tools).
    """

    final_message: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    iterations: int = 0
    terminated_at_cap: bool = False


def complete_with_tools(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    tool_executor: Callable[[str, dict[str, Any]], str] | None = None,
    max_iterations: int = 10,
    model: str | None = None,
    **kwargs: Any,
) -> ToolLoopResult:
    """Run a bounded LLM tool-use loop.

    Each iteration:
      1. Call `litellm.completion(messages=..., tools=...)`.
      2. If the assistant returned text (no tool calls), return immediately
         with `terminated_at_cap=False`.
      3. Otherwise execute each tool call via `tool_executor` (defaulting to
         a no-op that returns ""), append the assistant + tool-result
         messages, and loop.

    The loop runs at most `max_iterations` LLM calls. A pathological model
    that always returns tool calls terminates with `terminated_at_cap=True`
    after exactly that many iterations.

    Args:
      messages: Initial chat history (mutated locally; caller's list is not
        modified — we copy on entry).
      tools: OpenAI/litellm-shaped tool descriptors.
      tool_executor: Optional `(name, args) -> result_text` callback.
        When None, every tool call yields the empty string. The executor
        runs synchronously; raise to abort.
      max_iterations: Hard cap on LLM round-trips (default 10).
      model: Optional explicit model override; otherwise env-resolved.
      **kwargs: Forwarded to every `litellm.completion` call.

    Returns:
      `ToolLoopResult` describing the outcome.
    """
    chosen_model = model or _resolve_model()
    executor: Callable[[str, dict[str, Any]], str] = tool_executor or _noop_executor
    working_messages: list[dict[str, Any]] = list(messages)
    accumulated_calls: list[dict[str, Any]] = []

    for iteration in range(1, max_iterations + 1):
        call_kwargs: dict[str, Any] = {
            "model": chosen_model,
            "messages": working_messages,
            "tools": tools,
        }
        call_kwargs.update(kwargs)
        response = litellm.completion(**call_kwargs)

        message = response.choices[0].message
        tool_calls = getattr(message, "tool_calls", None)

        if not tool_calls:
            return ToolLoopResult(
                final_message=_extract_text(response),
                tool_calls=accumulated_calls,
                iterations=iteration,
                terminated_at_cap=False,
            )

        assistant_payload = _serialize_assistant_message(message)
        working_messages.append(assistant_payload)
        for raw_call in assistant_payload.get("tool_calls", []):
            accumulated_calls.append(raw_call)
            tool_id = raw_call.get("id", "")
            fn_block = raw_call.get("function", {})
            name = fn_block.get("name", "")
            args_raw = fn_block.get("arguments", "{}")
            args = _safe_load_args(args_raw)
            result_text = executor(name, args)
            working_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_id,
                    "name": name,
                    "content": result_text,
                }
            )

    return ToolLoopResult(
        final_message="",
        tool_calls=accumulated_calls,
        iterations=max_iterations,
        terminated_at_cap=True,
    )


def _noop_executor(_name: str, _args: dict[str, Any]) -> str:
    return ""


def _safe_load_args(args_raw: Any) -> dict[str, Any]:
    """Parse a tool-call `arguments` field into a dict, tolerating bad JSON.

    The LLM can emit malformed JSON; we never want that to crash the loop
    body — pass the raw string through under a `_raw` key instead.
    """
    if isinstance(args_raw, dict):
        return args_raw
    if not isinstance(args_raw, str):
        return {}
    try:
        parsed = json.loads(args_raw)
    except (TypeError, ValueError):
        return {"_raw": args_raw}
    return parsed if isinstance(parsed, dict) else {"_value": parsed}


def _serialize_assistant_message(message: Any) -> dict[str, Any]:
    """Render a litellm assistant message into a plain dict for re-sending.

    litellm's response message exposes `model_dump()`; we prefer that so we
    keep whatever provider-specific fields are required for the next turn.
    Fall back to manual reconstruction if `model_dump` is missing.
    """
    dump = getattr(message, "model_dump", None)
    if callable(dump):
        result = dump()
        if isinstance(result, dict):
            return result
    tool_calls_attr = getattr(message, "tool_calls", None) or []
    serialized_calls: list[dict[str, Any]] = []
    for tc in tool_calls_attr:
        fn = getattr(tc, "function", None)
        serialized_calls.append(
            {
                "id": getattr(tc, "id", ""),
                "type": getattr(tc, "type", "function"),
                "function": {
                    "name": getattr(fn, "name", "") if fn is not None else "",
                    "arguments": getattr(fn, "arguments", "{}") if fn is not None else "{}",
                },
            }
        )
    return {
        "role": "assistant",
        "content": getattr(message, "content", None),
        "tool_calls": serialized_calls,
    }


__all__ = [
    "DEFAULT_MODEL",
    "DEFAULT_PROVIDER",
    "ToolLoopResult",
    "complete",
    "complete_with_tools",
]

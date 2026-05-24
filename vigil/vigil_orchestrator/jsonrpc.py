"""V-CODE-410 — JSONRPC 2.0 dispatcher for Vigil A2A.

Routes `tasks.send`, `tasks.get`, `tasks.cancel` per the A2A v1 spec and
wraps every successful skill result in the `TASK_STATE_COMPLETED`
envelope literal (verbatim, matches Lumen's implementation and
po-community-a2a's `agent.py` line 242).

Hard guardrails:
  * `{"jsonrpc":"2.0"}` always present. Each response is `result` XOR
    `error`; never both.
  * Skill execution bounded by 60s `asyncio.wait_for` inside
    `vigil.vigil_orchestrator.skills.run_skill`.
  * In-memory store bounded at 1000 entries via OrderedDict LRU eviction.
  * Error messages truncated to 500 chars; never a stack-trace fragment.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any, Final, Literal

from pydantic import BaseModel, ValidationError

from shared.fhir.context import FHIR_CONTEXT, FHIRContext
from vigil.vigil_orchestrator.skills import (
    SKILL_REGISTRY,
    SKILL_SCAN_WORKSPACE,
    run_skill,
)

JSONRPC_VERSION: Final[str] = "2.0"
ERR_PARSE: Final[int] = -32700
ERR_INVALID_REQUEST: Final[int] = -32600
ERR_METHOD_NOT_FOUND: Final[int] = -32601
ERR_INVALID_PARAMS: Final[int] = -32602
ERR_INTERNAL: Final[int] = -32603

# A2A task-state vocabulary (verbatim — checked against Lumen + recon).
# `Final` without an explicit annotation lets mypy narrow each name to its
# literal value, which keeps `update_state(state=TASK_STATE_X)` callsites
# type-checking against the `TaskState` Literal alias below.
TASK_STATE_SUBMITTED: Final = "TASK_STATE_SUBMITTED"
TASK_STATE_WORKING: Final = "TASK_STATE_WORKING"
TASK_STATE_COMPLETED: Final = "TASK_STATE_COMPLETED"
TASK_STATE_FAILED: Final = "TASK_STATE_FAILED"
TASK_STATE_CANCELED: Final = "TASK_STATE_CANCELED"

MAX_TASKS: Final[int] = 1000
MAX_ERROR_MESSAGE_CHARS: Final[int] = 500

METHOD_TASKS_SEND: Final[str] = "tasks.send"
METHOD_TASKS_GET: Final[str] = "tasks.get"
METHOD_TASKS_CANCEL: Final[str] = "tasks.cancel"
METHOD_MESSAGE_SEND: Final[str] = "message/send"
METHOD_SEND_MESSAGE: Final[str] = "SendMessage"
METHOD_SEND_MESSAGE_CAMEL: Final[str] = "sendMessage"
METHOD_TASKS_GET_SLASH: Final[str] = "tasks/get"
METHOD_GET_TASK: Final[str] = "GetTask"
METHOD_TASKS_CANCEL_SLASH: Final[str] = "tasks/cancel"
METHOD_CANCEL_TASK: Final[str] = "CancelTask"

FHIR_CONTEXT_EXTENSION_URI: Final[str] = (
    "https://app.promptopinion.ai/schemas/a2a/v1/fhir-context"
)

TaskState = Literal[
    "TASK_STATE_SUBMITTED", "TASK_STATE_WORKING", "TASK_STATE_COMPLETED",
    "TASK_STATE_FAILED", "TASK_STATE_CANCELED",
]


class _Task(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    id: str
    context_id: str
    skill_id: str
    state: TaskState
    artifacts: list[dict[str, Any]] = []
    error: dict[str, Any] | None = None


class _TaskStore:
    """LRU-bounded in-memory task store. Single-process only."""

    def __init__(self, max_tasks: int = MAX_TASKS) -> None:
        self._tasks: OrderedDict[str, _Task] = OrderedDict()
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._max_tasks = max_tasks

    def __contains__(self, task_id: object) -> bool:
        return task_id in self._tasks

    def __len__(self) -> int:
        return len(self._tasks)

    def insert(self, task: _Task) -> None:
        self._tasks[task.id] = task
        self._tasks.move_to_end(task.id)
        while len(self._tasks) > self._max_tasks:
            evicted_id, _ = self._tasks.popitem(last=False)
            self._cancel_events.pop(evicted_id, None)

    def get(self, task_id: str) -> _Task | None:
        task = self._tasks.get(task_id)
        if task is not None:
            self._tasks.move_to_end(task_id)
        return task

    def update_state(
        self,
        task_id: str,
        *,
        state: TaskState,
        artifacts: list[dict[str, Any]] | None = None,
        error: dict[str, Any] | None = None,
    ) -> _Task | None:
        existing = self._tasks.get(task_id)
        if existing is None:
            return None
        updated = existing.model_copy(update={
            "state": state,
            "artifacts": artifacts if artifacts is not None else existing.artifacts,
            "error": error if error is not None else existing.error,
        })
        self._tasks[task_id] = updated
        self._tasks.move_to_end(task_id)
        return updated

    def register_cancel_event(self, task_id: str) -> asyncio.Event:
        event = asyncio.Event()
        self._cancel_events[task_id] = event
        return event

    def trigger_cancel(self, task_id: str) -> bool:
        event = self._cancel_events.get(task_id)
        if event is None:
            return False
        event.set()
        return True

    def reset(self) -> None:
        self._tasks.clear()
        self._cancel_events.clear()


_STORE: _TaskStore = _TaskStore()


def reset_task_store() -> None:
    _STORE.reset()


def get_task_store() -> _TaskStore:
    return _STORE


# Envelope helpers -----------------------------------------------------------


def _truncate(message: str) -> str:
    if len(message) <= MAX_ERROR_MESSAGE_CHARS:
        return message
    return message[: MAX_ERROR_MESSAGE_CHARS - 3] + "..."


def _ok(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": result}


def _err(
    request_id: Any,
    code: int,
    message: str,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": _truncate(message)}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "error": err}


def _to_jsonable(payload: BaseModel) -> dict[str, Any]:
    decoded: dict[str, Any] = json.loads(payload.model_dump_json())
    return decoded


def _completed_envelope(task: _Task) -> dict[str, Any]:
    return {"task": {
        "id": task.id,
        "contextId": task.context_id,
        "status": {"state": task.state},
        "artifacts": task.artifacts,
    }}


def _a2a_state(state: str) -> str:
    return {
        TASK_STATE_SUBMITTED: "submitted",
        TASK_STATE_WORKING: "working",
        TASK_STATE_COMPLETED: "completed",
        TASK_STATE_FAILED: "failed",
        TASK_STATE_CANCELED: "canceled",
    }.get(state, state.lower())


def _a2a_task_result(task: Mapping[str, Any], message: Mapping[str, Any]) -> dict[str, Any]:
    artifacts = task.get("artifacts")
    return {
        "id": task.get("id"),
        "contextId": task.get("contextId"),
        "status": {"state": _a2a_state(str((task.get("status") or {}).get("state", "")))},
        "artifacts": _a2a_artifacts(artifacts if isinstance(artifacts, list) else []),
        "history": [_a2a_history_message(task, message)],
        "kind": "task",
        "metadata": {},
    }


def _a2a_artifacts(artifacts: list[Any]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            continue
        data = _compact_a2a_data(_first_part_value(artifact.get("parts"), "data"))
        text = _summary_text(data)
        converted.append({
            "artifactId": str(artifact.get("artifactId") or uuid.uuid4()),
            "name": "vigil_workspace_scan",
            "parts": [
                {"kind": "text", "text": text},
                {"kind": "data", "data": data},
            ],
        })
    return converted


def _compact_a2a_data(data: Any) -> Any:
    """Keep A2A consult payloads small enough for PO's General Chat agent.

    The MCP tool intentionally returns the full report + signed bundle. A2A
    consults need the clinician-readable result, not the entire transaction
    bundle, because the caller LLM must fit the tool result into its own
    timeout/context budget.
    """
    if not isinstance(data, dict):
        return data
    if data.get("mode") != "live_report":
        return data
    live_report = data.get("live_report")
    live = live_report if isinstance(live_report, dict) else {}
    return {
        "workspace_id": data.get("workspace_id") or live.get("workspace_id"),
        "mode": data.get("mode"),
        "n_clusters": data.get("n_clusters"),
        "clusters": _compact_clusters(data.get("clusters")),
        "scan_summary": {
            "n_strata_scanned": live.get("n_strata_scanned"),
            "n_strata_flagged": live.get("n_strata_flagged"),
            "methodology_version": live.get("methodology_version"),
            "baseline_version": live.get("baseline_version"),
            "audit_chain_index": live.get("audit_chain_index"),
            "signed_bundle_entries": _bundle_entry_count(live.get("signed_bundle")),
        },
        "note": data.get("note"),
    }


def _compact_clusters(clusters: Any) -> list[dict[str, Any]]:
    if not isinstance(clusters, list):
        return []
    compacted: list[dict[str, Any]] = []
    for cluster in clusters:
        if not isinstance(cluster, dict):
            continue
        compacted.append({
            "cluster_id": cluster.get("cluster_id"),
            "drug_combination": cluster.get("drug_combination"),
            "event_condition": cluster.get("event_condition"),
            "n_patients": cluster.get("n_patients"),
            "agreeing_methods": cluster.get("expected_methods"),
            "summary": cluster.get("summary"),
        })
    return compacted


def _bundle_entry_count(bundle: Any) -> int | None:
    if not isinstance(bundle, dict):
        return None
    entries = bundle.get("entry")
    return len(entries) if isinstance(entries, list) else None


def _first_part_value(parts: Any, key: str) -> Any:
    if not isinstance(parts, list):
        return None
    for part in parts:
        if isinstance(part, dict) and key in part:
            return part[key]
    return None


def _summary_text(data: Any) -> str:
    if isinstance(data, dict):
        mode = data.get("mode")
        n_clusters = data.get("n_clusters")
        if mode == "live_report":
            return (
                "Vigil completed a live workspace FHIR scan and identified "
                f"{n_clusters} emerging adverse-event cluster(s)."
            )
        if mode == "hero_catalog":
            return (
                "Vigil returned the committed hero scenario catalog because "
                "no workspace FHIR context was attached."
            )
        if "scenarios" in data:
            return "Vigil returned the committed hero scenario catalog."
    return "Vigil completed the requested A2A task."


def _a2a_history_message(
    task: Mapping[str, Any],
    message: Mapping[str, Any],
) -> dict[str, Any]:
    parts = message.get("parts")
    return {
        "role": str(message.get("role") or "user"),
        "parts": _normalise_a2a_parts(parts if isinstance(parts, list) else []),
        "messageId": str(message.get("messageId") or uuid.uuid4()),
        "taskId": task.get("id"),
        "contextId": task.get("contextId"),
        "kind": "message",
    }


def _normalise_a2a_parts(parts: list[Any]) -> list[dict[str, Any]]:
    normalised: list[dict[str, Any]] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if "kind" in part:
            normalised.append(part)
        elif "text" in part:
            normalised.append({"kind": "text", "text": str(part.get("text") or "")})
        elif "data" in part:
            normalised.append({"kind": "data", "data": part.get("data")})
    return normalised


def _context_id_of(params: Mapping[str, Any]) -> str:
    raw = params.get("contextId")
    if isinstance(raw, str) and raw:
        return raw
    message = params.get("message")
    if isinstance(message, Mapping):
        raw = message.get("contextId")
        if isinstance(raw, str) and raw:
            return raw
    return str(uuid.uuid4())


# Cancel-aware runner --------------------------------------------------------


class _Canceled(Exception):
    pass


async def _run_with_cancel(
    skill_id: str,
    raw_input: dict[str, Any],
    cancel_event: asyncio.Event,
) -> dict[str, Any]:
    """Race `run_skill` against the cancel event.

    `run_skill` enforces its own 60s wait_for; this wrapper only adds
    cooperative cancellation so `tasks.cancel` can interrupt a long skill.
    """
    skill_task = asyncio.create_task(run_skill(skill_id, raw_input))
    cancel_task = asyncio.create_task(cancel_event.wait())
    try:
        done, _ = await asyncio.wait(
            {skill_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED
        )
        if cancel_task in done and skill_task not in done:
            skill_task.cancel()
            try:
                await skill_task
            except BaseException:  # noqa: BLE001
                pass
            raise _Canceled()
        result = await skill_task
        return _to_jsonable(result)
    finally:
        if not cancel_task.done():
            cancel_task.cancel()


# Method handlers ------------------------------------------------------------


async def _handle_tasks_send(
    request_id: Any, params: Mapping[str, Any]
) -> dict[str, Any]:
    skill_id = params.get("skillId")
    if not isinstance(skill_id, str):
        return _err(request_id, ERR_INVALID_PARAMS, "missing_skillId")
    if skill_id not in SKILL_REGISTRY:
        return _err(request_id, ERR_METHOD_NOT_FOUND, "skill_not_found",
                    {"skillId": skill_id, "available": list(SKILL_REGISTRY)})
    raw_input = params.get("input") or {}
    if not isinstance(raw_input, dict):
        return _err(request_id, ERR_INVALID_PARAMS, "params_input_must_be_object")

    task_id = str(uuid.uuid4())
    task = _Task(
        id=task_id,
        context_id=_context_id_of(params),
        skill_id=skill_id,
        state=TASK_STATE_WORKING,
    )
    _STORE.insert(task)
    cancel_event = _STORE.register_cancel_event(task_id)

    try:
        result = await _run_with_cancel(skill_id, raw_input, cancel_event)
    except asyncio.TimeoutError:
        _STORE.update_state(task_id, state=TASK_STATE_CANCELED,
                            error={"reason": "timeout", "limit_seconds": 60})
        return _err(request_id, ERR_INTERNAL, "skill_timeout",
                    {"taskId": task_id, "limit_seconds": 60})
    except _Canceled:
        _STORE.update_state(task_id, state=TASK_STATE_CANCELED,
                            error={"reason": "client_canceled"})
        return _err(request_id, ERR_INTERNAL, "task_canceled",
                    {"taskId": task_id})
    except ValidationError as exc:
        _STORE.update_state(task_id, state=TASK_STATE_FAILED,
                            error={"reason": "invalid_input"})
        return _err(request_id, ERR_INVALID_PARAMS, "input_validation_failed",
                    {"taskId": task_id, "n_errors": len(exc.errors())})
    except Exception as exc:  # noqa: BLE001 — boundary swallow
        # NO stack trace leak: type name + truncated str(exc) only.
        _STORE.update_state(task_id, state=TASK_STATE_FAILED,
                            error={"reason": "skill_raised"})
        return _err(
            request_id, ERR_INTERNAL,
            f"skill_error: {type(exc).__name__}: {_truncate(str(exc))}",
            {"taskId": task_id, "error_type": type(exc).__name__},
        )

    artifact = {
        "artifactId": str(uuid.uuid4()),
        "parts": [
            {"text": json.dumps(result, separators=(",", ":"))},
            {"data": result},
        ],
    }
    completed = _STORE.update_state(
        task_id, state=TASK_STATE_COMPLETED, artifacts=[artifact]
    )
    if completed is None:
        completed = task.model_copy(update={
            "state": TASK_STATE_COMPLETED, "artifacts": [artifact],
        })
    return _ok(request_id, _completed_envelope(completed))


async def _handle_tasks_get(
    request_id: Any, params: Mapping[str, Any]
) -> dict[str, Any]:
    task_id = params.get("id") or params.get("taskId")
    if not isinstance(task_id, str):
        return _err(request_id, ERR_INVALID_PARAMS, "missing_task_id")
    task = _STORE.get(task_id)
    if task is None:
        return _err(request_id, ERR_METHOD_NOT_FOUND, "task_not_found",
                    {"taskId": task_id})
    return _ok(request_id, _completed_envelope(task))


async def _handle_tasks_cancel(
    request_id: Any, params: Mapping[str, Any]
) -> dict[str, Any]:
    task_id = params.get("id") or params.get("taskId")
    if not isinstance(task_id, str):
        return _err(request_id, ERR_INVALID_PARAMS, "missing_task_id")
    task = _STORE.get(task_id)
    if task is None:
        return _err(request_id, ERR_METHOD_NOT_FOUND, "task_not_found",
                    {"taskId": task_id})
    terminal = (TASK_STATE_COMPLETED, TASK_STATE_FAILED, TASK_STATE_CANCELED)
    if task.state in terminal:
        return _ok(request_id, _completed_envelope(task))
    _STORE.trigger_cancel(task_id)
    updated = _STORE.update_state(
        task_id, state=TASK_STATE_CANCELED,
        error={"reason": "client_canceled"},
    )
    if updated is None:
        updated = task.model_copy(update={"state": TASK_STATE_CANCELED})
    return _ok(request_id, _completed_envelope(updated))


async def _handle_message_send(
    request_id: Any, params: Mapping[str, Any]
) -> dict[str, Any]:
    """A2A v1 `message/send` / `SendMessage` compatibility surface.

    Prompt Opinion sends user text plus FHIR context in `message.metadata`.
    Vigil's internal skill runner is `tasks.send`, so this adapter maps a
    natural-language A2A message to the primary workspace-scan skill and returns
    an A2A-shaped Task result.
    """
    message = params.get("message")
    if not isinstance(message, Mapping):
        return _err(request_id, ERR_INVALID_PARAMS, "missing_message")
    raw_input = _scan_input_from_message(params)
    task_params = {
        "skillId": SKILL_SCAN_WORKSPACE,
        "input": raw_input,
        "contextId": _context_id_of(params),
    }
    ctx = _fhir_context_from_message(params)
    token = FHIR_CONTEXT.set(ctx) if ctx is not None else None
    try:
        response = await _handle_tasks_send(request_id, task_params)
    finally:
        if token is not None:
            FHIR_CONTEXT.reset(token)
    if "result" not in response:
        return response
    task = response["result"].get("task")
    if not isinstance(task, Mapping):
        return _err(request_id, ERR_INTERNAL, "invalid_task_result")
    return _ok(request_id, _a2a_task_result(task, message))


def _scan_input_from_message(params: Mapping[str, Any]) -> dict[str, Any]:
    fhir_payload = _fhir_payload_from_message(params)
    workspace_id = _workspace_id_from_fhir_payload(fhir_payload)
    raw: dict[str, Any] = {}
    if workspace_id is not None:
        raw["workspace_id"] = workspace_id
    return raw


def _fhir_context_from_message(params: Mapping[str, Any]) -> FHIRContext | None:
    payload = _fhir_payload_from_message(params)
    if payload is None:
        return None
    fhir_url = payload.get("fhirUrl") or payload.get("fhir_url")
    if not isinstance(fhir_url, str) or not fhir_url:
        return None
    fhir_token = payload.get("fhirToken") or payload.get("fhir_token")
    patient_id = payload.get("patientId") or payload.get("patient_id")
    refresh_token = payload.get("fhirRefreshToken")
    refresh_url = payload.get("fhirRefreshTokenUrl")
    return FHIRContext(
        fhir_url=fhir_url.rstrip("/"),
        fhir_token=fhir_token if isinstance(fhir_token, str) else None,
        patient_id=patient_id if isinstance(patient_id, str) else None,
        refresh_token=refresh_token if isinstance(refresh_token, str) else None,
        refresh_url=refresh_url if isinstance(refresh_url, str) else None,
    )


def _fhir_payload_from_message(
    params: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    message = params.get("message")
    containers: list[Any] = [params.get("metadata")]
    if isinstance(message, Mapping):
        containers.append(message.get("metadata"))
    for metadata in containers:
        if not isinstance(metadata, Mapping):
            continue
        payload = metadata.get(FHIR_CONTEXT_EXTENSION_URI)
        if isinstance(payload, Mapping):
            return payload
    return None


def _workspace_id_from_fhir_payload(payload: Mapping[str, Any] | None) -> str | None:
    if payload is None:
        return None
    for key in ("workspaceId", "workspace_id"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    fhir_url = payload.get("fhirUrl") or payload.get("fhir_url")
    if not isinstance(fhir_url, str):
        return None
    marker = "/workspaces/"
    if marker not in fhir_url:
        return None
    tail = fhir_url.split(marker, 1)[1]
    workspace_id = tail.split("/", 1)[0]
    return workspace_id or None


# Public dispatcher ----------------------------------------------------------


async def dispatch(body: Any) -> dict[str, Any]:
    """Dispatch one JSONRPC 2.0 envelope to a handler.

    Validates the envelope (`jsonrpc=="2.0"`, `id` present, `method`
    string), then routes to the per-method handler. Returns a JSONRPC
    response (always with `id`, always exactly one of `result`/`error`).
    """
    if not isinstance(body, dict):
        return _err(None, ERR_INVALID_REQUEST, "envelope_must_be_object")

    request_id = body.get("id")
    if body.get("jsonrpc") != JSONRPC_VERSION:
        return _err(request_id, ERR_INVALID_REQUEST,
                    f"jsonrpc_version_must_be_{JSONRPC_VERSION}")

    method = body.get("method")
    if not isinstance(method, str):
        return _err(request_id, ERR_INVALID_REQUEST, "missing_method")

    params = body.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return _err(request_id, ERR_INVALID_PARAMS,
                    "params_must_be_object_or_omitted")

    if method == METHOD_TASKS_SEND:
        return await _handle_tasks_send(request_id, params)
    if method in (METHOD_MESSAGE_SEND, METHOD_SEND_MESSAGE, METHOD_SEND_MESSAGE_CAMEL):
        return await _handle_message_send(request_id, params)
    if method == METHOD_TASKS_GET:
        return await _handle_tasks_get(request_id, params)
    if method in (METHOD_TASKS_GET_SLASH, METHOD_GET_TASK):
        response = await _handle_tasks_get(request_id, params)
        if "result" not in response:
            return response
        task = response["result"].get("task")
        if not isinstance(task, Mapping):
            return _err(request_id, ERR_INTERNAL, "invalid_task_result")
        return _ok(request_id, _a2a_task_result(task, {}))
    if method == METHOD_TASKS_CANCEL:
        return await _handle_tasks_cancel(request_id, params)
    if method in (METHOD_TASKS_CANCEL_SLASH, METHOD_CANCEL_TASK):
        response = await _handle_tasks_cancel(request_id, params)
        if "result" not in response:
            return response
        task = response["result"].get("task")
        if not isinstance(task, Mapping):
            return _err(request_id, ERR_INTERNAL, "invalid_task_result")
        return _ok(request_id, _a2a_task_result(task, {}))

    return _err(
        request_id, ERR_METHOD_NOT_FOUND, "method_not_found",
        {"method": method, "available": [
            METHOD_TASKS_SEND, METHOD_TASKS_GET, METHOD_TASKS_CANCEL,
            METHOD_MESSAGE_SEND, METHOD_SEND_MESSAGE, METHOD_TASKS_GET_SLASH,
            METHOD_TASKS_CANCEL_SLASH,
        ]},
    )


__all__ = [
    "ERR_INTERNAL", "ERR_INVALID_PARAMS", "ERR_INVALID_REQUEST",
    "ERR_METHOD_NOT_FOUND", "ERR_PARSE", "JSONRPC_VERSION",
    "MAX_ERROR_MESSAGE_CHARS", "MAX_TASKS", "METHOD_CANCEL_TASK",
    "METHOD_GET_TASK", "METHOD_MESSAGE_SEND", "METHOD_SEND_MESSAGE",
    "METHOD_SEND_MESSAGE_CAMEL", "METHOD_TASKS_CANCEL",
    "METHOD_TASKS_CANCEL_SLASH", "METHOD_TASKS_GET", "METHOD_TASKS_GET_SLASH",
    "METHOD_TASKS_SEND",
    "TASK_STATE_CANCELED", "TASK_STATE_COMPLETED", "TASK_STATE_FAILED",
    "TASK_STATE_SUBMITTED", "TASK_STATE_WORKING",
    "dispatch", "get_task_store", "reset_task_store",
]

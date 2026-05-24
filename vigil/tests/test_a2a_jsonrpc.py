"""Tests for vigil_orchestrator/jsonrpc.py + skills.py (V-CODE-409 + V-CODE-410).

Covers the JSONRPC 2.0 envelope contract, the five skill happy paths,
error code mapping, timeout → CANCELED state, concurrent dispatch, and
LRU eviction. All tests are deterministic — LITELLM_MOCK_FALLBACK is
forced on so `explain_cluster_narrative` does not call the real LLM.
"""

from __future__ import annotations

import asyncio
import base64
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

from vigil.vigil_core.types import EnsembleSignal, Signal, Stratum
from vigil.vigil_orchestrator import skills
from vigil.vigil_orchestrator.jsonrpc import (
    ERR_INTERNAL,
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    JSONRPC_VERSION,
    MAX_ERROR_MESSAGE_CHARS,
    MAX_TASKS,
    METHOD_MESSAGE_SEND,
    METHOD_TASKS_CANCEL,
    METHOD_TASKS_GET,
    METHOD_TASKS_SEND,
    TASK_STATE_CANCELED,
    TASK_STATE_COMPLETED,
    TASK_STATE_WORKING,
    _TaskStore,
    dispatch,
    get_task_store,
    reset_task_store,
)
from vigil.vigil_orchestrator.skills import (
    SKILL_EXPLAIN_CLUSTER,
    SKILL_LIST_HERO_SCENARIOS,
    SKILL_LOOKUP_BASELINE,
    SKILL_REGISTRY,
    SKILL_SCAN_WORKSPACE,
    SKILL_VERIFY_SIGNED_REPORT,
    list_skill_ids,
    set_baseline_store_factory,
)

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _reset_store() -> Iterator[None]:
    reset_task_store()
    yield
    reset_task_store()


@pytest.fixture(autouse=True)
def _force_mock_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """`explain_cluster_narrative` calls the LLM unless this env is set."""
    monkeypatch.setenv("LITELLM_MOCK_FALLBACK", "1")


def _make_envelope(
    method: str,
    params: dict[str, Any] | None = None,
    *,
    request_id: int | str = 1,
) -> dict[str, Any]:
    body: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        body["params"] = params
    return body


def _stratum() -> Stratum:
    return Stratum(
        drug_combination=["warfarin", "amiodarone"],
        condition_combination=None,
        age_band="65-74",
        sex="female",
        event_condition="bleeding",
    )


def _ensemble_signal_payload() -> dict[str, Any]:
    """Build a JSON-roundtripped EnsembleSignal dict.

    `Signal` is `strict=True` + `extra="forbid"`, which rejects
    string-encoded UUIDs on re-validation. Going through
    `model_dump_json` → `json.loads` keeps the over-the-wire shape
    while letting strict mode rehydrate the UUID via the JSON
    deserializer rather than the strict instance check.
    """
    import json

    stratum = _stratum()
    z = Signal(
        signal_id=uuid.uuid4(), stratum=stratum, method="poisson_z",
        z_score=4.2, posterior=None, cusum_stat=None,
        observed_count=4, expected_count=0.8, patient_ids=["p1", "p2"],
        baseline_source="faers_prior", baseline_version="2025-01",
        assumptions={"window_days": "30"},
    )
    b = Signal(
        signal_id=uuid.uuid4(), stratum=stratum, method="bocpd",
        z_score=None, posterior=0.97, cusum_stat=None,
        observed_count=4, expected_count=0.8, patient_ids=["p1", "p2"],
        baseline_source="faers_prior", baseline_version="2025-01",
        assumptions={"hazard_rate": "0.004"},
    )
    c = Signal(
        signal_id=uuid.uuid4(), stratum=stratum, method="cusum",
        z_score=None, posterior=None, cusum_stat=13.5,
        observed_count=4, expected_count=0.8, patient_ids=["p1", "p2"],
        baseline_source="faers_prior", baseline_version="2025-01",
        assumptions={"decision_threshold": "13.0", "k": "0.5"},
    )
    ensemble = EnsembleSignal(
        z_signal=z, bocpd_signal=b, cusum_signal=c, flag=True,
        ensemble_confidence=0.92,
        agreeing_methods=["poisson_z", "bocpd", "cusum"],
        bh_q_value=0.01, disagreement_reason=None,
    )
    return json.loads(ensemble.model_dump_json())


# --------------------------------------------------------------------------- #
# Envelope sanity
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_malformed_envelope_returns_invalid_request() -> None:
    resp = await dispatch({"id": 1, "method": "tasks.send"})  # no jsonrpc field
    assert resp["jsonrpc"] == JSONRPC_VERSION
    assert resp["id"] == 1
    assert resp["error"]["code"] == ERR_INVALID_REQUEST
    assert "result" not in resp


@pytest.mark.asyncio
async def test_non_dict_envelope_rejected() -> None:
    resp = await dispatch("not-a-dict")
    assert resp["error"]["code"] == ERR_INVALID_REQUEST
    assert resp["id"] is None


@pytest.mark.asyncio
async def test_unknown_method_returns_method_not_found() -> None:
    resp = await dispatch(_make_envelope("does.not.exist"))
    assert resp["error"]["code"] == ERR_METHOD_NOT_FOUND
    assert resp["error"]["message"] == "method_not_found"
    # Available methods listed in error.data
    assert METHOD_TASKS_SEND in resp["error"]["data"]["available"]


@pytest.mark.asyncio
async def test_response_is_result_xor_error() -> None:
    # Happy path: result, no error
    happy = await dispatch(_make_envelope(
        METHOD_TASKS_SEND,
        {"skillId": SKILL_LIST_HERO_SCENARIOS, "input": {}},
    ))
    assert "result" in happy and "error" not in happy
    # Error path: error, no result
    sad = await dispatch(_make_envelope("bogus"))
    assert "error" in sad and "result" not in sad


# --------------------------------------------------------------------------- #
# tasks.send happy paths for each of the 5 skills
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_tasks_send_list_hero_scenarios_completes() -> None:
    resp = await dispatch(_make_envelope(
        METHOD_TASKS_SEND,
        {"skillId": SKILL_LIST_HERO_SCENARIOS, "input": {}},
    ))
    task = resp["result"]["task"]
    assert task["status"]["state"] == TASK_STATE_COMPLETED
    artifact = task["artifacts"][0]
    payload = artifact["parts"][1]["data"]
    assert isinstance(payload["scenarios"], list)
    assert len(payload["scenarios"]) == 4


@pytest.mark.asyncio
async def test_tasks_send_scan_workspace_completes() -> None:
    resp = await dispatch(_make_envelope(
        METHOD_TASKS_SEND,
        {
            "skillId": SKILL_SCAN_WORKSPACE,
            "input": {"workspace_id": "ws-test"},
            "contextId": "ctx-1",
        },
    ))
    task = resp["result"]["task"]
    assert task["status"]["state"] == TASK_STATE_COMPLETED
    assert task["contextId"] == "ctx-1"
    payload = task["artifacts"][0]["parts"][1]["data"]
    assert payload["workspace_id"] == "ws-test"
    assert payload["mode"] == "hero_catalog"
    assert payload["n_clusters"] == 4
    assert payload["live_report"] is None


@pytest.mark.asyncio
async def test_tasks_send_scan_workspace_uses_live_composer_when_fhir_context_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vigil.vigil_mcp.tools.compose_workspace_signal_report as ctool
    from shared.fhir.context import FHIR_CONTEXT, FHIRContext

    captured: dict[str, Any] = {}

    async def _fake_compose(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "workspace_id": kwargs["workspace_id"],
            "n_strata_flagged": 1,
            "signals": [{
                "agreeing_methods": ["poisson_z", "bocpd", "cusum"],
                "z_signal": {
                    "patient_ids": ["p1", "p2"],
                    "stratum": {
                        "drug_combination": ["11289", "703"],
                        "event_condition": "131148009",
                    },
                },
            }],
        }

    monkeypatch.setattr(ctool, "compose_workspace_signal_report", _fake_compose)
    token = FHIR_CONTEXT.set(
        FHIRContext(fhir_url="https://po-fhir.example/baseR4", fhir_token="tok")
    )
    try:
        resp = await dispatch(_make_envelope(
            METHOD_TASKS_SEND,
            {
                "skillId": SKILL_SCAN_WORKSPACE,
                "input": {
                    "workspace_id": "ws-live",
                    "lookback_days": 90,
                    "seal_audit": False,
                },
            },
        ))
    finally:
        FHIR_CONTEXT.reset(token)

    payload = resp["result"]["task"]["artifacts"][0]["parts"][1]["data"]
    assert payload["mode"] == "live_report"
    assert payload["workspace_id"] == "ws-live"
    assert payload["n_clusters"] == 1
    assert payload["clusters"][0]["n_patients"] == 2
    assert payload["live_report"]["n_strata_flagged"] == 1
    assert captured["lookback_days"] == 90
    assert captured["seal_audit"] is False


@pytest.mark.asyncio
async def test_a2a_message_send_defaults_to_workspace_scan() -> None:
    resp = await dispatch(_make_envelope(
        METHOD_MESSAGE_SEND,
        {
            "message": {
                "role": "user",
                "parts": [{"kind": "text", "text": "Scan this workspace"}],
                "messageId": "msg-1",
            }
        },
    ))

    task = resp["result"]
    assert task["kind"] == "task"
    assert task["status"]["state"] == "completed"
    payload = task["artifacts"][0]["parts"][1]["data"]
    assert payload["mode"] == "hero_catalog"
    assert payload["n_clusters"] == 4
    assert task["history"][0]["parts"][0]["kind"] == "text"


@pytest.mark.asyncio
async def test_send_message_bridges_prompt_opinion_fhir_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vigil.vigil_mcp.tools.compose_workspace_signal_report as ctool

    captured: dict[str, Any] = {}

    async def _fake_compose(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "workspace_id": kwargs["workspace_id"],
            "n_strata_flagged": 1,
            "signals": [{
                "agreeing_methods": ["poisson_z", "bocpd", "cusum"],
                "z_signal": {
                    "patient_ids": ["p1"],
                    "stratum": {
                        "drug_combination": ["11289"],
                        "event_condition": "Bleeding",
                    },
                },
            }],
        }

    monkeypatch.setattr(ctool, "compose_workspace_signal_report", _fake_compose)
    resp = await dispatch(_make_envelope(
        "SendMessage",
        {
            "message": {
                "role": "user",
                "parts": [{"text": "Consult Vigil and scan this workspace"}],
                "metadata": {
                    "https://app.promptopinion.ai/schemas/a2a/v1/fhir-context": {
                        "fhirUrl": (
                            "https://app.promptopinion.ai/api/workspaces/ws-abc/fhir"
                        ),
                        "fhirToken": "tok",
                    }
                },
            }
        },
    ))

    task = resp["result"]
    assert task["status"]["state"] == "completed"
    payload = task["artifacts"][0]["parts"][1]["data"]
    assert payload["mode"] == "live_report"
    assert payload["workspace_id"] == "ws-abc"
    assert "live_report" not in payload
    assert payload["scan_summary"]["n_strata_flagged"] == 1
    assert captured["workspace_id"] == "ws-abc"


@pytest.mark.asyncio
async def test_tasks_send_explain_cluster_completes_via_mock_fallback() -> None:
    resp = await dispatch(_make_envelope(
        METHOD_TASKS_SEND,
        {
            "skillId": SKILL_EXPLAIN_CLUSTER,
            "input": {
                "ensemble_signal": _ensemble_signal_payload(),
                "patient_count": 4,
                "drug_event_pair": "warfarin+amiodarone -> bleeding",
            },
        },
    ))
    task = resp["result"]["task"]
    assert task["status"]["state"] == TASK_STATE_COMPLETED
    narrative = task["artifacts"][0]["parts"][1]["data"]["narrative"]
    # Mock fallback derives confidence deterministically from ensemble.
    assert narrative["confidence_level"] == "high"
    assert narrative["bh_q_value"] == 0.01


@pytest.mark.asyncio
async def test_tasks_send_lookup_baseline_completes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    # Point the BaselineStore at a fresh tmpfile so we don't hit disk state.
    monkeypatch.setenv("VIGIL_BASELINE_DB", str(tmp_path / "baseline.sqlite"))

    def _fresh_store() -> Any:
        from vigil.vigil_core.baseline_store.sqlite_baseline import BaselineStore

        store = BaselineStore()
        store.init_schema()
        return store

    set_baseline_store_factory(_fresh_store)
    try:
        resp = await dispatch(_make_envelope(
            METHOD_TASKS_SEND,
            {
                "skillId": SKILL_LOOKUP_BASELINE,
                "input": {
                    "drug_combination": ["warfarin", "amiodarone"],
                    "condition_combination": None,
                    "age_band": "65-74",
                    "sex": "female",
                    "event_condition": "bleeding",
                },
            },
        ))
    finally:
        from vigil.vigil_core.baseline_store.sqlite_baseline import BaselineStore
        set_baseline_store_factory(BaselineStore)

    task = resp["result"]["task"]
    assert task["status"]["state"] == TASK_STATE_COMPLETED
    payload = task["artifacts"][0]["parts"][1]["data"]
    assert payload["found"] is False  # empty store
    assert payload["entry"] is None
    assert isinstance(payload["stratum_hash"], str) and payload["stratum_hash"]


@pytest.mark.asyncio
async def test_tasks_send_verify_signed_report_handles_mismatched_key() -> None:
    # Mint two unrelated ed25519 keypairs so the signature won't verify
    # against the second public key.
    priv = Ed25519PrivateKey.generate()
    other = Ed25519PrivateKey.generate()
    # Sign a fake proof tree with priv, then verify against other's pubkey.
    proof = b"proof-bytes"
    sig_b64 = base64.b64encode(priv.sign(proof)).decode()
    provenance = {
        "resourceType": "Provenance",
        "signature": [{"data": sig_b64}],
        "extension": [{
            "url": "urn:lumen:proof-tree",
            "valueAttachment": {"data": base64.b64encode(proof).decode()},
        }],
    }
    other_pem = other.public_key().public_bytes(
        Encoding.PEM, PublicFormat.SubjectPublicKeyInfo
    ).decode()
    resp = await dispatch(_make_envelope(
        METHOD_TASKS_SEND,
        {
            "skillId": SKILL_VERIFY_SIGNED_REPORT,
            "input": {"provenance": provenance, "public_key_pem": other_pem},
        },
    ))
    task = resp["result"]["task"]
    assert task["status"]["state"] == TASK_STATE_COMPLETED
    payload = task["artifacts"][0]["parts"][1]["data"]
    assert payload["valid"] is False
    assert payload["reason"] == "signature_mismatch"


@pytest.mark.asyncio
async def test_verify_signed_report_succeeds_with_matching_key() -> None:
    priv = Ed25519PrivateKey.generate()
    pub_pem = priv.public_key().public_bytes(
        Encoding.PEM, PublicFormat.SubjectPublicKeyInfo
    ).decode()
    proof = b"verifiable-proof"
    sig_b64 = base64.b64encode(priv.sign(proof)).decode()
    provenance = {
        "resourceType": "Provenance",
        "signature": [{"data": sig_b64}],
        "extension": [{
            "url": "urn:lumen:proof-tree",
            "valueAttachment": {"data": base64.b64encode(proof).decode()},
        }],
    }
    resp = await dispatch(_make_envelope(
        METHOD_TASKS_SEND,
        {
            "skillId": SKILL_VERIFY_SIGNED_REPORT,
            "input": {"provenance": provenance, "public_key_pem": pub_pem},
        },
    ))
    payload = resp["result"]["task"]["artifacts"][0]["parts"][1]["data"]
    assert payload["valid"] is True
    assert payload["reason"] == "signature_valid"


# --------------------------------------------------------------------------- #
# tasks.get + tasks.cancel
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_tasks_get_on_completed_task_returns_state_and_artifacts() -> None:
    sent = await dispatch(_make_envelope(
        METHOD_TASKS_SEND,
        {"skillId": SKILL_LIST_HERO_SCENARIOS, "input": {}},
    ))
    task_id = sent["result"]["task"]["id"]
    got = await dispatch(_make_envelope(
        METHOD_TASKS_GET, {"id": task_id}, request_id=2,
    ))
    task = got["result"]["task"]
    assert task["id"] == task_id
    assert task["status"]["state"] == TASK_STATE_COMPLETED
    assert task["artifacts"], "completed task must carry its artifacts"


@pytest.mark.asyncio
async def test_tasks_get_unknown_task_returns_method_not_found() -> None:
    resp = await dispatch(_make_envelope(
        METHOD_TASKS_GET, {"id": str(uuid.uuid4())},
    ))
    assert resp["error"]["code"] == ERR_METHOD_NOT_FOUND
    assert resp["error"]["message"] == "task_not_found"


@pytest.mark.asyncio
async def test_tasks_cancel_after_completion_returns_completed_state() -> None:
    sent = await dispatch(_make_envelope(
        METHOD_TASKS_SEND,
        {"skillId": SKILL_LIST_HERO_SCENARIOS, "input": {}},
    ))
    task_id = sent["result"]["task"]["id"]
    canceled = await dispatch(_make_envelope(
        METHOD_TASKS_CANCEL, {"id": task_id},
    ))
    # Cancel on a terminal task is a no-op; we return the existing state.
    assert canceled["result"]["task"]["status"]["state"] == TASK_STATE_COMPLETED


@pytest.mark.asyncio
async def test_tasks_cancel_interrupts_running_task() -> None:
    """Race tasks.cancel against a long-running skill via a fake registry entry."""
    # Inject a sleeping skill via the registry's runner (test-only).
    from vigil.vigil_orchestrator.skills import ListHeroScenariosOutput, SkillSpec
    started = asyncio.Event()

    async def _sleeper(_inp: Any) -> ListHeroScenariosOutput:
        started.set()
        await asyncio.sleep(30)  # would exceed cancel race if not interrupted
        return ListHeroScenariosOutput(scenarios=[])

    fake_id = "test.sleeper"
    SKILL_REGISTRY[fake_id] = SkillSpec(
        id=fake_id,
        input_model=skills.ListHeroScenariosInput,
        runner=_sleeper,
    )
    try:
        send_coro = dispatch(_make_envelope(
            METHOD_TASKS_SEND, {"skillId": fake_id, "input": {}},
        ))
        send_task = asyncio.create_task(send_coro)
        await started.wait()
        # Inspect the store for the in-flight task and cancel it.
        store = get_task_store()
        in_flight = [t for t in store._tasks.values()
                     if t.state == TASK_STATE_WORKING and t.skill_id == fake_id]
        assert in_flight, "expected one in-flight task"
        await dispatch(_make_envelope(
            METHOD_TASKS_CANCEL, {"id": in_flight[0].id},
        ))
        sent_resp = await send_task
        assert sent_resp["error"]["code"] == ERR_INTERNAL
        assert sent_resp["error"]["message"] == "task_canceled"
        # And the persisted task is in CANCELED state for a follow-up GET.
        got = await dispatch(_make_envelope(
            METHOD_TASKS_GET, {"id": in_flight[0].id},
        ))
        assert got["result"]["task"]["status"]["state"] == TASK_STATE_CANCELED
    finally:
        SKILL_REGISTRY.pop(fake_id, None)


# --------------------------------------------------------------------------- #
# Error paths
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_skill_raises_value_error_bounded_internal_error() -> None:
    """Skill raising ValueError → -32603 with bounded message and NO stack trace."""
    from vigil.vigil_orchestrator.skills import ListHeroScenariosOutput, SkillSpec

    fake_id = "test.boom"
    boom_message = "exploded: " + ("X" * 800)  # forces truncation

    async def _boom(_inp: Any) -> ListHeroScenariosOutput:
        raise ValueError(boom_message)

    SKILL_REGISTRY[fake_id] = SkillSpec(
        id=fake_id,
        input_model=skills.ListHeroScenariosInput,
        runner=_boom,
    )
    try:
        resp = await dispatch(_make_envelope(
            METHOD_TASKS_SEND, {"skillId": fake_id, "input": {}},
        ))
    finally:
        SKILL_REGISTRY.pop(fake_id, None)
    assert resp["error"]["code"] == ERR_INTERNAL
    # Bounded message
    assert len(resp["error"]["message"]) <= MAX_ERROR_MESSAGE_CHARS
    # Type name surfaced but NO stack-trace fragments
    assert "ValueError" in resp["error"]["message"]
    for forbidden in ("Traceback", "  File ", "line ", "raise "):
        assert forbidden not in resp["error"]["message"]
        if "data" in resp["error"]:
            assert forbidden not in repr(resp["error"]["data"])
    assert resp["error"]["data"]["error_type"] == "ValueError"


@pytest.mark.asyncio
async def test_skill_timeout_marks_task_canceled() -> None:
    """A skill that exceeds the 60s timeout returns -32603 + CANCELED state."""
    from vigil.vigil_orchestrator.skills import ListHeroScenariosOutput, SkillSpec

    fake_id = "test.timeout"

    async def _hangs(_inp: Any) -> ListHeroScenariosOutput:
        await asyncio.sleep(3600)
        return ListHeroScenariosOutput(scenarios=[])

    SKILL_REGISTRY[fake_id] = SkillSpec(
        id=fake_id,
        input_model=skills.ListHeroScenariosInput,
        runner=_hangs,
    )
    # Patch the timeout window down so the test runs in <1s but exercises the
    # same code path as the production 60s bound.
    import vigil.vigil_orchestrator.skills as skills_mod
    original = skills_mod.SKILL_TIMEOUT_SECONDS
    skills_mod.SKILL_TIMEOUT_SECONDS = 0.2  # type: ignore[assignment]
    try:
        resp = await dispatch(_make_envelope(
            METHOD_TASKS_SEND, {"skillId": fake_id, "input": {}},
        ))
    finally:
        skills_mod.SKILL_TIMEOUT_SECONDS = original  # type: ignore[assignment]
        SKILL_REGISTRY.pop(fake_id, None)
    assert resp["error"]["code"] == ERR_INTERNAL
    assert resp["error"]["message"] == "skill_timeout"
    # And the task state is CANCELED, not stuck in WORKING.
    task_id = resp["error"]["data"]["taskId"]
    got = await dispatch(_make_envelope(METHOD_TASKS_GET, {"id": task_id}))
    assert got["result"]["task"]["status"]["state"] == TASK_STATE_CANCELED


@pytest.mark.asyncio
async def test_missing_skill_id_returns_invalid_params() -> None:
    resp = await dispatch(_make_envelope(METHOD_TASKS_SEND, {}))
    assert resp["error"]["code"] == ERR_INVALID_PARAMS
    assert resp["error"]["message"] == "missing_skillId"


@pytest.mark.asyncio
async def test_unknown_skill_id_returns_method_not_found() -> None:
    resp = await dispatch(_make_envelope(
        METHOD_TASKS_SEND, {"skillId": "no.such.skill", "input": {}},
    ))
    assert resp["error"]["code"] == ERR_METHOD_NOT_FOUND
    assert resp["error"]["message"] == "skill_not_found"


@pytest.mark.asyncio
async def test_invalid_input_returns_invalid_params() -> None:
    """Pydantic ValidationError → -32602."""
    resp = await dispatch(_make_envelope(
        METHOD_TASKS_SEND,
        {
            "skillId": SKILL_LOOKUP_BASELINE,
            # missing the required `event_condition` field
            "input": {"drug_combination": ["warfarin"]},
        },
    ))
    assert resp["error"]["code"] == ERR_INVALID_PARAMS
    assert resp["error"]["message"] == "input_validation_failed"
    assert resp["error"]["data"]["n_errors"] >= 1


# --------------------------------------------------------------------------- #
# Concurrency + LRU
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_concurrent_tasks_send_all_complete() -> None:
    envelopes = [
        _make_envelope(
            METHOD_TASKS_SEND,
            {"skillId": SKILL_LIST_HERO_SCENARIOS, "input": {}},
            request_id=i,
        )
        for i in range(10)
    ]
    responses = await asyncio.gather(*(dispatch(e) for e in envelopes))
    assert len(responses) == 10
    task_ids = set()
    for r in responses:
        assert r["result"]["task"]["status"]["state"] == TASK_STATE_COMPLETED
        task_ids.add(r["result"]["task"]["id"])
    # 10 distinct task ids — each send minted its own UUID.
    assert len(task_ids) == 10


@pytest.mark.asyncio
async def test_lru_eviction_drops_oldest_task_beyond_capacity() -> None:
    """Direct exercise of the bounded store: 1001th insert evicts the 1st."""
    store = _TaskStore(max_tasks=MAX_TASKS)
    from vigil.vigil_orchestrator.jsonrpc import _Task

    first_id = "first-task"
    store.insert(_Task(
        id=first_id, context_id="c", skill_id="x",
        state=TASK_STATE_COMPLETED,
    ))
    for i in range(MAX_TASKS):  # MAX_TASKS more inserts → first must evict
        store.insert(_Task(
            id=f"task-{i}", context_id="c", skill_id="x",
            state=TASK_STATE_COMPLETED,
        ))
    assert len(store) == MAX_TASKS
    assert first_id not in store
    # The freshest task survived
    assert f"task-{MAX_TASKS - 1}" in store


# --------------------------------------------------------------------------- #
# Skill registry sanity
# --------------------------------------------------------------------------- #


def test_skill_registry_has_five_skills() -> None:
    ids = list_skill_ids()
    assert len(ids) == 5
    assert SKILL_SCAN_WORKSPACE in ids
    assert SKILL_EXPLAIN_CLUSTER in ids
    assert SKILL_LOOKUP_BASELINE in ids
    assert SKILL_VERIFY_SIGNED_REPORT in ids
    assert SKILL_LIST_HERO_SCENARIOS in ids


def test_ed25519_keypair_roundtrip_helper_works() -> None:
    """Sanity-check the helper used by the verify tests."""
    priv = Ed25519PrivateKey.generate()
    pem = priv.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
    assert b"BEGIN PRIVATE KEY" in pem

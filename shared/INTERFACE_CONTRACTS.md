# shared/ — Interface Contracts

_Co-owned by the Lumen and Vigil orchestrators. Source of truth for the cross-product API surface that both products consume. Version 0.5 — CODE-004 lands `shared/llm/` v1 (litellm wrapper + bounded tool-use loop) and closes the `gemini_model` debt by moving the model string out of `shared/types/config.py` and into `shared/llm/`. v0.1 read contract for `shared/fhir/` remains binding._

---

## Change-control protocol

1. Any change to a `shared/` module's public surface (function signatures, exported types, default behavior, observable side-effects) requires a PR.
2. Both orchestrators must approve the PR via the human (route review back through your orchestrator session, not directly to the PR).
3. Document material changes in this file's "Decision log" section below before merging.
4. CI must remain green; the cross-surface schema-diff test (see [LUMEN_ANTIFRAGILITY.md §3](../docs/LUMEN_ANTIFRAGILITY.md) → "Pydantic schema drift" P=0.10 item) gates merges.

**What does NOT require co-approval:** purely internal helpers, docstring updates, type narrowing that doesn't change call sites, test additions, and version-pin bumps inside the locked dep set ([FINAL_DECISIONS.md §1.8](../docs/FINAL_DECISIONS.md) → "Locked dep set").

---

## Module surfaces (current state)

### `shared/types/`

| Symbol | Defined in | Status | Notes |
|---|---|---|---|
| `Settings` (env config) | [config.py](types/config.py) | v0 placeholder | LLM model strings now live exclusively in `shared/llm/` (CODE-004). `gemini_api_key` retained for legacy archive readers; new code reads `<PROVIDER>_API_KEY` directly via litellm. |
| `compute_due_date_from_timing` | [helpers.py](types/helpers.py) | v0 carryover from medsafe_core | Used by FHIR Task draft tools. |
| `coerce_due_date` | [helpers.py](types/helpers.py) | v0 carryover | Same. |
| `collect_patient_classes` | [helpers.py](types/helpers.py) | v0 carryover | Imports `lumen.lumen_core.fast_path.normalizer` (post-CODE-006 migration). |
| `FHIRContext`, `CodedConcept`, `MedicationExposure`, `Observation`, `Allergy`, `AllergySeverity`, `DataCompleteness`, `Recommendation`, `RecommendationAction`, `PatientState`, `FhirResource` | [clinical.py](types/clinical.py) | **v1 (CODE-002)** | Clinical domain primitives. All `frozen=True`; round-trip lossless. Pinned to LUMEN_SPEC.md §5 build_patient_state / verify_recommendation I/O. |
| `Verdict`, `UndeterminedReason`, `TheoremSeverity`, `TheoremCitation`, `VerificationResult`, `TrajectoryBand`, `InformationAction` | [verification.py](types/verification.py) | **v1 (CODE-002)** | Engine outputs (verify / simulate / VOI). `UndeterminedReason` enum is 4-valued: `data_insufficient`, `guideline_gap`, `solver_timeout`, `decidability_gap`. |
| `LumenBrief`, `BriefTemplate`, `BriefTable`, `BriefTask`, `BriefTransaction`, `VoiRanking`, `AdversarialAlternative` | [brief.py](types/brief.py) | **v1 (CODE-002)** | Five-section composition emitted by `compose_lumen_brief` (spec §5.5). Signed into the audit chain by CODE-005. |
| `AuditEntry` | [audit.py](types/audit.py) | **v1 (CODE-002)** | Forward hash-chain row. 64-hex `prev_hash` / `this_hash`, ed25519 `signature` (base64), ISO timestamp, `payload: dict`. Consumed by CODE-005. |

### `shared/fhir/`

**Pinned cross-product contract (v0.1, ratified 2026-05-10 by Lumen orchestrator).** Vigil's V-CODE-101 stub at [shared/fhir/client.py](fhir/client.py) (commit `15e9530`) establishes the read-side surface. CODE-003's canonical implementation MUST preserve every symbol below, either by name or via a documented rename + grep-equivalent. Breaking changes require both-orchestrator approval at the cross-product sync.

| Symbol | Status | Surface contract (do not break) |
|---|---|---|
| `FhirClient(base_url, *, bearer_token=None, min_delay_s=0.1, max_retries=3, timeout_s=10.0, transport=None)` | **v0.2 (CODE-003)** | Constructor signature preserved from v0.1. Adding kwargs OK; removing/renaming the listed kwargs is breaking. |
| `await client.get(path, params=None) -> dict[str, Any]` | **v0.2 (CODE-003)** | Single-GET surface. Pinned by V-CODE-101 cohort builder. |
| `async for resource in client.iter_search(rtype, params)` | **v0.2 (CODE-003)** | Paged-search async iterator; yields each entry's `resource` dict and follows `link[rel=next]`. Pinned by V-CODE-101. |
| `client.request_count: int` | **v0.2 (CODE-003)** | Monotonic counter across **all** verbs (GET / search / POST / PUT / DELETE). **Pinned by V-CODE-101's ≤500-GETs/cohort-build budget.** Removing this breaks Vigil's acceptance test. |
| `DEFAULT_MIN_REQUEST_DELAY_S = 0.1` | **v0.2 (CODE-003)** | Operational primitive — 100 ms inter-request spacing. Tunable per-instance via `min_delay_s=…`. |
| `DEFAULT_MAX_RETRIES = 3` | **v0.2 (CODE-003)** | TinyDx pattern: bounded retry on httpx transport errors and HTTP 5xx via tenacity. |
| `DEFAULT_TIMEOUT_S = 10.0` | **v0.2 (CODE-003)** | Per-request HTTP timeout. |
| `DEFAULT_USER_AGENT` | **v0.2 (CODE-003)** | Project-identifying User-Agent header. |
| `FHIRContext` (Pydantic BaseModel, frozen) + `FHIR_CONTEXT` ContextVar + `require_fhir_context()` + `FHIRContextMiddleware` | **v0.2 (CODE-003)** | Pharmacovigil ContextVar pattern (LUMEN_SPEC §4.7). Middleware implements TrustedRisk `_FRAMEWORK_RPC_METHODS` bypass (LUMEN_SPEC §4.6) so `initialize` / `tools/list` / `ping` succeed without FHIR context. |
| `TransactionBundle.add(resource_type, resource, *, method="POST"\|"PUT"\|"DELETE") -> str` | **v0.2 (CODE-003)** | Pydantic-backed composer. Every `entry.fullUrl` is `urn:uuid:<v4>` (validated; HAPI 502s otherwise — memory-locked invariant). PUT/DELETE methods require `resource["id"]` so the typed `<rtype>/<id>` URL can be built. |
| `client.post(path, body) / put(path, body) / delete(path)` | **v0.2 (CODE-003)** | Write surface. Same throttle + retry as `get`. Each call increments `request_count`. |

**Vigil drop-in:** With CODE-003 merged, Vigil drops the V-CODE-101 stub (commit `15e9530` at `shared/fhir/client.py` on `claude/zen-euler-1a05cf`) during their rebase. Imports remain `from shared.fhir import FhirClient`; the contract above guarantees byte-equivalent semantics on every pinned symbol.

### `shared/llm/`

| Symbol | Defined in | Status | Notes |
|---|---|---|---|
| `complete(messages, *, model=None, max_tokens=None, **kwargs) -> str` | [client.py](llm/client.py) | **v1 (CODE-004)** | Thin litellm wrapper. Returns the assistant message text content (or `""` for tool-only / null-content turns). `**kwargs` is forwarded to `litellm.completion` so callers can pass `temperature`, `response_format`, etc. |
| `complete_with_tools(messages, tools, *, tool_executor=None, max_iterations=10, model=None, **kwargs) -> ToolLoopResult` | [client.py](llm/client.py) | **v1 (CODE-004)** | Bounded tool-use loop (po-community-a2a pattern). Caller-supplied `tool_executor: (name, args) -> str` runs each tool call and the result is fed back to the LLM. A model that always returns tool calls terminates at exactly `max_iterations` with `terminated_at_cap=True`. |
| `ToolLoopResult` (frozen dataclass) | [client.py](llm/client.py) | **v1 (CODE-004)** | Fields: `final_message: str`, `tool_calls: list[dict]`, `iterations: int`, `terminated_at_cap: bool`. |
| `DEFAULT_PROVIDER = "gemini"` | [client.py](llm/client.py) | **v1 (CODE-004)** | Used when `LITELLM_PROVIDER` is unset and `LITELLM_MODEL` is bare. |
| `DEFAULT_MODEL = "gemini/gemini-2.5-flash"` | [client.py](llm/client.py) | **v1 (CODE-004)** | Used when `LITELLM_MODEL` is unset. **Single allowed location for any LLM model string in the repo.** CI greps for `claude-3`, `gpt-4`, `o1-`, `haiku`, `gemini-` outside `shared/llm/` and fails. |
| Provider/model env selection (`LITELLM_PROVIDER`, `LITELLM_MODEL`) | [client.py](llm/client.py) | **v1 (CODE-004)** | Read lazily on every call; supports both bare (`claude-sonnet-4-6`) and provider-qualified (`anthropic/claude-sonnet-4-6`) `LITELLM_MODEL` values. API keys read by litellm via `<PROVIDER>_API_KEY` env (GEMINI_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY). |

### `shared/audit/`

| Symbol | Defined in | Status | Notes |
|---|---|---|---|
| `ForwardHashChain(store_path)` | [forward_chain.py](audit/forward_chain.py) | **v1 (CODE-005)** | SHA-256 chained refs (NOT RFC 6962 Merkle). Atomic JSONL writes via temp-file + `os.replace`. |
| `chain.append(payload) -> AuditEntry` | [forward_chain.py](audit/forward_chain.py) | **v1 (CODE-005)** | Reads previous entry, computes `SHA256(prev_hash + canonical_json(payload))`. Propagates filesystem errors. |
| `chain.verify() -> tuple[bool, int]` | [forward_chain.py](audit/forward_chain.py) | **v1 (CODE-005)** | `(True, -1)` if intact else `(False, first_bad_index)`. Returns False on tamper (does NOT raise); raises `ChainIntegrityError` only on filesystem-level failure. Tamper is a normal, well-defined result; an unreadable chain is a different incident. |
| `ChainIntegrityError` | [forward_chain.py](audit/forward_chain.py) | **v1 (CODE-005)** | Filesystem-level failure only. |
| `Signer(private_key_path=None)` | [certificates.py](audit/certificates.py) | **v1 (CODE-005)** | Loads from `LUMEN_SIGNING_KEY_PATH` env if path is None. **Raises** on key-load failure (verification primitive). |
| `Signer.sign(message: bytes) -> str` | [certificates.py](audit/certificates.py) | **v1 (CODE-005)** | Returns base64-encoded ed25519 signature. Propagates. |
| `verify_signature(public_key, message, sig_b64) -> bool` | [certificates.py](audit/certificates.py) | **v1 (CODE-005)** | Module-level verifier. |
| `compose_provenance(*, verification_id, patient_id, verdict, recommendation, proof_tree, signer, chain_index) -> dict` | [certificates.py](audit/certificates.py) | **v1 (CODE-005)** | FHIR R4 Provenance JSON dict with signed proof-tree attachment, audit-chain-index extension, v4-UUID id (HAPI invariant). Consumed by CODE-113 `emit_proof_certificate` and CODE-501 `compose_lumen_brief`. |
| `gen_keypair(out_dir) -> tuple[Path, Path]` | [keys.py](audit/keys.py) | **v1 (CODE-005)** | PEM PKCS8 private + SubjectPublicKeyInfo public. |
| `load_private_key`, `load_private_key_pem`, `load_public_key` | [keys.py](audit/keys.py) | **v1 (CODE-005)** | Raise on missing or wrong format. `load_private_key_pem` supports Fly/env-secret deployments where PEM content is stored directly rather than mounted as a file. |
| `AuditLogger(chain, signer)` | [logger.py](audit/logger.py) | **v1 (CODE-005)** | Swallowing audit logger. |
| `AuditLogger.emit_event(event_type, payload) -> AuditEntry \| None` | [logger.py](audit/logger.py) | **v1 (CODE-005)** | **Swallows exceptions** (`try / except Exception: pass`) per FINAL_DECISIONS.md §1.5. Surfaces swallowed errors via `structlog` (`audit.swallowed` event). Returns the signed entry on success, None on swallowed failure. A failing logger must never crash a clinical tool call. |

---

## Cross-product invariants (CI-enforced)

These are wired into `.github/workflows/ci.yml` and gated by greps. Changing the rules requires both orchestrators' approval.

| Invariant | Enforcement | Rationale source |
|---|---|---|
| `uvicorn --workers 1` everywhere | grep `Dockerfile*` and `*.toml` for `--workers`; fail if any value ≠ 1 | [LUMEN_SPEC.md §0 #18](../docs/LUMEN_SPEC.md) — multi-worker splits in-process session cache → SESSION_EXPIRED |
| No LLM model strings outside `shared/llm/` | grep `claude-3`, `gpt-4`, `o1-`, `haiku`, `gemini-` across `lumen/`, `vigil/`, `shared/` except `shared/llm/` and this file | [LUMEN_SPEC.md §14 #13](../docs/LUMEN_SPEC.md) — LLM hot-pinned to one module |
| All `Bundle.entry.fullUrl` are `urn:uuid:<v4>` | pytest fixture validates every committed FHIR bundle | HAPI invariant (memory-locked) |
| Every clinical claim carries provenance | pytest in `*/eval/` checks every returned claim has `(fhir_ref, source_citation, retrieval_timestamp)` | [START_HERE.md §3](../docs/execution_prep/START_HERE.md) hard guardrail |

---

## Decision log

| Date | Decision | Rationale |
|---|---|---|
| 2026-05-10 | INTERFACE_CONTRACTS.md created as v0.1 stub | Required by orchestrator role definition and START_HERE.md; was missing post-bootstrap. |
| 2026-05-10 | `shared/types/config.py:15` `gemini_model` default discrepancy flagged (`gemini-3.1-flash-lite-preview` vs spec's `gemini/gemini-2.5-flash`) | Defer resolution to CODE-004; tracked in decision log so it doesn't get lost. |
| 2026-05-10 | **CODE-002 landed** — `shared/types/` split into `clinical.py` / `verification.py` / `brief.py` / `audit.py`, re-exported via `__init__.py`. 43 pytest cases pass (35 round-trip + 8 enum/field invariants). `mypy --strict shared/types/` clean. 100% coverage on the new modules. Gate `--cov=shared.types --cov-fail-under=80` wired into `pyproject.toml`. | LUMEN_IMPLEMENTATION_PLAN.md §3.0 CODE-002. Deviation from plan: types live under `shared/types/` (not `lumen_core/types.py`) so Vigil can import the same surface — confirmed by orchestrator prompt. Sub-models (`CodedConcept`, `MedicationExposure`, `Observation`, `Allergy`, `FhirResource`, `DataCompleteness`, `BriefTemplate/Table/Task/Transaction`, `VoiRanking`, `AdversarialAlternative`) added beyond the plan's bullet list because they appear inline in spec §5 schemas. |
| 2026-05-10 | **`shared/fhir/client.py` v0.1 cross-product contract pinned.** Vigil's V-CODE-101 stub at commit `15e9530` (205 lines) ratified as the read-side surface. CODE-003 MUST preserve `FhirClient` constructor, `get()`, `iter_search()`, `request_count` property, and the four `DEFAULT_*` constants. Vigil's V-CODE-101 acceptance test enforces the ≤500-GETs/build budget via `request_count` — removing that property breaks Vigil. CODE-003 ADDS the `FHIRContext` ContextVar + middleware + write surface + Transaction Bundle composer. | Cross-product coordination via human relay; both orchestrators agreed. Vigil-side action: drop stub + swap import once CODE-003 lands. Lumen-side action: bake this contract into CODE-003's spawn prompt. |
| 2026-05-10 | **`shared/fhir/` v0.2 anticipated** — CODE-003 will bump the surface to v0.2 by adding the write side (POST/PUT/DELETE), `FHIRContext` ContextVar + FastAPI middleware, and the Transaction Bundle composer. The v0.1 read surface above remains binding under v0.2 — v0.2 is strictly additive. | Vigil approval recorded in cross-product protocol ratification message (2026-05-10). |
| 2026-05-10 | **Cross-product operating protocol ratified.** Both orchestrators (via human relay) approved Rules 1–4: (1) rebase-before-push hard rule, (2) PR-canonical merging via `gh pr merge --squash --delete-branch` with the documented exception for orchestrator standup + decision-log appends, (3) `shared/` writes need cross-product approval before commit (this PR is the first exercise), (4) end-of-day cross-product standup at `docs/standups/cross-product-YYYY-MM-DD.md` with level-2 timestamped headers (Vigil amendment) so concurrent appends auto-merge. Format starts 2026-05-11. See `docs/CROSS_PRODUCT_PROTOCOL.md`. | Day-1 friction: branch divergence, duplicate pyproject work, stale PR SHAs, retroactive `shared/fhir/` contract pinning. Protocols cost minutes per day; prevent each failure mode. |
| 2026-05-10 | **`DataCompleteness` name-collision flagged.** Both `shared/types/clinical.py:DataCompleteness` (Lumen, patient-scope: lab freshness per-patient) and `vigil/vigil_core/types.py:DataCompleteness` (Vigil, workspace-scope: cohort-level data freshness) collide on the symbol name with different semantics. **Vigil-side resolution:** rename Vigil's type to `WorkspaceDataCompleteness` during the `claude/zen-euler-1a05cf` rebase onto main `9ef82ae`. Lumen's per-patient `DataCompleteness` keeps its name. To be confirmed at the first cross-product standup (2026-05-11). | Caught during Vigil's protocol-ratification reply. Surface clash would have caused mypy / pylint confusion + reviewer drift if left. |
| 2026-05-11 | **CODE-005 landed** — `shared/audit/` brought from empty placeholder to v1: `forward_chain.py` (ForwardHashChain + ChainIntegrityError, atomic temp-file + `os.replace` write), `keys.py` (gen_keypair + load_{private,public}_key), `certificates.py` (Signer + verify_signature + compose_provenance for FHIR R4 Provenance), `logger.py` (swallowing AuditLogger). 27 audit tests pass (chain tamper detection, atomic-write recovery, signer round-trip, Provenance shape, logger-swallows). `mypy --strict shared/audit/` clean. **Safety semantics pinned per FINAL_DECISIONS.md §1.5:** chain `verify()` returns `(False, idx)` on tamper (does NOT raise — tamper is a normal result); `ChainIntegrityError` is reserved for filesystem-level failure; `Signer.__init__` / `Signer.sign` propagate; `AuditLogger.emit_event` is the ONE swallowing primitive and surfaces losses via `structlog` (`audit.swallowed` event). | LUMEN_IMPLEMENTATION_PLAN.md §3.0 CODE-005. **Deviation from plan:** `verify()` returns False on tamper rather than raising — raising is reserved for the filesystem-level case so tamper detection and chain unavailability are distinguishable at the call site. `emit_event` returns `AuditEntry \| None` (not bare `None`). `compose_provenance` takes a required `chain_index: int` kwarg. |
| 2026-05-11 | **CODE-004 landed — `shared/llm/` v1 + `gemini_model` debt closed.** Canonical litellm wrapper at `shared/llm/client.py`: `complete(messages, *, model=None, max_tokens=None, **kwargs) -> str` and `complete_with_tools(messages, tools, *, tool_executor=None, max_iterations=10, ...) -> ToolLoopResult`. Defaults pinned to `gemini` / `gemini/gemini-2.5-flash` per LUMEN_SPEC.md §11/§11.1; provider/model swappable via `LITELLM_PROVIDER` + `LITELLM_MODEL` env (lazy read, supports bare or provider-qualified model strings). Bounded loop terminates at exactly `max_iterations` LLM round-trips even if the LLM keeps requesting tool calls (po-community-a2a pattern). 15 new tests in `tests/test_llm_client.py` (all-mocked, no real API calls); `mypy --strict shared/llm/` clean; coverage 95% on the new module. **`gemini_model` debt resolved**: removed `gemini_model` field from `shared/types/config.py`, removed the `shared/types/config.py` exclusion from both the `enforce-llm-pinning` CI grep and the local mirror in `tests/test_ci_invariants.py`. **`medsafe_core/llm/` absorbed via `git mv`**: pure-rename commit preserves history of `cache.py`, `client.py`, `schemas.py`, `prompts/*`; the orphaned legacy files (Phase-1/3 structured-output schemas + Gemini-SDK-shaped prompts, only consumed by archive trees) were pruned in the same change since the new litellm wrapper replaces the `GeminiClient.generate_structured` surface they were built for. Coverage gate combined: `--cov=shared.types --cov=shared.fhir --cov=shared.audit --cov=shared.llm`. | LUMEN_IMPLEMENTATION_PLAN.md §3.0 CODE-004. **Deviation from plan:** the spawn prompt directed `shared/llm/` (not `lumen_core/llm/` as the plan text reads) — using `shared/llm/` keeps the Vigil explain-path call site (CI's `enforce-llm-pinning` allow-list already includes `vigil/vigil_core/explain/`) on the same import surface as Lumen's adversary path. **`tool_executor` extension beyond the plan:** the bounded loop accepts an optional `(name, args) -> str` callback so call sites can actually wire tools (CODE-401 adversary, etc.) — the default no-op preserves the plan's "loop terminates regardless" property and is what the iteration-cap test exercises. |
| 2026-05-11 | **CODE-003 landed — `shared/fhir/` v0.2.** Canonical implementation of the v0.1 read surface preserved byte-equivalent (constructor, `get`, `iter_search`, `request_count`, four `DEFAULT_*` constants); v0.2 additions land strictly additive: write surface (`post` / `put` / `delete`), `FHIRContext` Pydantic model + `FHIR_CONTEXT` ContextVar + `FHIRContextMiddleware` (with `_FRAMEWORK_RPC_METHODS` bypass per LUMEN_SPEC §4.6), and `TransactionBundle` composer that emits `urn:uuid:<v4>` fullUrls. `medsafe_core/fhir/` absorbed into `shared/fhir/` with `git mv` (history preserved). 44 new tests added (v0.1 contract preservation: 15; client behavior: 18; transaction composer: 11). `mypy --strict shared/fhir/` clean. **Vigil-side action:** drop the V-CODE-101 stub on next rebase — `from shared.fhir import FhirClient` continues to work unchanged. Coverage gate combined with CODE-005's: `--cov=shared.types --cov=shared.fhir --cov=shared.audit`. | LUMEN_IMPLEMENTATION_PLAN.md §3.0 CODE-003. v0.1 contract pinning from 2026-05-10 preserved the cross-product cohort-builder budget; v0.2 surface specified in the same decision-log entry is now in code. **Rule 1 rebase resolution:** the anticipated pyproject.toml coverage-line conflict materialized at merge time when CODE-003 rebased atop CODE-005 (already on main) — combined the three scopes (`shared.types,fhir,audit`) per protocol. Deviation from plan: `shared/fhir/resource_builders.py` (pre-Lumen FHIR resource constructors) carried over inside the rename for the eventual port into `lumen/lumen_mcp/tools/` (CODE-109+); kept out of the v0.2 public surface and omitted from the coverage gate. Archive trees retain `medsafe_core.fhir` imports unchanged. |

---

## When in doubt

- Orchestrators: re-read [docs/FINAL_DECISIONS.md](../docs/FINAL_DECISIONS.md) and [docs/CRITICAL_REVIEW.md](../docs/CRITICAL_REVIEW.md).
- Execution sessions: read your product's `*_SPEC.md` and the relevant `*_IMPLEMENTATION_PLAN.md` section; if it touches `shared/`, also read this file.
- Conflicts between this file and a product spec → flag to the human; both orchestrators decide at the cross-product sync.

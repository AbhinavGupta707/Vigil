# Vigil — Architecture (V-CONT-006)

> Module-path map + engine wiring + data flow + determinism guarantees. Source of truth for "where does X live in the repo." Mermaid diagrams render inline on GitHub. For statistical methodology rationale, see [`METHODOLOGY.md`](METHODOLOGY.md). For end-to-end story, see [`../JUDGING.md`](../JUDGING.md).

---

## 1. Architecture diagram — A2A → MCP → 5 engines

```mermaid
graph LR
  Operator([Operator in PO]) -->|workspace-scope prompt| A2A
  subgraph A2A_LAYER["A2A workspace-scope agent · vigil/vigil_orchestrator/"]
    A2A[vigil_orchestrator/<br/>Vigil A2A · /rpc · /a2a-http-json<br/>card.py · skills.py · jsonrpc.py]
  end
  A2A -->|HTTP JSONRPC| MCP
  subgraph MCP_LAYER["MCP server · vigil/vigil_mcp/"]
    MCP[vigil_mcp/<br/>FastMCP on / and /mcp<br/>experimental.workspace_scope = true<br/>experimental.fhir_context_required = false<br/>server.py · middleware.py · instructions.py]
  end
  MCP --> SCAN
  MCP --> DETECT
  MCP --> EXPLAIN
  MCP --> WRITE
  MCP --> BASELINE
  subgraph ENGINES["5 engines · vigil/vigil_core/"]
    SCAN["SCAN<br/>vigil_core/scan/<br/>cohort_builder.py · strata.py · events.py"]
    DETECT["DETECT<br/>vigil_core/detect/<br/>poisson_z.py · bocpd.py · cusum.py · ensemble.py"]
    EXPLAIN["EXPLAIN<br/>vigil_core/explain/<br/>llm_narrative.py · guideline_cite.py<br/><b>(only LLM use)</b>"]
    WRITE["WRITE<br/>vigil_core/write/<br/>detected_issue.py · workspace_signal.py · audit.py"]
    BASELINE["BASELINE<br/>vigil_core/baseline_store/<br/>sqlite_baseline.py · seed.py (FAERS)"]
  end
  SCAN -.->|reads| FHIR[(Prompt Opinion<br/>FHIR workspace)]
  WRITE -.->|writes Composition +<br/>DetectedIssue + Provenance<br/>+ AuditEvent| FHIR
  BASELINE -.->|seed · 30 top<br/>drug-event pairs| FAERS[(openFDA FAERS<br/>seed parquet)]
```

**Workspace-scope contract.** The A2A agent card declares `agent_scope=workspace`. The MCP server declares `experimental.workspace_scope.value=true` and `experimental.fhir_context_required.value=false`. Together these signal to Prompt Opinion that **no selected patient is required** — Vigil receives the workspace ID via the `ai.promptopinion/fhir-context` extension and reads broadly.

**14 MCP tools** total, in 5 verb-keyed bundles: 3 `scan/` + 5 `detect/` + 2 `explain/` + 3 `write/` + 1 `baseline/`. Full schemas in `docs/VIGIL_SPEC.md` §5.

---

## 2. Cross-product dependency map (`shared/` import graph)

Vigil shares foundational infrastructure with Lumen via the `shared/` top-level package. Every Vigil subtree's `shared/*` imports are listed below.

```mermaid
graph TD
  subgraph VIGIL["vigil/"]
    V_SCAN[vigil_core/scan/]
    V_DETECT[vigil_core/detect/]
    V_EXPLAIN[vigil_core/explain/]
    V_WRITE[vigil_core/write/]
    V_BASELINE[vigil_core/baseline_store/]
    V_MCP[vigil_mcp/]
    V_ORCH[vigil_orchestrator/]
    V_EVALS[evals/]
  end
  subgraph SHARED["shared/ · cross-product"]
    S_FHIR["shared/fhir/<br/>client.py · context.py<br/>resource_builders.py · transactions.py"]
    S_AUDIT["shared/audit/<br/>certificates.py · forward_chain.py<br/>keys.py · logger.py · ed25519"]
    S_LLM["shared/llm/<br/>client.py · litellm wrapper<br/>bounded loop"]
    S_TYPES["shared/types/<br/>audit.py · brief.py · clinical.py<br/>config.py · verification.py"]
  end
  V_SCAN --> S_FHIR
  V_SCAN --> S_TYPES
  V_DETECT --> S_TYPES
  V_EXPLAIN --> S_LLM
  V_EXPLAIN --> S_TYPES
  V_WRITE --> S_FHIR
  V_WRITE --> S_AUDIT
  V_WRITE --> S_TYPES
  V_BASELINE --> S_TYPES
  V_MCP --> S_FHIR
  V_MCP --> S_TYPES
  V_ORCH --> S_TYPES
  V_EVALS --> S_TYPES
  V_EVALS --> S_AUDIT
```

**Read-side.** `shared/fhir/` — the v0.1 cross-product FHIR client contract (see `shared/INTERFACE_CONTRACTS.md`). Vigil's stub became the pinned contract; Lumen's canonical implementation preserves the surface. `FhirClient.iter_search` yields full `Bundle.entry` objects, not stripped resources.

**Write-side.** `shared/audit/` — ed25519 `Signer`, `compose_provenance`, `ForwardHashChain` (append-only JSONL with `SHA256(prev_hash || canonical_json(payload))` chaining), `gen_keypair`, `load_public_key`, `verify_signature`. Both Lumen `LumenBrief` and Vigil `Composition` resources back onto the same primitives.

**LLM access.** `shared/llm/` — the litellm wrapper. **Only** `vigil/vigil_core/explain/llm_narrative.py` imports it on the Vigil side. CI rejects any LLM client invocation outside the cross-product allow-list (`vigil/vigil_core/explain/` + `shared/llm/` + Lumen's adversary path) and fails the build if violated.

**Type surface.** `shared/types/` — Pydantic v2 contracts. The cross-surface schema diff test (`tests/integration/test_cross_surface_schema.py`) fires both products' surfaces and asserts equivalence — catches drift instantly.

---

## 3. Data flow — workspace scan to signed FHIR transaction Bundle

```mermaid
flowchart TD
  WS[(FHIR workspace<br/>65 patients in demo)]
  WS -->|FhirClient.iter_search| COHORT
  COHORT["scan/cohort_builder.py<br/>Polars cohort index<br/>(Patient · MedicationRequest ·<br/>Condition · Observation · Encounter)"]
  COHORT --> STRATA
  STRATA["scan/strata.py<br/>by drug · by drug-combo<br/>by condition · by age band<br/>by sex"]
  STRATA --> EVENTS
  EVENTS["scan/events.py<br/>adverse-event extraction<br/>Condition + Observation<br/>(e.g. INR > 4 · creatinine 1.5× baseline)"]
  EVENTS --> POISSON
  EVENTS --> BOCPD
  EVENTS --> CUSUM
  POISSON["detect/poisson_z.py<br/>z = (obs − exp) / √exp<br/>threshold 3.0"]
  BOCPD["detect/bocpd.py<br/>run-length posterior<br/>(Adams & MacKay 2007)<br/>threshold 0.95"]
  CUSUM["detect/cusum.py<br/>cumulative-sum chart<br/>(Page 1954)<br/>threshold 4.0"]
  POISSON --> ENSEMBLE
  BOCPD --> ENSEMBLE
  CUSUM --> ENSEMBLE
  ENSEMBLE["detect/ensemble.py<br/>ALL THREE MUST AGREE<br/>+ Benjamini–Hochberg q-value<br/>across stratum grid (1995)"]
  ENSEMBLE -->|fired Signals| EXPLAIN
  EXPLAIN["explain/llm_narrative.py<br/>(LLM only here)<br/>+ guideline_cite.py<br/>(FDA · NICE · Beers)"]
  EXPLAIN --> WRITE
  WRITE["write/detected_issue.py per-patient<br/>+ write/workspace_signal.py Composition<br/>+ write/audit.py ed25519 Provenance"]
  WRITE -->|FHIR transaction Bundle<br/>signed Composition + DetectedIssue ×N +<br/>Provenance + AuditEvent| OUT[(Workspace write-back<br/>or drafts in WorkspaceSignalReport)]
  BASELINE["baseline_store/<br/>sqlite_baseline.py +<br/>seed.py (FAERS prior)"]
  BASELINE -.->|expected rate<br/>per stratum| POISSON
  BASELINE -.->|prior rate| BOCPD
```

**The ensemble gate.** A `Signal` fires only when (a) Poisson z ≥ 3.0, (b) BOCPD posterior ≥ 0.95, (c) CUSUM ≥ 4.0 — **all three.** The Benjamini–Hochberg q-value is computed once across the workspace stratum grid in a single scan and reported on every fired signal as `EnsembleSignal.bh_q_value` (mandatory at the schema level — Pydantic v2 strict-mode validator rejects construction without it).

**Baseline precedence.** When the workspace has ≥6 months of history, the workspace-derived baseline takes precedence. When workspace history is insufficient, Vigil falls back to the FAERS-seeded baseline at `vigil/data/faers_seed.parquet`. Every fired signal carries `baseline_source` and `baseline_version` so the operator sees which baseline was used and how old the snapshot is.

**Transaction Bundle composition.** The final write step emits a single FHIR transaction `Bundle` containing: one workspace-level `Composition`, N per-patient `DetectedIssue` resources, one `Provenance` with the methodology attachment + ed25519 signature, and one `AuditEvent` chained via `shared.audit.ForwardHashChain`. Cross-bundle entry references resolve via `urn:uuid:<UUID>` within the same bundle; cross-bundle references use server-assigned IDs or `Identifier` (per the FHIR `urn:uuid` constraint — non-UUID `fullUrl` values crash HAPI).

---

## 4. Determinism guarantees by module

| Layer | Module | Determinism | Why |
|---|---|---|---|
| Scan | `vigil_core/scan/cohort_builder.py` | **Deterministic** | Polars over paged FHIR `Patient?_count=200`. Same workspace + same snapshot → byte-identical cohort frame. |
| Scan | `vigil_core/scan/strata.py` | **Deterministic** | Pure pandas/polars groupings on cohort frame columns. No randomness. |
| Scan | `vigil_core/scan/events.py` | **Deterministic** | Rule-based extraction (`Condition.code` + `Observation.value`-threshold). No LLM, no sampling. |
| Detect | `vigil_core/detect/poisson_z.py` | **Deterministic** | Closed-form z = (observed − expected) / √expected. SciPy `stats.poisson` p-values. |
| Detect | `vigil_core/detect/bocpd.py` | **Deterministic** | Run-length posterior is iterative-deterministic per Adams & MacKay 2007. Hazard rate fixed at construction; recorded in `metadata.bocpd.hazard`. |
| Detect | `vigil_core/detect/cusum.py` | **Deterministic** | Running cumulative sum with fixed reference `μ₀`, slack `k`, threshold `h`. Recorded in `metadata.cusum.{k,threshold}`. |
| Detect | `vigil_core/detect/ensemble.py` | **Deterministic** | Boolean AND across three signals + BH FDR computation (Benjamini & Hochberg 1995) over the stratum grid. Pure function of three signal inputs. |
| Baseline | `vigil_core/baseline_store/sqlite_baseline.py` | **Deterministic** | SQLite read on a frozen schema. Same DB state → same baseline rate. |
| Baseline | `vigil_core/baseline_store/seed.py` | **Deterministic** | Parquet read on committed `vigil/data/faers_seed.parquet`. Snapshot date in `faers_seed_metadata.json`. |
| Explain | `vigil_core/explain/llm_narrative.py` | **Non-deterministic (LLM)** | The single LLM call site in Vigil. Default `gemini/gemini-2.5-flash`. **Does not decide signal significance** — only generates clinician-facing narrative *after* the deterministic ensemble has fired. |
| Explain | `vigil_core/explain/guideline_cite.py` | **Deterministic** | Rule-based lookup against the bundled FDA / NICE / Beers guideline citation table. |
| Write | `vigil_core/write/detected_issue.py` | **Deterministic** | FHIR `DetectedIssue` construction from `Signal` + cohort row. Pydantic-validated. `urn:uuid` `fullUrl` per FHIR spec. |
| Write | `vigil_core/write/workspace_signal.py` | **Deterministic** | FHIR `Composition` construction with deterministic section ordering. |
| Write | `vigil_core/write/audit.py` | **Deterministic given key** | ed25519 sign over canonical-JSON payload. Same payload + same private key → same signature bytes. `ForwardHashChain` write is append-only, deterministic given chain head. |

**Determinism gate at the schema level.** Every `Signal` carries its method-specific assumptions in `metadata` (`assumptions["hazard_rate"]`, `assumptions["window_days"]`, `assumptions["decision_threshold"]`, etc.). Pydantic v2 strict-mode validator enforces presence at construction time. Every `EnsembleSignal` carries `bh_q_value` as a mandatory field — a downstream tool that omits BH cannot construct an `EnsembleSignal`.

**LLM allow-list (CI-enforced).** The CI grep at `.github/workflows/llm-call-site-grep.yml` (per the chore commit `eb0145a`) scopes LLM-call-site detection to source-file extensions and rejects any new LLM client invocation outside `{vigil/vigil_core/explain/, shared/llm/, lumen/lumen_core/adversary/}`. The signal-significance decision cannot regress to "ask the model."

---

## Cross-references

- [`../JUDGING.md`](../JUDGING.md) — judge-facing entry point.
- [`../VERIFICATION.md`](../VERIFICATION.md) — re-runnable eval manifest.
- [`METHODOLOGY.md`](METHODOLOGY.md) — statistical methodology with sensitivity analysis.
- [`../DEMO_SCRIPT.md`](../DEMO_SCRIPT.md) — 3-minute demo storyboard.
- [`../../docs/VIGIL_SPEC.md`](../../docs/VIGIL_SPEC.md) §3 + §4 + §5 — full product specification (architecture, capabilities, 14-tool schemas).
- [`../../shared/INTERFACE_CONTRACTS.md`](../../shared/INTERFACE_CONTRACTS.md) — v0.1 cross-product FHIR client contract.

---

*End of Vigil Architecture. Mermaid renders inline on GitHub; no separate `.drawio` artefact is shipped — the markdown is the source of truth.*

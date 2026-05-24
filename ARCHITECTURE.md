# Architecture

Module-by-module walkthrough of the Vigil codebase. For the product pitch, see [README.md](README.md). For the hands-on demo, see [DEMO.md](DEMO.md).

---

## Overview

Vigil is a pipeline of four stages — **scan → detect → explain → write** — wrapped in two transport surfaces (MCP + A2A). A single workspace-level prompt enters, fans out into the four stages, and exits as a signed FHIR bundle containing one `DetectedIssue` per implicated patient plus a workspace-level `Composition`.

```
                ┌──────────────────────────────────────────────┐
                │           transport surfaces                  │
                │  ┌──────────────┐  ┌────────────────────┐    │
   operator ───►│  │  A2A         │  │  MCP               │    │◄── direct
   "scan the    │  │  workspace-  │  │  FastMCP           │    │    (MCP-aware
    workspace"  │  │  scope agent │  │  workers=1         │    │     clients)
                │  └──────┬───────┘  └─────┬──────────────┘    │
                │         └─── self-fan ───┘                   │
                └────────────────┬─────────────────────────────┘
                                 │
                                 ▼
              ┌──────────────────────────────────┐
              │  SCAN — workspace cohort         │
              │   build_workspace_cohort         │
              │   stratify_cohort                │
              │   extract_recent_events          │
              └────────────────┬─────────────────┘
                               │
                               ▼
              ┌──────────────────────────────────┐
              │  DETECT — three-method ensemble  │
              │   BOCPD (Adams & MacKay 2007)    │
              │   Poisson-z (CDC EARS, Sentinel) │
              │   CUSUM (Page 1954)              │
              │   → AND-gate                     │
              │   → BH FDR across stratum grid   │
              └────────────────┬─────────────────┘
                               │
                               ▼
              ┌──────────────────────────────────┐
              │  EXPLAIN                         │
              │   guideline citation             │
              │   confounder check               │
              │   LLM narrative (only call site) │
              └────────────────┬─────────────────┘
                               │
                               ▼
              ┌──────────────────────────────────┐
              │  WRITE / COMPOSE                 │
              │   DetectedIssue × N patients     │
              │   workspace Composition          │
              │   Provenance + AuditEvent        │
              │   ed25519 · SHA-256 chain        │
              └──────────────────────────────────┘
```

---

## Transport surfaces

### `vigil/vigil_mcp/` — FastMCP server

Tools exposed:

- `build_workspace_cohort` — pulls patients from the workspace FHIR endpoint, normalises into a Polars dataframe
- `stratify_cohort` — applies age × sex × comorbidity grid
- `extract_recent_events` — pulls `Observation`/`Condition` resources within the surveillance window
- `detect_bocpd`, `detect_zscore`, `detect_cusum` — individual statistical tests
- `detect_ensemble` — AND-gate across the three
- `explain_guideline_cite`, `explain_confounders`, `explain_llm_narrative` — explanation surface
- `write_detected_issue`, `write_workspace_signal`, `write_audit` — FHIR write surface
- `compose_workspace_signal_report` — end-to-end composer (most consumers call only this)

Hard rule: `--workers 1` (FastMCP session cache).

### `vigil/vigil_orchestrator/` — A2A workspace-scope agent

FastAPI service that publishes an A2A agent card at `/.well-known/agent-card.json` (or `agent.json` depending on client). Critical flags on the card:

- `experimental.fhir_context_required.value = false`
- `experimental.workspace_scope.value = true`

These two flags are what make Vigil work without a selected patient. The orchestrator accepts both legacy and modern A2A method names (`message/send`, `SendMessage`, `tasks/get`, `GetTask`, etc.) for client compatibility, and self-fans-out into the MCP for the actual scan.

---

## Engine modules

### `vigil/vigil_mcp/tools/scan/` — cohort construction

- `build_workspace_cohort.py` — async FHIR pagination via `shared/fhir/client.py`. Hardened: tolerates `_total=accurate` rejection (HTTP 422) by retrying the first page without it; subsequent paged links are untouched.
- `stratify_cohort.py` — Polars-native stratification on age × sex × comorbidity grid. Deterministic ordering for hash-stable signal metadata.
- `extract_recent_events.py` — pulls `Observation` and `Condition` resources within the surveillance window. Observation-based extraction for cases where the diagnostic code (e.g. AKI) isn't reliably coded as a `Condition`.

### `vigil/vigil_mcp/tools/detect/` — statistical ensemble

Each detector is independent and side-effect-free. The ensemble combiner AND-gates them and computes the BH q-value once across the full stratum grid.

- `bocpd.py` — posterior run-length distribution. Hazard rate is a hyperparameter; default 1/250 (rare-event surveillance regime). Sensitivity analysis in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).
- `zscore.py` — Poisson z on observed-vs-expected counts. Expected derived from the baseline store; threshold default 3.0.
- `cusum.py` — Page 1954 upward chart with reference μ₀, slack `k`, decision threshold `h`. Defaults calibrated against the C30 corpus.
- `ensemble.py` — combiner. Returns `(fired, methods_passed, q_value, metadata)`.
- `baseline_store.py` — pre-computed rate baselines from openFDA FAERS data, snapshot at `data/faers_seed.parquet`.

### `vigil/vigil_mcp/tools/explain/` & `vigil/vigil_core/explain/` — explanation surface

The sole LLM call site in Vigil. Three explanation paths:

- `guideline_cite.py` — pure-Python lookup of named guidelines that the signal implicates (e.g. NICE NG203 for the AKI cluster). No LLM.
- `confounders.py` — structured confounder check: are there alternate explanations the operator should consider before acting? Pure Python.
- `llm_narrative.py` — the only LLM call. Generates a paragraph of clinician-facing narrative explaining the fired signal in plain English. Bounded by the fired-signal payload; cannot decide whether the signal fires.

CI invariant: any LLM call outside `vigil/vigil_core/explain/` fails the build.

### `vigil/vigil_mcp/tools/write/` — FHIR R4 write surface

- `detected_issue.py` — emits one `DetectedIssue` per implicated patient with the signal metadata in the `evidence.detail` attachment
- `workspace_signal.py` — emits the workspace-level `Composition`
- `audit.py` — emits the `Provenance` + `AuditEvent` pair, signed with ed25519 and chained with SHA-256

---

## Shared infrastructure (`shared/`, vendored)

Vendored from the source monorepo. Identical files in [Lumen's shared/](https://github.com/AbhinavGupta707/Lumen) — they will drift over time, which is fine for portfolio.

- `shared/fhir/` — async FHIR client (R4 transactions), resource builders, intra-bundle reference resolution, graceful 422 retry on first-page `_total` rejection.
- `shared/audit/` — ed25519 signer/verifier, SHA-256 forward-hash chain, `Chain.verify()` raises on tamper.
- `shared/llm/` — single LLM client via `litellm`. Hardcoded-model-string CI gate.
- `shared/types/` — Pydantic-strict shared types.

---

## Determinism invariants

| Invariant | Where | What it greps |
|---|---|---|
| LLM call-site allow-list | `tests/test_ci_invariants.py` (carried from monorepo origin) | LLM model strings outside `vigil/vigil_core/explain/` and `shared/llm/` |
| Workers count | same | Any `--workers N` where `N != 1` |
| Ensemble gate | `vigil/tests/test_ensemble.py` | All-three-must-agree; any 2-of-3 fires returns `not fired` |
| BH q-value | `vigil/tests/test_evals_runner.py` | Q-value computed once over the full stratum grid, not per-cluster |
| FHIR R4 conformance | `vigil/tests/test_detected_issue.py` | Strict R4 schema validation |

---

## Eval framework

`vigil/evals/runner.py` is the headline runner. C30 is the deterministic numeric corpus (30 cases, 10 true + 20 controls); pass criterion is 30/30 with expected FDR 0.000 at gate ≤ 0.10. B20 and T15 are committed corpora with validator tests rather than part of the runner command (they cover baseline robustness and temporal-window edge cases respectively).

`vigil/scripts/calibrate_demo_thresholds.py` computes the calibration table (z, BOCPD, CUSUM margins) against the 65-patient live demo workspace. Hero scenarios in `README.md` quote these calibrations directly.

---

## Deployment

Two Fly.io apps:

- `Dockerfile.mcp` + `fly.toml` → Vigil MCP
- `Dockerfile.a2a` + `fly.a2a.toml` → Vigil A2A workspace agent

Both deployed at `iad`. The MCP serves the engine tools; the A2A surfaces them as a workspace-scope agent for marketplace consumption.

---

## Where the bodies are buried

- **The hazard-rate hyperparameter in BOCPD is sensitive.** The default `1/250` works well for rare-event surveillance but is wrong for high-frequency event types. The METHODOLOGY doc has a sensitivity table; production use would need per-event-type tuning.
- **FAERS baseline is a snapshot, not a feed.** `data/faers_seed.parquet` was pulled once and committed for hermetic re-runs. Real production needs a refresh pipeline; the snapshot date is in `data/faers_seed_metadata.json`.
- **The all-three-agree gate is conservative.** It will miss real clusters where only two of three methods clear threshold (e.g. CUSUM is slow to react). A 2-of-3 mode is plumbed but disabled by default to keep false positives low.
- **Vigil currently does not back-fill historical scans.** Each scan is point-in-time; longitudinal trend reporting is not in v1.

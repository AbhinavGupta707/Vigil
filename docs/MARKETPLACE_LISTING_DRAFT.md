# Vigil — Marketplace Listing Copy Draft (V-CONT-008)

> **Purpose.** Source of truth for the two Prompt Opinion marketplace listings Vigil ships. The orchestrator / a human pastes this content into the PO marketplace submit flow at publish time. Listing URLs are TBD until publication.
>
> **Scope.** Both listings — **Vigil MCP server** (Path A) and **Vigil A2A workspace-scope agent** (Path B) — are by the same author, same submission, same shared infrastructure, but they expose different surfaces. The MCP listing is the tool-pack; the A2A listing is the conversational agent that consumes those tools.

---

## Listing 1 — Vigil MCP server (Path A)

**Listing URL (TBD at publish time):** `https://promptopinion.ai/marketplace/<MCP-UUID-TBD>`

### Title

```
Vigil — Workspace adverse-event horizon scanner (MCP)
```

### 2-line marketplace pitch

> Vigil is the first marketplace agent that detects adverse-event clusters across an entire workspace before they reach the FDA. Bayesian change-point detection + Poisson z-score + CUSUM all have to agree before Vigil emits signed FHIR `DetectedIssue` resources, with the full statistical methodology in a `Provenance` attachment.

### What it does — feature bullets

- **Workspace-scope by construction.** `experimental.fhir_context_required.value = false` and `experimental.workspace_scope.value = true`. No selected patient required — Vigil scans every patient in the workspace from a single workspace-scope invocation.
- **14 MCP tools**: 1 primary workspace composer (`compose_workspace_signal_report`) + 3 `scan/*` (cohort build · stratify · extract events) + 5 `detect/*` (Poisson z · BOCPD · CUSUM · ensemble · update baseline) + 2 `explain/*` (cluster narrative · guideline link, the only LLM call sites) + 3 `write/*` (per-patient `DetectedIssue` · workspace `Composition` · `AuditEvent`).
- **Three-method ensemble gate.** Every signal requires Bayesian online change-point detection **and** Poisson z-score syndromic surveillance **and** CUSUM control chart all to clear their thresholds. The Benjamini–Hochberg q-value is computed once across the workspace stratum grid and reported on every fired signal (target FDR ≤ 0.05).
- **Signed FHIR write-back.** Every workspace `Composition` and per-patient `DetectedIssue` carries a signed FHIR `Provenance` (ed25519, `shared/audit/`) with the statistical methodology cited inline in the `Provenance` attachment — Adams & MacKay 2007 (BOCPD), CDC EARS (Poisson syndromic surveillance), Benjamini & Hochberg 1995 (false-discovery control). Audit chain via `ForwardHashChain` (SHA-256 hash-chained JSONL).
- **Determinism by construction.** LLMs **do not** decide signal significance. Statistics decide; LLMs only narrate after the deterministic ensemble has fired. CI rejects any LLM client invocation outside the `vigil/vigil_core/explain/` allow-list.
- **Offline reproducible evidence.** C30 is re-runnable via `python -m vigil.evals.runner --frozen submission-v1`; B20/T15 are committed corpora with validator tests; the live 65-patient FHIR workspace is replayed by `test_demo_workspace_live_path`. No network, no `GEMINI_API_KEY` required for numeric verification.

### Eval headline block

```
Vigil — Eval v1.0 (frozen at submission)
─────────────────────────────────────────
Cluster detection : 30/30 (100%) on C30 corpus
                    10/10 true clusters flagged
                    0/20 false positives
                    expected FDR 0.000 (gate <= 0.10)
Live demo path    : 65 FHIR patients, 4/4 hero clusters
                    fired through compose_workspace_signal_report
Calibration       : 4/4 engineered hero clusters clear
                    z-score + BOCPD + CUSUM with margin
B20/T15 corpora   : 20 baseline + 15 temporal cases validator-green
─────────────────────────────────────────
65 committed eval cases + live FHIR workspace evidence:
  python -m vigil.evals.runner --frozen submission-v1
```

The C30 runner prints `pass: 30`, `fail: 0`, `expected FDR (corpus): 0.000`. B20/T15 are replayed by validator tests; the live FHIR workspace is replayed by `pytest vigil/tests/test_demo_workspace_live_path.py --no-cov -q`.

### Hero scenario teaser — Warfarin + Amiodarone bleeding cluster

> In a demo workspace of 65 synthetic patients, Vigil flags an emerging warfarin + amiodarone bleeding cluster: 15 patients on the combination, 15 major bleeding events in the live bundle window versus an expected baseline of ~0.8. The calibration path reports Poisson z=15.88, Bayesian change-point posterior=1.000, and CUSUM fired; the live compose path reports BH q <= 0.05. Vigil writes per-patient `DetectedIssue` resources for implicated patients, plus a workspace-level signed `Composition` with the methodology references attached inline as a `Provenance` attachment. The clinician sees this in their normal worklist, not in a separate dashboard.

### Hosting & deployment

- **Fly.io** free tier. Persistent volume mounted at `/data` for SQLite baseline tables (`vigil_core/baseline_store/sqlite_baseline.py`).
- **MCP endpoints:** both `/` and `/mcp` POST (handles PO inconsistency per the Aegis comment in `docs/VIGIL_SPEC.md` §2).
- **Pre-warming:** UptimeRobot-driven 30-min warmup keeps cold starts off the demo path.

### LLM provider & policy

- `gemini/gemini-2.5-flash` default via `shared/llm/`.
- LLM only inside `vigil/vigil_core/explain/{llm_narrative,guideline_cite}.py`.
- CI grep (`llm-call-site-grep.yml`) rejects any new LLM call site outside the allow-list and fails the build.

### License & FAERS attribution

License: MIT (see repo `LICENSE-AND-ATTRIBUTION.md` at submission cut).

This work uses **openFDA FAERS** (FDA Adverse Event Reporting System) data as a prior baseline for surveillance comparison only — not as standalone clinical evidence. Source: U.S. FDA — openFDA Drug Adverse Event endpoint (`https://api.fda.gov/drug/event.json`). License: public domain. Terms: <https://open.fda.gov/terms/>. Disclaimer: *"Do not rely on openFDA to make decisions regarding medical care. Always speak to your health provider about the risks and benefits of FDA-regulated products."* Snapshot retrieval date in `vigil/data/faers_seed_metadata.json`. Frozen-submission eval runs use only the committed seed parquet; no live openFDA calls.

### Cross-references in the listing description

- Source repository: <https://github.com/AbhinavGupta707/Signal-Loop>
- Companion A2A listing: **Vigil A2A workspace-scope agent** (Listing 2 below)
- Companion product: **Lumen** (formal-verification meta-layer for prospective recommendations) — same author, same submission, same `shared/` infrastructure.
- Judge-facing entry: `vigil/JUDGING.md` in the repo.
- Re-runnable eval manifest: `vigil/VERIFICATION.md` in the repo.

---

## Listing 2 — Vigil A2A workspace-scope agent (Path B)

**Listing URL (TBD at publish time):** `https://promptopinion.ai/marketplace/<A2A-UUID-TBD>`

### Title

```
Vigil Orchestrator — Workspace adverse-event horizon scanner (A2A)
```

### 2-line marketplace pitch

> Vigil watches every patient in a workspace continuously. A single workspace-scope prompt — "scan for emerging adverse-event clusters" — runs a three-method statistical ensemble and writes signed FHIR `DetectedIssue` resources back to the workspace, before harm patterns reach external pharmacovigilance authorities.

### What it does — feature bullets

- **A2A v1 workspace-scope agent.** Card at `/.well-known/agent-card.json` declares `agent_scope=workspace`. Three reference submissions in the marketplace (Aivara `GetWorkspaceRiskSummary`, TrustedRisk `compute_syndromic_surveillance`, CareGap `panel_gap_summary`) confirm the pattern works in production Prompt Opinion.
- **5 A2A skills:** `scan_workspace_for_emerging_clusters` (primary live compose path when workspace FHIR context is attached), `explain_cluster_narrative`, `lookup_baseline`, `verify_signed_report`, `list_hero_scenarios`.
- **Transport:** `/rpc` (JSON-RPC), `/a2a-http-json`. Extensions: `ai.promptopinion/fhir-context` (workspace scope), `vigil.signal/v1/surveillance-session`.
- **Driven by the Vigil MCP** (Listing 1). The A2A agent is the conversational surface; the MCP is the tool-pack. Both ship paired in the same submission.
- **Same signed FHIR write-back, same offline reproducible eval, same determinism guarantees** as the MCP listing — the A2A surface inherits the MCP's `shared/audit/` ed25519 chain and the three-method ensemble gate.
- **On-demand invocation.** The operator triggers Vigil with a single workspace-scope prompt. Optional UptimeRobot-driven warmup keeps cold starts off the demo path.

### Eval headline block

```
Vigil — Eval v1.0 (frozen at submission)
─────────────────────────────────────────
Cluster detection : 30/30 (100%) on C30 corpus
                    10/10 true clusters flagged
                    0/20 false positives
                    expected FDR 0.000 (gate <= 0.10)
Live demo path    : 65 FHIR patients, 4/4 hero clusters
                    fired through compose_workspace_signal_report
Calibration       : 4/4 engineered hero clusters clear
                    z-score + BOCPD + CUSUM with margin
B20/T15 corpora   : 20 baseline + 15 temporal cases validator-green
─────────────────────────────────────────
65 committed eval cases + live FHIR workspace evidence:
  python -m vigil.evals.runner --frozen submission-v1
```

The C30 runner is frozen at 30/30 with expected FDR 0.000; B20/T15 and the live FHIR workspace are replayed by pytest validators.

### Hero scenario teaser — Warfarin + Amiodarone bleeding cluster

> The operator opens Prompt Opinion, leaves the patient picker closed, and types into the Vigil A2A agent: *"Scan the workspace for emerging adverse-event clusters."* Three seconds later, Vigil returns a flagged cluster: warfarin + amiodarone, 15 patients implicated, 15 major bleeding events in the live bundle window. Poisson z = 15.88, BOCPD posterior = 1.000, CUSUM fired, and Benjamini–Hochberg q is under the 0.05 target in the live compose path. The operator sees the ensemble agreement on screen, drills into per-patient `DetectedIssue` resources to verify each implicated patient, and reviews the signed `Provenance` attachment with the methodology citations inline (Adams & MacKay 2007 · CDC EARS · Benjamini–Hochberg 1995). The whole packet is verifiable offline via the published ed25519 public key.

### License & FAERS attribution

Identical to Listing 1. License: MIT. Data: openFDA FAERS public domain — <https://open.fda.gov/terms/>. Snapshot details: `vigil/data/faers_seed_metadata.json`. Frozen eval runs are offline-only.

### Cross-references in the listing description

- Source repository: <https://github.com/AbhinavGupta707/Signal-Loop>
- Companion MCP listing: **Vigil MCP server** (Listing 1 above)
- Companion product: **Lumen** — formal-verification meta-layer for prospective recommendations. Same author, same submission, same `shared/` infrastructure.
- Judge-facing entry: `vigil/JUDGING.md` in the repo.
- Re-runnable eval manifest: `vigil/VERIFICATION.md` in the repo.
- 3-minute demo storyboard: `vigil/DEMO_SCRIPT.md` in the repo.

---

## Listing-publication checklist

When the orchestrator (or a human) publishes these two listings, the swaps required are:

| Placeholder | Source | Set at |
|---|---|---|
| `<MCP-UUID-TBD>` | PO Marketplace publication response | Publish time |
| `<A2A-UUID-TBD>` | PO Marketplace publication response | Publish time |
| Cluster-#1 numerics in teaser paragraphs | Output of `python -m vigil.scripts.calibrate_demo_thresholds` and `pytest vigil/tests/test_demo_workspace_live_path.py --no-cov -q` | Submission freeze |

After publication, paste the resolved URLs back into:

- [`../README.md`](../README.md) — repository + marketplace section
- [`../JUDGING.md`](../JUDGING.md) — marketplace listings section
- [`../SUBMISSION.md`](../SUBMISSION.md) — Devpost write-up

---

## Cross-references

- [`../JUDGING.md`](../JUDGING.md) — judge-facing entry point.
- [`../README.md`](../README.md) — repository-facing marketplace summary.
- [`../VERIFICATION.md`](../VERIFICATION.md) — re-runnable eval manifest.
- [`../DEMO_SCRIPT.md`](../DEMO_SCRIPT.md) — 3-minute demo storyboard.
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — module-path map.
- [`METHODOLOGY.md`](METHODOLOGY.md) — full statistical methodology.
- [`../../docs/VIGIL_SPEC.md`](../../docs/VIGIL_SPEC.md) §1 + §2 + §4 — vision, submission shape, MCP capability declaration.

---

*End of Vigil Marketplace Listing Copy Draft. Marketplace URLs are TBD at publish time.*

# Vigil — 5-minute demo

Goes from `git clone` to a workspace scan against 65 committed FHIR patients with four hero clusters firing end-to-end. No live LLM calls and no network needed for the numeric path.

## 0. Prerequisites

- Python 3.11+
- ~500 MB free disk
- For the LLM narrative path (optional): any `litellm`-supported provider key (Gemini, Claude, GPT-4)

## 1. Clone and install

```bash
git clone https://github.com/AbhinavGupta707/Vigil
cd Vigil
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
```

Expected: ~1 minute (much lighter than Lumen — no JAX, Z3, or sklearn).

## 2. Run the test suite

```bash
pytest -q
```

Expected: all tests pass in well under a minute.

## 3. Re-run the eval headline (C30)

```bash
python -m vigil.evals.runner --frozen v1
```

Expected output:

```
Vigil — Eval v1.0
─────────────────────────────────────────
C30 corpus :  30/30 (10 true clusters + 20 controls)
              0 false positives
              expected FDR 0.000 (gate ≤ 0.10)
```

## 4. Run the live workspace path

The 65-patient demo workspace lives under [fhir-bundles/](vigil/fhir-bundles/). This test boots the cohort, runs the scan, and verifies all four hero clusters fire:

```bash
pytest vigil/tests/test_demo_workspace_live_path.py -v
```

You should see all four hero clusters (warfarin+amiodarone bleeding, NSAID triple-whammy AKI, sulfonylurea ≥75y hypoglycaemia, methotrexate hepatotoxicity) fire with z, BOCPD, CUSUM, and BH q-value reported.

## 5. Inspect the calibration table

```bash
python -m vigil.scripts.calibrate_demo_thresholds
```

This prints the calibration table the README quotes — per-scenario z-score, BOCPD posterior, CUSUM signal, and BH q-value with margin.

## 6. Boot the MCP server

```bash
uvicorn vigil.vigil_mcp.main:app --workers 1
```

MCP at `http://localhost:8000`. Tools available: `build_workspace_cohort`, `detect_ensemble`, `compose_workspace_signal_report`, plus the granular building blocks.

## 7. Boot the A2A workspace agent

In a second terminal:

```bash
source .venv/bin/activate
uvicorn vigil.vigil_orchestrator.main:app --port 8080 --workers 1
```

Verify the workspace-scope agent card:

```bash
curl -s http://localhost:8080/.well-known/agent-card.json | jq '.experimental'
```

Expected:

```json
{
  "fhir_context_required": { "value": false },
  "workspace_scope":       { "value": true }
}
```

## 8. Trigger a workspace scan via A2A

```bash
curl -sS -X POST http://localhost:8080/a2a/v1/message:send \
  -H 'content-type: application/json' \
  -d '{
    "jsonrpc": "2.0",
    "id": "demo-1",
    "method": "message/send",
    "params": {
      "message": {
        "role": "user",
        "parts": [{"kind": "text", "text": "Scan this workspace for emerging adverse-event clusters"}],
        "messageId": "msg-1"
      }
    }
  }' | jq '.result.status, .result.artifacts[0].parts[1].data'
```

Expected: `completed` status, and a payload listing the fired clusters with their methods-agreed metadata.

## 9. Inspect a signed FHIR `DetectedIssue`

```bash
ls vigil/fhir-bundles/expected/
cat vigil/fhir-bundles/expected/warfarin_amiodarone_bleed.json | jq '.entry[0].resource'
```

The bundle contains one `DetectedIssue` per implicated patient plus a workspace-level `Composition`. Each entry is ed25519-signed.

## 10. Verify the audit chain offline

The composed bundle contains ed25519 signatures per entry (`shared.audit.certificates.Signer`) and a SHA-256 forward chain (`shared.audit.forward_chain.ForwardHashChain`). The chain raises `ChainIntegrityError` on tamper.

```python
from shared.audit import ForwardHashChain, verify_signature, load_public_key
# ForwardHashChain.verify(events) -> raises ChainIntegrityError on tamper
# verify_signature(public_key, payload, signature) -> bool
```

See [shared/INTERFACE_CONTRACTS.md](shared/INTERFACE_CONTRACTS.md) for the full public surface.

## 11. Connect from an MCP-aware client

Point at `http://localhost:8000/mcp` (local) or `https://vigil-mcp-ag707.fly.dev/mcp` (live). The `compose_workspace_signal_report` tool is the one-shot entry point most consumers will use.

---

## Troubleshooting

**`presidio-analyzer` model not found.** First run downloads spaCy `en_core_web_sm`; `python -m spacy download en_core_web_sm` if it doesn't auto-resolve.

**A2A agent returns 401 on `/.well-known/agent-card.json`.** Expected if you boot the orchestrator without an auth bypass for local use — `export VIGIL_ALLOW_ANON=1` before `uvicorn` to disable it locally.

**Hero scenarios don't fire on a custom workspace.** Default thresholds are calibrated to the 65-patient demo bundle. For a different cohort, re-run `python -m vigil.scripts.calibrate_demo_thresholds` against your workspace and use the suggested thresholds.

**FAERS baseline drift.** The frozen runs use a snapshot at `vigil/data/faers_seed.parquet`. Snapshot provenance is in `vigil/data/faers_seed_metadata.json`. There is no refresh pipeline in v1.

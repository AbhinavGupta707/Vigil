#!/usr/bin/env bash
# scripts/deploy_fly.sh — opinionated Fly.io deploy helper for Vigil.
#
# Deploys both apps:
#   * vigil-mcp-ag707  (MCP — FastMCP server,    config: fly.toml)
#   * vigil-a2a        (A2A — workspace agent,   config: fly.a2a.toml)
#
# Exits 0 only when both /healthz endpoints return 200 with
# {"status": "ok", "signing_key_loaded": true}. Anything else fails the deploy.
#
# Pre-reqs (one-time, not done by this script):
#   * `flyctl auth signup` / `flyctl auth login`
#   * `flyctl apps create vigil-mcp-ag707 --org personal`
#   * `flyctl apps create vigil-a2a --org personal`
#   * Secrets: `fly secrets set VIGIL_SIGNING_KEY_PRIVATE=...` per app.
#
# Usage: bash scripts/deploy_fly.sh
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

MCP_HOST="vigil-mcp-ag707.fly.dev"
A2A_HOST="vigil-a2a.fly.dev"
LOG_TAIL_SECONDS=30

log()  { printf '[deploy_fly] %s\n' "$*"; }
fail() { printf '[deploy_fly][ERROR] %s\n' "$*" >&2; exit 1; }

# 1. Tool presence + auth
command -v flyctl >/dev/null 2>&1 || fail "flyctl not installed — see https://fly.io/docs/hands-on/install-flyctl/"
flyctl auth whoami >/dev/null 2>&1 || fail "flyctl not authenticated — run 'flyctl auth login'"
command -v curl >/dev/null 2>&1   || fail "curl is required for healthz checks"
command -v jq >/dev/null 2>&1     || fail "jq is required for healthz parsing — install via brew/apt"

# 2. Deploy MCP
log "deploying vigil-mcp-ag707 via fly.toml..."
flyctl deploy --config fly.toml --remote-only

# 3. Deploy A2A
log "deploying vigil-a2a via fly.a2a.toml..."
flyctl deploy --config fly.a2a.toml --remote-only

# 4. Tail logs briefly to surface boot errors before we probe /healthz.
log "tailing logs for ${LOG_TAIL_SECONDS}s to confirm boot..."
(
  flyctl logs --config fly.toml &
  MCP_LOG_PID=$!
  flyctl logs --config fly.a2a.toml &
  A2A_LOG_PID=$!
  trap 'kill "$MCP_LOG_PID" "$A2A_LOG_PID" 2>/dev/null || true' EXIT
  sleep "$LOG_TAIL_SECONDS"
)

# 5. Healthz probe — both endpoints must return status=ok AND signing_key_loaded=true.
check_healthz() {
  local label="$1"
  local url="$2"
  log "probing ${label} at ${url}..."
  local body
  body=$(curl -fsS --max-time 10 "$url") || fail "${label} /healthz non-200"
  local status
  local signing
  status=$(printf '%s' "$body" | jq -r '.status // empty')
  signing=$(printf '%s' "$body" | jq -r '.signing_key_loaded // empty')
  if [ "$status" != "ok" ]; then
    fail "${label} /healthz status='${status}' (want 'ok'); body=${body}"
  fi
  if [ "$signing" != "true" ]; then
    fail "${label} /healthz signing_key_loaded='${signing}' (want true) — did you 'fly secrets set VIGIL_SIGNING_KEY_PRIVATE=...'?"
  fi
  log "${label} OK (status=ok, signing_key_loaded=true)"
}

check_healthz "vigil-mcp-ag707" "https://${MCP_HOST}/healthz"
check_healthz "vigil-a2a" "https://${A2A_HOST}/healthz"

log "deploy complete — both endpoints healthy."
log "next: python scripts/smoke_test_fly.py  # tools/list + initialize + agent-card"

#!/usr/bin/env bash
# Start all three apps; Ctrl-C stops all of them.
#
#   API (FastAPI)          http://localhost:8000      docs at /docs
#   Product UI (Next.js)   http://localhost:3000
#   Evidence (Streamlit)   http://localhost:8501/story
#
# Usage:  scripts/dev.sh            (Next.js dev server)
#         scripts/dev.sh --prod     (next build + next start)
# Needs: .venv with requirements.txt, Node >= 20, and the pipeline outputs (README section 2).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
MODE="${1:-dev}"
PIDS=()

die() { echo "dev.sh: $*" >&2; exit 1; }

[ -x "$PY" ] || die "no virtualenv at $ROOT/.venv (README section 1)"
command -v node >/dev/null || die "Node.js is not installed (brew install node)"
node -e 'process.exit(parseInt(process.versions.node) >= 20 ? 0 : 1)' || die "Node >= 20 required, found $(node -v)"
for port in 8000 3000 8501; do
  if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    die "port $port is already in use (lsof -nP -iTCP:$port -sTCP:LISTEN)"
  fi
done
if [ ! -d "$ROOT/web/node_modules" ]; then
  echo "Installing web dependencies (npm ci)..."
  (cd "$ROOT/web" && npm ci)
fi

cleanup() {
  trap - INT TERM EXIT
  echo
  echo "Stopping..."
  for pid in "${PIDS[@]}"; do
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  echo "All stopped."
}
trap cleanup INT TERM EXIT

set -m   # every background job gets its own process group, so children (next, uvicorn workers) stop too

(cd "$ROOT" && exec "$PY" -m uvicorn api.main:app --host 127.0.0.1 --port 8000) &
PIDS+=($!)

(cd "$ROOT" && exec "$PY" -m streamlit run app/streamlit_app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false) &
PIDS+=($!)

if [ "$MODE" = "--prod" ]; then
  (cd "$ROOT/web" && npm run build && exec npm run start) &
else
  (cd "$ROOT/web" && exec npm run dev) &
fi
PIDS+=($!)

echo "Waiting for the API to load its models..."
for _ in $(seq 1 90); do
  if curl -fsS http://localhost:8000/health >/dev/null 2>&1; then
    echo
    echo "  API          http://localhost:8000/docs"
    echo "  Product UI   http://localhost:3000"
    echo "  Evidence     http://localhost:8501/story"
    echo
    echo "Ctrl-C stops all three."
    break
  fi
  sleep 1
done
curl -fsS http://localhost:8000/health >/dev/null 2>&1 || echo "dev.sh: the API did not answer /health within 90 s; see its log above." >&2

wait

#!/usr/bin/env bash
# Start the local server if it is not already up, then run FOLIO.
# Extra arguments are passed to run_local_s1s2.py.
# Default subset is 50 items per class (100 items, 200 generations).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
BIN="$ROOT/llama-bin/llama-b13385/llama-server"
MODEL="$ROOT/models/gguf/gemma-4-E2B-it-Q4_K_M.gguf"
LOG="$ROOT/runs/llama-server.log"
PIDFILE="$ROOT/runs/llama-server.pid"
mkdir -p "$ROOT/runs"
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"

if ! curl -sf "http://127.0.0.1:8080/v1/models" >/dev/null; then
  echo "starting llama-server (log: $LOG)"
  nohup "$BIN" \
    -m "$MODEL" \
    --host 127.0.0.1 \
    --port 8080 \
    -c 8192 \
    -np 1 \
    --reasoning off \
    -t 4 \
    >>"$LOG" 2>&1 &
  echo $! >"$PIDFILE"
  ready=0
  for _ in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:8080/v1/models" >/dev/null; then
      ready=1
      break
    fi
    if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "llama-server exited. Last log lines:"
      tail -40 "$LOG" || true
      exit 1
    fi
    sleep 2
  done
  if [[ "$ready" != 1 ]]; then
    echo "llama-server did not become ready. Last log lines:"
    tail -40 "$LOG" || true
    exit 1
  fi
fi

cd "$ROOT"
exec python run_local_s1s2.py \
  --repo abstention-repo \
  --backend llamacpp \
  --tag gemma-4-E2B-it-Q4KM \
  --datasets FOLIO \
  --base_url http://127.0.0.1:8080/v1 \
  --api_key dummy \
  "$@"

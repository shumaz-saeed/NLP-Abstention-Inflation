#!/usr/bin/env bash
# One local slot, thinking off, context large enough for a 3072-token answer.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
BIN="$ROOT/llama-bin/llama-b13385/llama-server"
MODEL="$ROOT/models/gguf/gemma-4-E2B-it-Q4_K_M.gguf"
mkdir -p "$ROOT/runs"
exec "$BIN" \
  -m "$MODEL" \
  --host 127.0.0.1 \
  --port 8080 \
  -c 8192 \
  -np 1 \
  --reasoning off \
  -t 4

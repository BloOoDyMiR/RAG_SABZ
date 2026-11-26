#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required."
  exit 1
fi

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
.venv/bin/pip install -q -r requirements.txt

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "Created .env. Set API_KEY, then run bash start.sh again."
  exit 1
fi

if [[ ! -f web/dist/index.html ]]; then
  if ! command -v npm >/dev/null 2>&1; then
    echo "The chat page build is missing and npm is not installed."
    exit 1
  fi
  (cd web && npm install && npm run build)
fi

CERT="${SSL_CERTFILE:-/root/cert.crt}"
KEY="${SSL_KEYFILE:-/root/private.key}"
SSL_ARGS=()
if [[ -f "$CERT" && -f "$KEY" ]]; then
  PORT="${PORT:-443}"
  SSL_ARGS=(--ssl-certfile "$CERT" --ssl-keyfile "$KEY")
else
  PORT="${PORT:-8000}"
fi

mkdir -p logs
if [[ -f logs/rag.pid ]] && kill -0 "$(cat logs/rag.pid)" 2>/dev/null; then
  echo "Already running (pid $(cat logs/rag.pid)) on port ${PORT}."
  exit 0
fi

if [[ ${#SSL_ARGS[@]} -gt 0 ]]; then
  nohup .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port "$PORT" "${SSL_ARGS[@]}" > logs/rag.log 2>&1 &
else
  nohup .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port "$PORT" > logs/rag.log 2>&1 &
fi
echo $! > logs/rag.pid
sleep 1

if ! kill -0 "$(cat logs/rag.pid)" 2>/dev/null; then
  echo "The app did not stay up. Last log lines:"
  tail -n 40 logs/rag.log || true
  exit 1
fi

echo "RAG Sabz is up on port ${PORT}."
echo "Log: logs/rag.log"

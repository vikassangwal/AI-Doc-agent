#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  uv venv .venv || python3 -m venv .venv
  uv pip install --python .venv/bin/python -e . || .venv/bin/pip install -e .
fi

PORT="${DOCFORGE_PORT:-8000}"
HOST="${DOCFORGE_HOST:-0.0.0.0}"

echo "=========================================="
echo "  DocForge AI Document Probe Studio"
echo "  Classic Studio:    http://localhost:${PORT}/"
echo "  3-Pane Pro UI:     http://localhost:${PORT}/workspace"
echo "  OpenAPI Docs:      http://localhost:${PORT}/docs"
echo "=========================================="

exec .venv/bin/uvicorn docforge.api.server:app --host "$HOST" --port "$PORT"

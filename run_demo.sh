#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
VENV_PY="$VENV_DIR/bin/python"

if [[ ! -x "$VENV_PY" ]]; then
  echo "Lan dau chay: dang tao moi truong Python (.venv) va cai thu vien..."
  PY_BIN="$(command -v python3.14 || command -v python3.13 || command -v python3.12 || command -v python3.11 || command -v python3)"
  "$PY_BIN" -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install --upgrade pip -q
  "$VENV_DIR/bin/pip" install -r "$SCRIPT_DIR/backend/requirements.txt"
fi

if [[ -f "$SCRIPT_DIR/backend/weights/council_v21/manifest.json" ]]; then
  "$VENV_PY" "$SCRIPT_DIR/backend/scripts/download_weights.py" --quiet || \
    echo "Canh bao: chua tai duoc trong so V2.1 tu Release, dang dung fallback cuc bo."
fi

PORT="${PORT:-8010}"
echo "================================================================"
echo " SonataLab Demo dang chay tai: http://127.0.0.1:${PORT}"
echo " Nhan Ctrl+C de dung."
echo "================================================================"
cd "$SCRIPT_DIR/backend"
exec "$VENV_PY" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT"

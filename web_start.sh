#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ -n "${PYTHON_BIN:-}" ]; then
  PYTHON_BIN="$PYTHON_BIN"
elif [ -x /opt/homebrew/bin/python3 ]; then
  PYTHON_BIN=/opt/homebrew/bin/python3
else
  PYTHON_BIN=python3
fi
PORT="${1:-8766}"
DATA_ROOT="${SHUSOU_DATA:-$PWD/.local-data}"
VENV="${VENV:-.venv}"

if [ ! -x "$VENV/bin/python" ]; then
  echo "Virtual environment not found. Run:"
  echo "  $PYTHON_BIN -m venv $VENV"
  echo "  $VENV/bin/pip install -r requirements.txt"
  exit 1
fi

export PYTHONPATH=""
export SHUSOU_DATA="$DATA_ROOT"
echo "Prism Library Web starting at http://127.0.0.1:$PORT"
echo "Data directory: $SHUSOU_DATA"
exec "$VENV/bin/python" web_server.py "$PORT"

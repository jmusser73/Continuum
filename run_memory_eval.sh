#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"
DATASET_DIR="${DATASET_DIR:-memory_eval_dataset}"
SOURCE_MEETINGS_DIR="${SOURCE_MEETINGS_DIR:-eval_dataset/expected}"
PREDICTIONS_DIR="${PREDICTIONS_DIR:-memory_eval_runs/latest}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python is required but was not found: $PYTHON_BIN" >&2
  exit 1
fi

if [ ! -d "$VENV_DIR" ]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

mkdir -p "$PREDICTIONS_DIR"

python evaluate_memory.py \
  --dataset-dir "$DATASET_DIR" \
  --source-meetings-dir "$SOURCE_MEETINGS_DIR" \
  --write-predictions-dir "$PREDICTIONS_DIR" \
  "$@"

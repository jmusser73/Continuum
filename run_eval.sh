#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"
DATASET_DIR="${DATASET_DIR:-eval_dataset}"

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

if [ "${1:-}" = "--gold" ]; then
  shift
  python evaluate.py --dataset-dir "$DATASET_DIR" --use-expected-as-predictions "$@"
  exit 0
fi

if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama is required for live evaluation but is not installed." >&2
  echo "Install it from https://ollama.com/download or run ./run_eval.sh --gold" >&2
  exit 1
fi

MODEL="${OLLAMA_MODEL:-gemma4:31b-cloud}"
OLLAMA_URL="${OLLAMA_BASE_URL:-http://localhost:11434}"
PREDICTIONS_DIR="${PREDICTIONS_DIR:-eval_runs/latest}"

mkdir -p "$PREDICTIONS_DIR"

if ! curl -fsS "$OLLAMA_URL/api/tags" >/dev/null 2>&1; then
  echo "Starting Ollama server..."
  nohup ollama serve >/tmp/ai-knowledge-base-ollama.log 2>&1 &
  for _ in $(seq 1 20); do
    if curl -fsS "$OLLAMA_URL/api/tags" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
fi

if ! curl -fsS "$OLLAMA_URL/api/tags" >/dev/null 2>&1; then
  echo "Ollama server did not start at $OLLAMA_URL" >&2
  exit 1
fi

if ! ollama show "$MODEL" >/dev/null 2>&1; then
  ollama pull "$MODEL"
fi

export LLM_BACKEND="ollama"
export OLLAMA_MODEL="$MODEL"
export OLLAMA_BASE_URL="$OLLAMA_URL"

python evaluate.py --dataset-dir "$DATASET_DIR" --write-predictions-dir "$PREDICTIONS_DIR" "$@"

#!/usr/bin/env zsh
set -euo pipefail

if [[ ! -d ".venv" ]]; then
  python3 -m venv .venv
fi

export LLM_BACKEND="${LLM_BACKEND:-ollama}"
export OLLAMA_MODEL="${OLLAMA_MODEL:-gemma4:31b-cloud}"

.venv/bin/python -m pip install -r requirements.txt >/dev/null
.venv/bin/python evaluate_fact_relations.py "$@"

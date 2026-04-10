#!/usr/bin/env zsh
set -euo pipefail

if [[ ! -d ".venv" ]]; then
  python3 -m venv .venv
fi

.venv/bin/python -m pip install -r requirements.txt >/dev/null
.venv/bin/python evaluate_fact_relations.py "$@"

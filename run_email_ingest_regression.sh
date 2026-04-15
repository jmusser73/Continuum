#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

POSTGRES_DSN="${FACT_MEMORY_POSTGRES_DSN:-postgresql://postgres:postgres@localhost:54329/ai_memory_live}"
EMAIL_FILE="${1:-knowledge-ingestion-test/email-test.txt}"
EXTRACTOR_MODEL="${EXTRACTOR_OLLAMA_MODEL:-gemma4:31b-cloud}"
QUESTION="In the Email Test source, what did Jeff say about testing on Tuesday?"
EXPECTED="We should be good to go for testing on Tuesday either way."

if [[ ! -f "$EMAIL_FILE" ]]; then
  echo "Email file not found: $EMAIL_FILE" >&2
  exit 1
fi

if [[ ! -x ".venv/bin/python" ]]; then
  echo "Missing virtualenv python at .venv/bin/python" >&2
  exit 1
fi

export FACT_MEMORY_POSTGRES_DSN="$POSTGRES_DSN"
export EXTRACTOR_OLLAMA_MODEL="$EXTRACTOR_MODEL"
export EXTRACTOR_LLM_TIMEOUT_SECONDS="${EXTRACTOR_LLM_TIMEOUT_SECONDS:-180}"
export EXTRACTOR_LLM_MAX_RETRIES="${EXTRACTOR_LLM_MAX_RETRIES:-0}"

.venv/bin/python - <<'PY'
import os
import psycopg

dsn = os.environ["FACT_MEMORY_POSTGRES_DSN"]
tables = [
    "fact_claims",
    "fact_source_turns",
    "fact_source_documents",
    "memory_thread_views",
    "source_fragments",
    "source_documents",
    "raw_artifacts",
    "ingestion_runs",
    "ingestion_connectors",
]
with psycopg.connect(dsn) as conn:
    with conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE " + ", ".join(tables) + " RESTART IDENTITY CASCADE")
    conn.commit()
PY

.venv/bin/python ingest_sources.py --postgres-dsn "$POSTGRES_DSN" ingest-file --source-type email --file "$EMAIL_FILE"

.venv/bin/python - <<'PY'
import json
import os
import sys

from fact_query_service import FactQueryService

question = "In the Email Test source, what did Jeff say about testing on Tuesday?"
expected = "We should be good to go for testing on Tuesday either way."
service = FactQueryService(
    views_dir="memory_views",
    fact_dir="fact_base",
    postgres_dsn=os.environ["FACT_MEMORY_POSTGRES_DSN"],
)
result = service.handle_request({"command": "ask", "question": question})
payload = {
    "retrieval_path": result["result"].get("retrieval_path"),
    "answer": result["result"].get("answer"),
}
print(json.dumps(payload, ensure_ascii=False, indent=2))
if payload["retrieval_path"] != "exact_source":
    raise SystemExit("Expected retrieval_path=exact_source")
if expected not in (payload["answer"] or ""):
    raise SystemExit("Expected Tuesday-testing answer fragment not found")
PY

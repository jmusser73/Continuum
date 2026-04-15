#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

POSTGRES_DSN="${FACT_MEMORY_POSTGRES_DSN:-postgresql://postgres:postgres@localhost:54329/ai_memory_live}"
MEETING_FILE="${1:-knowledge-ingestion-test/meeting_transcript-test.rtf}"
EXTRACTOR_MODEL="${EXTRACTOR_OLLAMA_MODEL:-gemma4:31b-cloud}"
QUESTION="What did Jeff say about email versus calls?"
EXPECTED="not a big email person"

if [[ ! -f "$MEETING_FILE" ]]; then
  echo "Meeting file not found: $MEETING_FILE" >&2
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

.venv/bin/python ingest_sources.py --postgres-dsn "$POSTGRES_DSN" ingest-file --source-type meeting_transcript --file "$MEETING_FILE"

.venv/bin/python - <<'PY'
import json
import os

from fact_query_service import FactQueryService

question = "What did Jeff say about email versus calls?"
expected = "not a big email person"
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
answer = (payload["answer"] or "").casefold()
if payload["retrieval_path"] not in {"exact_source", "exact_thread"}:
    raise SystemExit("Expected exact_source or exact_thread retrieval")
if expected not in answer:
    raise SystemExit("Expected Jeff email-vs-calls answer fragment not found")
PY

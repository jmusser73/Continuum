# Fact Query Layer

The fact query layer is the first read interface built on the new canonical architecture:

`source material -> extracted claims -> append-only fact bundles -> derived thread views -> vector index -> retrieval`

## Goal

Query immutable fact bundles and conservative thread views without relying on the older synthesized topic-memory graph.

## Files

- fact query engine:
  [fact_query.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/fact_query.py)
- CLI:
  [query_fact_memory.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/query_fact_memory.py)
- global operator CLI:
  [memory_cli.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/memory_cli.py)
- global wrapper:
  [memory](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/memory)
- long-lived service:
  [fact_query_service.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/fact_query_service.py)
- MCP server:
  [mcp_fact_memory_server.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/mcp_fact_memory_server.py)
- evaluator:
  [evaluate_fact_queries.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/evaluate_fact_queries.py)
- runner:
  [run_fact_query_eval.sh](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/run_fact_query_eval.sh)
- vector index:
  [vector_index.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/vector_index.py)
- vector-index CLI:
  [build_vector_index.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/build_vector_index.py)

## Current Behavior

1. Load derived thread views.
2. Load canonical fact bundles.
3. Score exact thread and exact source candidates.
4. Stay on exact retrieval when confidence is high enough.
5. If a vector index exists, use it to narrow semantic candidates before any model-backed semantic selection.
6. Repeated semantic selections are cached by question, intent, and candidate set.
7. If exact confidence is weak and `FACT_QUERY_MODE=semantic`, escalate to read-time semantic selection.
8. If no stable thread is safe, fall back to source-local evidence from fact bundles and raw turns.
9. In service mode, thread views, fact bundles, and the vector index stay resident across requests.

Important constraint:

- semantic query selection is read-time only
- semantic cache entries are read-time only
- the vector index is only a retrieval accelerator
- it does not store truth and does not replace facts or views
- it does not mutate stored memory identity
- if it fails, the underlying facts remain unchanged

The query response now includes:

- `retrieval_path`
- `retrieval_confidence`
- `escalated`
- `routing_reasons`
- `gate_recommendation`
- `route_diagnostics`
- `context_payload`

`context_payload` is intended for downstream LLM consumption, not just human-readable CLI output. It separates:

- direct state
- broader context
- authority signals
- evidence

For `person` views it also includes:

- `role_attributes`
- `relationship_attributes`
- `relationship_extraction`
- `authority_events`

`relationship_extraction` makes missing relationship context interpretable. An empty `relationship_attributes` list can now mean:

- no relations were extracted from the available source
- the relation extractor was not configured
- the backend failed while relation extraction was attempted

`route_diagnostics` now includes vector-search observability when semantic or auto mode is used:

- whether a vector index was loaded
- semantic candidate counts before narrowing
- semantic candidate counts after narrowing
- vector hit counts for thread and source retrieval
- semantic cache hit status for thread and source selection

## Query Modes

- `exact`
  Use only deterministic exact thread/source routing.
- `semantic`
  Allow read-time semantic escalation when exact routing is weak.
- `auto`
  Use the calibrated gate in [query_gate_config.json](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/query_gate_config.json):
  - accept exact thread when the exact match is structurally strong enough
  - accept exact source fallback when thread identity is weak but grounded source-local retrieval is sufficient
  - otherwise escalate to semantic retrieval

The calibrated gate is built from observable exact-route signals, not from model self-reported confidence:

- exact thread/source score
- confidence bucket
- support bonus
- source-grounding bonus
- ambiguity and top-gap

## Usage

Build facts and views:

```bash
.venv/bin/python build_fact_base.py extracted_meetings --output-dir fact_base
.venv/bin/python derive_memory_views.py fact_base --output-dir memory_views
.venv/bin/python build_vector_index.py --fact-dir fact_base --views-dir memory_views --output-dir vector_index
```

Query with exact mode:

```bash
.venv/bin/python query_fact_memory.py --views-dir memory_views --fact-dir fact_base ask "What happened with hiring next steps?"
```

Query with semantic read-time fallback:

```bash
FACT_QUERY_MODE=semantic LLM_BACKEND=ollama OLLAMA_MODEL=gemma4:31b-cloud \
  .venv/bin/python query_fact_memory.py --views-dir memory_views --fact-dir fact_base ask "What happened with hiring next steps?"
```

Query with calibrated auto mode:

```bash
.venv/bin/python query_fact_memory.py --views-dir memory_views --fact-dir fact_base --query-mode auto ask "What happened with hiring next steps?"
```

Example person query:

```bash
.venv/bin/python query_fact_memory.py --views-dir memory_views --fact-dir fact_base --query-mode auto ask "Who is Jeff Musser?"
```

If `vector_index/index.json` exists, semantic query mode will use it to narrow candidate threads and sources before sending any semantic-selection prompt.

If `fact_query_cache/` exists, repeated semantic selections can be served from cache instead of paying the model-backed selection cost again. The cache is keyed by normalized question, intent, and candidate set, so it is only a read-time accelerator.

Semantic and embedding backends are now bounded by `LLM_HTTP_TIMEOUT_SECONDS` so query-time escalation cannot hang indefinitely waiting on the model backend.

## Current User-Facing Path

The recommended local operator surface is now `ai-memory`, not the lower-level query script.

Typical usage:

```bash
ai-memory ask "Who is Lena?"
ai-memory ask --query-mode auto "What changed with billing alerts?"
ai-memory ask --format json "What is Shield Base?"
ai-memory list-threads
```

`query_fact_memory.py` still matters for:

- explicit debugging
- evaluation development
- lower-level service experiments
- running the query layer without the global CLI wrapper

## Service Mode And MCP

The long-lived query service remains available for direct JSONL use:

```bash
.venv/bin/python query_fact_memory.py --views-dir memory_views --fact-dir fact_base --vector-index-dir vector_index --query-mode auto serve
```

For normal MCP use, prefer the dedicated `ai-memory` MCP server:

```bash
.venv/bin/python mcp_fact_memory_server.py \
  --postgres-dsn postgresql://postgres:postgres@localhost:54329/ai_memory_live \
  --query-mode auto
```

Current MCP shape:

- server name: `ai-memory`
- canonical tools: `ai-memory.ask`, `ai-memory.list_threads`, `ai-memory.get_source`, `ai-memory.get_thread`, `ai-memory.reload`, `ai-memory.rebuild`, `ai-memory.ingestion_status`
- legacy aliases: `memory.*` still work for compatibility
- resources:
  - `ai-memory://usage`
  - `ai-memory://source/{source_id}`
  - `ai-memory://thread/{thread_id}`

The MCP server now exposes usage/resources intentionally so resource-first agents do not conclude the server is empty.

For direct JSONL query-service use:

```bash
.venv/bin/python query_fact_memory.py --views-dir memory_views --fact-dir fact_base --vector-index-dir vector_index --query-mode auto serve
```

The service reads one JSON object per line from stdin and writes one JSON object per line to stdout.

Supported commands:

- `ping`
- `list_threads`
- `ask`
- `reload`
- `shutdown`

Example request sequence:

```json
{"request_id":"1","command":"ping"}
{"request_id":"2","command":"ask","question":"What happened with hiring next steps?"}
{"request_id":"3","command":"shutdown"}
```

Service mode matters because it avoids reloading:

- thread views
- fact bundles
- vector index

between requests. That makes the observed latency much closer to day-to-day MCP behavior than one-shot CLI runs.

## Evaluation

```bash
./run_fact_query_eval.sh
.venv/bin/python calibrate_fact_query_gate.py
```

Metrics:

- thread hit rate
- source match rate
- intent hit rate
- answer keyword coverage
- source meeting coverage
- gate alignment rate
- vector index loaded rate
- vector narrowing rate
- average vector candidate reduction
- semantic cache hit rate
- semantic cache conversion rate

The evaluator also supports explicit query mode selection:

```bash
.venv/bin/python evaluate_fact_queries.py --query-mode exact
.venv/bin/python evaluate_fact_queries.py --query-mode auto
FACT_QUERY_MODE=semantic LLM_BACKEND=ollama OLLAMA_MODEL=gemma4:31b-cloud \
  .venv/bin/python evaluate_fact_queries.py
```

The gate calibrator writes a tracked config file:

- [query_gate_config.json](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/query_gate_config.json)

It also reports:

- gate alignment rate
- exact gate precision
- semantic gate recall

## Current Limitation

The fact query layer is safer than the older graph query path because it falls back to source-local evidence instead of forcing weak merges, and the new auto mode gives it a measured decision boundary. The largest remaining gaps are still held-out semantic pressure, cleaner identity answers under mixed source context, and broader source/entity coverage beyond the current meeting/email/document working slice.

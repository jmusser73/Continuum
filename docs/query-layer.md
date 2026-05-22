# Legacy Query Layer

This file documents the older synthesized-memory query path, not the current primary architecture.

## Status

The legacy graph query layer is still present in the repo for reference and comparison, but it is no longer the recommended read path.

Current primary read path:

- facts and views:
  [fact_query.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/fact_query.py)
- operator CLI:
  [memory_cli.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/memory_cli.py)
- query CLI:
  [query_fact_memory.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/query_fact_memory.py)
- MCP server:
  [mcp_fact_memory_server.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/mcp_fact_memory_server.py)

## Legacy Files

- query engine: [memory_query.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/memory_query.py)
- CLI: [query_memory.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/query_memory.py)
- evaluator: [evaluate_queries.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/evaluate_queries.py)
- dataset: [query_eval_dataset/cases.json](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/query_eval_dataset/cases.json)

## What It Did

The legacy layer queried synthesized topic memories and supported:

- `topic-state`
- `decisions`
- `action-items`
- `open-questions`
- `ask`

It worked by:

1. loading synthesized topic memories
2. classifying query intent
3. ranking memory nodes lexically
4. assembling a grounded response from topic state and lifecycle state

## Why It Is Legacy

The repo moved to the fact/view/query architecture because it provides:

- clearer truth boundaries
- rebuildable derived views
- exact-first routing
- safer source-local fallback
- explicit semantic escalation
- better MCP exposure over the stable read path

## When To Use It

Only use the legacy layer when:

- comparing older benchmark behavior
- debugging regressions against topic-memory prototypes
- reading historical docs or experiments that still reference `query_memory.py`

For current usage, use `ai-memory` or the fact-query layer instead.

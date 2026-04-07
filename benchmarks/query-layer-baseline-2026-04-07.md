# Query Layer Baseline

Date: 2026-04-07

Phase: Initial Local Query Layer

Purpose:
This file records the first accepted local read/query baseline over the communication memory graph.

## Run Context

- Runner: `./run_query_eval.sh`
- Evaluator: [evaluate_queries.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/evaluate_queries.py)
- Query engine: [memory_query.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/memory_query.py)
- CLI: [query_memory.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/query_memory.py)
- Dataset: [query_eval_dataset/cases.json](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/query_eval_dataset/cases.json)

## Aggregate Metrics

- topic hit rate: 1.000
- intent hit rate: 1.000
- answer keyword coverage: 1.000
- source meeting coverage: 1.000

## Current Read

What is working:

- The query layer can retrieve topic state, changes, decisions, action items, and open questions from the synthesized memory graph.
- Responses remain source-grounded rather than becoming freeform summaries.
- The query benchmark covers multiple intents across rollout, hiring, and launch scenarios.

What still needs work:

- Query ranking is still deterministic and lexical.
- The read layer does not yet expose richer time-window comparisons.
- This is still a local interface; it is not yet the MCP tool surface.

## Freeze Decision

This benchmark represents the accepted initial query-layer baseline.

Future changes should preserve:

- query topic hit rate
- intent hit rate
- answer keyword coverage
- source meeting coverage

The next meaningful step should be deciding whether to deepen local query semantics further or expose this layer through MCP.

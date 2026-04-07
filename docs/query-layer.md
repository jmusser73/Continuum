# Query Layer

The local query layer is the first read interface over the synthesized communication memory graph.

## Goal

Provide deterministic, source-grounded access to the memory graph before MCP exposure.

This layer is intended to answer questions like:

- what is going on with X?
- what changed recently?
- what decisions were made?
- what action items are still open?
- what questions remain unresolved?

## Current Design

Implementation files:

- query engine: [memory_query.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/memory_query.py)
- CLI: [query_memory.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/query_memory.py)
- evaluator: [evaluate_queries.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/evaluate_queries.py)
- dataset: [query_eval_dataset/cases.json](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/query_eval_dataset/cases.json)

The query layer currently supports:

- `topic-state`
- `decisions`
- `action-items`
- `open-questions`
- `ask`

It works by:

1. loading the synthesized topic memories
2. classifying query intent
3. ranking relevant memory nodes
4. assembling a grounded response from current state, lifecycle state, change highlights, and item-level sources

## Usage

```bash
python3 query_memory.py --memory-dir topic_memories topic-state "Scoped access rollout"
python3 query_memory.py --memory-dir topic_memories decisions --topic "Dashboard rollout"
python3 query_memory.py --memory-dir topic_memories action-items --topic "Rollout readiness" --status open
python3 query_memory.py --memory-dir topic_memories ask "What changed with scoped access rollout?"
```

Text output:

```bash
python3 query_memory.py --memory-dir topic_memories --format text ask "What changed with scoped access rollout?"
```

## Evaluation

Run the query benchmark with:

```bash
./run_query_eval.sh
```

Current benchmark metrics:

- topic hit rate
- intent hit rate
- answer keyword coverage
- source meeting coverage

## Known Limits

- query ranking is still deterministic and lexical, not embedding-based
- this layer assembles grounded responses, but it does not yet do richer temporal diffs like custom time-window comparisons
- it is optimized for local validation before MCP, not final production retrieval behavior

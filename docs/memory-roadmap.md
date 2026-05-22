# Memory Roadmap

This file records the next priorities for the communication memory layer after the current Phase 3 baseline so they do not get lost.

## Next Priorities

1. Expand the source model beyond meetings so the same memory graph can ingest text threads, calls, and future communication sources.
2. Deepen change detection so the system can answer richer time-window diffs, not just latest-change highlights.
3. Harden the `ai-memory` MCP and CLI operator surface now that MCP exposure and persistent storage already exist.
4. Add stronger cross-source entity continuity so the same people, projects, and threads survive naming drift across source types.
5. Expand the durable source model and query behavior beyond the current meeting/email/document working slice.

## Completed

- Postgres-backed storage and rebuild flow now exist for the canonical fact/view path.
- The stable retrieval layer is already exposed through MCP via the `ai-memory` server.
- A simple operator-facing CLI now exists through `ai-memory` for setup, ingest, and query.
- Lifecycle semantics are now implemented and benchmarked:
  - decisions can become `superseded`
  - action items can become `done`, `blocked`, or `cancelled`
  - open questions can become `resolved`
- Lifecycle correctness is now measured in [evaluate_memory.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/evaluate_memory.py) through status-exact metrics that only score scenarios where the rubric explicitly specifies a status.
- Initial change detection is now implemented through per-topic `change_highlights`, which surface meaningful new items and lifecycle transitions from the latest communication without regressing the graph baseline.
- The initial local query layer is now implemented and benchmarked:
  - `topic-state`
  - `decisions`
  - `action-items`
  - `open-questions`
  - `ask`

## Current Recommended Direction

Near-term work should focus on:

1. better held-out validation, especially semantic naming drift
2. cleaner person/entity continuity in answers
3. broader source coverage beyond the current meeting/email/document path
4. more accurate operator docs around `ai-memory` setup and usage

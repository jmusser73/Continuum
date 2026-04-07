# Memory Roadmap

This file records the next priorities for the communication memory layer after the current Phase 3 baseline so they do not get lost.

## Next Priorities

1. Expand the source model beyond meetings so the same memory graph can ingest text threads, calls, and future communication sources.
2. Deepen change detection so the system can answer richer time-window diffs, not just latest-change highlights.
3. Expose the stable retrieval layer through MCP only after the underlying memory behavior is validated.
4. Add storage and retrieval infrastructure only after the communication-memory behavior is stable enough to deserve persistence.
5. Add stronger cross-source entity continuity so the same people, projects, and threads survive naming drift across source types.

## Completed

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

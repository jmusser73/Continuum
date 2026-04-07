# Memory Roadmap

This file records the next priorities for the communication memory layer after the current Phase 3 baseline so they do not get lost.

## Next Priorities

1. Expand the source model beyond meetings so the same memory graph can ingest text threads, calls, and future communication sources.
2. Add memory-change detection so the system can identify what is new, what changed, and what is no longer true.
3. Build a local read/query layer with topic-state, decision, action-item, question, and thread retrieval before MCP exposure.
4. Expose the stable retrieval layer through MCP only after the underlying memory behavior is validated.
5. Add storage and retrieval infrastructure only after the communication-memory behavior is stable enough to deserve persistence.

## Completed

- Lifecycle semantics are now implemented and benchmarked:
  - decisions can become `superseded`
  - action items can become `done`, `blocked`, or `cancelled`
  - open questions can become `resolved`
- Lifecycle correctness is now measured in [evaluate_memory.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/evaluate_memory.py) through status-exact metrics that only score scenarios where the rubric explicitly specifies a status.
- Initial change detection is now implemented through per-topic `change_highlights`, which surface meaningful new items and lifecycle transitions from the latest communication without regressing the graph baseline.

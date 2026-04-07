# Memory Synthesis

Phase 3 turns isolated extracted communications into an evolving memory graph.

## Goal

Input:

- multiple extracted communication JSON files in the Phase 2 schema

Output:

- synthesized memory-node JSON files plus a graph-aware index

## Current Design

The first implementation is intentionally simple but extensible.

Each memory node contains:

- `topic_id`
- `topic`
- `topic_role`
- `memory_status`
- `parent_topic_id`
- `child_topic_ids`
- `related_topic_ids`
- `aliases`
- `background`
- `current_state`
- `key_points`
- `decisions`
- `action_items`
- `open_questions`
- `recent_changes`
- `timeline`
- `supporting_meetings`
- `participants`
- `source_meetings`
- `source_types`
- `last_updated`

This is enough to start answering:

- what is going on with X?
- what decisions have accumulated here?
- what is still unresolved?
- what work remains open?

## Source Grounding

Every decision, action item, and open question keeps source references:

- `meeting_id`
- `timestamp`
- `evidence`

Each memory node also preserves topic-specific supporting slices so the system does not collapse everything into one sentence:

- `topic_summary`
- `context_notes`
- `key_points`
- `decision_context`
- lists of relevant `decisions`, `action_items`, and `open_questions`
- supporting `sources`

That keeps the memory layer auditable instead of becoming an untraceable blob.

The source fields are intentionally becoming source-agnostic:

- `meeting_id` remains for current compatibility
- `source_id` and `source_type` allow the same memory graph to expand beyond meetings

## Current Merge Strategy

- one or more extracted communications are loaded from a directory
- extracted topics seed memory nodes
- decisions, action items, and open questions are attached to the best explicit topic when there is a clear topic anchor
- synthetic topics are only created when there is no reliable explicit topic to attach to
- source references and recent changes are appended
- `background`, `key_points`, `timeline`, and `supporting_meetings` are retained to preserve richer recall context
- `current_state` is synthesized from the latest topic-specific support plus current signals
- supporting context is selected from topic-relevant fragments, not copied from the whole communication summary
- graph links are inferred so operational subtopics can roll up under broader communication threads

## Known Limits

- graph inference is new and still heuristic
- topic merging is still conservative and partly string-based
- there is no decision reversal or supersession model yet
- there is no persistent database yet
- memory status fields are still minimal
- the supporting context is richer, but still more compressed than the original extracted communications
- current-state coverage is weaker than full context coverage on context-only topics, so summary phrasing still needs future tuning

These are acceptable for the first synthesis layer because the goal is to prove the memory update loop before adding heavier infrastructure.

## Evaluation

Phase 3 now has a dedicated evaluation harness:

- evaluator: [evaluate_memory.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/evaluate_memory.py)
- dataset: `memory_eval_dataset`
- source fixtures: `eval_dataset/expected`

The evaluator scores:

- topic assignment correctness
- topic-context keyword coverage
- current-state keyword coverage
- source meeting coverage across multi-meeting sequences
- supporting meeting accumulation for recurring topics
- source-backed support presence for durable claims
- decision/action-item/open-question assignment quality
- cross-topic duplication

Run it with:

```bash
./run_memory_eval.sh
```

## Usage

```bash
python3 synthesize_memory.py extracted_meetings/
```

Example:

```bash
mkdir -p extracted_meetings
cp output.json extracted_meetings/meeting-001.json
python3 synthesize_memory.py extracted_meetings/
```

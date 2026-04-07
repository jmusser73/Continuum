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
- `change_highlights`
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

The memory items now carry lifecycle state as part of the graph:

- decisions: `active | superseded`
- action items: `open | done | blocked | cancelled`
- open questions: `open | resolved`

Each lifecycle-bearing item can also retain:

- `resolved_in`
- `superseded_by`
- `resolution_note`

Each memory node also carries a compact change layer:

- `change_highlights`

This is built from meaningful recent events only, such as:

- new decisions
- new action items
- new open questions
- decisions being superseded
- action items being completed, blocked, or cancelled
- open questions being resolved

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
- later meetings can update the lifecycle state of an existing decision, action item, or open question instead of only appending another copy
- meaningful recent lifecycle transitions and additions are summarized into `change_highlights` so the memory layer can answer "what changed?" without reading the full timeline first
- `background`, `key_points`, `timeline`, and `supporting_meetings` are retained to preserve richer recall context
- `current_state` is synthesized from the latest topic-specific support plus current signals
- supporting context is selected from topic-relevant fragments, not copied from the whole communication summary
- graph links are inferred so operational subtopics can roll up under broader communication threads

## Known Limits

- graph inference is new and still heuristic
- topic merging is still conservative and partly string-based
- there is no persistent database yet
- current-state phrasing is still weaker than full context retention on simpler context-only memories
- change detection is still shallow: `change_highlights` summarize the latest meaningful changes, but there is not yet a richer cross-window diff layer like "what changed this week versus last week?"
- the supporting context is richer, but still more compressed than the original extracted communications

These are acceptable for the current synthesis layer because the system now supports topic continuity, graph structure, and lifecycle state, but still needs change detection and broader source ingestion before it can serve as the final communication memory layer.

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
- decision/action-item/open-question lifecycle correctness when the rubric specifies statuses
- change-highlight keyword coverage where the rubric specifies expected change signals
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

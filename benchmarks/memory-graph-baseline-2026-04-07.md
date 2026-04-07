# Memory Graph Baseline

Date: 2026-04-07

Phase: Phase 3 Communication Memory Graph

Purpose:
This file records the first graph-aware Phase 3 baseline after broadening the project from meeting memory to a general communication memory layer.

## Run Context

- Runner: `./run_memory_eval.sh`
- Dataset: `memory_eval_dataset`
- Source extracted meetings: `eval_dataset/expected`
- Evaluator: [evaluate_memory.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/evaluate_memory.py)
- Synthesizer: [memory_synthesizer.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/memory_synthesizer.py)

## Seeded Aggregate Metrics

- topics: precision=1.000 recall=1.000 f1=1.000
- context keyword coverage: 0.963
- current state keyword coverage: 0.868
- source meeting coverage: 1.000
- supporting meeting satisfaction: 1.000
- operational parent-link rate: 1.000
- linked memory rate: 0.375
- topic support source presence rate: 1.000
- decisions f1: 1.000
- action items f1: 1.000
- open questions f1: 1.000
- cross-topic duplicate text ratio: 0.022

## Held-Out Graph Check

Dataset:

- `/tmp/ai-kb-heldout/memory_eval_dataset`

Metrics:

- topics: precision=1.000 recall=1.000 f1=1.000
- context keyword coverage: 0.917
- current state keyword coverage: 1.000
- source meeting coverage: 1.000
- supporting meeting satisfaction: 1.000
- operational parent-link rate: 1.000
- linked memory rate: 1.000
- cross-topic duplicate text ratio: 0.069
- decisions f1: 1.000
- action items f1: 1.000
- open questions f1: 1.000

## Current Read

What improved:

- Memory nodes now have graph identity and can represent parent/child communication threads.
- The graph structure generalizes on unseen rollout-style sequences well enough to form linked parent/child memories instead of a flat set of orphan topics.
- Provenance is less meeting-specific through `source_id` and `source_type`, while remaining backward-compatible with `meeting_id`.
- Held-out sibling-node consolidation now keeps topic precision and source coverage at `1.000` on the unseen rollout sequence.

What still needs work:

- The current evaluator still measures topic/content quality better than it measures graph usefulness.
- The graph can now preserve unseen communication threads well, but linked-memory coverage on seeded scenarios is still uneven because many simple single-topic cases legitimately stay unlinked.
- Lifecycle semantics and change detection are still missing, so memory truth does not yet evolve beyond additive accumulation.

## Freeze Decision

This benchmark represents the current graph-aware Phase 3 baseline.

Future synthesis changes should preserve:

- seeded item-level correctness
- seeded context/source coverage
- graph linkage on unseen data

Future work should focus on improving held-out context retention and supporting-meeting accumulation without regressing the current graph structure.

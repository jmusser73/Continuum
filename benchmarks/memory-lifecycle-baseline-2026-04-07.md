# Memory Lifecycle Baseline

Date: 2026-04-07

Phase: Phase 3 Communication Memory Graph with Lifecycle Semantics

Purpose:
This file records the first accepted Phase 3 baseline after adding lifecycle-aware memory items and status-aware evaluation.

## Run Context

- Seeded runner: `.venv/bin/python evaluate_memory.py --write-predictions-dir memory_eval_runs/latest --report-file memory_eval_runs/latest/report.json`
- Held-out runner: `.venv/bin/python evaluate_memory.py --dataset-dir /tmp/ai-kb-heldout/memory_eval_dataset --source-meetings-dir /tmp/ai-kb-heldout/eval_dataset/expected --write-predictions-dir /tmp/ai-kb-heldout/memory_eval_runs_graph --report-file /tmp/ai-kb-heldout/memory_eval_runs_graph/report.json`
- Dataset: `memory_eval_dataset`
- Held-out dataset: `/tmp/ai-kb-heldout/memory_eval_dataset`
- Source extracted meetings: `eval_dataset/expected`
- Evaluator: [evaluate_memory.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/evaluate_memory.py)
- Synthesizer: [memory_synthesizer.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/memory_synthesizer.py)

## Seeded Aggregate Metrics

- topics: precision=1.000 recall=1.000 f1=1.000
- context keyword coverage: 0.968
- current state keyword coverage: 0.833
- source meeting coverage: 1.000
- supporting meeting satisfaction: 1.000
- operational parent-link rate: 1.000
- linked memory rate: 0.464
- topic support source presence rate: 1.000
- decisions f1: 1.000
- decision source-backed rate: 1.000
- decision status exact rate: 1.000
- action items f1: 1.000
- action item source-backed rate: 1.000
- action item status exact rate: 1.000
- open questions f1: 1.000
- open question source-backed rate: 1.000
- open question status exact rate: 1.000
- cross-topic duplicate text ratio: 0.037

## Held-Out Aggregate Metrics

- topics: precision=1.000 recall=1.000 f1=1.000
- context keyword coverage: 0.917
- current state keyword coverage: 1.000
- source meeting coverage: 1.000
- supporting meeting satisfaction: 1.000
- operational parent-link rate: 1.000
- linked memory rate: 1.000
- topic support source presence rate: 1.000
- decisions f1: 1.000
- decision source-backed rate: 1.000
- decision status exact rate: 1.000
- action items f1: 1.000
- action item source-backed rate: 1.000
- action item status exact rate: 1.000
- open questions f1: 1.000
- open question source-backed rate: 1.000
- open question status exact rate: 1.000
- cross-topic duplicate text ratio: 0.069

## Current Read

What is working:

- Lifecycle transitions are now represented directly in memory instead of only through additive accumulation.
- Decisions can be superseded without losing history.
- Action items can move through `open`, `blocked`, `done`, and `cancelled`.
- Open questions can be resolved while keeping their source trail.
- The seeded suite and the held-out alerts sequence both preserve the previously accepted graph and context-preservation gains.

What still needs work:

- Current-state phrasing on simpler context-only topics is still weaker than the richer support context stored underneath.
- Linked-memory coverage on seeded single-meeting scenarios remains intentionally uneven because many trivial cases do not need graph links.
- The graph still does not explicitly answer "what changed since the last communication?" even though lifecycle state is now present.
- The source model is still meeting-heavy; future ingestion needs to generalize beyond meeting-shaped inputs.

## Freeze Decision

This benchmark represents the accepted Phase 3 lifecycle baseline.

Future changes should preserve:

- seeded and held-out item-level correctness
- seeded and held-out lifecycle status correctness
- held-out topic continuity and support accumulation
- current held-out duplication ceiling of `0.069`

The next major step should be memory-change detection rather than more lifecycle tuning.

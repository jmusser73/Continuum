# Memory Change Baseline

Date: 2026-04-07

Phase: Phase 3 Communication Memory Graph with Initial Change Detection

Purpose:
This file records the first accepted Phase 3 baseline after adding `change_highlights`, a compact layer for answering "what changed?" from the latest meaningful communication updates.

## Run Context

- Seeded runner: `.venv/bin/python evaluate_memory.py --write-predictions-dir memory_eval_runs/latest --report-file memory_eval_runs/latest/report.json`
- Held-out runner: `.venv/bin/python evaluate_memory.py --dataset-dir /tmp/ai-kb-heldout/memory_eval_dataset --source-meetings-dir /tmp/ai-kb-heldout/eval_dataset/expected --write-predictions-dir /tmp/ai-kb-heldout/memory_eval_runs_graph --report-file /tmp/ai-kb-heldout/memory_eval_runs_graph/report.json`
- Dataset: `memory_eval_dataset`
- Held-out dataset: `/tmp/ai-kb-heldout/memory_eval_dataset`
- Evaluator: [evaluate_memory.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/evaluate_memory.py)
- Synthesizer: [memory_synthesizer.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/memory_synthesizer.py)

## Seeded Aggregate Metrics

- topics: precision=1.000 recall=1.000 f1=1.000
- context keyword coverage: 0.968
- current state keyword coverage: 0.833
- change keyword coverage: 1.000
- source meeting coverage: 1.000
- supporting meeting satisfaction: 1.000
- operational parent-link rate: 1.000
- linked memory rate: 0.464
- decisions f1: 1.000
- decision status exact rate: 1.000
- action items f1: 1.000
- action item status exact rate: 1.000
- open questions f1: 1.000
- open question status exact rate: 1.000
- cross-topic duplicate text ratio: 0.033

## Held-Out Aggregate Metrics

- topics: precision=1.000 recall=1.000 f1=1.000
- context keyword coverage: 0.917
- current state keyword coverage: 1.000
- change keyword coverage: 1.000
- source meeting coverage: 1.000
- supporting meeting satisfaction: 1.000
- operational parent-link rate: 1.000
- linked memory rate: 1.000
- decisions f1: 1.000
- decision status exact rate: 1.000
- action items f1: 1.000
- action item status exact rate: 1.000
- open questions f1: 1.000
- open question status exact rate: 1.000
- cross-topic duplicate text ratio: 0.059

## Current Read

What is working:

- Each topic memory can now surface the latest meaningful additions and lifecycle transitions without forcing retrieval to parse the full timeline.
- The change layer is built from existing recent-change history rather than a separate, parallel system.
- The new capability did not regress the accepted seeded or held-out graph/context metrics.

What still needs work:

- `change_highlights` are latest-window oriented, not arbitrary diff windows.
- There is not yet a query layer that can ask for changes across custom periods or compare two snapshots directly.
- Current-state phrasing is still weaker than the richer supporting context stored underneath.

## Freeze Decision

This benchmark represents the accepted initial change-detection baseline for Phase 3.

Future changes should preserve:

- seeded and held-out item-level correctness
- seeded and held-out lifecycle correctness
- held-out graph/context/support coverage
- held-out duplication ceiling of `0.059`

The next improvement should focus on a richer read/query layer over this memory graph rather than more ad hoc synthesis tuning.

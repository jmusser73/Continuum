# Memory Synthesis Baseline

Date: 2026-04-06

Phase: Phase 3 Memory Synthesis

Purpose:
This file records the current benchmark for the layered topic-memory synthesis pipeline so future Phase 3 tuning can be compared against a known baseline.

## Run Context

- Runner: `./run_memory_eval.sh`
- Dataset: `memory_eval_dataset`
- Source extracted meetings: `eval_dataset/expected`
- Evaluator: [evaluate_memory.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/evaluate_memory.py)
- Synthesizer: [memory_synthesizer.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/memory_synthesizer.py)

## Aggregate Metrics

- topics: precision=1.000 recall=1.000 f1=1.000
- context keyword coverage: 0.963
- current state keyword coverage: 0.868
- source meeting coverage: 1.000
- supporting meeting satisfaction: 1.000
- topic support source presence rate: 1.000
- decisions f1: 1.000
- decision source-backed rate: 1.000
- action items f1: 1.000
- action item source-backed rate: 1.000
- open questions f1: 1.000
- open question source-backed rate: 1.000
- cross-topic duplicate text ratio: 0.023

## Per-Scenario Metrics

- scenario_001_hiring_single.json: topics_f1=1.000, context_cov=0.833, state_cov=1.000, source_cov=1.000, supporting_ok=1.000, decisions_f1=1.000, action_items_f1=1.000, open_questions_f1=1.000, dup_ratio=0.000
- scenario_002_launch_single.json: topics_f1=1.000, context_cov=1.000, state_cov=0.833, source_cov=1.000, supporting_ok=1.000, decisions_f1=1.000, action_items_f1=1.000, open_questions_f1=1.000, dup_ratio=0.000
- scenario_003_incident_single.json: topics_f1=1.000, context_cov=1.000, state_cov=1.000, source_cov=1.000, supporting_ok=1.000, decisions_f1=1.000, action_items_f1=1.000, open_questions_f1=1.000, dup_ratio=0.000
- scenario_004_brainstorm_single.json: topics_f1=1.000, context_cov=1.000, state_cov=0.500, source_cov=1.000, supporting_ok=1.000, decisions_f1=1.000, action_items_f1=1.000, open_questions_f1=1.000, dup_ratio=0.000
- scenario_005_portfolio_mixed.json: topics_f1=1.000, context_cov=0.944, state_cov=0.875, source_cov=1.000, supporting_ok=1.000, decisions_f1=1.000, action_items_f1=1.000, open_questions_f1=1.000, dup_ratio=0.000
- scenario_006_dashboard_sequence.json: topics_f1=1.000, context_cov=1.000, state_cov=1.000, source_cov=1.000, supporting_ok=1.000, decisions_f1=1.000, action_items_f1=1.000, open_questions_f1=1.000, dup_ratio=0.138

## Current Read

What is strong:

- Topic memories now preserve topic-specific supporting context instead of repeating whole-meeting summaries.
- Durable claims remain source-backed at the item level and at the supporting-topic-slice level.
- Decisions, action items, and open questions attach to the correct topic memories on the current benchmark scenarios.
- Source meeting accumulation and supporting-meeting counts are correct on the current longitudinal scenario.
- Duplicate context bleed across topic files is effectively eliminated on the current seed scenarios.

What still needs future work:

- Current-state phrasing is still weaker than the richer supporting context layer.
- Context-only topics can have good background and support but still somewhat shallow `current_state` text.
- Longitudinal duplication can still appear within a single topic memory when repeated sequences preserve overlapping context fragments.
- The benchmark is rubric-based and small, so future tuning should expand the scenario set before treating these numbers as sufficient proof of broad robustness.

## Freeze Decision

This benchmark represents the current Phase 3 layered-memory baseline.

Future synthesizer changes should be compared against this file. Regressions on topic assignment, source-backed support, or duplication control should be treated as high risk.

## Reproduce

```bash
./run_memory_eval.sh
```

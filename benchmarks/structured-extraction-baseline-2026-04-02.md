# Structured Extraction Baseline

Date: 2026-04-02

Phase: Phase 2 Structured Extraction

Purpose:
This file records the current benchmark for the structured extraction pipeline so future tuning can be compared against a known baseline.

## Run Context

- Model: `qwen2.5:7b`
- Runner: `./run_eval.sh`
- Dataset: `eval_dataset`
- Evaluator: [evaluate.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/evaluate.py)
- Extractor: [extractor.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/extractor.py)

## Aggregate Metrics

- participants: precision=1.000 recall=1.000 f1=1.000
- topics: precision=0.778 recall=0.636 f1=0.700
- decisions: precision=1.000 recall=1.000 f1=1.000
- action_items: precision=1.000 recall=1.000 f1=1.000
- open_questions: precision=1.000 recall=1.000 f1=1.000
- summary keyword coverage: 0.875
- topic keyword coverage: 1.000
- decision timestamp exact rate: 1.000
- decision evidence valid rate: 1.000
- action item owner exact rate: 1.000
- action item timestamp exact rate: 1.000
- open question timestamp exact rate: 1.000

## Per-Case Metrics

- case_001_hiring.json: participants_f1=1.000, topics_f1=0.667, decisions_f1=1.000, action_items_f1=1.000, open_questions_f1=1.000
- case_002_launch_planning.json: participants_f1=1.000, topics_f1=1.000, decisions_f1=1.000, action_items_f1=1.000, open_questions_f1=1.000
- case_003_incident_review.json: participants_f1=1.000, topics_f1=0.500, decisions_f1=1.000, action_items_f1=1.000, open_questions_f1=1.000
- case_004_brainstorm.json: participants_f1=1.000, topics_f1=0.500, decisions_f1=1.000, action_items_f1=1.000, open_questions_f1=1.000

## Current Read

What is strong:

- Participants are stable for the current transcript JSON format.
- Decisions are precise and grounded.
- Action items are precise and grounded.
- Open questions are precise and grounded.
- Evidence and timestamp grounding are effectively perfect on the current seed dataset.
- Summary quality is strong enough to support downstream synthesis.

What still needs future work:

- Topic extraction remains the weakest field.
- Topic recall and segmentation are the main remaining extraction problems.
- Topic quality is weakest on incident review and brainstorm cases.

## Freeze Decision

This benchmark represents the extractor state we are freezing before moving into Phase 3 memory synthesis.

Future extractor changes should be compared against this file. Regressions on decisions, action items, open questions, evidence validity, timestamp grounding, or summary coverage should be treated as high risk.

## Reproduce

```bash
./run_eval.sh
```

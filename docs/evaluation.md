# Extraction Evaluation Contract

This repository treats extraction quality as an engineering problem, not a vibes problem.

The structured extractor is judged against a gold dataset using repeatable metrics. Each evaluation case has:

- `cases/<name>.json`: raw transcript in the canonical input format
- `expected/<name>.json`: human-authored reference output in the extractor schema
- `rubric/<name>.json`: objective matching rules and coverage requirements

## Why the rubric exists

Some fields are objective:

- `participants`
- `timestamp`
- whether an evidence string is grounded in the transcript

Some fields are inherently more flexible:

- `summary`
- `topic names`
- exact wording of a decision or action item

To avoid turning subjective wording into false failures, the rubric uses aliases and keyword coverage instead of exact string equality where needed.

## Field-level metrics

### Participants

- Matching: exact normalized string match
- Metrics: precision, recall, F1

### Topics

- Matching: acceptable topic aliases or required keyword coverage
- Metrics: precision, recall, F1
- Additional metric: keyword coverage across matched topics

### Decisions

- Matching: acceptable decision aliases or required term coverage
- Metrics: precision, recall, F1
- Additional metrics:
  - exact timestamp rate on matched items
  - evidence validity rate on matched items

### Action items

- Matching: acceptable task aliases or required term coverage
- Metrics: precision, recall, F1
- Additional metrics:
  - exact owner rate on scored items
  - exact timestamp rate on matched items
  - evidence validity rate on matched items

### Open questions

- Matching: acceptable question aliases or required term coverage
- Metrics: precision, recall, F1
- Additional metrics:
  - exact owner rate on scored items
  - exact timestamp rate on matched items
  - evidence validity rate on matched items

### Summary

- Matching: not exact string equality
- Metric: required keyword coverage

This intentionally rewards coverage of the important facts without overfitting to a single sentence.

## Current operating rule

Do not ship extractor changes based only on ad hoc transcript inspection. Run the evaluator and compare the metrics.

## Usage

Dry run the evaluator with gold outputs as predictions:

```bash
python3 evaluate.py --use-expected-as-predictions
```

Run the real extractor across the dataset:

```bash
export OLLAMA_MODEL=qwen2.5:7b
python3 evaluate.py --write-predictions-dir eval_runs/latest
```

Write a machine-readable report:

```bash
python3 evaluate.py --use-expected-as-predictions --report-file eval-report.json
```

## Next dataset milestone

The seeded dataset is enough to validate the harness. It is not enough to validate the product.

Expand it toward 20-50 cases covering:

- interview / recruiting
- 1:1
- planning
- status / sync
- brainstorming
- incident review
- technical design review
- meetings with no durable outputs

# Fact Query Held-Out Benchmark 2026-04-07

## Scope

Held-out benchmark for the new fact/view query router on the unseen alerts sequence in `/tmp/ai-kb-heldout`.

This benchmark compares:

- exact-only routing
- confidence-based semantic escalation
- both using raw source turns in addition to extracted claims

## Commands

Exact:

```bash
.venv/bin/python evaluate_fact_queries.py \
  --dataset-file /tmp/ai-kb-heldout/query_eval_dataset/cases.json \
  --source-meetings-dir /tmp/ai-kb-heldout/eval_dataset/expected \
  --raw-source-dir /tmp/ai-kb-heldout/eval_dataset/cases \
  --query-mode exact
```

Semantic escalation:

```bash
FACT_QUERY_MODE=semantic LLM_BACKEND=ollama OLLAMA_MODEL=gemma4:31b-cloud \
  .venv/bin/python evaluate_fact_queries.py \
  --dataset-file /tmp/ai-kb-heldout/query_eval_dataset/cases.json \
  --source-meetings-dir /tmp/ai-kb-heldout/eval_dataset/expected \
  --raw-source-dir /tmp/ai-kb-heldout/eval_dataset/cases
```

## Result

Exact with raw turns:

- thread hit rate: `0.200`
- source match rate: `0.800`
- intent hit rate: `1.000`
- answer keyword coverage: `0.900`
- source meeting coverage: `1.000`

Semantic escalation with raw turns:

- thread hit rate: `0.800`
- source match rate: `0.600`
- intent hit rate: `1.000`
- answer keyword coverage: `1.000`
- source meeting coverage: `0.900`

## Interpretation

- exact-only routing is safer but misses most unseen thread-name variations
- semantic escalation materially improves unseen thread recall
- raw turns improve grounded recall when extracted claims miss an update
- one finance case still under-attributes sources, so semantic routing is promising but not yet fully calibrated

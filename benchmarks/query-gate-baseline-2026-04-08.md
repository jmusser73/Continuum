# Query Gate Baseline (2026-04-08)

This baseline freezes the first calibrated gate for the fact-query layer.

Files:

- [fact_query.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/fact_query.py)
- [evaluate_fact_queries.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/evaluate_fact_queries.py)
- [calibrate_fact_query_gate.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/calibrate_fact_query_gate.py)
- [query_gate_config.json](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/query_gate_config.json)

## Gate Policy

The gate uses deterministic exact-route diagnostics:

- exact thread/source score
- confidence bucket
- support bonus
- source-grounding bonus
- ambiguity / top-gap

Decision policy:

- stay on `exact_thread` when the exact thread is structurally strong enough
- stay on `exact_source` when thread identity is weak but grounded source-local retrieval is good enough
- escalate to `semantic` otherwise

## Seeded Result

Command:

```bash
.venv/bin/python evaluate_fact_queries.py --query-mode auto
```

Result:

- thread hit rate: `1.000`
- intent hit rate: `1.000`
- answer keyword coverage: `1.000`
- source meeting coverage: `1.000`
- gate alignment rate: `1.000`
- exact gate precision: `1.000`
- semantic gate recall: `1.000`

## Held-Out Exact Observation Result

Command:

```bash
.venv/bin/python evaluate_fact_queries.py \
  --dataset-file /tmp/ai-kb-heldout/query_eval_dataset/cases.json \
  --source-meetings-dir /tmp/ai-kb-heldout/eval_dataset/expected \
  --raw-source-dir /tmp/ai-kb-heldout/eval_dataset/cases \
  --query-mode auto
```

Result:

- thread hit rate: `0.200`
- source match rate: `0.800`
- intent hit rate: `1.000`
- answer keyword coverage: `0.900`
- source meeting coverage: `1.000`
- gate alignment rate: `1.000`
- exact gate precision: `1.000`
- semantic gate recall: `1.000`

Interpretation:

- The gate is correctly identifying when exact thread retrieval is safe on the seeded set.
- On the held-out set, the gate correctly prefers a mix of exact thread, exact source-local fallback, and semantic escalation.
- Low held-out thread hit does not mean the gate is wrong by itself; it reflects that held-out exact responses often remain source-local rather than matching the rubric’s canonical thread name.

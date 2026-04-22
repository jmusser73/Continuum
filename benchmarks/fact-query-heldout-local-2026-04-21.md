# Fact Query Local Held-Out Benchmark 2026-04-21

## Scope

Checked-in non-person held-out query set for broader MVP validation without depending on `/tmp/ai-kb-heldout`.

Dataset paths:

- query cases: [heldout_query_eval_dataset/cases.json](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/heldout_query_eval_dataset/cases.json)
- extracted meetings: [heldout_eval_dataset/expected](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/heldout_eval_dataset/expected)
- raw sources: [heldout_eval_dataset/cases](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/heldout_eval_dataset/cases)

Coverage:

- non-person topic changes
- decisions
- action items
- open-question resolution folded into topic-state answers
- multi-meeting continuity

## Commands

Exact:

```bash
.venv/bin/python evaluate_fact_queries.py \
  --dataset-file heldout_query_eval_dataset/cases.json \
  --source-meetings-dir heldout_eval_dataset/expected \
  --raw-source-dir heldout_eval_dataset/cases \
  --query-mode exact
```

Semantic:

```bash
FACT_QUERY_MODE=semantic OLLAMA_MODEL=gemma4:31b-cloud \
  .venv/bin/python evaluate_fact_queries.py \
  --dataset-file heldout_query_eval_dataset/cases.json \
  --source-meetings-dir heldout_eval_dataset/expected \
  --raw-source-dir heldout_eval_dataset/cases
```

## Goal

This set is not person-identity focused. It is meant to catch regressions in broader fact/view/query behavior for:

- thread continuity across meetings
- exact-first routing on non-person topics
- grounded answer assembly for decisions and action items
- topic-state answers after unresolved -> resolved transitions

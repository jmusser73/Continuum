# Fact Query Baseline 2026-04-07

## Scope

Baseline for the new read path built on:

- append-only fact bundles
- conservative derived thread views
- fact/view query engine

Files:

- [fact_builder.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/fact_builder.py)
- [derive_memory_views.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/derive_memory_views.py)
- [fact_query.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/fact_query.py)
- [query_fact_memory.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/query_fact_memory.py)
- [evaluate_fact_queries.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/evaluate_fact_queries.py)

## Command

```bash
./run_fact_query_eval.sh
```

## Result

- thread hit rate: `1.000`
- source match rate: `0.000`
- intent hit rate: `1.000`
- answer keyword coverage: `1.000`
- source meeting coverage: `1.000`

## Notes

- This benchmark validates the seeded query cases against the new fact/view read path.
- It does not yet validate semantic query selection.
- The new path now supports a conservative source-local fallback when no stable thread view exists, but the seeded benchmark cases all resolved to explicit thread views.

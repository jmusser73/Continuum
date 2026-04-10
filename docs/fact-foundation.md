# Fact Foundation

## Goal

Make source-grounded facts the canonical memory store.

This architecture exists to fix a structural weakness in the earlier prototype: synthesized memory graphs were acting like the source of truth, which made the system too dependent on fragile matching and topic naming.

The new direction is:

`source material -> extracted claims -> append-only fact bundles -> derived memory views -> vector index -> retrieval`

## Principles

- Facts are canonical.
- Views are derived.
- Rebuilding views should never lose the original extracted claims.
- Weak merges are worse than extra splits.
- Source-local fallback views are acceptable when stable thread identity is unclear.

## Current Files

- schemas for canonical facts and derived views:
  [fact_schemas.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/fact_schemas.py)
- fact builder:
  [fact_builder.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/fact_builder.py)
- fact-base CLI:
  [build_fact_base.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/build_fact_base.py)
- conservative derived-view CLI:
  [derive_memory_views.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/derive_memory_views.py)
- vector index builder:
  [build_vector_index.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/build_vector_index.py)
- vector retrieval accelerator:
  [vector_index.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/vector_index.py)

## What This Gives Us

- immutable, source-grounded claims
- deterministic IDs for claims and source turns
- a clean separation between stored facts and memory views
- conservative source-local fallbacks when a claim does not yet belong to a stable cross-source thread
- a retrieval accelerator that can narrow semantic candidates without becoming the source of truth

## Current Limitation

This first slice does not yet solve semantic identity across sources.

That problem now has a better place to live:
- facts stay append-only
- identity reconciliation can improve later
- views can be rebuilt without rewriting the facts
- vector retrieval can accelerate semantic selection later without changing stored memory

That is the point of the new foundation.

# Semantic Memory Rebuild Plan

## Why This Rebuild Exists

The current prototype proved useful schemas, lifecycle handling, and source grounding, but its foundation is still too dependent on topic strings, keyword overlap, and fuzzy matching.

That makes the system fragile:

- new wording can create wrong memory merges
- new retrieval phrasing can miss the right memory entirely
- evaluation can look stronger than the true semantic behavior

The goal of this rebuild is to replace string-first memory identity with semantic, source-grounded memory reconciliation.

## New Direction

The memory layer should be built around stable memory identity, not topic labels.

Core design rules:

- a memory thread must have a stable identity even when names drift
- topic labels are display names, not the primary identity key
- ambiguous attachment should be handled by semantic reconciliation, not fuzzy string matching
- deterministic logic should validate and constrain the result, not define identity by itself

## Rebuild Steps

1. Introduce stable memory identity objects.
2. Remove fuzzy topic matching from the default synthesis path.
3. Add a semantic reconciliation layer for ambiguous identity decisions.
4. Store provenance for why a memory thread was matched or created.
5. Rebuild retrieval on top of stable identities instead of topic-name similarity.
6. Replace keyword-heavy evaluation with more semantic evaluation over time.

## What Has Started

The repo now includes the first architectural pieces of this rebuild:

- shared LLM backend in [llm_backend.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/llm_backend.py)
- semantic reconciliation seam in [semantic_reconciliation.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/semantic_reconciliation.py)
- memory identity stored on each topic memory in [memory_schemas.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/memory_schemas.py)
- synthesis no longer uses fuzzy topic similarity as the default identity matcher in [memory_synthesizer.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/memory_synthesizer.py)
- synthesis CLI exposes `--reconciliation-mode exact|semantic` in [synthesize_memory.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/synthesize_memory.py)

## Current Modes

- `exact`
  - only exact canonical/alias identity matches are auto-merged
  - safe default while the semantic layer matures
- `semantic`
  - ambiguous candidates can be reconciled through the LLM backend
  - intended for real synthesis experiments, not yet treated as fully trusted

## Success Criteria

This rebuild is only successful if:

- unseen data uses stable memory identities without ad hoc keyword patching
- retrieval can use natural language without relying on the exact stored topic name
- evaluation shows semantic correctness on held-out data, not just keyword similarity
- the system fails conservatively when it is unsure

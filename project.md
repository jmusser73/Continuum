# Project.md

## 1. Project Goal

The goal of this project is to build a **general communication memory layer for an LLM**.

The target is not just meeting summaries. The target is a memory system that helps an LLM reason with context closer to what a human worker knows across:

- meetings and calls
- transcripts
- text threads
- eventually email, docs, code, PRs, and other work artifacts

The memory layer should improve:

- factual accuracy
- nuance
- continuity across time
- source grounding
- awareness of people, roles, authority, decisions, open work, unresolved questions, and relationships

The system must prefer **truthful grounded memory** over clever-looking but brittle behavior.

## 2. Where We Are Currently

The current architecture is on the right foundation:

1. raw sources as ground truth
2. fact bundles as canonical structured memory
3. derived views as rebuildable lenses
4. vector index as retrieval accelerator only
5. query/router layer over facts and views

What is currently strong:

- exact query routing
- source-grounded responses
- role extraction
- authority extraction
- structured `context_payload` for downstream LLM use

What is still weak:

- robust person-to-person relationship extraction
- broader entity memory beyond people
- broader source coverage beyond conversation-like data

Current honest state:

- the repo is in a better architectural position than before
- the system is more explicit about uncertainty and unavailable extraction
- relationship extraction is still an unresolved capability, not a solved one

## 3. Next Steps

The next major steps are:

1. Improve the constrained relation extractor until it works against the relation benchmark without phrase-specific hacks.
2. Keep strengthening person memory with richer role, relationship, and authority structure.
3. Continue improving LLM-oriented context payloads so downstream models get better structured context.
4. Expand raw-source-first ingestion and later broaden source types.
5. Keep validating against held-out behavior so the system does not drift into overfitting seeded fixtures.

## 4. Immediate Next Step

The immediate next step is:

- work directly on the constrained relationship extraction path in `fact_builder.py`
- use `relation_eval_dataset/` and `evaluate_fact_relations.py` as the primary benchmark
- improve live relation extraction through prompt/validation changes, not heuristic phrase branches

This is the most important unresolved problem in the current architecture.

## Canonical Rule

If there is a tension between:

- making a benchmark look better quickly
- and solving the underlying architectural problem

the repo should choose the architectural solution.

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

What is implemented now:

- append-only fact bundles and rebuildable thread views
- lifecycle-aware derived memory for decisions, action items, and open questions
- exact query routing with conservative source-local fallback
- semantic escalation path, calibrated gate, vector narrowing, and semantic cache
- Postgres-backed ingestion/rebuild flow for normalized source documents and fact storage
- an MCP server over the fact/query layer
- initial multi-source ingestion plumbing, with meeting transcript and email paths already represented in the repo

What is currently strong:

- exact query routing
- source-grounded responses
- role extraction
- seeded relationship extraction
- authority extraction
- structured `context_payload` for downstream LLM use
- lifecycle state representation in derived memory
- architectural separation between canonical facts, derived views, and vector acceleration
- Postgres-backed ingest/rebuild flow for meeting transcripts and email
- MCP exposure for the fact/query layer, already usable from the Codex app

What is still weak:

- held-out and live-backend validation of relationship extraction
- semantic routing calibration on held-out naming drift
- cleaner entity continuity for person identity answers under mixed source context
- broader entity memory beyond people
- broader source coverage beyond the meeting/email-first path

Current honest state:

- the repo is no longer just a prototype read path; it now has ingestion, storage, rebuild, query, and MCP surfaces
- the architecture is ahead of its held-out validation and live-backend verification
- the system is more explicit about uncertainty and unavailable extraction than before
- seeded relationship extraction is currently strong on local evaluation, but live-backend behavior and held-out generalization still need verification
- the ingest -> rebuild -> ask -> MCP slice already exists for meeting transcripts and email
- identity answers are useful but still sometimes pull mixed thread context instead of clean short identity summaries

## 3. Working State

The near-term target should be a **working memory slice**, not “full product completeness.”

That working state should mean:

1. ingest meeting transcripts and email into canonical sources through the Postgres-backed path
2. rebuild facts and thread views deterministically
3. answer grounded questions through the fact-query layer with usable provenance and `context_payload`
4. expose the same read path through MCP
5. surface extraction failure and unavailable capability explicitly rather than fabricating memory
6. pass seeded benchmarks and behave credibly on at least one held-out path

## 4. Next Steps

The next major steps to reach that working state are:

1. Verify relationship extraction beyond seeded fixtures.
   Keep the constrained relation extractor, but validate live-backend behavior and held-out generalization before treating the capability as solved.
2. Harden exact-first retrieval against unseen naming drift.
   Keep exact and source-local retrieval as the primary path, but calibrate semantic escalation on held-out cases where names and thread labels differ.
3. Strengthen source-grounded entity continuity.
   Improve stable identities for people, threads, and cross-source references without letting semantic retrieval become the truth layer, and reduce mixed-context person answers.
4. Expand only after the above slice is stable.
   Broaden source types and non-person entity memory after relationship quality and retrieval calibration are dependable.

## 5. Immediate Next Step

The immediate next step is:

- verify seeded wins hold under live-backend and held-out evaluation, especially for relationship extraction and identity continuity
- use [relation_eval_dataset/cases.json](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/relation_eval_dataset/cases.json) and [evaluate_fact_relations.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/evaluate_fact_relations.py) as the primary benchmark
- verify no regressions in [evaluate_fact_queries.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/evaluate_fact_queries.py)
- inspect concrete person queries with [query_fact_memory.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/query_fact_memory.py) to reduce mixed-context identity answers without heuristic phrase branches

This is the most important verification and cleanup problem in the current architecture.

## Canonical Rule

If there is a tension between:

- making a benchmark look better quickly
- and solving the underlying architectural problem

the repo should choose the architectural solution.

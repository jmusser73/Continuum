# AGENTS.md

Start here for the high-level project briefing:

- [project.md](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/project.md)

## Project Goal

This repo is building a **general communication memory layer for LLMs**.

The target is not just meeting summaries. The target is a memory system that helps an LLM reason with context closer to what a human worker knows across:

- meetings and calls
- transcripts
- text threads
- eventually email, docs, code, PRs, and other work artifacts

The memory system should improve:

- factual accuracy
- nuance
- continuity across time
- source grounding
- awareness of people, roles, authority, decisions, open work, and unresolved questions

The system must prefer **truthful grounded memory** over clever-looking but brittle behavior.

## Current Architecture

The current intended stack is:

1. raw sources as ground truth
2. fact bundles as canonical structured memory
3. derived views as rebuildable retrieval lenses
4. vector index as retrieval accelerator only
5. query/router layer for exact, source-local, and semantic retrieval

Important principle:

- facts are canonical
- views are derived
- vectors are only an index
- query-time semantic selection must never mutate stored truth

## Current Status

Broadly:

- extraction is usable
- fact/view/query architecture is on the right path
- role and authority memory are strong on current seeded evaluation
- seeded relationship extraction is now strong on current local evaluation
- lifecycle-aware derived memory is implemented and benchmarked
- exact query routing plus source-local fallback are implemented and benchmarked
- semantic query escalation, gate calibration, vector narrowing, and cache paths now exist
- Postgres-backed ingestion/rebuild flow and an MCP server now exist for the fact/view layer

What is currently strong:

- role extraction
- seeded relationship extraction
- authority extraction
- exact query routing
- source-grounded responses
- query-time context payload structure
- lifecycle state tracking for decisions, action items, and open questions
- rebuildable fact/view architecture with clear truth boundaries
- MCP exposure over the fact/query layer
- ingestion/storage scaffolding for multi-source workflows
- meeting transcript, email, and document ingest/rebuild are already wired into the supported path

What is still an active gap:

- held-out and live-backend validation of relationship extraction
- held-out calibration of semantic retrieval and entity/thread naming drift
- cleaner entity continuity for person identity answers under mixed source context
- broader entity memory beyond people
- broader source coverage beyond the current meeting/email/document working slice

## Working State Definition

The near-term goal is not “everything solved.” The near-term goal is a **working end-to-end memory slice** that is reliable enough to use and iterate on.

That working slice should mean:

- ingest at least meeting transcripts, email, and documents into canonical source documents
- rebuild fact bundles and thread views deterministically
- answer grounded questions through the fact query layer with usable `context_payload`
- expose that same read path through MCP and the `ai-memory` CLI
- surface extraction gaps explicitly instead of faking missing capability
- pass seeded evaluations and hold up on at least one held-out path without benchmark-specific hacks

If a change does not help that working slice become more real, it is probably not the next best task.

## Non-Negotiable Engineering Rules

### 1. Do not overfit the datasets

Do **not** write code that exists mainly to pass the current fixtures by matching local phrasing patterns.

Bad examples:

- `if "friend" in text: ...`
- hard-coded behavior for one case or one transcript
- topic routing logic built around one benchmark’s naming scheme
- keyword branches added only because a benchmark is failing

If a proposed change mostly helps a known case but does not generalize, do not ship it.

### 2. Solve root problems, not symptoms

Prefer:

- schema improvements
- constrained extraction
- better grounding
- better validation
- better retrieval architecture
- better benchmarks

Do not prefer:

- ad hoc regex patches
- phrase-specific heuristics
- keyword scoring tricks
- hidden fallback behavior that makes the system look smarter than it is

### 3. Safe failure is better than fake capability

If the system cannot confidently extract or reconcile something:

- return nothing
- return uncertain / unavailable state
- surface extraction status

Do not invent structure because the user probably wants it.

### 4. Preserve provenance

Every durable memory object should remain source-grounded.

If a fact cannot be anchored to source evidence, it should not become a durable canonical fact.

### 5. Views are rebuildable

Do not treat derived views as truth.

If a choice belongs in:

- raw source
- fact bundle
- derived view
- vector index

put it in the correct layer.

## Repo Patterns

### Canonical memory

- `fact_schemas.py`
- `fact_builder.py`
- `build_fact_base.py`

These define and build the canonical fact layer.

### Derived memory

- `derive_memory_views.py`

These are rebuildable views over facts.

### Query layer

- `fact_query.py`
- `query_fact_memory.py`
- `fact_query_service.py`

These read facts/views and assemble retrieval results plus `context_payload`.

### Retrieval acceleration

- `vector_index.py`
- `build_vector_index.py`

These exist only to narrow search space. They are not truth.

### Legacy / prototype layers

- `memory_synthesizer.py`
- `memory_query.py`
- `query_memory.py`

These still exist, but new foundational work should prefer the fact/view/query stack unless the task is explicitly about the older prototype.

## Query and Memory Design Rules

### Exact before semantic

Preferred retrieval order:

1. exact thread or entity match
2. exact source-local fallback
3. semantic escalation only when the exact path is structurally weak

### Semantic is a bounded fallback

Semantic retrieval is allowed only as:

- query-time selection
- candidate narrowing / routing
- controlled reconciliation

It must not silently become the main truth layer.

### Context payloads are for downstream LLMs

When improving query responses, optimize for:

- information density
- structure
- provenance
- interpretability by another model

Do not optimize mainly for chatty prose.

## Dataset Map

Use the smallest relevant dataset first.

### `eval_dataset/`

Purpose:

- structured extraction evaluation

Contents:

- `eval_dataset/cases/`
  raw conversation-style source JSON
- `eval_dataset/expected/`
  expected extracted meeting JSON
- `eval_dataset/rubric/`
  extraction rubric for early cases

Typical commands:

```bash
./run_eval.sh --gold
./run_eval.sh
```

Use this when:

- working on extraction
- checking whether raw transcript -> extracted meeting behavior changed

### `memory_eval_dataset/`

Purpose:

- memory synthesis / derived memory evaluation

Contents:

- `memory_eval_dataset/scenarios/`
- `memory_eval_dataset/rubric/`

Typical command:

```bash
./run_memory_eval.sh
```

Use this when:

- working on memory synthesis
- working on lifecycle and memory continuity
- validating derived memory behavior against seeded scenarios

### `query_eval_dataset/`

Purpose:

- fact-query layer evaluation

Typical command:

```bash
./run_fact_query_eval.sh
```

Use this when:

- changing query routing
- changing context payload shape
- changing exact/source/semantic selection

### `relation_eval_dataset/`

Purpose:

- person role / relationship / authority extraction evaluation

Typical command:

```bash
./run_relation_eval.sh
```

Use this when:

- changing person fact extraction
- changing relationship extraction
- changing authority extraction

### Held-out datasets in `/tmp`

Purpose:

- reality check for generalization

Examples used in this repo:

- `/tmp/ai-kb-heldout/eval_dataset`
- `/tmp/ai-kb-heldout/memory_eval_dataset`
- `/tmp/ai-kb-heldout/query_eval_dataset`

Use these when:

- a change looks good on seeded data
- you need to verify you did not just optimize for the local fixture set

Do not rely on held-out paths existing in every environment.

## Low-Token Workflow Rules

Future agents should avoid wasting tokens and time.

### Start small

When debugging:

- use one relevant file
- use one relevant case
- use one targeted command

Do not start by reading every dataset file.

### Prefer targeted reads

Use:

- `rg`
- `sed -n`
- direct file reads for only the relevant sections

Do not dump full large JSON files unless necessary.

### Run the narrowest evaluator first

Examples:

- extraction bug: one extraction case, then `run_eval.sh`
- relation bug: `evaluate_fact_relations.py`, not full memory eval
- query bug: one `query_fact_memory.py ask ...`, then `run_fact_query_eval.sh`

### Use live model runs sparingly

Live model-backed steps cost more time and tokens.

Use them when:

- deterministic paths are not enough
- you are validating semantic extraction/retrieval behavior
- you need to inspect a live model output to fix a constrained prompt

Do not run full live suites when a single targeted case will answer the question.

### Distinguish environment failure from model failure

If live behavior is missing, check whether:

- backend is configured
- backend is reachable
- extraction was attempted

The system now records some of this explicitly, for example:

- `source_document.metadata.relationship_extraction`
- `context_payload.relationship_extraction`

Use those signals before concluding the model is failing.

## Recommended Order Of Work

Current priority order for this repo:

1. robust person, role, and authority memory
2. better LLM-oriented context payloads
3. raw-source-first fact building
4. broader source coverage
5. accuracy and generalization refinement after the above are stronger

## Next Steps To Reach Working State

1. Make relationship extraction actually usable.
   - Get relationship recall off zero on the relation benchmark through extractor/schema/validation improvements.
   - Keep explicit extraction-status reporting so failure stays visible.
2. Harden query routing on unseen naming drift.
   - Keep exact-first routing, but improve semantic escalation only where exact/source-local retrieval is structurally weak.
   - Validate against held-out query behavior, not only seeded thread names.
3. Strengthen canonical source and entity continuity.
   - Improve stable identity for people, threads, and cross-source references without moving truth into vectors.
   - Expand beyond people only after the person memory path is reliably grounded.
4. Expand source coverage after the current slice is stable.
   - Broaden beyond the current meeting/email/document working slice only after relationship quality and retrieval calibration are dependable.

## If You Change Person/Relation Logic

Always do all of the following:

1. run `./run_relation_eval.sh`
2. run `./run_fact_query_eval.sh`
3. inspect at least one concrete person query with `query_fact_memory.py`
4. confirm you did not reintroduce heuristic overfitting

If relationship extraction still fails:

- improve the constrained extractor
- improve validation
- improve the benchmark

Do **not** add another phrase-specific rule.

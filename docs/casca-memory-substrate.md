# Casca Memory Substrate Requirements

This file defines what `ai-knowledge-base` must provide in order to serve as the long-term memory substrate for CASCA.

The purpose is to keep the boundary clear:

- `ai-knowledge-base` owns durable, source-grounded memory
- CASCA owns runtime state, activation, controller policy, verification, and learning

CASCA should not become a second durable memory system. If a capability belongs in the long-term substrate, it should be implemented here.

## Storage Recommendation

Do not split the substrate into separate "knowledge memory" and "technical memory" storage systems.

The better design is:

- one canonical durable substrate
- one provenance model
- one query and write-back boundary
- stronger type and scope separation inside the substrate

Why:

- CASCA will need both product/organizational memory and technical/coding memory in the same task
- separate durable stores would duplicate identity, provenance, retrieval, and write-back rules
- the current fact/view/query architecture already wants one canonical truth layer with multiple derived views

What is needed is not a second store, but better internal distinctions such as:

- `source_type`
  - meeting
  - email
  - doc
  - ticket
  - pull request
  - repo artifact
- `memory_type`
  - fact
  - decision
  - procedure
  - episode
  - outcome
  - artifact reference
- `domain`
  - org/product
  - coding/runtime
- `scope`
  - repo
  - project
  - task
  - file
  - symbol
  - person
  - thread
- `provenance_kind`
  - human source
  - tool output
  - verification result
  - repo observation

The substrate should then expose multiple retrieval lenses over the same canonical store rather than maintaining separate databases.

## Goal

Support CASCA as a sparse coding controller that:

- retrieves grounded engineering memory
- operates with bounded working memory
- chooses among deterministic and tool-driven actions
- writes verified outcomes back into durable memory
- improves over time without moving truth boundaries into the controller

## Current Strengths

`ai-knowledge-base` already provides a strong read foundation:

- canonical fact/view/query architecture
- Postgres-backed durable storage
- exact-first grounded retrieval
- MCP exposure through `ai-memory`
- operator-facing ingest/query through the `ai-memory` CLI
- current working ingest slice for meetings, email, and documents

That means the system is already a usable read substrate.

## Remaining Gaps For CASCA

To properly support CASCA as a coding controller, the following still need to be explicit and stable.

### 1. Stable Controller-Facing Memory Contract

CASCA needs a substrate contract that is more specific than a generic Q&A interface.

The contract should expose stable read operations such as:

- search memory candidates for a task/query
- fetch a full thread/entity/source by id
- fetch supporting source evidence for candidate ids
- inspect substrate capabilities

The contract should also expose stable write operations such as:

- record a grounded event
- record a verified task outcome
- submit a source-grounded memory candidate for durable ingestion

Important rule:

- CASCA should not write canonical facts directly
- CASCA should submit grounded events/outcomes to the substrate
- `ai-knowledge-base` should remain responsible for deriving durable memory from those submissions

### 2. Safe Write-Back Path

This is the largest substrate gap for CASCA.

CASCA needs to write back things like:

- verified coding outcomes
- task episodes
- procedure usage
- artifact references
- verification evidence

But that write-back must preserve truth boundaries.

Safe write-back means:

- every durable write is source-grounded
- raw supporting evidence is preserved
- write submissions can fail safely
- the substrate derives canonical memory objects from the write input
- CASCA never silently promotes unsupported conclusions into durable truth

### 3. Coding-Domain Durable Memory Types

CASCA needs more than communication-only memory.

This does not require a second technical-memory database. It requires stronger durable typing inside the existing substrate.

The substrate needs durable support for coding-relevant memory such as:

- `Procedure`
- `Episode`
- `Outcome`
- `ArtifactRef`
- task/repo-scoped source references

If any of these are missing in current substrate reality, they should be treated as explicit follow-on work instead of being assumed implicitly.

### 4. Better Scope And Identity

CASCA will need stable linking across:

- repo
- task
- project
- file path
- symbol or code artifact
- thread/source ids

The substrate does not need to become a code indexer, but it must support stable identity and provenance for engineering memory objects that CASCA may later activate.

In practice this means strengthening schema and retrieval boundaries inside the same substrate, not introducing a parallel storage system for technical memory.

### 5. Controller-Friendly Retrieval Shape

CASCA should not depend only on final answer strings.

The substrate should provide controller-usable retrieval output including:

- candidate ids
- candidate type
- confidence
- route diagnostics
- provenance
- supporting source ids
- memory capabilities

Some of this already exists in query output today. For CASCA, it should be treated as a stable interface rather than an incidental byproduct of human-facing query responses.

### 6. Coding-Shaped Evaluation

Current local benchmarks are useful, but they are not enough to validate CASCA support.

The substrate should add evaluation paths for:

- prior task continuity
- procedure recall
- verified outcome recall
- repo-scoped retrieval
- naming drift across docs/issues/notes
- write-back and round-trip retrieval of coding outcomes

Without these cases, the substrate may look strong on communication memory while still being weak for coding-controller continuity.

## Required Boundary Rules

To prevent duplication between CASCA and `ai-knowledge-base`, these rules should remain explicit.

### Durable Truth Lives In The Substrate

`ai-knowledge-base` owns:

- canonical source ingestion
- source grounding and provenance
- fact bundles
- derived views
- durable memory identity
- read-time retrieval over durable memory

That durable substrate should include both knowledge-oriented and technical/coding memory under one canonical storage model.

CASCA should not reimplement any of the above as a second store.

### Runtime Cognition Lives In CASCA

CASCA owns:

- task state
- hypotheses
- bounded activation
- controller action selection
- local code observations
- verification loop
- trajectory logging
- learned ranking/policy layers

These are runtime/controller responsibilities, not durable substrate responsibilities.

### Write-Back Must Be Grounded

CASCA may submit:

- grounded events
- verified outcomes
- source-linked artifacts
- procedure-use traces

CASCA may not:

- mint canonical facts directly
- assert durable truth without evidence
- collapse provenance into controller summaries only

## Recommended Next Steps

Priority order for turning `ai-knowledge-base` into a better CASCA substrate:

1. define and stabilize the controller-facing substrate contract
2. implement a safe source-grounded write-back path
3. strengthen schema separation for `memory_type`, `domain`, `scope`, and provenance kind inside the existing substrate
4. confirm or add coding-domain durable memory types
5. improve engineering scope/identity support
6. add CASCA-shaped evaluation cases

## Non-Goal

Do not turn `ai-knowledge-base` into the controller.

This repo should become a stronger memory substrate for CASCA, not a duplicate of CASCA’s runtime, policy, verification, or training layers.

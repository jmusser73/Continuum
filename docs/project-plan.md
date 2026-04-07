# Communication Memory Layer Plan

## Goal

Build a memory layer for an LLM that preserves the human worker's communication context across:

- text conversations
- meetings
- audio and video calls
- async follow-ups
- future communication artifacts

The target is not note-taking. The target is an evolving, source-grounded memory system that gives the LLM enough context to answer with human-level accuracy and nuance.

## Architecture Direction

The system should evolve toward this layered model:

`communication sources -> source-specific extraction -> common memory model -> evolving memory graph -> retrieval/context assembly -> LLM`

The key design rule is that memory quality is measured by recall quality and source grounding, not by how aggressively information can be compressed.

## Current Build Order

1. Structured extraction from source material into durable entities
2. Memory synthesis into a communication memory graph
3. Lifecycle and change detection across time
4. Retrieval and context assembly
5. MCP exposure after retrieval behavior is validated

## Core Memory Principles

- Preserve provenance for every durable claim
- Track what is current, what changed, and what is no longer true
- Keep compact state for fast lookup, but preserve rich supporting context for recall
- Prefer graph structure over flat summaries when communication threads branch into subtopics
- Evaluate each layer with repeatable metrics, including held-out scenarios

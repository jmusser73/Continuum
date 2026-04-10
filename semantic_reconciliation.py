from __future__ import annotations

import os
import re
from dataclasses import dataclass

from llm_backend import call_json_llm
from memory_schemas import MemoryIdentity, TopicMemory


@dataclass
class ReconciliationCandidate:
    proposed_name: str
    role_hint: str | None
    summary: str
    source_signals: list[str]


@dataclass
class ReconciliationResult:
    action: str
    matched_topic_id: str | None = None
    canonical_name: str | None = None
    confidence: str | None = None
    provenance: str = "deterministic"


def reconciliation_mode() -> str:
    return os.getenv("MEMORY_RECONCILIATION_MODE", "exact").strip().lower() or "exact"


def reconcile_candidate(
    candidate: ReconciliationCandidate,
    existing_memories: list[TopicMemory],
) -> ReconciliationResult:
    exact_match = _exact_identity_match(candidate, existing_memories)
    if exact_match:
        return ReconciliationResult(
            action="match",
            matched_topic_id=exact_match.topic_id,
            canonical_name=exact_match.topic,
            confidence="high",
            provenance="exact",
        )

    if not existing_memories or reconciliation_mode() != "semantic":
        return ReconciliationResult(
            action="create",
            canonical_name=candidate.proposed_name,
            confidence="medium",
            provenance="deterministic",
        )

    return _semantic_reconcile(candidate, existing_memories)


def build_memory_identity(
    *,
    topic: str,
    role_hint: str | None,
    source_signals: list[str],
    provenance: str,
    confidence: str | None,
) -> MemoryIdentity:
    return MemoryIdentity(
        canonical_name=topic,
        role_hint=role_hint,
        source_signals=_dedupe_signals(source_signals),
        provenance=provenance,
        confidence=confidence,
    )


def _exact_identity_match(
    candidate: ReconciliationCandidate,
    existing_memories: list[TopicMemory],
) -> TopicMemory | None:
    candidate_key = _normalize(candidate.proposed_name)
    for memory in existing_memories:
        names = [memory.topic, *(memory.aliases or [])]
        if memory.identity and memory.identity.canonical_name:
            names.append(memory.identity.canonical_name)
        if any(_normalize(name) == candidate_key for name in names if name):
            return memory
    return None


def _semantic_reconcile(
    candidate: ReconciliationCandidate,
    existing_memories: list[TopicMemory],
) -> ReconciliationResult:
    memories_payload = []
    for memory in existing_memories[:12]:
        memories_payload.append(
            {
                "topic_id": memory.topic_id,
                "topic": memory.topic,
                "role_hint": (memory.identity.role_hint if memory.identity else None)
                or memory.topic_role,
                "background": memory.background,
                "current_state": memory.current_state,
                "signals": (memory.identity.source_signals if memory.identity else [])[:6],
            }
        )

    result = call_json_llm(
        system_prompt=(
            "You reconcile communication-memory identities. "
            "Return JSON only. Your job is to decide whether a new candidate refers to an "
            "existing memory thread or should create a new canonical memory thread. "
            "Do not match on wording alone; match on meaning and durable thread identity."
        ),
        user_prompt=f"""
Candidate memory:
- proposed_name: {candidate.proposed_name}
- role_hint: {candidate.role_hint or "unknown"}
- summary: {candidate.summary or "none"}
- source_signals: {candidate.source_signals}

Existing memories:
{memories_payload}

Return JSON with this shape:
{{
  "action": "match|create",
  "matched_topic_id": "topic id or null",
  "canonical_name": "canonical topic name",
  "confidence": "high|medium|low"
}}

Rules:
- Use "match" only when the candidate is clearly the same ongoing communication thread.
- Prefer "create" over a weak merge.
- Canonical names should be durable thread names, not generic buckets.
- Do not invent data beyond the candidate and existing memory descriptions.
""".strip(),
    )

    action = str(result.get("action", "create")).strip().lower()
    canonical_name = _clean_text(result.get("canonical_name")) or candidate.proposed_name
    confidence = _clean_text(result.get("confidence")) or "low"
    matched_topic_id = _clean_text(result.get("matched_topic_id")) or None

    if action == "match" and matched_topic_id:
        return ReconciliationResult(
            action="match",
            matched_topic_id=matched_topic_id,
            canonical_name=canonical_name,
            confidence=confidence,
            provenance="semantic",
        )

    return ReconciliationResult(
        action="create",
        canonical_name=canonical_name,
        confidence=confidence,
        provenance="semantic",
    )


def _normalize(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", value.casefold()).split())


def _clean_text(value: object) -> str:
    return str(value).strip() if value is not None else ""


def _dedupe_signals(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        cleaned = _clean_text(value)
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(cleaned)
    return deduped[:8]

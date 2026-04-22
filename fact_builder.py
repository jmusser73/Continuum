from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from fact_schemas import ClaimFact, FactBundle, FactSourceRef, SourceDocument, SourceTurn
from llm_backend import LLMBackendError, call_json_llm
from schemas import Meeting


def load_meeting(path: Path) -> Meeting:
    return Meeting(**json.loads(path.read_text(encoding="utf-8")))


def build_fact_bundle(
    *,
    source_id: str,
    meeting: Meeting,
    source_type: str = "meeting",
    source_document: SourceDocument | None = None,
    turns: list[dict[str, Any]] | None = None,
    title: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> FactBundle:
    turns = turns or []
    source_metadata = dict(source_document.metadata if source_document else {})
    source_metadata.update(metadata or {})
    if source_document is None:
        source_document = SourceDocument(
            source_id=source_id,
            source_type=source_type,
            title=title,
            summary=meeting.summary,
            participants=list(meeting.participants),
            turn_count=len(turns),
            metadata=source_metadata,
        )
    else:
        source_document = SourceDocument(**source_document.to_dict())
        source_document.source_id = source_id
        source_document.source_type = source_type
        source_document.title = title or source_document.title
        source_document.summary = meeting.summary
        source_document.participants = _dedupe_people(
            list(source_document.participants) + list(meeting.participants)
        )
        source_document.turn_count = len(turns)
        source_document.metadata = source_metadata

    source_turns = [
        SourceTurn(
            turn_id=_stable_id("turn", source_id, str(index), turn.get("timestamp") or "", turn.get("speaker") or "", turn.get("message") or ""),
            source_id=source_id,
            source_type=source_type,
            fragment_id=_optional_text(turn.get("fragment_id") or turn.get("turn_id")),
            ordinal=index,
            timestamp=_optional_text(turn.get("timestamp")),
            speaker=_optional_text(turn.get("speaker")),
            text=_clean_text(turn.get("message") or turn.get("text") or ""),
            source_url=_optional_text(turn.get("source_url")),
            metadata=dict(turn.get("metadata") or {}),
        )
        for index, turn in enumerate(turns)
        if _clean_text(turn.get("message") or turn.get("text") or "")
    ]
    source_metadata["has_raw_turns"] = bool(source_turns)
    source_summary_ref = _best_turn_ref_for_text(source_id, source_type, source_turns, meeting.summary)

    claims: list[ClaimFact] = []

    for topic in meeting.topics:
        if not _clean_text(topic.name):
            continue
        topic_text = _clean_text(topic.summary or topic.name)
        claims.append(
            ClaimFact(
                fact_id=_stable_id("topic", source_id, topic.name, topic.summary),
                source_id=source_id,
                source_type=source_type,
                claim_type="topic_summary",
                text=topic_text,
                topic_hint=_clean_text(topic.name),
                metadata={"topic_name": _clean_text(topic.name)},
                source_refs=_optional_source_refs(
                    _best_turn_ref_for_text(source_id, source_type, source_turns, " ".join([topic.name, topic_text]))
                ),
            )
        )

    for decision in meeting.decisions:
        claims.append(
            ClaimFact(
                fact_id=_stable_id("decision", source_id, decision.text, decision.timestamp or "", decision.evidence or ""),
                source_id=source_id,
                source_type=source_type,
                claim_type="decision",
                text=_clean_text(decision.text),
                topic_hint=_optional_text(decision.topic),
                status=_optional_text(decision.status),
                metadata={"resolution_note": _optional_text(decision.resolution_note)},
                source_refs=[_source_ref_from_turns(source_id, source_type, source_turns, decision.timestamp, decision.evidence)],
            )
        )

    for action_item in meeting.action_items:
        claims.append(
            ClaimFact(
                fact_id=_stable_id("action_item", source_id, action_item.task, action_item.timestamp or "", action_item.evidence or ""),
                source_id=source_id,
                source_type=source_type,
                claim_type="action_item",
                text=_clean_text(action_item.task),
                topic_hint=_optional_text(getattr(action_item, "topic", None)),
                status=_optional_text(action_item.status),
                owner=_optional_text(action_item.owner),
                due_date=_optional_text(action_item.due_date),
                metadata={"resolution_note": _optional_text(action_item.resolution_note)},
                source_refs=[_source_ref_from_turns(source_id, source_type, source_turns, action_item.timestamp, action_item.evidence)],
            )
        )

    for question in meeting.open_questions:
        claims.append(
            ClaimFact(
                fact_id=_stable_id("open_question", source_id, question.question, question.timestamp or "", question.evidence or ""),
                source_id=source_id,
                source_type=source_type,
                claim_type="open_question",
                text=_clean_text(question.question),
                topic_hint=_optional_text(question.topic),
                status=_optional_text(question.status),
                owner=_optional_text(question.owner),
                metadata={"resolution_note": _optional_text(question.resolution_note)},
                source_refs=[_source_ref_from_turns(source_id, source_type, source_turns, question.timestamp, question.evidence)],
            )
        )

    if _clean_text(meeting.summary):
        claims.append(
            ClaimFact(
                fact_id=_stable_id("meeting_summary", source_id, meeting.summary),
                source_id=source_id,
                source_type=source_type,
                claim_type="source_summary",
                text=_clean_text(meeting.summary),
                source_refs=_optional_source_refs(source_summary_ref),
            )
        )

    person_claims, person_metadata = _extract_person_facts(
        source_id=source_id,
        source_type=source_type,
        participants=list(meeting.participants),
        meeting=meeting,
        source_turns=source_turns,
    )
    claims.extend(person_claims)
    source_metadata["relationship_extraction"] = person_metadata.get("relationship_extraction", {})
    source_document.metadata = source_metadata

    return FactBundle(source_document=source_document, turns=source_turns, claims=claims)


def write_fact_bundle(bundle: FactBundle, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{bundle.source_document.source_id}.json"
    path.write_text(
        json.dumps(bundle.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _source_ref(
    source_id: str,
    source_type: str,
    timestamp: str | None,
    evidence: str | None,
    *,
    fragment_id: str | None = None,
    source_url: str | None = None,
) -> FactSourceRef:
    return FactSourceRef(
        source_id=source_id,
        source_type=source_type,
        fragment_id=_optional_text(fragment_id),
        timestamp=_optional_text(timestamp),
        speaker=_speaker_from_evidence(evidence),
        evidence=_optional_text(evidence),
        source_url=_optional_text(source_url),
    )


def _optional_source_refs(source_ref: FactSourceRef | None) -> list[FactSourceRef]:
    if source_ref is None:
        return []
    return [source_ref]


def _best_turn_ref_for_text(
    source_id: str,
    source_type: str,
    turns: list[SourceTurn],
    text: str | None,
) -> FactSourceRef | None:
    normalized_text = _normalize(text)
    if not normalized_text or not turns:
        return None
    query_terms = set(_meaningful_terms(normalized_text))
    if not query_terms:
        return None

    best_score = 0
    best_turn: SourceTurn | None = None
    for turn in turns:
        turn_terms = set(_meaningful_terms(turn.text))
        if not turn_terms:
            continue
        overlap = len(query_terms & turn_terms)
        if overlap <= 0:
            continue
        score = overlap * 10
        if normalized_text in _normalize(turn.text):
            score += 5
        if score > best_score:
            best_score = score
            best_turn = turn

    if best_turn is None:
        return None
    return FactSourceRef(
        source_id=source_id,
        source_type=source_type,
        fragment_id=best_turn.fragment_id or best_turn.turn_id,
        timestamp=best_turn.timestamp,
        speaker=best_turn.speaker,
        evidence=best_turn.text,
        source_url=best_turn.source_url,
    )


def _source_ref_from_turns(
    source_id: str,
    source_type: str,
    turns: list[SourceTurn],
    timestamp: str | None,
    evidence: str | None,
) -> FactSourceRef:
    timestamp_text = _optional_text(timestamp)
    speaker = _speaker_from_evidence(evidence)
    if timestamp_text and turns:
        for turn in turns:
            if turn.timestamp != timestamp_text:
                continue
            if speaker and turn.speaker and speaker.casefold() != turn.speaker.casefold():
                continue
            return FactSourceRef(
                source_id=source_id,
                source_type=source_type,
                fragment_id=turn.fragment_id or turn.turn_id,
                timestamp=turn.timestamp,
                speaker=turn.speaker,
                evidence=turn.text,
                source_url=turn.source_url,
            )
    matched = _best_turn_ref_for_text(source_id, source_type, turns, evidence)
    if matched is not None:
        return matched
    return _source_ref(source_id, source_type, timestamp, evidence)


def _extract_person_facts(
    *,
    source_id: str,
    source_type: str,
    participants: list[str],
    meeting: Meeting,
    source_turns: list[SourceTurn],
) -> tuple[list[ClaimFact], dict[str, Any]]:
    claims: list[ClaimFact] = []
    seen: set[str] = set()
    text_blocks = _person_text_blocks(
        source_id=source_id,
        source_type=source_type,
        meeting=meeting,
        source_turns=source_turns,
    )

    relationship_signals, relationship_status = _extract_relationship_signals(
        source_id=source_id,
        source_type=source_type,
        participants=participants,
        source_turns=source_turns,
    )
    person_metadata = {"relationship_extraction": relationship_status}

    for participant in participants:
        for role_signal in _find_role_signals(participant, text_blocks):
            fact_id = _stable_id("person_role", source_id, participant, role_signal["text"])
            if fact_id in seen:
                continue
            seen.add(fact_id)
            claims.append(
                ClaimFact(
                    fact_id=fact_id,
                    source_id=source_id,
                    source_type=source_type,
                    claim_type="person_role",
                    text=role_signal["text"],
                    topic_hint=participant,
                    metadata={
                        "person_name": participant,
                        "role_title": role_signal.get("role_title"),
                        "organization": role_signal.get("organization"),
                        "authority_level": role_signal.get("authority_level"),
                    },
                    source_refs=_optional_source_refs(role_signal.get("source_ref")),
                )
            )
        for relationship_signal in relationship_signals:
            if _normalize(relationship_signal.get("person_name")) != _normalize(participant):
                continue
            fact_id = _stable_id(
                "person_relationship",
                source_id,
                participant,
                relationship_signal["relationship_type"],
                relationship_signal["related_person"],
                relationship_signal["text"],
            )
            if fact_id in seen:
                continue
            seen.add(fact_id)
            claims.append(
                ClaimFact(
                    fact_id=fact_id,
                    source_id=source_id,
                    source_type=source_type,
                    claim_type="person_relationship",
                    text=relationship_signal["text"],
                    topic_hint=participant,
                    metadata={
                        "person_name": participant,
                        "related_person": relationship_signal.get("related_person"),
                        "relationship_type": relationship_signal.get("relationship_type"),
                    },
                    source_refs=_optional_source_refs(relationship_signal.get("source_ref")),
                )
            )

    for decision in meeting.decisions:
        speaker = _speaker_from_evidence(decision.evidence)
        if speaker and speaker in participants:
            fact_id = _stable_id("person_authority", source_id, speaker, decision.text, decision.evidence or "")
            if fact_id in seen:
                continue
            seen.add(fact_id)
            claims.append(
                ClaimFact(
                    fact_id=fact_id,
                    source_id=source_id,
                    source_type=source_type,
                    claim_type="person_authority",
                    text=f"{speaker} communicated a decision: {_clean_text(decision.text)}",
                    topic_hint=speaker,
                    status=_optional_text(decision.status),
                    metadata={
                        "person_name": speaker,
                        "authority_kind": "decision_speaker",
                    },
                    source_refs=[_source_ref(source_id, source_type, decision.timestamp, decision.evidence)],
                )
            )

    for action_item in meeting.action_items:
        speaker = _speaker_from_evidence(action_item.evidence)
        if speaker and speaker in participants:
            fact_id = _stable_id("person_authority", source_id, speaker, action_item.task, action_item.evidence or "")
            if fact_id in seen:
                continue
            seen.add(fact_id)
            claims.append(
                ClaimFact(
                    fact_id=fact_id,
                    source_id=source_id,
                    source_type=source_type,
                    claim_type="person_authority",
                    text=f"{speaker} assigned or discussed follow-up work: {_clean_text(action_item.task)}",
                    topic_hint=speaker,
                    status=_optional_text(action_item.status),
                    metadata={
                        "person_name": speaker,
                        "authority_kind": "action_item_speaker",
                        "owner": _optional_text(action_item.owner),
                    },
                    source_refs=[_source_ref(source_id, source_type, action_item.timestamp, action_item.evidence)],
                )
            )

    return claims, person_metadata


def _find_role_signals(participant: str, text_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    signals: list[dict[str, str]] = []
    seen: set[str] = set()
    full_name = _normalize(participant)
    first_name = full_name.split()[0] if full_name else ""
    possessive_first = f"{first_name} s" if first_name else ""
    person_blocks = []
    for block in text_blocks:
        cleaned = _clean_text(block.get("text"))
        normalized = _normalize(cleaned)
        if not normalized:
            continue
        speaker = _normalize((getattr(block.get("source_ref"), "speaker", None) or ""))
        is_self_turn = bool(speaker and speaker == full_name)
        mentions_person = (
            (full_name and full_name in normalized)
            or (first_name and first_name in normalized)
            or (possessive_first and possessive_first in normalized)
        )
        if not is_self_turn and not mentions_person:
            continue
        person_blocks.append(
            {
                "text": cleaned,
                "normalized": normalized,
                "source_ref": block.get("source_ref"),
                "is_self_turn": is_self_turn,
                "supports_role_inference": _supports_role_inference(cleaned, participant, is_self_turn=is_self_turn),
            }
        )

    for index, block in enumerate(person_blocks):
        cleaned = block["text"]
        normalized = block["normalized"]
        if not block.get("supports_role_inference"):
            continue
        for role in _extract_role_titles(normalized):
            if not _is_valid_role_signal(role, cleaned, participant, is_self_turn=bool(block.get("is_self_turn"))):
                continue
            organization = _extract_organization(cleaned) or _nearby_self_reported_organization(person_blocks, index)
            signal_text = cleaned
            key = _normalize("||".join([signal_text, role, organization or ""]))
            if key in seen:
                continue
            seen.add(key)
            signals.append(
                {
                    "text": signal_text,
                    "role_title": role,
                    "organization": organization,
                    "authority_level": _authority_level_for_role(role),
                    "source_ref": block.get("source_ref"),
                }
            )
    return signals


def _nearby_self_reported_organization(person_blocks: list[dict[str, Any]], origin_index: int) -> str | None:
    if origin_index < 0 or origin_index >= len(person_blocks):
        return None
    ordered_indices = sorted(range(len(person_blocks)), key=lambda index: (abs(index - origin_index), index))
    for index in ordered_indices:
        block = person_blocks[index]
        if not block.get("is_self_turn"):
            continue
        organization = _extract_organization(block.get("text") or "")
        if organization:
            return organization
    return None


def _extract_role_titles(normalized_text: str) -> list[str]:
    explicit_titles = (
        "vice president of engineering",
        "vp of engineering",
        "director of engineering",
        "engineering director",
        "engineering manager",
        "head of operations",
        "product manager",
        "staff engineer",
        "senior engineer",
        "junior engineer",
        "software engineer",
        "founder",
        "cto",
        "ceo",
        "cfo",
        "coo",
        "tech lead",
        "team lead",
    )
    titles: list[str] = []
    seen: set[str] = set()

    def add_title(value: str) -> None:
        normalized = _trim_role_title(_normalize(value))
        if not normalized or normalized in seen:
            return
        seen.add(normalized)
        titles.append(normalized)

    for title in explicit_titles:
        if re.search(rf"\b{re.escape(title)}\b", normalized_text):
            add_title(title)

    generic_patterns = (
        r"\b((?:vice president|vp)\s+of\s+[a-z]+(?:\s+[a-z]+){0,2})\b",
        r"\b((?:head)\s+of\s+[a-z]+(?:\s+[a-z]+){0,2})\b",
        r"\b((?:director|manager|lead)\s+of\s+[a-z]+(?:\s+[a-z]+){0,2})\b",
        r"\b(([a-z]+(?:\s+[a-z]+){0,2})\s+(?:director|manager|lead))\b",
        r"\b((?:staff|senior|junior|software)\s+[a-z]+(?:\s+[a-z]+)?\s+engineer)\b",
    )
    for pattern in generic_patterns:
        for match in re.finditer(pattern, normalized_text):
            candidate = match.group(1)
            if candidate:
                add_title(candidate)
    return titles


def _trim_role_title(value: str) -> str:
    connectors = (" at ", " for ", " in ", " on ", " with ")
    trimmed = value
    for connector in connectors:
        if connector in trimmed:
            trimmed = trimmed.split(connector, 1)[0].strip()
            break
    for prefix in ("and ", "or ", "to ", "sort of ", "kind of ", "basically "):
        if trimmed.startswith(prefix):
            trimmed = trimmed[len(prefix):].strip()
    for suffix in (" essentially", " basically", " or something"):
        if trimmed.endswith(suffix):
            trimmed = trimmed[: -len(suffix)].strip()
    return trimmed


def _supports_role_inference(text: str, participant: str, *, is_self_turn: bool) -> bool:
    normalized_text = _normalize(text)
    full_name = _normalize(participant)
    first_name = full_name.split()[0] if full_name else ""
    if is_self_turn:
        self_cues = (
            "i am the ",
            "i m the ",
            "i'm the ",
            "my role ",
            "my title ",
            "i head ",
            "i run ",
            "i work as ",
            "i worked as ",
            "i serve as ",
            "i served as ",
            "i became ",
            "hired me as ",
            "hired me again as ",
            "hired me back as ",
            "joined as ",
        )
        return any(cue in normalized_text for cue in self_cues)
    direct_cues = (
        f"{full_name} is " if full_name else "",
        f"{full_name} was " if full_name else "",
        f"{first_name} is " if first_name else "",
        f"{first_name} was " if first_name else "",
        f"{full_name} joined as " if full_name else "",
        f"{full_name} works as " if full_name else "",
        f"{full_name} serves as " if full_name else "",
    )
    return any(cue and cue in normalized_text for cue in direct_cues)


def _is_valid_role_signal(role: str, text: str, participant: str, *, is_self_turn: bool) -> bool:
    normalized_role = _normalize(role)
    if not normalized_role:
        return False
    invalid_prefixes = ("and ", "or ", "to ", "sort of ", "kind of ", "my cousin ")
    if any(normalized_role.startswith(_normalize(prefix)) for prefix in invalid_prefixes):
        return False
    normalized_text = _normalize(text)
    escaped_role = re.escape(normalized_role)
    if is_self_turn:
        self_patterns = (
            rf"\bi\s+(?:am|m|was)\s+(?:an?|the|their|his|her)?\s*{escaped_role}\b",
            rf"\bmy\s+(?:role|title)\s+(?:is|was)?\s*(?:an?|the)?\s*{escaped_role}\b",
            rf"\bi\s+(?:work|worked|serve|served)\s+as\s+(?:an?|the)?\s*{escaped_role}\b",
            rf"\bi\s+became\s+(?:an?|the)?\s*{escaped_role}\b",
            rf"\bhired\s+me(?:\s+back|\s+again)?\s+as\s+(?:an?|the|their|his|her)?\s*{escaped_role}\b",
            rf"\bi\s+joined\s+as\s+(?:an?|the)?\s*{escaped_role}\b",
        )
        return any(re.search(pattern, normalized_text) for pattern in self_patterns)

    full_name = _normalize(participant)
    first_name = full_name.split()[0] if full_name else ""
    direct_patterns = tuple(
        pattern
        for pattern in (
            rf"\b{re.escape(full_name)}\s+(?:is|was)\s+(?:an?|the)?\s*{escaped_role}\b" if full_name else "",
            rf"\b{re.escape(first_name)}\s+(?:is|was)\s+(?:an?|the)?\s*{escaped_role}\b" if first_name else "",
            rf"\b{re.escape(full_name)}\s+(?:works|worked|serves|served)\s+as\s+(?:an?|the)?\s*{escaped_role}\b" if full_name else "",
            rf"\b{re.escape(full_name)}\s+joined\s+as\s+(?:an?|the)?\s*{escaped_role}\b" if full_name else "",
        )
        if pattern
    )
    return any(re.search(pattern, normalized_text) for pattern in direct_patterns)


def _extract_relationship_signals(
    *,
    source_id: str,
    source_type: str,
    participants: list[str],
    source_turns: list[SourceTurn],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not source_turns:
        return [], {
            "attempted": False,
            "backend_configured": _relationship_llm_available(),
            "success": False,
            "reason": "no_raw_turns",
            "extracted_count": 0,
        }
    participant_aliases = _participant_alias_map(participants)
    related_person_catalog = _related_person_catalog(participants, source_turns)
    candidate_turns = _relationship_candidate_turns(participants, source_turns)
    if not candidate_turns:
        return [], {
            "attempted": False,
            "backend_configured": True,
            "success": False,
            "reason": "no_candidate_turns",
            "extracted_count": 0,
        }

    backend_configured = _relationship_llm_available()
    transcript = "\n".join(
        f"[{turn.timestamp or 'unknown'}] {turn.speaker or 'Unknown'}: {turn.text}"
        for turn in candidate_turns
    )
    candidate_turn_hints = [
        {
            "speaker": turn.speaker,
            "timestamp": turn.timestamp,
            "mentioned_people": _extract_named_people(turn.text, exclude_names={turn.speaker or ""}),
            "text": turn.text,
        }
        for turn in candidate_turns
    ]
    structural_relationships = _structural_relationship_candidates(
        participants=participants,
        source_turns=candidate_turns,
    )
    allowed_relationships = [
        "collaborator",
        "hired_by",
        "mentor",
        "manager_of",
        "reports_to",
        "approver",
        "assigner",
    ]
    retry_count = _relationship_llm_retry_count()
    timeout_seconds = _relationship_llm_timeout_seconds()
    raw_relationships: list[dict[str, Any]] = []
    llm_raw_relationship_count = 0
    llm_error: dict[str, Any] | None = None
    if backend_configured:
        try:
            response = call_json_llm(
                system_prompt=(
                    "You extract person-to-person relationship facts from communication transcripts. "
                    "Return valid JSON only. Be conservative. Use source-grounded extraction, not guessing. "
                    "Only extract relationships explicitly supported by a single speaker turn. "
                    "Do not infer friendships, trust, or hierarchy unless directly stated."
                ),
                timeout_seconds=timeout_seconds,
                max_retries=retry_count,
                user_prompt=f"""
Participants:
{json.dumps(participants, indent=2)}

Participant aliases:
{json.dumps(participant_aliases, indent=2)}

Known non-participant people mentioned in transcript:
{json.dumps(sorted(related_person_catalog), indent=2)}

        Allowed relationship types:
{json.dumps(allowed_relationships)}

Relationship type guidance:
- collaborator: the participant explicitly says they worked closely, side by side, or repeatedly with someone
- hired_by: the participant explicitly says someone hired them or brought them into a role
- mentor: the participant explicitly says someone mentored them or is their mentor
- manager_of: the participant explicitly says they manage another person or that person rolls up through them
- reports_to: the participant explicitly says they report to another person or roll up to them
- approver: the participant explicitly says they approve another person's work or request, or that it needs their sign-off
- assigner: the participant explicitly assigns work to another person, including cases like "I had X do Y"

Candidate speaker turns:
{json.dumps(candidate_turn_hints, indent=2)}

Return JSON with this shape:
{{
  "relationships": [
    {{
      "person_name": "participant name from the participant list",
      "related_person": "other person name mentioned in source",
      "relationship_type": "one of the allowed values",
      "summary": "short factual sentence",
      "evidence_text": "short evidence excerpt copied from one source turn"
    }}
  ]
}}

Rules:
- Work turn-by-turn. First identify speaker turn with direct relationship evidence, then classify relation.
- `person_name` must be one of the listed participants.
- `related_person` should match a person actually named in the transcript when possible.
- Only emit relationship when one turn directly supports it.
- `summary` must stay factual and close to the evidence.
- `evidence_text` must match words from a single turn in the transcript.
- Prefer exact named person in same turn. Only use pronoun-based resolution when exactly one named non-speaker person appears in that same turn.
- Do not use role titles, organizations, weekdays, or product names as `related_person`.
- If relation seems plausible but source text is not explicit, omit it.
- Do not invent titles, organizations, or unstated relationships.
- When a participant describes their own relationship to another person, set `person_name` to the speaking participant.

Example:
Transcript turn:
`Jeff Musser: I've worked with Ryan throughout my career. He hired me for my first job and has been a mentor.`

Valid output items:
{{
  "person_name": "Jeff Musser",
  "related_person": "Ryan",
  "relationship_type": "hired_by",
  "summary": "Jeff Musser said Ryan hired him.",
  "evidence_text": "He hired me for my first job"
}}
{{
  "person_name": "Jeff Musser",
  "related_person": "Ryan",
  "relationship_type": "mentor",
  "summary": "Jeff Musser described Ryan as a mentor.",
  "evidence_text": "has been a mentor"
}}

Transcript:
{transcript}
""".strip(),
            )
            llm_relationships = response.get("relationships")
            if not isinstance(llm_relationships, list):
                llm_error = {"reason": "invalid_response_shape", "attempt_count": 1}
            else:
                llm_raw_relationship_count = len(llm_relationships)
                raw_relationships = [item for item in llm_relationships if isinstance(item, dict)]
                existing_keys = {
                    _normalize(
                        "||".join(
                            [
                                str(item.get("person_name") or ""),
                                str(item.get("related_person") or ""),
                                str(item.get("relationship_type") or ""),
                            ]
                        )
                    )
                    for item in raw_relationships
                }
                for candidate in structural_relationships:
                    candidate_key = _normalize(
                        "||".join(
                            [
                                str(candidate.get("person_name") or ""),
                                str(candidate.get("related_person") or ""),
                                str(candidate.get("relationship_type") or ""),
                            ]
                        )
                    )
                    if candidate_key and candidate_key not in existing_keys:
                        raw_relationships.append(candidate)
                        existing_keys.add(candidate_key)
        except LLMBackendError as exc:
            llm_error = {
                "reason": exc.code,
                "error": str(exc),
                "error_code": exc.code,
                "transient": exc.transient,
                "timeout": exc.is_timeout,
                "attempt_count": exc.attempt_count,
            }

    if not raw_relationships and llm_error is not None and not structural_relationships:
        return [], {
            "attempted": backend_configured,
            "backend_configured": backend_configured,
            "success": False,
            "reason": str(llm_error.get("reason") or "relationship_extraction_failed"),
            "error": llm_error.get("error"),
            "error_code": llm_error.get("error_code"),
            "transient": llm_error.get("transient"),
            "timeout": llm_error.get("timeout"),
            "attempt_count": llm_error.get("attempt_count"),
            "max_retries": retry_count,
            "timeout_seconds": timeout_seconds,
            "structural_candidate_count": len(structural_relationships),
            "llm_raw_relationship_count": llm_raw_relationship_count,
            "extracted_count": 0,
        }
    if not raw_relationships and not backend_configured and not structural_relationships:
        return [], {
            "attempted": False,
            "backend_configured": False,
            "success": False,
            "reason": "no_backend_configured",
            "max_retries": retry_count,
            "timeout_seconds": timeout_seconds,
            "structural_candidate_count": len(structural_relationships),
            "llm_raw_relationship_count": llm_raw_relationship_count,
            "extracted_count": 0,
        }
    if not raw_relationships and structural_relationships:
        raw_relationships = list(structural_relationships)

    validated: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen: set[str] = set()
    participant_lookup = _person_alias_lookup(participants)
    for item in raw_relationships:
        if not isinstance(item, dict):
            continue
        person_name = participant_lookup.get(_normalize(item.get("person_name")))
        related_person = _optional_text(item.get("related_person"))
        relationship_type = _optional_text(item.get("relationship_type"))
        summary = _optional_text(item.get("summary"))
        evidence_text = _optional_text(item.get("evidence_text"))
        if not person_name or not related_person or not relationship_type or not summary or not evidence_text:
            rejected.append({"item": item, "reason": "missing_required_fields"})
            continue
        if relationship_type not in allowed_relationships:
            rejected.append({"item": item, "reason": "invalid_relationship_type"})
            continue
        matched_turn = _match_turn_for_evidence(source_turns, person_name, evidence_text)
        if matched_turn is None:
            rejected.append({"item": item, "reason": "could_not_anchor_evidence"})
            continue
        canonical_related_person = _canonicalize_related_person(
            related_person=related_person,
            source_turn=matched_turn,
            participants=participants,
            related_person_catalog=related_person_catalog,
        )
        if not canonical_related_person or _normalize(canonical_related_person) == _normalize(person_name):
            rejected.append({"item": item, "reason": "invalid_related_person"})
            continue
        source_ref = FactSourceRef(
            source_id=source_id,
            source_type=source_type,
            timestamp=matched_turn.timestamp,
            speaker=matched_turn.speaker,
            evidence=matched_turn.text,
        )
        key = _normalize("||".join([person_name, canonical_related_person, relationship_type]))
        if not key or key in seen:
            rejected.append({"item": item, "reason": "duplicate"})
            continue
        seen.add(key)
        validated.append(
            {
                "person_name": person_name,
                "related_person": canonical_related_person,
                "relationship_type": relationship_type,
                "text": summary,
                "source_ref": source_ref,
            }
        )
    validated, suppressed = _suppress_subsumed_relationships(validated)
    rejected.extend(suppressed)
    reason = "ok"
    if llm_error is not None and validated:
        reason = "ok_structural_fallback"
    elif not backend_configured and validated:
        reason = "ok_structural_only"
    return validated, {
        "attempted": backend_configured,
        "backend_configured": backend_configured,
        "success": True,
        "reason": reason,
        "max_retries": retry_count,
        "timeout_seconds": timeout_seconds,
        "candidate_turn_count": len(candidate_turns),
        "structural_candidate_count": len(structural_relationships),
        "llm_raw_relationship_count": llm_raw_relationship_count,
        "raw_relationship_count": len(raw_relationships),
        "rejected_count": len(rejected),
        "rejected_reasons": _dedupe_texts([str(item.get("reason") or "") for item in rejected])[:6],
        "extracted_count": len(validated),
        **({"error_code": llm_error.get("error_code")} if llm_error and llm_error.get("error_code") else {}),
        **({"attempt_count": llm_error.get("attempt_count")} if llm_error and llm_error.get("attempt_count") else {}),
        **({"transient": llm_error.get("transient")} if llm_error and llm_error.get("transient") is not None else {}),
        **({"timeout": llm_error.get("timeout")} if llm_error and llm_error.get("timeout") is not None else {}),
    }


def _relationship_candidate_turns(participants: list[str], source_turns: list[SourceTurn]) -> list[SourceTurn]:
    participant_names = {_normalize(name) for name in participants}
    candidate_indexes: set[int] = set()
    for index, turn in enumerate(source_turns):
        speaker_name = _normalize(turn.speaker)
        if speaker_name not in participant_names:
            continue
        mentioned_people = _extract_named_people(turn.text, exclude_names={turn.speaker or ""})
        if mentioned_people:
            start = max(0, index - 1)
            end = min(len(source_turns), index + 2)
            candidate_indexes.update(range(start, end))
    return [source_turns[index] for index in sorted(candidate_indexes)]


def _structural_relationship_candidates(
    *,
    participants: list[str],
    source_turns: list[SourceTurn],
) -> list[dict[str, Any]]:
    participant_lookup = _person_alias_lookup(participants)
    candidates: list[dict[str, Any]] = []
    for turn in source_turns:
        speaker = participant_lookup.get(_normalize(turn.speaker))
        if not speaker:
            continue
        mentioned_people = _extract_named_people(turn.text, exclude_names={turn.speaker or ""})
        candidates.extend(
            _relationship_candidates_from_turn(
                speaker=speaker,
                turn=turn,
                mentioned_people=mentioned_people,
            )
        )
    return candidates


def _relationship_candidates_from_turn(
    *,
    speaker: str,
    turn: SourceTurn,
    mentioned_people: list[str],
) -> list[dict[str, Any]]:
    text = _clean_text(turn.text)
    if not text:
        return []
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    sole_person = mentioned_people[0] if len(mentioned_people) == 1 else None

    def add_candidate(relationship_type: str, related_person: str | None, evidence_text: str | None) -> None:
        canonical_related = _optional_text(related_person)
        canonical_evidence = _optional_text(evidence_text)
        if not canonical_related or not canonical_evidence:
            return
        key = _normalize("||".join([speaker, canonical_related, relationship_type, canonical_evidence]))
        if not key or key in seen:
            return
        seen.add(key)
        candidates.append(
            {
                "person_name": speaker,
                "related_person": canonical_related,
                "relationship_type": relationship_type,
                "summary": _relationship_summary(
                    related_person=canonical_related,
                    relationship_type=relationship_type,
                ),
                "evidence_text": canonical_evidence,
            }
        )

    for related_person in mentioned_people:
        escaped = re.escape(related_person)
        patterns = [
            ("reports_to", rf"\bI\s+report\s+to\s+{escaped}\b"),
            ("reports_to", rf"\bI\s+roll\s+up\s+to\s+{escaped}\b"),
            ("manager_of", rf"\bI\s+manage\s+{escaped}\b"),
            ("manager_of", rf"\b{escaped}\s+rolls?\s+up\s+through\s+me\b"),
            ("assigner", rf"\bI\s+assigned\s+{escaped}\b"),
            ("approver", rf"\bI\s+approve\s+{escaped}(?:'s\b|\b)"),
            ("approver", rf"\b{escaped}(?:'s\b|\b).{{0,80}}\bneeds\s+my\s+(?:sign[\-\s]?off|approval)\b"),
            ("collaborator", rf"\bI\s+(?:worked|work)\s+closely\s+with\s+{escaped}\b"),
            ("hired_by", rf"\b{escaped}\s+hired\s+me\b"),
            ("hired_by", rf"\b{escaped}\s+brought\s+me\s+into\b"),
            ("mentor", rf"\b{escaped}\s+(?:is|was)\s+my\s+mentor\b"),
        ]
        for relationship_type, pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                add_candidate(relationship_type, related_person, match.group(0))

    pronoun_person = sole_person or _sole_related_person_from_candidates(candidates)
    if pronoun_person:
        hired_match = re.search(r"\b(?:he|she)\s+hired\s+me(?:\s+[^.]*)?", text, flags=re.IGNORECASE)
        if hired_match:
            add_candidate("hired_by", pronoun_person, hired_match.group(0))
        brought_match = re.search(r"\b(?:he|she)\s+brought\s+me\s+into(?:\s+[^.]*)?", text, flags=re.IGNORECASE)
        if brought_match:
            add_candidate("hired_by", pronoun_person, brought_match.group(0))
        mentor_match = re.search(
            r"\b(?:he|she)(?:\s+has\s+been|['’]s\s+been|\s+was|\s+is)\s+(?:(?:a|my)\s+)?mentor\b|\bhas\s+been\s+(?:a|my)\s+mentor\b|\bis\s+my\s+mentor\b",
            text,
            flags=re.IGNORECASE,
        )
        if mentor_match:
            add_candidate("mentor", pronoun_person, mentor_match.group(0))

    return candidates


def _sole_related_person_from_candidates(candidates: list[dict[str, Any]]) -> str | None:
    related_people = {_optional_text(candidate.get("related_person")) for candidate in candidates}
    related_people = {name for name in related_people if name}
    if len(related_people) != 1:
        return None
    return next(iter(related_people))


def _relationship_summary(*, related_person: str, relationship_type: str) -> str:
    templates = {
        "collaborator": f"Worked closely with {related_person}.",
        "hired_by": f"Was hired by {related_person}.",
        "mentor": f"Describes {related_person} as a mentor.",
        "manager_of": f"Manages {related_person}.",
        "reports_to": f"Reports to {related_person}.",
        "approver": f"Approves work or requests for {related_person}.",
        "assigner": f"Assigned work to {related_person}.",
    }
    return templates.get(relationship_type, f"Has a documented relationship with {related_person}.")


def _extract_named_people(text: str, *, exclude_names: set[str] | None = None) -> list[str]:
    exclude_normalized = {_normalize(name) for name in (exclude_names or set())}
    candidates = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b", text)
    blocked = {
        "HealthMine",
        "Kino",
        "Project Spark",
        "Claude",
        "Friday",
        "Tuesday",
        "He",
        "She",
        "They",
        "Director",
        "Engineering",
        "Manager",
        "Platform",
        "FinOps",
    }
    filtered: list[str] = []
    for candidate in candidates:
        normalized = _normalize(candidate)
        if not normalized or normalized in exclude_normalized:
            continue
        if candidate in blocked:
            continue
        if candidate not in filtered:
            filtered.append(candidate)
    return filtered


def _participant_alias_map(participants: list[str]) -> dict[str, list[str]]:
    alias_map: dict[str, list[str]] = {}
    for participant in participants:
        aliases = [participant]
        parts = [part for part in participant.split() if part]
        if parts:
            aliases.append(parts[0])
        alias_map[participant] = _dedupe_texts(aliases)
    return alias_map


def _person_alias_lookup(names: list[str]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for person_name, aliases in _participant_alias_map(names).items():
        for alias in aliases:
            normalized = _normalize(alias)
            if normalized and normalized not in lookup:
                lookup[normalized] = person_name
    return lookup


def _related_person_catalog(participants: list[str], source_turns: list[SourceTurn]) -> set[str]:
    participant_lookup = _person_alias_lookup(participants)
    catalog: set[str] = set()
    for turn in source_turns:
        for mentioned_person in _extract_named_people(turn.text, exclude_names={turn.speaker or ""}):
            if _normalize(mentioned_person) in participant_lookup:
                continue
            catalog.add(mentioned_person)
    return catalog


def _relationship_llm_available() -> bool:
    backend = os.getenv("LLM_BACKEND", "ollama").strip().lower() or "ollama"
    return bool(os.getenv("OLLAMA_MODEL") or os.getenv("OPENAI_API_KEY") or backend == "ollama")


def _relationship_llm_retry_count() -> int:
    raw = os.getenv("RELATIONSHIP_LLM_MAX_RETRIES", "2").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 2


def _relationship_llm_timeout_seconds() -> float | None:
    raw = os.getenv("RELATIONSHIP_LLM_TIMEOUT_SECONDS", "25").strip()
    if not raw:
        return None
    try:
        return max(1.0, float(raw))
    except ValueError:
        return None


def _suppress_subsumed_relationships(
    relationships: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    specific_types = {"hired_by", "mentor", "manager_of", "reports_to", "approver", "assigner"}
    kept: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []

    for relationship in relationships:
        if relationship.get("relationship_type") != "collaborator":
            kept.append(relationship)
            continue
        source_ref = relationship.get("source_ref")
        source_key = ""
        if isinstance(source_ref, FactSourceRef):
            source_key = _normalize(
                "||".join(
                    [
                        relationship.get("person_name") or "",
                        relationship.get("related_person") or "",
                        source_ref.timestamp or "",
                        source_ref.evidence or "",
                    ]
                )
            )
        has_more_specific_relation = any(
            other is not relationship
            and other.get("person_name") == relationship.get("person_name")
            and other.get("related_person") == relationship.get("related_person")
            and other.get("relationship_type") in specific_types
            and _normalize(
                "||".join(
                    [
                        other.get("person_name") or "",
                        other.get("related_person") or "",
                        ((other.get("source_ref") or FactSourceRef(source_id="", source_type="")).timestamp or ""),
                        ((other.get("source_ref") or FactSourceRef(source_id="", source_type="")).evidence or ""),
                    ]
                )
            )
            == source_key
            for other in relationships
        )
        if has_more_specific_relation:
            suppressed.append({"item": relationship, "reason": "subsumed_by_specific_relation"})
            continue
        kept.append(relationship)

    return kept, suppressed


def _match_turn_for_evidence(
    source_turns: list[SourceTurn],
    person_name: str,
    evidence_text: str,
) -> SourceTurn | None:
    normalized_evidence = _normalize(evidence_text)
    normalized_person = _normalize(person_name)
    best_turn: SourceTurn | None = None
    best_score = 0
    evidence_terms = set(_meaningful_terms(normalized_evidence))
    for turn in source_turns:
        if _normalize(turn.speaker) != normalized_person:
            continue
        normalized_turn = _normalize(turn.text)
        if not normalized_turn:
            continue
        score = 0
        if normalized_evidence and normalized_evidence in normalized_turn:
            score += 20
        overlap = len(evidence_terms & set(_meaningful_terms(normalized_turn)))
        score += overlap * 5
        if score > best_score:
            best_score = score
            best_turn = turn
    if best_turn is None or best_score <= 0:
        return None
    return best_turn


def _canonicalize_related_person(
    *,
    related_person: str,
    source_turn: SourceTurn,
    participants: list[str],
    related_person_catalog: set[str],
) -> str | None:
    participant_lookup = _person_alias_lookup(participants)
    normalized_related_person = _normalize(related_person)
    if not normalized_related_person:
        return None
    if normalized_related_person in participant_lookup:
        return participant_lookup[normalized_related_person]

    related_lookup = {_normalize(name): name for name in related_person_catalog}
    if normalized_related_person in related_lookup:
        return related_lookup[normalized_related_person]

    mentioned_people = _extract_named_people(source_turn.text, exclude_names={source_turn.speaker or ""})
    mentioned_lookup = {_normalize(name): name for name in mentioned_people}
    if normalized_related_person in mentioned_lookup:
        return mentioned_lookup[normalized_related_person]

    if len(mentioned_people) == 1:
        return mentioned_people[0]
    return None


def _extract_organization(text: str) -> str | None:
    cleaned = _clean_text(text)
    match = re.search(r"\bat\s+([^.,;:!?]{1,60})", cleaned, flags=re.IGNORECASE)
    if not match:
        return None
    organization = " ".join(match.group(1).split())
    for stop in (
        " and ",
        " but ",
        " because ",
        " where ",
        " while ",
        " currently ",
        " now ",
        " focus ",
        " focusing ",
        " we've ",
        " we have ",
        " we ve ",
        " that ",
    ):
        lowered = organization.casefold()
        if stop.strip() in lowered:
            split_index = lowered.find(stop.strip())
            organization = organization[:split_index].strip()
            break
    normalized = _normalize(organization)
    if not normalized:
        return None
    invalid_tokens = {
        "his", "her", "their", "my", "our", "first", "last", "current", "next", "previous",
        "job", "role", "company", "team", "conversation", "time",
    }
    if normalized in invalid_tokens:
        return None
    if all(token in invalid_tokens for token in normalized.split()):
        return None
    return organization or None


def _person_text_blocks(
    *,
    source_id: str,
    source_type: str,
    meeting: Meeting,
    source_turns: list[SourceTurn],
) -> list[dict[str, Any]]:
    if source_turns:
        return [
            {
                "text": turn.text,
                "source_ref": FactSourceRef(
                    source_id=source_id,
                    source_type=source_type,
                    fragment_id=turn.fragment_id or turn.turn_id,
                    timestamp=turn.timestamp,
                    speaker=turn.speaker,
                    evidence=turn.text,
                    source_url=turn.source_url,
                ),
            }
            for turn in source_turns
        ]
    text_blocks = [{"text": meeting.summary, "source_ref": _best_turn_ref_for_text(source_id, source_type, source_turns, meeting.summary)}]
    text_blocks.extend(
        {
            "text": topic.summary or topic.name,
            "source_ref": _best_turn_ref_for_text(source_id, source_type, source_turns, " ".join([topic.name, topic.summary or topic.name])),
        }
        for topic in meeting.topics
    )
    return text_blocks


def _authority_level_for_role(role_title: str) -> str:
    normalized = _normalize(role_title)
    if any(re.search(rf"\b{re.escape(term)}\b", normalized) for term in ("vice president", "vp", "ceo", "cto", "cfo", "coo", "founder")):
        return "executive"
    if any(re.search(rf"\b{re.escape(term)}\b", normalized) for term in ("director", "manager", "lead", "head")):
        return "management"
    if any(re.search(rf"\b{re.escape(term)}\b", normalized) for term in ("staff engineer", "senior engineer")):
        return "senior_ic"
    return "individual_contributor"


def _speaker_from_evidence(evidence: str | None) -> str | None:
    cleaned = _clean_text(evidence)
    if ":" not in cleaned:
        return None
    return _optional_text(cleaned.split(":", 1)[0])


def _stable_id(*parts: str) -> str:
    payload = "||".join(_normalize(part) for part in parts if _normalize(part))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _normalize(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", str(value).casefold()).split())


def _meaningful_terms(value: str) -> list[str]:
    stop_words = {
        "the", "a", "an", "and", "or", "to", "of", "for", "on", "in", "is", "was", "were",
        "will", "this", "that", "with", "after", "before", "during", "now", "still", "their",
        "they", "team", "from", "into", "until", "back", "week", "today",
    }
    return [term for term in value.split() if term not in stop_words]


def _dedupe_texts(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = _normalize(value)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(value)
    return deduped


def _dedupe_people(values: list[str]) -> list[str]:
    return _dedupe_texts([_clean_text(value) for value in values if _clean_text(value)])


def _clean_text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _optional_text(value: Any) -> str | None:
    text = _clean_text(value)
    return text or None

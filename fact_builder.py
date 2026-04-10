from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from fact_schemas import ClaimFact, FactBundle, FactSourceRef, SourceDocument, SourceTurn
from llm_backend import call_json_llm
from schemas import Meeting


def load_meeting(path: Path) -> Meeting:
    return Meeting(**json.loads(path.read_text(encoding="utf-8")))


def build_fact_bundle(
    *,
    source_id: str,
    meeting: Meeting,
    source_type: str = "meeting",
    turns: list[dict[str, Any]] | None = None,
    title: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> FactBundle:
    turns = turns or []
    source_metadata = dict(metadata or {})
    source_document = SourceDocument(
        source_id=source_id,
        source_type=source_type,
        title=title,
        summary=meeting.summary,
        participants=list(meeting.participants),
        turn_count=len(turns),
        metadata=source_metadata,
    )

    source_turns = [
        SourceTurn(
            turn_id=_stable_id("turn", source_id, str(index), turn.get("timestamp") or "", turn.get("speaker") or "", turn.get("message") or ""),
            source_id=source_id,
            source_type=source_type,
            ordinal=index,
            timestamp=_optional_text(turn.get("timestamp")),
            speaker=_optional_text(turn.get("speaker")),
            text=_clean_text(turn.get("message") or turn.get("text") or ""),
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
                source_refs=[_source_ref(source_id, source_type, decision.timestamp, decision.evidence)],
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
                source_refs=[_source_ref(source_id, source_type, action_item.timestamp, action_item.evidence)],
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
                source_refs=[_source_ref(source_id, source_type, question.timestamp, question.evidence)],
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
) -> FactSourceRef:
    return FactSourceRef(
        source_id=source_id,
        source_type=source_type,
        timestamp=_optional_text(timestamp),
        speaker=_speaker_from_evidence(evidence),
        evidence=_optional_text(evidence),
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
        timestamp=best_turn.timestamp,
        speaker=best_turn.speaker,
        evidence=best_turn.text,
    )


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
    text_blocks = [{"text": meeting.summary, "source_ref": _best_turn_ref_for_text(source_id, source_type, source_turns, meeting.summary)}]
    text_blocks.extend(
        {
            "text": topic.summary or topic.name,
            "source_ref": _best_turn_ref_for_text(source_id, source_type, source_turns, " ".join([topic.name, topic.summary or topic.name])),
        }
        for topic in meeting.topics
    )
    text_blocks.extend(
        {
            "text": turn.text,
            "source_ref": FactSourceRef(
                source_id=source_id,
                source_type=source_type,
                timestamp=turn.timestamp,
                speaker=turn.speaker,
                evidence=turn.text,
            ),
        }
        for turn in source_turns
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
    role_patterns = (
        "vice president of engineering",
        "vp of engineering",
        "director of engineering",
        "engineering director",
        "engineering manager",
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
        person_blocks.append({"text": cleaned, "normalized": normalized, "source_ref": block.get("source_ref")})

    fallback_org = None
    for block in person_blocks:
        fallback_org = _extract_organization(block["text"]) or fallback_org

    for block in person_blocks:
        cleaned = block["text"]
        normalized = block["normalized"]
        for role in role_patterns:
            if not re.search(rf"\b{re.escape(role)}\b", normalized):
                continue
            organization = _extract_organization(cleaned) or fallback_org
            signal_text = cleaned
            key = _normalize(signal_text)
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
            break
    return signals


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
    if not _relationship_llm_available():
        return [], {
            "attempted": False,
            "backend_configured": False,
            "success": False,
            "reason": "no_backend_configured",
            "extracted_count": 0,
        }

    transcript = "\n".join(
        f"[{turn.timestamp or 'unknown'}] {turn.speaker or 'Unknown'}: {turn.text}"
        for turn in source_turns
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
    try:
        response = call_json_llm(
            system_prompt=(
                "You extract person-to-person relationship facts from communication transcripts. "
                "Return valid JSON only. Be conservative. Only extract relationships explicitly supported "
                "by the source text. Do not infer friendships, trust, or hierarchy unless directly stated."
            ),
            user_prompt=f"""
Participants:
{json.dumps(participants, indent=2)}

Allowed relationship types:
{json.dumps(allowed_relationships)}

Relationship type guidance:
- collaborator: the participant explicitly says they worked closely or repeatedly with someone
- hired_by: the participant explicitly says someone hired them
- mentor: the participant explicitly says someone mentored them or is their mentor
- manager_of: the participant explicitly says they manage another person
- reports_to: the participant explicitly says they report to another person
- approver: the participant explicitly says they approve another person's work or request
- assigner: the participant explicitly assigns work to another person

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
- `person_name` must be one of the listed participants.
- Only emit a relationship when the transcript directly supports it.
- `summary` must stay factual and close to the evidence.
- `evidence_text` must match words from a single turn in the transcript.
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
    except RuntimeError as exc:
        return [], {
            "attempted": True,
            "backend_configured": True,
            "success": False,
            "reason": "backend_error",
            "error": str(exc),
            "extracted_count": 0,
        }

    raw_relationships = response.get("relationships")
    if not isinstance(raw_relationships, list):
        return [], {
            "attempted": True,
            "backend_configured": True,
            "success": False,
            "reason": "invalid_response_shape",
            "extracted_count": 0,
        }

    validated: list[dict[str, Any]] = []
    seen: set[str] = set()
    normalized_participants = {_normalize(name): name for name in participants}
    for item in raw_relationships:
        if not isinstance(item, dict):
            continue
        person_name = normalized_participants.get(_normalize(item.get("person_name")))
        related_person = _optional_text(item.get("related_person"))
        relationship_type = _optional_text(item.get("relationship_type"))
        summary = _optional_text(item.get("summary"))
        evidence_text = _optional_text(item.get("evidence_text"))
        if not person_name or not related_person or not relationship_type or not summary or not evidence_text:
            continue
        if relationship_type not in allowed_relationships:
            continue
        source_ref = _match_turn_ref_for_evidence(source_id, source_type, source_turns, person_name, evidence_text)
        if source_ref is None:
            continue
        key = _normalize("||".join([person_name, related_person, relationship_type, summary]))
        if not key or key in seen:
            continue
        seen.add(key)
        validated.append(
            {
                "person_name": person_name,
                "related_person": related_person,
                "relationship_type": relationship_type,
                "text": summary,
                "source_ref": source_ref,
            }
        )
    return validated, {
        "attempted": True,
        "backend_configured": True,
        "success": True,
        "reason": "ok",
        "extracted_count": len(validated),
    }


def _relationship_llm_available() -> bool:
    backend = os.getenv("LLM_BACKEND", "").strip().lower()
    return bool(os.getenv("OLLAMA_MODEL") or os.getenv("OPENAI_API_KEY") or backend == "ollama")


def _match_turn_ref_for_evidence(
    source_id: str,
    source_type: str,
    source_turns: list[SourceTurn],
    person_name: str,
    evidence_text: str,
) -> FactSourceRef | None:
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
    return FactSourceRef(
        source_id=source_id,
        source_type=source_type,
        timestamp=best_turn.timestamp,
        speaker=best_turn.speaker,
        evidence=best_turn.text,
    )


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
    return organization or None


def _authority_level_for_role(role_title: str) -> str:
    normalized = _normalize(role_title)
    if any(re.search(rf"\b{re.escape(term)}\b", normalized) for term in ("vice president", "vp", "ceo", "cto", "cfo", "coo", "founder")):
        return "executive"
    if any(re.search(rf"\b{re.escape(term)}\b", normalized) for term in ("director", "manager", "lead")):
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


def _clean_text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _optional_text(value: Any) -> str | None:
    text = _clean_text(value)
    return text or None

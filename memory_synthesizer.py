from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from memory_schemas import (
    MemoryActionItem,
    MemoryDecision,
    MemoryIdentity,
    MemoryOpenQuestion,
    RecentChange,
    SourceRef,
    SupportingMeetingMemory,
    TimelineEvent,
    TopicMemory,
)
from semantic_reconciliation import (
    ReconciliationCandidate,
    build_memory_identity,
    reconcile_candidate,
)
from schemas import ActionItem, Decision, Meeting, OpenQuestion, Topic


@dataclass
class MeetingRecord:
    meeting_id: str
    meeting: Meeting


def synthesize_topic_memories(meeting_records: list[MeetingRecord]) -> list[TopicMemory]:
    topics: dict[str, TopicMemory] = {}
    ordered_records = sorted(meeting_records, key=lambda record: record.meeting_id)

    for record in ordered_records:
        topic_map = _build_topic_map(record.meeting)
        candidate_names = list(topic_map)
        candidate_names.extend(_topics_from_entities(record.meeting))

        for candidate_name in candidate_names:
            if not candidate_name:
                continue
            topic_summary = topic_map[candidate_name].summary if candidate_name in topic_map else ""
            memory = _get_or_create_memory(
                topics,
                candidate_name,
                summary=topic_summary,
                role_hint=_topic_role(candidate_name, topic_summary),
                source_signals=[topic_summary] if topic_summary else [],
            )
            _merge_topic_alias(memory, candidate_name)
            _merge_meeting_context(memory, record)
            if candidate_name in topic_map:
                _merge_topic_summary(
                    memory,
                    record,
                    topic_map[candidate_name],
                )

        for decision in record.meeting.decisions:
            memory = _resolve_memory_for_entity(
                topics,
                record.meeting,
                "decision",
                getattr(decision, "topic", None),
                decision.text,
                evidence=decision.evidence,
            )
            _merge_meeting_context(memory, record)
            _merge_decision(memory, record.meeting_id, decision)
            _merge_supporting_item(
                memory,
                record,
                kind="decision",
                text=decision.text,
                timestamp=decision.timestamp,
                evidence=decision.evidence,
            )

        for action_item in record.meeting.action_items:
            memory = _resolve_memory_for_entity(
                topics,
                record.meeting,
                "action_item",
                getattr(action_item, "topic", None),
                action_item.task,
                evidence=action_item.evidence,
            )
            _merge_meeting_context(memory, record)
            _merge_action_item(memory, record.meeting_id, action_item)
            _merge_supporting_item(
                memory,
                record,
                kind="action_item",
                text=action_item.task,
                timestamp=action_item.timestamp,
                evidence=action_item.evidence,
            )

        for open_question in record.meeting.open_questions:
            memory = _resolve_memory_for_entity(
                topics,
                record.meeting,
                "open_question",
                getattr(open_question, "topic", None),
                open_question.question,
                evidence=open_question.evidence,
            )
            _merge_meeting_context(memory, record)
            _merge_open_question(memory, record.meeting_id, open_question)
            _merge_supporting_item(
                memory,
                record,
                kind="open_question",
                text=open_question.question,
                timestamp=open_question.timestamp,
                evidence=open_question.evidence,
            )

    memories = list(topics.values())
    for memory in memories:
        memory.aliases = _dedupe_strings(memory.aliases)
        memory.participants = _dedupe_strings(memory.participants)
        memory.source_meetings = _dedupe_strings(memory.source_meetings)
        memory.source_types = _dedupe_strings(memory.source_types or ["meeting"])
        memory.topic_id = _slugify(memory.topic)

    _finalize_memory_graph(memories)
    memories = _consolidate_operational_siblings(memories)
    _finalize_memory_graph(memories)
    _propagate_thread_context(memories)

    for memory in memories:
        _finalize_supporting_meetings(memory)
        memory.source_meetings = _dedupe_strings(
            memory.source_meetings
            + [supporting.meeting_id for supporting in memory.supporting_meetings if supporting.meeting_id]
        )
        memory.background = _build_background(memory)
        memory.change_highlights = _build_change_highlights(memory)
        memory.key_points = _build_key_points(memory)
        memory.current_state = _build_current_state(memory)
        memory.identity = build_memory_identity(
            topic=memory.topic,
            role_hint=memory.topic_role,
            source_signals=_identity_signals(memory),
            provenance=(memory.identity.provenance if memory.identity else "deterministic"),
            confidence=(memory.identity.confidence if memory.identity else None),
        )
        memory.last_updated = memory.source_meetings[-1] if memory.source_meetings else None
        memory.recent_changes = memory.recent_changes[-10:]
        memory.timeline = memory.timeline[-20:]

    return sorted(memories, key=lambda memory: memory.topic.casefold())


def load_meeting_record(path: Path) -> MeetingRecord:
    data = json.loads(path.read_text(encoding="utf-8"))
    meeting = Meeting(**data)
    meeting_id = _clean_text(
        data.get("meeting_id") or data.get("id") or _meeting_id_from_path(path)
    )
    return MeetingRecord(meeting_id=meeting_id, meeting=meeting)


def write_topic_memories(memories: list[TopicMemory], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for memory in memories:
        filename = f"{_slugify(memory.topic)}.json"
        (output_dir / filename).write_text(
            json.dumps(memory.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def _build_topic_map(meeting: Meeting) -> dict[str, Topic]:
    topic_map: dict[str, Topic] = {}
    for topic in meeting.topics:
        key = _clean_text(topic.name)
        if key:
            topic_map[key] = topic
    return topic_map


def _topics_from_entities(meeting: Meeting) -> list[str]:
    names: list[str] = []
    for collection in (meeting.decisions, meeting.action_items, meeting.open_questions):
        for item in collection:
            topic_name = _clean_text(getattr(item, "topic", ""))
            if topic_name:
                names.append(topic_name)
    return names


def _get_or_create_memory(
    topics: dict[str, TopicMemory],
    candidate_name: str,
    *,
    summary: str = "",
    role_hint: str | None = None,
    source_signals: list[str] | None = None,
) -> TopicMemory:
    matched_key = _find_matching_topic_key(topics, candidate_name)
    if matched_key:
        return topics[matched_key]

    existing_memories = list(topics.values())
    reconciliation = reconcile_candidate(
        ReconciliationCandidate(
            proposed_name=_clean_text(candidate_name),
            role_hint=role_hint,
            summary=_clean_text(summary),
            source_signals=[value for value in (source_signals or []) if _clean_text(value)],
        ),
        existing_memories,
    )

    if reconciliation.action == "match" and reconciliation.matched_topic_id:
        matched = _find_memory_by_topic_id(existing_memories, reconciliation.matched_topic_id)
        if matched:
            return matched

    canonical_name = _clean_text(reconciliation.canonical_name or candidate_name)
    key = _normalize_topic_key(canonical_name)
    memory = TopicMemory(
        topic=canonical_name,
        identity=build_memory_identity(
            topic=canonical_name,
            role_hint=role_hint,
            source_signals=[value for value in (source_signals or []) if _clean_text(value)],
            provenance=reconciliation.provenance,
            confidence=reconciliation.confidence,
        ),
    )
    topics[key] = memory
    return memory


def _resolve_memory_for_entity(
    topics: dict[str, TopicMemory],
    meeting: Meeting,
    entity_kind: str,
    explicit_topic: str | None,
    fallback_text: str,
    evidence: str | None = None,
) -> TopicMemory:
    if explicit_topic:
        return _get_or_create_memory(topics, explicit_topic)

    entity_role = _entity_role(entity_kind, fallback_text, evidence)
    role_topic = _topic_from_matching_role(topics, meeting.topics, entity_role)
    if role_topic:
        return role_topic

    entity_categories = _operational_categories(fallback_text, evidence)
    category_topic = _topic_from_operational_category(
        meeting.topics, entity_kind, fallback_text, evidence
    )
    if category_topic:
        return _get_or_create_memory(
            topics,
            category_topic.name,
            summary=category_topic.summary,
            role_hint=_topic_role(category_topic.name, category_topic.summary),
            source_signals=[fallback_text, evidence or "", category_topic.summary],
        )

    related_topic = _topic_from_related_decision(meeting, evidence)
    if related_topic:
        return _get_or_create_memory(topics, related_topic, source_signals=[fallback_text, evidence or ""])

    best_topic, best_score, second_best_score = _best_meeting_topic_match(
        meeting.topics, fallback_text, evidence
    )
    if best_topic and _topic_match_is_confident(
        entity_kind,
        best_score,
        second_best_score,
        lexical_overlap=_entity_topic_lexical_overlap(best_topic, fallback_text, evidence),
        category_compatible=_categories_are_compatible(
            entity_categories, _operational_categories(best_topic.name, best_topic.summary)
        ),
    ):
        return _get_or_create_memory(
            topics,
            best_topic.name,
            summary=best_topic.summary,
            role_hint=_topic_role(best_topic.name, best_topic.summary),
            source_signals=[fallback_text, evidence or "", best_topic.summary],
        )

    overlap_topic, overlap_count, second_overlap_count = _best_meeting_topic_keyword_overlap(
        meeting.topics, fallback_text, evidence
    )
    if overlap_topic and _topic_overlap_is_confident(
        entity_kind, overlap_count, second_overlap_count
    ):
        return _get_or_create_memory(
            topics,
            overlap_topic.name,
            summary=overlap_topic.summary,
            role_hint=_topic_role(overlap_topic.name, overlap_topic.summary),
            source_signals=[fallback_text, evidence or "", overlap_topic.summary],
        )

    fallback_name = _synthetic_topic_name(
        entity_kind=entity_kind,
        meeting_topics=meeting.topics,
        text=fallback_text,
        evidence=evidence,
    )
    return _get_or_create_memory(
        topics,
        fallback_name,
        role_hint=_entity_role(entity_kind, fallback_text, evidence),
        source_signals=[fallback_text, evidence or ""],
    )


def _best_meeting_topic_match(
    topics: list[Topic], text: str, evidence: str | None = None
) -> tuple[Topic | None, float, float]:
    best_topic: Topic | None = None
    best_score = 0.0
    second_best_score = 0.0
    normalized_text = _normalize_match_text(" ".join(filter(None, [text, evidence or ""])))

    for topic in topics:
        candidate = f"{topic.name} {topic.summary}".strip()
        candidate_norm = _normalize_match_text(candidate)
        sequence = difflib.SequenceMatcher(None, normalized_text, candidate_norm).ratio()
        overlap = _token_overlap(normalized_text, candidate_norm)
        name_overlap = _token_overlap(normalized_text, _normalize_match_text(topic.name))
        score = max(sequence, overlap, name_overlap)
        if score > best_score:
            second_best_score = best_score
            best_score = score
            best_topic = topic
        elif score > second_best_score:
            second_best_score = score

    return best_topic, best_score, second_best_score


def _topic_from_related_decision(meeting: Meeting, evidence: str | None) -> str | None:
    evidence_norm = _normalize_match_text(evidence or "")
    if not evidence_norm:
        return None
    for decision in meeting.decisions:
        decision_evidence_norm = _normalize_match_text(decision.evidence or "")
        if not decision.topic or not decision_evidence_norm:
            continue
        if evidence_norm == decision_evidence_norm:
            return decision.topic
    return None


def _topic_match_is_confident(
    entity_kind: str,
    best_score: float,
    second_best_score: float,
    lexical_overlap: float = 0.0,
    category_compatible: bool = True,
) -> bool:
    if best_score >= 0.6:
        return True
    if entity_kind in {"action_item", "open_question"}:
        if not category_compatible and best_score < 0.45:
            return False
        if (
            best_score >= 0.25
            and (best_score - second_best_score) >= 0.02
            and (best_score >= 0.35 or lexical_overlap >= 0.1)
        ):
            return True
    if best_score >= 0.45 and (best_score - second_best_score) >= 0.12:
        return True
    return False


def _topic_overlap_is_confident(
    entity_kind: str, overlap_count: int, second_overlap_count: int
) -> bool:
    if entity_kind in {"action_item", "open_question"}:
        return overlap_count >= 1 and overlap_count > second_overlap_count
    if entity_kind == "decision":
        return overlap_count >= 2 and overlap_count > second_overlap_count
    return False


def _synthetic_topic_name(
    entity_kind: str,
    meeting_topics: list[Topic],
    text: str,
    evidence: str | None = None,
) -> str:
    anchor = _best_anchor_token(meeting_topics, text, evidence)
    if entity_kind == "decision":
        suffix = "next steps" if _looks_like_next_step(text, evidence) else "decisions"
    elif entity_kind == "action_item":
        suffix = _action_item_topic_suffix(text, evidence)
    elif entity_kind == "open_question":
        suffix = "open questions"
    else:
        suffix = "context"

    if suffix[:1].isupper():
        return suffix
    if anchor:
        return f"{anchor} {suffix}".strip()
    return {
        "decision": "Decisions and approvals",
        "action_item": "Follow-up actions",
        "open_question": "Open questions",
    }.get(entity_kind, "General Context")


def _best_anchor_token(meeting_topics: list[Topic], text: str, evidence: str | None = None) -> str | None:
    source_tokens = _meaningful_tokens(" ".join(filter(None, [text, evidence or ""])))
    if not source_tokens:
        return None

    best_token: str | None = None
    best_score = 0
    for topic in meeting_topics:
        topic_tokens = _meaningful_tokens(topic.name)
        overlap = source_tokens & topic_tokens
        if not overlap:
            continue
        overlap_score = len(overlap)
        if overlap_score > best_score:
            best_score = overlap_score
            best_token = sorted(overlap, key=len, reverse=True)[0]

    if not best_token:
        return None
    raw_sources = [text, evidence or ""]
    raw_sources.extend(topic.name for topic in meeting_topics)
    return _original_token_variant(best_token, raw_sources)


def _best_meeting_topic_keyword_overlap(
    topics: list[Topic], text: str, evidence: str | None = None
) -> tuple[Topic | None, int, int]:
    source_tokens = _meaningful_tokens(" ".join(filter(None, [text, evidence or ""])))
    best_topic: Topic | None = None
    best_count = 0
    second_best_count = 0

    for topic in topics:
        topic_tokens = _meaningful_tokens(f"{topic.name} {topic.summary}")
        overlap_count = len(source_tokens & topic_tokens)
        if overlap_count > best_count:
            second_best_count = best_count
            best_count = overlap_count
            best_topic = topic
        elif overlap_count > second_best_count:
            second_best_count = overlap_count

    return best_topic, best_count, second_best_count


def _entity_topic_lexical_overlap(topic: Topic, text: str, evidence: str | None = None) -> float:
    entity_norm = _normalize_match_text(" ".join(filter(None, [text, evidence or ""])))
    topic_norm = _normalize_match_text(f"{topic.name} {topic.summary}".strip())
    return _token_overlap(entity_norm, topic_norm)


def _topic_from_operational_category(
    topics: list[Topic],
    entity_kind: str,
    text: str,
    evidence: str | None = None,
) -> Topic | None:
    if entity_kind not in {"action_item", "open_question"}:
        return None

    entity_categories = _operational_categories(text, evidence)
    if not entity_categories:
        return None

    best_topic: Topic | None = None
    best_score = 0
    for topic in topics:
        topic_categories = _operational_categories(topic.name, topic.summary)
        if not topic_categories:
            continue
        overlap_score = len(entity_categories & topic_categories)
        if overlap_score > best_score:
            best_score = overlap_score
            best_topic = topic

    if best_score > 0:
        return best_topic
    return None


def _topic_from_matching_role(
    memory_topics: dict[str, TopicMemory],
    meeting_topics: list[Topic],
    entity_role: str | None,
) -> TopicMemory | None:
    if not entity_role:
        return None

    for topic in meeting_topics:
        if _topic_role(topic.name, topic.summary) == entity_role:
            return _get_or_create_memory(memory_topics, topic.name)

    for memory in memory_topics.values():
        if _topic_role(memory.topic, memory.background or memory.current_state) == entity_role:
            return memory

    synthetic_name = _synthetic_role_topic_name(entity_role)
    if synthetic_name:
        return _get_or_create_memory(memory_topics, synthetic_name)
    return None


def _operational_categories(text: str, evidence: str | None = None) -> set[str]:
    normalized = _normalize_match_text(" ".join(filter(None, [text, evidence or ""])))
    categories: set[str] = set()
    category_terms = {
        "monitoring": (
            "monitor",
            "monitoring",
            "watch",
            "latency",
            "volume",
            "reply",
            "replies",
            "issue",
            "issues",
        ),
        "readiness": (
            "rollout",
            "launch",
            "checklist",
            "deploy",
            "deployment",
            "support",
            "vendor",
            "email",
            "communication",
            "notice",
            "migration notice",
            "note",
            "readiness",
            "preparation",
        ),
        "controls": (
            "setting",
            "settings",
            "flag",
            "config",
            "configuration",
            "control",
            "controls",
            "mute",
        ),
        "finance": (
            "finance",
            "legal",
            "approval",
            "sla",
            "cadence",
            "weekly",
            "immediately",
        ),
    }

    for category, terms in category_terms.items():
        if any(term in normalized for term in terms):
            categories.add(category)
    return categories


def _entity_role(entity_kind: str, text: str, evidence: str | None = None) -> str | None:
    normalized = _normalize_match_text(" ".join(filter(None, [text, evidence or ""])))
    if entity_kind in {"action_item", "open_question"}:
        categories = _operational_categories(text, evidence)
        if any(term in normalized for term in ("monitor", "monitoring", "watch", "latency", "volume", "reply", "replies")):
            return "monitoring"
        if "readiness" in categories:
            return "readiness"
        if "finance" in categories:
            return "finance"
        if any(term in normalized for term in ("mute", "setting", "settings", "flag", "config", "configuration", "control", "controls")):
            return "controls"
    if entity_kind == "decision":
        if _looks_like_next_step(text, evidence):
            return None
        if any(term in normalized for term in ("pilot", "launch", "beta", "move", "open", "customers", "july", "may")):
            return "rollout"
    return None


def _topic_role(name: str, summary: str) -> str | None:
    normalized = _normalize_match_text(f"{name} {summary}".strip())
    if any(term in normalized for term in ("monitor", "monitoring", "watch", "latency", "volume", "reply", "replies")):
        return "monitoring"
    if any(term in normalized for term in ("checklist", "deploy", "deployment", "support", "vendor", "email", "communication", "launch note", "brief", "instrumentation", "readiness", "preparation", "notice")):
        return "readiness"
    if any(term in normalized for term in ("mute", "setting", "settings", "flag", "config", "configuration", "control", "controls")):
        return "controls"
    if any(term in normalized for term in ("finance", "legal", "sla", "approval", "weekly", "immediate", "cadence")):
        return "finance"
    if any(term in normalized for term in ("pilot", "launch", "beta", "rollout", "open", "customers", "timeline", "date")):
        return "rollout"
    return None


def _synthetic_role_topic_name(role: str) -> str | None:
    return {
        "readiness": "Rollout readiness",
        "monitoring": "Launch monitoring",
        "controls": "Alert controls",
        "finance": "Finance alert cadence",
        "rollout": "Rollout decisions",
    }.get(role)


def _action_item_topic_suffix(text: str, evidence: str | None = None) -> str:
    categories = _operational_categories(text, evidence)
    if "monitoring" in categories:
        return "Launch monitoring"
    if "readiness" in categories:
        return "Rollout readiness"
    if "controls" in categories:
        return "Operational controls"
    return "follow-up actions"


def _categories_are_compatible(
    entity_categories: set[str], topic_categories: set[str]
) -> bool:
    if not entity_categories or not topic_categories:
        return True
    return bool(entity_categories & topic_categories)


def _looks_like_next_step(text: str, evidence: str | None = None) -> bool:
    normalized = _normalize_match_text(" ".join(filter(None, [text, evidence or ""])))
    cues = (
        "move forward",
        "follow up",
        "proceed",
        "next step",
        "fast track",
        "go ahead",
    )
    return any(cue in normalized for cue in cues)


def _find_matching_topic_key(topics: dict[str, TopicMemory], candidate_name: str) -> str | None:
    candidate_key = _normalize_topic_key(candidate_name)
    if candidate_key in topics:
        return candidate_key

    for existing_key, memory in topics.items():
        names = [memory.topic, *(memory.aliases or [])]
        if memory.identity and memory.identity.canonical_name:
            names.append(memory.identity.canonical_name)
        if any(_normalize_topic_key(name) == candidate_key for name in names if name):
            return existing_key
    return None


def _find_memory_by_topic_id(memories: list[TopicMemory], topic_id: str) -> TopicMemory | None:
    normalized = _clean_text(topic_id)
    for memory in memories:
        if (memory.topic_id or "") == normalized:
            return memory
    return None


def _topic_similarity(left: str, right: str) -> float:
    left_norm = _normalize_topic_key(left)
    right_norm = _normalize_topic_key(right)
    if not left_norm or not right_norm:
        return 0.0
    if left_norm == right_norm:
        return 1.0

    left_tokens = set(left_norm.split())
    right_tokens = set(right_norm.split())
    overlap = len(left_tokens & right_tokens) / max(len(left_tokens | right_tokens), 1)
    sequence = difflib.SequenceMatcher(None, left_norm, right_norm).ratio()
    return max(overlap, sequence)


def _merge_topic_alias(memory: TopicMemory, candidate_name: str) -> None:
    cleaned = _clean_text(candidate_name)
    if not cleaned:
        return
    if cleaned.casefold() == memory.topic.casefold():
        return
    memory.aliases.append(cleaned)


def _identity_signals(memory: TopicMemory) -> list[str]:
    signals: list[str] = []
    if memory.background:
        signals.append(memory.background)
    if memory.current_state:
        signals.append(memory.current_state)
    signals.extend(memory.change_highlights)
    signals.extend(item.text for item in memory.decisions[:3])
    signals.extend(item.task for item in memory.action_items[:3])
    signals.extend(item.question for item in memory.open_questions[:3])
    return _dedupe_strings(signals)


def _merge_meeting_context(memory: TopicMemory, record: MeetingRecord) -> None:
    memory.participants.extend(record.meeting.participants)
    memory.source_meetings.append(record.meeting_id)


def _merge_topic_summary(
    memory: TopicMemory, record: MeetingRecord, topic: Topic
) -> None:
    cleaned = _clean_text(topic.summary)
    if not cleaned and not _clean_text(topic.name):
        return
    supporting = _get_or_create_supporting_meeting(memory, record)
    if cleaned and not supporting.topic_summary:
        supporting.topic_summary = cleaned
    elif cleaned and cleaned.casefold() != (supporting.topic_summary or "").casefold():
        supporting.key_points.append(cleaned)
    for fragment in _topic_relevant_fragments(
        topic_name=topic.name,
        topic_summary=topic.summary,
        meeting_summary=record.meeting.summary,
    ):
        supporting.context_notes = _append_unique_text(supporting.context_notes, fragment)


def _merge_decision(memory: TopicMemory, meeting_id: str, decision: Decision) -> None:
    existing = _find_memory_decision(memory.decisions, decision.text)
    normalized_status = _normalize_decision_status(decision.status)
    if existing:
        _append_source(existing.sources, meeting_id, decision.timestamp, decision.evidence)
        existing.last_seen_in = meeting_id
        if normalized_status != existing.status:
            existing.status = normalized_status
            existing.resolution_note = _clean_text(
                decision.resolution_note or decision.evidence or existing.resolution_note
            ) or None
            if normalized_status == "superseded":
                existing.resolved_in = meeting_id
            _append_recent_change(
                memory,
                f"decision_status_{normalized_status}",
                decision.text,
                meeting_id,
                decision.timestamp,
            )
        else:
            _append_recent_change(memory, "decision_seen", decision.text, meeting_id, decision.timestamp)
        return

    created = MemoryDecision(
        text=_clean_text(decision.text),
        status=normalized_status,
        sources=[_source_ref(meeting_id, decision.timestamp, decision.evidence)],
        first_seen_in=meeting_id,
        last_seen_in=meeting_id,
        resolved_in=meeting_id if normalized_status == "superseded" else None,
        resolution_note=_clean_text(decision.resolution_note or decision.evidence) or None,
    )
    memory.decisions.append(created)
    if normalized_status == "active":
        _link_recent_superseded_decision(memory, created.text, meeting_id)
    _append_recent_change(memory, "decision_added", decision.text, meeting_id, decision.timestamp)


def _merge_action_item(memory: TopicMemory, meeting_id: str, action_item: ActionItem) -> None:
    existing = _find_memory_action_item(memory.action_items, action_item)
    normalized_status = _normalize_action_item_status(action_item.status)
    if existing:
        _append_source(existing.sources, meeting_id, action_item.timestamp, action_item.evidence)
        existing.last_seen_in = meeting_id
        if normalized_status != existing.status:
            existing.status = normalized_status
            existing.resolution_note = _clean_text(
                action_item.resolution_note or action_item.evidence or existing.resolution_note
            ) or None
            if normalized_status in {"done", "cancelled"}:
                existing.resolved_in = meeting_id
            _append_recent_change(
                memory,
                f"action_item_status_{normalized_status}",
                action_item.task,
                meeting_id,
                action_item.timestamp,
            )
        else:
            _append_recent_change(memory, "action_item_seen", action_item.task, meeting_id, action_item.timestamp)
        if action_item.due_date:
            existing.due_date = action_item.due_date
        if action_item.owner:
            existing.owner = action_item.owner
        return

    memory.action_items.append(
        MemoryActionItem(
            task=_clean_text(action_item.task),
            owner=action_item.owner,
            status=normalized_status,
            due_date=action_item.due_date,
            sources=[_source_ref(meeting_id, action_item.timestamp, action_item.evidence)],
            first_seen_in=meeting_id,
            last_seen_in=meeting_id,
            resolved_in=meeting_id if normalized_status in {"done", "cancelled"} else None,
            resolution_note=_clean_text(action_item.resolution_note or action_item.evidence) or None,
        )
    )
    _append_recent_change(memory, "action_item_added", action_item.task, meeting_id, action_item.timestamp)


def _merge_open_question(memory: TopicMemory, meeting_id: str, question: OpenQuestion) -> None:
    existing = _find_memory_open_question(memory.open_questions, question)
    normalized_status = _normalize_open_question_status(getattr(question, "status", "open"))
    if existing:
        _append_source(existing.sources, meeting_id, question.timestamp, question.evidence)
        existing.last_seen_in = meeting_id
        if question.owner:
            existing.owner = question.owner
        if normalized_status != existing.status:
            existing.status = normalized_status
            existing.resolution_note = _clean_text(
                getattr(question, "resolution_note", None)
                or question.evidence
                or existing.resolution_note
            ) or None
            if normalized_status == "resolved":
                existing.resolved_in = meeting_id
            _append_recent_change(
                memory,
                f"open_question_status_{normalized_status}",
                question.question,
                meeting_id,
                question.timestamp,
            )
        else:
            _append_recent_change(memory, "open_question_seen", question.question, meeting_id, question.timestamp)
        return

    memory.open_questions.append(
        MemoryOpenQuestion(
            question=_clean_text(question.question),
            owner=question.owner,
            status=normalized_status,
            sources=[_source_ref(meeting_id, question.timestamp, question.evidence)],
            first_seen_in=meeting_id,
            last_seen_in=meeting_id,
            resolved_in=meeting_id if normalized_status == "resolved" else None,
            resolution_note=_clean_text(
                getattr(question, "resolution_note", None) or question.evidence
            ) or None,
        )
    )
    _append_recent_change(memory, "open_question_added", question.question, meeting_id, question.timestamp)


def _merge_supporting_item(
    memory: TopicMemory,
    record: MeetingRecord,
    kind: str,
    text: str,
    timestamp: str | None,
    evidence: str | None,
) -> None:
    supporting = _get_or_create_supporting_meeting(memory, record)
    cleaned_text = _clean_text(text)
    if not cleaned_text:
        return

    if kind == "decision":
        supporting.relevant_decisions = _append_unique_text(
            supporting.relevant_decisions, cleaned_text
        )
        for context_line in _decision_context_lines(
            memory_topic=memory.topic,
            meeting_summary=record.meeting.summary,
            item_text=cleaned_text,
            evidence=evidence,
        ):
            supporting.decision_context = _append_unique_text(
                supporting.decision_context, context_line
            )
    elif kind == "action_item":
        supporting.relevant_action_items = _append_unique_text(
            supporting.relevant_action_items, cleaned_text
        )
    elif kind == "open_question":
        supporting.relevant_open_questions = _append_unique_text(
            supporting.relevant_open_questions, cleaned_text
        )

    for context_line in _entity_context_lines(
        memory_topic=memory.topic,
        meeting_summary=record.meeting.summary,
        item_text=cleaned_text,
        evidence=evidence,
        kind=kind,
    ):
        supporting.context_notes = _append_unique_text(supporting.context_notes, context_line)

    if evidence or timestamp:
        _append_source(
            supporting.sources,
            record.meeting_id,
            timestamp,
            evidence,
        )


def _find_memory_decision(decisions: list[MemoryDecision], text: str) -> MemoryDecision | None:
    for decision in decisions:
        if _text_similarity(decision.text, text) >= 0.9:
            return decision
    return None


def _find_memory_action_item(
    action_items: list[MemoryActionItem], item: ActionItem
) -> MemoryActionItem | None:
    for existing in action_items:
        score = _text_similarity(existing.task, item.task)
        same_owner = _normalize_match_text(existing.owner or "") == _normalize_match_text(item.owner or "")
        if score >= 0.88 and (same_owner or not item.owner or not existing.owner):
            return existing
    return None


def _find_memory_open_question(
    open_questions: list[MemoryOpenQuestion], item: OpenQuestion
) -> MemoryOpenQuestion | None:
    for existing in open_questions:
        if _text_similarity(existing.question, item.question) >= 0.88:
            return existing
    return None


def _normalize_decision_status(status: str | None) -> str:
    normalized = _normalize_match_text(status or "")
    if normalized in {"superseded", "replaced"}:
        return "superseded"
    return "active"


def _normalize_action_item_status(status: str | None) -> str:
    normalized = _normalize_match_text(status or "")
    if normalized in {"done", "completed", "complete", "closed"}:
        return "done"
    if normalized in {"blocked", "on hold"}:
        return "blocked"
    if normalized in {"cancelled", "canceled"}:
        return "cancelled"
    return "open"


def _normalize_open_question_status(status: str | None) -> str:
    normalized = _normalize_match_text(status or "")
    if normalized in {"resolved", "answered", "closed"}:
        return "resolved"
    return "open"


def _link_recent_superseded_decision(memory: TopicMemory, replacement_text: str, meeting_id: str) -> None:
    for decision in reversed(memory.decisions):
        if decision.last_seen_in != meeting_id:
            continue
        if decision.status != "superseded":
            continue
        if decision.superseded_by:
            continue
        decision.superseded_by = replacement_text
        return


def _append_source(sources: list[SourceRef], meeting_id: str, timestamp: str | None, evidence: str | None) -> None:
    candidate = _source_ref(meeting_id, timestamp, evidence)
    for source in sources:
        if (
            source.meeting_id == candidate.meeting_id
            and source.timestamp == candidate.timestamp
            and _clean_text(source.evidence) == _clean_text(candidate.evidence)
        ):
            return
    sources.append(candidate)


def _append_recent_change(
    memory: TopicMemory, kind: str, text: str, meeting_id: str, timestamp: str | None
) -> None:
    cleaned_text = _clean_text(text)
    memory.recent_changes.append(
        RecentChange(
            kind=kind,
            text=cleaned_text,
            meeting_id=meeting_id,
            timestamp=timestamp,
        )
    )
    memory.timeline.append(
        TimelineEvent(
            kind=kind,
            text=cleaned_text,
            meeting_id=meeting_id,
            timestamp=timestamp,
        )
    )


def _build_current_state(memory: TopicMemory) -> str:
    parts: list[str] = []
    direct_supporting = [supporting for supporting in memory.supporting_meetings if not supporting.inherited]
    effective_supporting = direct_supporting or memory.supporting_meetings
    if effective_supporting:
        latest_context = effective_supporting[-1]
        latest_summary = _clean_text(
            latest_context.topic_summary
            or _first_non_empty(latest_context.context_notes)
            or _first_non_empty(latest_context.decision_context)
        )
    else:
        latest_summary = ""

    active_decisions = [item for item in memory.decisions if item.status == "active"]
    if active_decisions:
        parts.append(f"{len(active_decisions)} active decision(s)")
    superseded_decisions = [item for item in memory.decisions if item.status == "superseded"]
    if superseded_decisions:
        parts.append(f"{len(superseded_decisions)} superseded decision(s)")
    open_actions = [item for item in memory.action_items if item.status.casefold() == "open"]
    if open_actions:
        parts.append(f"{len(open_actions)} open action item(s)")
    blocked_actions = [item for item in memory.action_items if item.status.casefold() == "blocked"]
    if blocked_actions:
        parts.append(f"{len(blocked_actions)} blocked action item(s)")
    unresolved_questions = [item for item in memory.open_questions if item.status == "open"]
    if unresolved_questions:
        parts.append(f"{len(unresolved_questions)} unresolved question(s)")
    if memory.child_topic_ids:
        parts.append(f"{len(memory.child_topic_ids)} linked subtopic(s)")
    if latest_summary:
        if parts:
            return f'{latest_summary} Current signals: {", ".join(parts)}.'
        return latest_summary
    return ", ".join(parts) if parts else "No synthesized state yet."


def _build_background(memory: TopicMemory) -> str:
    direct_supporting = [supporting for supporting in memory.supporting_meetings if not supporting.inherited]
    effective_supporting = direct_supporting or memory.supporting_meetings
    for supporting in effective_supporting:
        topic_summary = _clean_text(supporting.topic_summary)
        if topic_summary:
            return topic_summary
    for supporting in effective_supporting:
        context_note = _clean_text(_first_non_empty(supporting.context_notes))
        if context_note:
            return context_note
    return ""


def _build_key_points(memory: TopicMemory) -> list[str]:
    points: list[str] = []

    if memory.background:
        points.append(memory.background)
    points.extend(memory.change_highlights)

    direct_supporting = [supporting for supporting in memory.supporting_meetings if not supporting.inherited]
    for supporting in direct_supporting:
        points.extend(supporting.context_notes)
        points.extend(supporting.key_points)
        points.extend(supporting.decision_context)
        points.extend(supporting.relevant_decisions)
        points.extend(supporting.relevant_action_items)
        points.extend(supporting.relevant_open_questions)

    return _dedupe_strings(points)[:12]


def _build_change_highlights(memory: TopicMemory) -> list[str]:
    meaningful_changes = [
        change for change in memory.recent_changes if _is_meaningful_change_kind(change.kind)
    ]
    if not meaningful_changes:
        return []

    latest_meeting_id = meaningful_changes[-1].meeting_id
    latest_changes = [
        change for change in meaningful_changes if change.meeting_id == latest_meeting_id
    ]
    highlights: list[str] = []
    for change in latest_changes:
        rendered = _render_change_highlight(change)
        if rendered:
            highlights = _append_unique_text(highlights, rendered)
    return highlights[:5]


def _is_meaningful_change_kind(kind: str) -> bool:
    normalized = _normalize_match_text(kind)
    if normalized.endswith("seen"):
        return False
    return normalized.endswith("added") or "status" in normalized


def _render_change_highlight(change: RecentChange) -> str:
    label = {
        "decision_added": "New decision",
        "decision_status_active": "Decision active",
        "decision_status_superseded": "Decision superseded",
        "action_item_added": "New action item",
        "action_item_status_open": "Action item open",
        "action_item_status_done": "Action item completed",
        "action_item_status_blocked": "Action item blocked",
        "action_item_status_cancelled": "Action item cancelled",
        "open_question_added": "New open question",
        "open_question_status_open": "Open question",
        "open_question_status_resolved": "Question resolved",
    }.get(change.kind)
    text = _clean_text(change.text)
    if not label or not text:
        return ""
    return f"{label}: {text}"


def _source_ref(meeting_id: str, timestamp: str | None, evidence: str | None) -> SourceRef:
    return SourceRef(
        meeting_id=meeting_id,
        source_id=meeting_id,
        source_type="meeting",
        timestamp=timestamp,
        evidence=evidence,
    )


def _get_or_create_supporting_meeting(
    memory: TopicMemory, record: MeetingRecord
) -> SupportingMeetingMemory:
    for supporting in memory.supporting_meetings:
        if supporting.meeting_id == record.meeting_id:
            return supporting

    supporting = SupportingMeetingMemory(
        meeting_id=record.meeting_id,
        source_id=record.meeting_id,
        source_type="meeting",
        participants=list(record.meeting.participants),
    )
    memory.supporting_meetings.append(supporting)
    return supporting


def _finalize_supporting_meetings(memory: TopicMemory) -> None:
    for supporting in memory.supporting_meetings:
        supporting.participants = _dedupe_strings(supporting.participants)
        supporting.context_notes = _dedupe_strings(supporting.context_notes)
        supporting.key_points = _dedupe_strings(supporting.key_points)
        supporting.decision_context = _dedupe_strings(supporting.decision_context)
        supporting.relevant_decisions = _dedupe_strings(supporting.relevant_decisions)
        supporting.relevant_action_items = _dedupe_strings(supporting.relevant_action_items)
        supporting.relevant_open_questions = _dedupe_strings(supporting.relevant_open_questions)

        if supporting.inherited:
            continue

        if not supporting.key_points:
            fallback_points: list[str] = []
            if supporting.topic_summary:
                fallback_points.append(supporting.topic_summary)
            fallback_points.extend(supporting.context_notes)
            fallback_points.extend(supporting.decision_context)
            fallback_points.extend(supporting.relevant_decisions)
            fallback_points.extend(supporting.relevant_action_items)
            fallback_points.extend(supporting.relevant_open_questions)
            supporting.key_points = _dedupe_strings(fallback_points)[:8]


def _finalize_memory_graph(memories: list[TopicMemory]) -> None:
    for memory in memories:
        memory.topic_role = _classify_topic_role(memory)
        memory.memory_status = _classify_memory_status(memory)
        memory.parent_topic_id = None
        memory.child_topic_ids = []
        memory.related_topic_ids = []

    for memory in memories:
        parent = _infer_parent_memory(memory, memories)
        if not parent:
            continue
        memory.parent_topic_id = parent.topic_id
        parent.child_topic_ids = _append_unique_text(parent.child_topic_ids, memory.topic_id or "")

    for memory in memories:
        related_ids: list[str] = []
        for candidate in memories:
            if candidate.topic_id == memory.topic_id:
                continue
            if _memories_are_related(memory, candidate):
                related_ids = _append_unique_text(related_ids, candidate.topic_id or "")
        memory.related_topic_ids = [value for value in related_ids if value]
        memory.child_topic_ids = [value for value in _dedupe_strings(memory.child_topic_ids) if value]


def _consolidate_operational_siblings(memories: list[TopicMemory]) -> list[TopicMemory]:
    by_id = {memory.topic_id: memory for memory in memories if memory.topic_id}
    removed_ids: set[str] = set()

    for parent in memories:
        if not parent.child_topic_ids:
            continue
        child_memories = [
            by_id[topic_id]
            for topic_id in parent.child_topic_ids
            if topic_id in by_id and topic_id not in removed_ids
        ]
        readiness = next(
            (memory for memory in child_memories if memory.topic_role == "operational_readiness"),
            None,
        )
        if not readiness:
            continue

        for child in child_memories:
            if child.topic_id == readiness.topic_id:
                continue
            if not _should_merge_into_readiness(child, readiness):
                continue
            _merge_memory_nodes(readiness, child)
            removed_ids.add(child.topic_id or "")

    return [memory for memory in memories if (memory.topic_id or "") not in removed_ids]


def _should_merge_into_readiness(candidate: TopicMemory, readiness: TopicMemory) -> bool:
    if candidate.topic_role != "monitoring":
        return False

    direct_supporting = [supporting for supporting in candidate.supporting_meetings if not supporting.inherited]
    if not direct_supporting:
        return False

    monitoring_blob = " ".join(
        filter(
            None,
            [
                candidate.topic,
                candidate.background,
                candidate.current_state,
                " ".join(item.task for item in candidate.action_items),
                " ".join(
                    value
                    for supporting in direct_supporting
                    for value in (
                        [supporting.topic_summary or ""]
                        + supporting.context_notes
                        + supporting.key_points
                        + supporting.relevant_action_items
                    )
                ),
            ],
        )
    )
    normalized = _normalize_match_text(monitoring_blob)

    strong_monitoring_terms = (
        "latency",
        "issue",
        "issues",
        "error",
        "errors",
        "performance",
        "incident",
        "outage",
        "uptime",
        "health",
    )
    if any(term in normalized for term in strong_monitoring_terms):
        return False

    launch_ops_terms = (
        "reply",
        "replies",
        "volume",
        "support",
        "customer",
        "launch",
        "pilot",
        "first day",
    )
    if not any(term in normalized for term in launch_ops_terms):
        return False

    readiness_meetings = set(readiness.source_meetings)
    candidate_meetings = set(candidate.source_meetings)
    if not candidate_meetings:
        return False
    if len(candidate_meetings - readiness_meetings) > 1:
        return False
    return True


def _merge_memory_nodes(target: TopicMemory, source: TopicMemory) -> None:
    target.aliases = _dedupe_strings(target.aliases + [source.topic] + source.aliases)
    target.participants = _dedupe_strings(target.participants + source.participants)
    target.source_meetings = _dedupe_strings(target.source_meetings + source.source_meetings)
    target.source_types = _dedupe_strings(target.source_types + source.source_types)
    target.decisions.extend(source.decisions)
    target.action_items.extend(source.action_items)
    target.open_questions.extend(source.open_questions)
    target.recent_changes.extend(source.recent_changes)
    target.timeline.extend(source.timeline)

    existing_supporting = {supporting.meeting_id for supporting in target.supporting_meetings}
    for supporting in source.supporting_meetings:
        if supporting.meeting_id not in existing_supporting:
            target.supporting_meetings.append(supporting)
            existing_supporting.add(supporting.meeting_id)
            continue
        merged_supporting = _get_or_create_supporting_by_meeting_id(target, supporting.meeting_id)
        _merge_supporting_records(merged_supporting, supporting)


def _get_or_create_supporting_by_meeting_id(
    memory: TopicMemory, meeting_id: str
) -> SupportingMeetingMemory:
    for supporting in memory.supporting_meetings:
        if supporting.meeting_id == meeting_id:
            return supporting
    supporting = SupportingMeetingMemory(meeting_id=meeting_id)
    memory.supporting_meetings.append(supporting)
    return supporting


def _merge_supporting_records(
    target: SupportingMeetingMemory, source: SupportingMeetingMemory
) -> None:
    if target.inherited and not source.inherited:
        target.topic_summary = source.topic_summary or target.topic_summary
        target.context_notes = list(source.context_notes)
        target.key_points = list(source.key_points)
        target.decision_context = list(source.decision_context)
        target.relevant_decisions = list(source.relevant_decisions)
        target.relevant_action_items = list(source.relevant_action_items)
        target.relevant_open_questions = list(source.relevant_open_questions)
        target.inherited = False
        if not target.source_id:
            target.source_id = source.source_id
        if not target.source_type:
            target.source_type = source.source_type
        for value in source.sources:
            _append_source(target.sources, value.meeting_id, value.timestamp, value.evidence)
        return

    if not target.topic_summary and source.topic_summary and not source.inherited:
        target.topic_summary = source.topic_summary
    target.participants = _dedupe_strings(target.participants + source.participants)
    target.context_notes = _dedupe_strings(target.context_notes + source.context_notes)
    target.key_points = _dedupe_strings(target.key_points + source.key_points)
    target.decision_context = _dedupe_strings(target.decision_context + source.decision_context)
    target.relevant_decisions = _dedupe_strings(
        target.relevant_decisions + source.relevant_decisions
    )
    target.relevant_action_items = _dedupe_strings(
        target.relevant_action_items + source.relevant_action_items
    )
    target.relevant_open_questions = _dedupe_strings(
        target.relevant_open_questions + source.relevant_open_questions
    )
    target.inherited = target.inherited and source.inherited
    if not target.source_id:
        target.source_id = source.source_id
    if not target.source_type:
        target.source_type = source.source_type
    for value in source.sources:
        _append_source(target.sources, value.meeting_id, value.timestamp, value.evidence)


def _propagate_thread_context(memories: list[TopicMemory]) -> None:
    by_id = {memory.topic_id: memory for memory in memories if memory.topic_id}
    for memory in memories:
        if not memory.parent_topic_id:
            continue
        parent = by_id.get(memory.parent_topic_id)
        if not parent:
            continue
        _inherit_parent_context(memory, parent, by_id)


def _inherit_parent_context(
    child: TopicMemory,
    parent: TopicMemory,
    memories_by_id: dict[str, TopicMemory],
) -> None:
    existing_meetings = {supporting.meeting_id for supporting in child.supporting_meetings}
    sibling_memories = [
        memories_by_id[topic_id]
        for topic_id in parent.child_topic_ids
        if topic_id in memories_by_id and topic_id != child.topic_id
    ]

    for parent_support in parent.supporting_meetings:
        if not parent_support.meeting_id or parent_support.meeting_id in existing_meetings:
            continue

        sibling_support = _supporting_from_siblings_for_meeting(
            sibling_memories,
            parent_support.meeting_id,
            preferred_roles=_inherited_sibling_roles(child.topic_role),
        )
        supporting = SupportingMeetingMemory(
            meeting_id=parent_support.meeting_id,
            source_id=parent_support.source_id or parent_support.meeting_id,
            source_type=parent_support.source_type or "meeting",
            inherited=True,
            participants=list(parent_support.participants),
        )

        continuity_note = _build_thread_continuity_note(child, parent, sibling_support)
        if continuity_note:
            supporting.context_notes = _append_unique_text(supporting.context_notes, continuity_note)

        for value in parent_support.sources:
            _append_source(supporting.sources, value.meeting_id, value.timestamp, value.evidence)
        if sibling_support:
            for value in sibling_support.sources:
                _append_source(supporting.sources, value.meeting_id, value.timestamp, value.evidence)

        if supporting.topic_summary or supporting.context_notes or supporting.key_points:
            child.supporting_meetings.append(supporting)


def _supporting_from_siblings_for_meeting(
    siblings: list[TopicMemory],
    meeting_id: str,
    preferred_roles: set[str],
) -> SupportingMeetingMemory | None:
    if not preferred_roles:
        return None
    preferred_matches: list[tuple[TopicMemory, SupportingMeetingMemory]] = []
    for sibling in siblings:
        if sibling.topic_role not in preferred_roles:
            continue
        for supporting in sibling.supporting_meetings:
            if supporting.meeting_id != meeting_id:
                continue
            preferred_matches.append((sibling, supporting))

    if preferred_matches:
        return preferred_matches[0][1]
    return None


def _inherited_sibling_roles(topic_role: str) -> set[str]:
    if topic_role == "operational_readiness":
        return {"monitoring"}
    if topic_role == "monitoring":
        return {"operational_readiness"}
    return set()


def _build_thread_continuity_note(
    child: TopicMemory,
    parent: TopicMemory,
    sibling_support: SupportingMeetingMemory | None,
) -> str:
    if sibling_support:
        sibling_label = _inherited_role_label(child.topic_role)
        if sibling_label:
            return (
                f"{sibling_label} remained relevant to the {child.topic.casefold()} thread in this meeting."
            )
    return (
        f"The broader {parent.topic.casefold()} thread remained relevant to the {child.topic.casefold()} thread in this meeting."
    )


def _inherited_role_label(topic_role: str) -> str:
    return {
        "operational_readiness": "Launch monitoring",
        "monitoring": "Launch preparation",
    }.get(topic_role)


def _classify_topic_role(memory: TopicMemory) -> str:
    topic_name_norm = _normalize_match_text(memory.topic)
    topic_blob = " ".join(
        filter(
            None,
            [
                memory.topic,
                memory.background,
                memory.current_state,
                " ".join(memory.key_points[:4]),
            ],
        )
    )
    normalized = _normalize_match_text(topic_blob)

    if any(term in topic_name_norm for term in ("rollout", "launch timeline", "timeline", "program", "initiative")) and not any(
        term in topic_name_norm
        for term in (
            "readiness",
            "monitoring",
            "controls",
            "security review",
            "finance",
            "approval",
            "cadence",
        )
    ):
        return "domain"

    if any(
        term in normalized
        for term in ("monitor", "monitoring", "watch", "latency", "volume", "incident", "issue")
    ):
        return "monitoring"
    if any(
        term in normalized
        for term in ("mute", "setting", "settings", "flag", "config", "configuration", "control")
    ):
        return "controls"
    if any(
        term in normalized
        for term in ("finance", "legal", "approval", "cadence", "budget", "contract", "pricing")
    ):
        return "policy_or_finance"
    if any(
        term in normalized
        for term in (
            "readiness",
            "checklist",
            "support",
            "vendor",
            "email",
            "communication",
            "instrumentation",
            "review",
            "security",
            "preparation",
            "launch note",
        )
    ):
        return "operational_readiness"
    if any(
        term in normalized
        for term in ("hiring", "next steps", "follow up", "interview", "candidate", "employment")
    ):
        return "domain"
    if any(
        term in normalized
        for term in (
            "background",
            "motivation",
            "career",
            "experience",
            "current role",
            "professional",
            "history",
        )
    ):
        return "background"
    return "domain"


def _classify_memory_status(memory: TopicMemory) -> str:
    if any(item.status == "open" for item in memory.open_questions):
        return "active"
    if any(item.status.casefold() in {"open", "blocked"} for item in memory.action_items):
        return "active"
    if any(item.status == "active" for item in memory.decisions):
        return "active"
    if memory.decisions or memory.key_points or memory.supporting_meetings:
        return "tracked"
    return "inactive"


def _infer_parent_memory(memory: TopicMemory, memories: list[TopicMemory]) -> TopicMemory | None:
    if memory.topic_role not in {
        "operational_readiness",
        "monitoring",
        "controls",
        "policy_or_finance",
    }:
        return None

    best_candidate: TopicMemory | None = None
    best_score = 0.0
    for candidate in memories:
        if candidate.topic_id == memory.topic_id:
            continue
        if candidate.topic_role != "domain":
            continue
        score = _parent_candidate_score(memory, candidate)
        if score > best_score:
            best_score = score
            best_candidate = candidate

    if best_candidate and best_score >= 0.85:
        return best_candidate
    return None


def _parent_candidate_score(child: TopicMemory, parent: TopicMemory) -> float:
    child_meetings = set(child.source_meetings)
    parent_meetings = set(parent.source_meetings)
    if not child_meetings or not parent_meetings:
        return 0.0
    meeting_overlap = len(child_meetings & parent_meetings) / len(child_meetings)
    if meeting_overlap <= 0:
        return 0.0

    child_anchor_tokens = _topic_anchor_tokens(child.topic, child.background, child.current_state)
    parent_anchor_tokens = _topic_anchor_tokens(parent.topic, parent.background, parent.current_state)
    anchor_overlap = _token_overlap_from_tokens(child_anchor_tokens, parent_anchor_tokens)

    child_context_tokens = _meaningful_tokens(_memory_context_blob(child))
    parent_context_tokens = _meaningful_tokens(_memory_context_blob(parent))
    context_overlap = _token_overlap_from_tokens(child_context_tokens, parent_context_tokens)

    broadness_bonus = 0.15 if len(parent.source_meetings) >= len(child.source_meetings) else 0.0
    return (meeting_overlap * 0.7) + (anchor_overlap * 0.2) + (context_overlap * 0.25) + broadness_bonus


def _memories_are_related(left: TopicMemory, right: TopicMemory) -> bool:
    if left.parent_topic_id and left.parent_topic_id == right.parent_topic_id:
        return True
    if left.parent_topic_id == right.topic_id or right.parent_topic_id == left.topic_id:
        return True

    left_meetings = set(left.source_meetings)
    right_meetings = set(right.source_meetings)
    if not left_meetings or not right_meetings:
        return False

    overlap = len(left_meetings & right_meetings) / max(min(len(left_meetings), len(right_meetings)), 1)
    if overlap < 0.6:
        return False

    left_tokens = _topic_anchor_tokens(left.topic, left.background, left.current_state)
    right_tokens = _topic_anchor_tokens(right.topic, right.background, right.current_state)
    return _token_overlap_from_tokens(left_tokens, right_tokens) >= 0.2


def _topic_anchor_tokens(*values: str) -> set[str]:
    tokens = _meaningful_tokens(" ".join(filter(None, values)))
    role_words = {
        "monitoring",
        "monitor",
        "readiness",
        "launch",
        "rollout",
        "controls",
        "control",
        "finance",
        "approval",
        "security",
        "review",
        "background",
        "context",
        "questions",
        "decisions",
        "actions",
        "next",
        "steps",
    }
    return {token for token in tokens if token not in role_words}


def _memory_context_blob(memory: TopicMemory) -> str:
    parts: list[str] = [memory.topic, memory.background, memory.current_state]
    parts.extend(memory.key_points[:6])
    for supporting in memory.supporting_meetings:
        parts.append(supporting.topic_summary or "")
        parts.extend(supporting.context_notes[:3])
        parts.extend(supporting.key_points[:3])
    return " ".join(_clean_text(part) for part in parts if _clean_text(part))


def _topic_relevant_fragments(
    topic_name: str,
    topic_summary: str,
    meeting_summary: str,
) -> list[str]:
    summary = _clean_text(meeting_summary)
    if not summary:
        return []

    topic_tokens = _meaningful_tokens(" ".join(filter(None, [topic_name, topic_summary])))
    fragments = _summary_fragments(summary)
    relevant: list[str] = []

    for fragment in fragments:
        cleaned_fragment = _clean_text(fragment)
        if not cleaned_fragment:
            continue
        if topic_tokens and _token_overlap_from_tokens(
            topic_tokens, _meaningful_tokens(cleaned_fragment)
        ) < 0.18:
            continue
        if _text_similarity(cleaned_fragment, topic_summary) >= 0.92:
            continue
        relevant.append(cleaned_fragment)

    if relevant:
        return _dedupe_strings(relevant)[:3]

    # Only keep the full meeting summary when the meeting summary is already tightly scoped.
    if len(_summary_fragments(summary)) == 1 and len(topic_tokens) >= 2:
        return [summary]
    return []


def _entity_context_lines(
    memory_topic: str,
    meeting_summary: str,
    item_text: str,
    evidence: str | None,
    kind: str,
) -> list[str]:
    lines = _relevant_fragments_for_text(
        topic_text=memory_topic,
        meeting_summary=meeting_summary,
        reference_text=" ".join(filter(None, [item_text, evidence or ""])),
    )
    if lines:
        return lines

    label = {
        "decision": f"A concrete decision was recorded for {memory_topic.casefold()}.",
        "action_item": f"A follow-up action was recorded for {memory_topic.casefold()}.",
        "open_question": f"An unresolved question was recorded for {memory_topic.casefold()}.",
    }.get(kind, f"Additional context was recorded for {memory_topic.casefold()}.")
    return [label]


def _decision_context_lines(
    memory_topic: str,
    meeting_summary: str,
    item_text: str,
    evidence: str | None,
) -> list[str]:
    context_lines = _relevant_fragments_for_text(
        topic_text=memory_topic,
        meeting_summary=meeting_summary,
        reference_text=" ".join(filter(None, [item_text, evidence or ""])),
    )
    if context_lines:
        return context_lines
    cleaned_evidence = _clean_text(evidence)
    return [cleaned_evidence] if cleaned_evidence else []


def _relevant_fragments_for_text(
    topic_text: str,
    meeting_summary: str,
    reference_text: str,
) -> list[str]:
    summary = _clean_text(meeting_summary)
    if not summary:
        return []

    reference_tokens = _meaningful_tokens(" ".join(filter(None, [topic_text, reference_text])))
    if not reference_tokens:
        return []

    matches: list[str] = []
    for fragment in _summary_fragments(summary):
        cleaned_fragment = _clean_text(fragment)
        if not cleaned_fragment:
            continue
        score = _token_overlap_from_tokens(reference_tokens, _meaningful_tokens(cleaned_fragment))
        if score >= 0.18:
            matches.append(cleaned_fragment)
    return _dedupe_strings(matches)[:2]


def _summary_fragments(text: str) -> list[str]:
    fragments = re.split(r"[.;]|\s*,\s*", _clean_text(text))
    cleaned_fragments: list[str] = []
    for fragment in fragments:
        cleaned = _clean_fragment_text(fragment)
        if cleaned:
            cleaned_fragments.append(cleaned)
    return cleaned_fragments


def _clean_fragment_text(text: str) -> str:
    cleaned = _clean_text(text)
    cleaned = re.sub(
        r"^(and|but|before|after|while|with|including|focusing on|focused on)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip()


def _token_overlap_from_tokens(left_tokens: set[str], right_tokens: set[str]) -> float:
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _first_non_empty(values: list[str]) -> str:
    for value in values:
        cleaned = _clean_text(value)
        if cleaned:
            return cleaned
    return ""


def _append_unique_text(values: list[str], text: str) -> list[str]:
    updated = list(values)
    for existing in updated:
        if existing.casefold() == text.casefold():
            return updated
    updated.append(text)
    return updated


def _text_similarity(left: str, right: str) -> float:
    return difflib.SequenceMatcher(
        None, _normalize_match_text(left), _normalize_match_text(right)
    ).ratio()


def _token_overlap(left: str, right: str) -> float:
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _meaningful_tokens(text: str) -> set[str]:
    tokens = set(_normalize_match_text(text).split())
    stop_words = {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "role",
        "tools",
        "implementation",
        "expectations",
        "actions",
        "questions",
        "decisions",
        "context",
        "general",
    }
    return {token for token in tokens if len(token) >= 4 and token not in stop_words}


def _original_token_variant(token: str, raw_texts: list[str]) -> str:
    for raw_text in raw_texts:
        for raw_token in re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", raw_text):
            if raw_token.casefold() == token.casefold():
                return raw_token
    return token[0].upper() + token[1:]


def _normalize_topic_key(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.casefold())
    return " ".join(cleaned.split())


def _normalize_match_text(text: str) -> str:
    return _normalize_topic_key(text)


def _dedupe_strings(values: list[str]) -> list[str]:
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
    return deduped


def _meeting_id_from_path(path: Path) -> str:
    return path.stem


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.casefold())
    return cleaned.strip("-") or "topic-memory"


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Any

from memory_schemas import (
    MemoryActionItem,
    MemoryDecision,
    MemoryOpenQuestion,
    SourceRef,
    TopicMemory,
)


def load_topic_memories(
    index_file: str | Path | None = None,
    memory_dir: str | Path | None = None,
) -> list[TopicMemory]:
    if index_file:
        path = Path(index_file)
        data = json.loads(path.read_text(encoding="utf-8"))
        return [TopicMemory(**item) for item in data]

    directory = Path(memory_dir or "topic_memories")
    default_index = directory / "index.json"
    if default_index.is_file():
        data = json.loads(default_index.read_text(encoding="utf-8"))
        return [TopicMemory(**item) for item in data]

    memory_paths = sorted(
        path for path in directory.glob("*.json") if path.is_file() and path.name != "index.json"
    )
    return [
        TopicMemory(**json.loads(path.read_text(encoding="utf-8"))) for path in memory_paths
    ]


def classify_query_intent(question: str) -> str:
    normalized = _normalize_text(question)
    if any(
        phrase in normalized
        for phrase in ("what changed", "what s changed", "changed", "latest update", "latest changes")
    ):
        return "changes"
    if any(
        phrase in normalized
        for phrase in (
            "status",
            "what happened",
            "what is going on",
            "what s going on",
            "what is happening",
            "where do things stand",
        )
    ) and not any(
        phrase in normalized
        for phrase in (
            "what decisions",
            "what action items",
            "what open questions",
            "what questions",
        )
    ):
        return "topic_state"
    if any(
        phrase in normalized
        for phrase in ("decision", "decisions", "decided", "approval", "approved")
    ):
        return "decisions"
    if any(
        phrase in normalized
        for phrase in (
            "action item",
            "action items",
            "next step",
            "next steps",
            "follow up",
            "follow-up",
            "todo",
            "to do",
            "task",
            "tasks",
            "still open",
        )
    ):
        return "action_items"
    if any(
        phrase in normalized
        for phrase in ("open question", "open questions", "unresolved", "question", "questions")
    ):
        return "open_questions"
    return "topic_state"


def find_relevant_memories(
    memories: list[TopicMemory], query: str, limit: int = 3
) -> list[dict[str, Any]]:
    intent = classify_query_intent(query)
    scored: list[dict[str, Any]] = []
    for memory in memories:
        score = _score_memory(memory, query, intent)
        if score <= 0:
            continue
        if not _memory_confident_for_query(memory, query, intent, score):
            continue
        scored.append(
            {
                "topic_id": memory.topic_id,
                "topic": memory.topic,
                "score": score,
            }
        )
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:limit]


def get_topic_state(memories: list[TopicMemory], topic_query: str) -> dict[str, Any]:
    selected = _select_query_memories(memories, topic_query, "topic_state")
    primary = selected[0] if selected else None
    if not primary:
        return {
            "query": topic_query,
            "intent": "topic_state",
            "matched_topics": [],
            "answer": "No matching memory topic found.",
            "sources": [],
        }

    related_topics = [memory.topic for memory in selected[1:]]
    open_actions = [item for item in primary.action_items if item.status == "open"]
    unresolved_questions = [item for item in primary.open_questions if item.status == "open"]

    return {
        "query": topic_query,
        "intent": "topic_state",
        "matched_topics": _matched_topics(selected),
        "topic": primary.topic,
        "background": primary.background,
        "current_state": primary.current_state,
        "change_highlights": primary.change_highlights,
        "active_decisions": [item.text for item in primary.decisions if item.status == "active"],
        "open_action_items": [item.task for item in open_actions],
        "open_questions": [item.question for item in unresolved_questions],
        "related_topics": related_topics,
        "sources": _collect_sources(selected, "topic_state"),
        "answer": _render_topic_state(primary, related_topics),
    }


def get_decisions(
    memories: list[TopicMemory],
    topic_query: str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    selected = _select_query_memories(memories, topic_query or "decisions", "decisions")
    normalized_status = _normalize_text(status) if status else ""
    items: list[dict[str, Any]] = []
    for memory in selected:
        for decision in memory.decisions:
            if normalized_status and _normalize_text(decision.status) != normalized_status:
                continue
            items.append(
                {
                    "topic": memory.topic,
                    "text": decision.text,
                    "status": decision.status,
                    "sources": [source.to_dict() for source in decision.sources],
                }
            )

    return {
        "query": topic_query,
        "intent": "decisions",
        "matched_topics": _matched_topics(selected),
        "items": items,
        "sources": _collect_sources(selected, "decisions"),
        "answer": _render_decisions(selected, items),
    }


def get_action_items(
    memories: list[TopicMemory],
    topic_query: str | None = None,
    status: str | None = None,
    owner: str | None = None,
) -> dict[str, Any]:
    selected = _select_query_memories(memories, topic_query or "action items", "action_items")
    normalized_status = _normalize_text(status) if status else ""
    normalized_owner = _normalize_text(owner) if owner else ""
    items: list[dict[str, Any]] = []
    for memory in selected:
        for action_item in memory.action_items:
            if normalized_status and _normalize_text(action_item.status) != normalized_status:
                continue
            if normalized_owner and _normalize_text(action_item.owner or "") != normalized_owner:
                continue
            items.append(
                {
                    "topic": memory.topic,
                    "task": action_item.task,
                    "owner": action_item.owner,
                    "status": action_item.status,
                    "sources": [source.to_dict() for source in action_item.sources],
                }
            )

    return {
        "query": topic_query,
        "intent": "action_items",
        "matched_topics": _matched_topics(selected),
        "items": items,
        "sources": _collect_sources(selected, "action_items"),
        "answer": _render_action_items(selected, items),
    }


def get_open_questions(
    memories: list[TopicMemory],
    topic_query: str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    selected = _select_query_memories(memories, topic_query or "open questions", "open_questions")
    normalized_status = _normalize_text(status) if status else ""
    items: list[dict[str, Any]] = []
    for memory in selected:
        for question in memory.open_questions:
            if normalized_status and _normalize_text(question.status) != normalized_status:
                continue
            items.append(
                {
                    "topic": memory.topic,
                    "question": question.question,
                    "status": question.status,
                    "sources": [source.to_dict() for source in question.sources],
                }
            )

    return {
        "query": topic_query,
        "intent": "open_questions",
        "matched_topics": _matched_topics(selected),
        "items": items,
        "sources": _collect_sources(selected, "open_questions"),
        "answer": _render_open_questions(selected, items),
    }


def ask_memory(memories: list[TopicMemory], question: str) -> dict[str, Any]:
    intent = classify_query_intent(question)
    if intent == "decisions":
        return get_decisions(memories, topic_query=question)
    if intent == "action_items":
        return get_action_items(memories, topic_query=question)
    if intent == "open_questions":
        return get_open_questions(memories, topic_query=question)

    selected = _select_query_memories(memories, question, intent)
    if not selected:
        return {
            "query": question,
            "intent": intent,
            "matched_topics": [],
            "answer": "No matching memory topic found.",
            "sources": [],
        }

    primary = selected[0]
    sources = _collect_sources(selected, intent)
    if intent == "changes":
        answer = _render_changes(primary, selected[1:])
    else:
        related_topics = [memory.topic for memory in selected[1:]]
        answer = _render_topic_state(primary, related_topics)

    return {
        "query": question,
        "intent": intent,
        "matched_topics": _matched_topics(selected),
        "answer": answer,
        "sources": sources,
    }


def _score_memory(memory: TopicMemory, query: str, intent: str) -> float:
    query_norm = _normalize_text(query)
    query_tokens = _meaningful_tokens(query)
    if not query_tokens:
        return 0.0

    topic_text = " ".join([memory.topic, *memory.aliases])
    structural_text = " ".join(
        filter(
            None,
            [
                memory.background,
                memory.current_state,
                " ".join(memory.change_highlights),
                " ".join(memory.key_points),
            ],
        )
    )
    decision_text = " ".join(item.text for item in memory.decisions)
    action_text = " ".join(item.task for item in memory.action_items)
    question_text = " ".join(item.question for item in memory.open_questions)

    score = 0.0
    score += 7.0 * _best_text_match_score(query_norm, [topic_text])
    score += 4.0 * _token_overlap_score(query_tokens, _meaningful_tokens(topic_text))
    score += 2.5 * _token_overlap_score(query_tokens, _meaningful_tokens(structural_text))

    if intent == "changes":
        score += 3.0 * _token_overlap_score(
            query_tokens, _meaningful_tokens(" ".join(memory.change_highlights))
        )
        if memory.change_highlights:
            score += 0.5
    elif intent == "decisions":
        score += 3.0 * _token_overlap_score(query_tokens, _meaningful_tokens(decision_text))
        if memory.decisions:
            score += 0.5
    elif intent == "action_items":
        score += 3.0 * _token_overlap_score(query_tokens, _meaningful_tokens(action_text))
        if any(item.status == "open" for item in memory.action_items):
            score += 0.5
    elif intent == "open_questions":
        score += 3.0 * _token_overlap_score(query_tokens, _meaningful_tokens(question_text))
        if any(item.status == "open" for item in memory.open_questions):
            score += 0.5
    else:
        score += 1.5 * _token_overlap_score(query_tokens, _meaningful_tokens(decision_text))
        score += 1.5 * _token_overlap_score(query_tokens, _meaningful_tokens(action_text))
        score += 1.5 * _token_overlap_score(query_tokens, _meaningful_tokens(question_text))

    return score


def _select_query_memories(
    memories: list[TopicMemory], query: str, intent: str, limit: int = 3
) -> list[TopicMemory]:
    scored = sorted(
        ((memory, _score_memory(memory, query, intent)) for memory in memories),
        key=lambda item: item[1],
        reverse=True,
    )
    selected = [
        memory
        for memory, score in scored
        if score > 0 and _memory_confident_for_query(memory, query, intent, score)
    ][:limit]
    if not selected:
        return []

    by_id = {memory.topic_id: memory for memory in memories if memory.topic_id}
    primary = selected[0]
    expanded = [primary]

    if primary.parent_topic_id and intent in {"topic_state", "changes"}:
        parent = by_id.get(primary.parent_topic_id)
        if parent and parent not in expanded:
            expanded.append(parent)

    if intent in {"topic_state", "changes"}:
        for child_id in primary.child_topic_ids[:2]:
            child = by_id.get(child_id)
            if child and child not in expanded:
                expanded.append(child)

    for memory in selected[1:]:
        if memory not in expanded:
            expanded.append(memory)

    return expanded[:limit]


def _memory_confident_for_query(
    memory: TopicMemory, query: str, intent: str, score: float
) -> bool:
    query_norm = _normalize_text(query)
    query_tokens = _meaningful_tokens(query)
    topic_text = " ".join([memory.topic, *memory.aliases])
    topic_tokens = _meaningful_tokens(topic_text)
    topic_overlap = _token_overlap_score(query_tokens, topic_tokens)
    topic_text_score = _best_text_match_score(query_norm, [topic_text])

    if topic_text_score >= 0.82:
        return True
    if topic_overlap >= 0.6:
        return True

    if intent in {"changes", "topic_state"}:
        return score >= 8.5 and topic_overlap >= 0.34
    if intent in {"decisions", "action_items", "open_questions"}:
        return score >= 7.25 and topic_overlap >= 0.34
    return False


def _matched_topics(memories: list[TopicMemory]) -> list[dict[str, Any]]:
    return [
        {
            "topic_id": memory.topic_id,
            "topic": memory.topic,
            "topic_role": memory.topic_role,
        }
        for memory in memories
    ]


def _render_topic_state(primary: TopicMemory, related_topics: list[str]) -> str:
    sentences: list[str] = []
    if primary.current_state:
        sentences.append(primary.current_state)
    elif primary.background:
        sentences.append(primary.background)

    active_decisions = [item.text for item in primary.decisions if item.status == "active"]
    if active_decisions:
        sentences.append(f"Active decisions: {'; '.join(active_decisions[:3])}.")

    if primary.change_highlights:
        sentences.append(f"Recent changes: {'; '.join(primary.change_highlights)}.")

    open_actions = [item.task for item in primary.action_items if item.status == "open"]
    if open_actions:
        sentences.append(f"Open action items: {'; '.join(open_actions[:3])}.")

    unresolved = [item.question for item in primary.open_questions if item.status == "open"]
    if unresolved:
        sentences.append(f"Open questions: {'; '.join(unresolved[:3])}.")

    if related_topics:
        sentences.append(f"Related threads: {', '.join(related_topics)}.")

    return " ".join(sentences) if sentences else "No synthesized state available."


def _render_changes(primary: TopicMemory, related: list[TopicMemory]) -> str:
    parts: list[str] = []
    if primary.current_state:
        parts.append(primary.current_state)
    if primary.change_highlights:
        parts.append(f"Latest changes: {'; '.join(primary.change_highlights)}.")
    else:
        parts.append("No recent material change was captured for this topic.")

    for memory in related:
        if memory.change_highlights:
            parts.append(f"{memory.topic}: {'; '.join(memory.change_highlights)}.")

    return " ".join(parts)


def _render_decisions(memories: list[TopicMemory], items: list[dict[str, Any]]) -> str:
    if not items:
        return "No matching decisions found."
    lines: list[str] = []
    for item in items[:8]:
        lines.append(f"{item['topic']}: {item['text']} [{item['status']}]")
    return "Decisions: " + "; ".join(lines) + "."


def _render_action_items(memories: list[TopicMemory], items: list[dict[str, Any]]) -> str:
    if not items:
        return "No matching action items found."
    lines: list[str] = []
    for item in items[:8]:
        owner = f" ({item['owner']})" if item.get("owner") else ""
        lines.append(f"{item['topic']}: {item['task']}{owner} [{item['status']}]")
    return "Action items: " + "; ".join(lines) + "."


def _render_open_questions(memories: list[TopicMemory], items: list[dict[str, Any]]) -> str:
    if not items:
        return "No matching open questions found."
    lines: list[str] = []
    for item in items[:8]:
        lines.append(f"{item['topic']}: {item['question']} [{item['status']}]")
    return "Open questions: " + "; ".join(lines) + "."


def _collect_sources(memories: list[TopicMemory], intent: str) -> list[dict[str, Any]]:
    collected: list[SourceRef] = []
    for memory in memories:
        if intent == "decisions":
            for item in memory.decisions:
                collected.extend(item.sources)
        elif intent == "action_items":
            for item in memory.action_items:
                collected.extend(item.sources)
        elif intent == "open_questions":
            for item in memory.open_questions:
                collected.extend(item.sources)
        elif intent == "changes":
            direct_support = [item for item in memory.supporting_meetings if not item.inherited]
            if direct_support:
                collected.extend(direct_support[-1].sources)
            else:
                for item in memory.decisions:
                    collected.extend(item.sources)
                for item in memory.action_items:
                    collected.extend(item.sources)
                for item in memory.open_questions:
                    collected.extend(item.sources)
        else:
            direct_support = [item for item in memory.supporting_meetings if not item.inherited]
            if direct_support:
                collected.extend(direct_support[-1].sources)
            for item in memory.decisions:
                if item.status == "active":
                    collected.extend(item.sources[-1:])
            for item in memory.action_items:
                if item.status == "open":
                    collected.extend(item.sources[-1:])
            for item in memory.open_questions:
                if item.status == "open":
                    collected.extend(item.sources[-1:])

    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str | None, str | None]] = set()
    for source in collected:
        key = (source.meeting_id, source.timestamp, source.evidence)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(source.to_dict())
    return deduped[:12]


def _best_text_match_score(query_norm: str, candidates: list[str]) -> float:
    best = 0.0
    for candidate in candidates:
        candidate_norm = _normalize_text(candidate)
        if not candidate_norm:
            continue
        if query_norm == candidate_norm:
            return 1.0
        score = difflib.SequenceMatcher(None, query_norm, candidate_norm).ratio()
        if score > best:
            best = score
    return best


def _token_overlap_score(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left)


def _meaningful_tokens(value: str) -> set[str]:
    normalized = _normalize_text(value)
    return {
        token
        for token in normalized.split()
        if len(token) > 2 and token not in {"what", "with", "about", "still", "this"}
    }


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", str(value).casefold())
    return " ".join(cleaned.split())

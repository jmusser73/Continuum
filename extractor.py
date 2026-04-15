from __future__ import annotations

import difflib
import json
import os
import re
from typing import Any

from llm_backend import call_json_llm
from schemas import ActionItem, Decision, Meeting, OpenQuestion, Topic


def call_llm(prompt: str) -> dict[str, Any]:
    return call_json_llm(
        system_prompt=(
            "You extract durable information from meeting transcripts. "
            "Return valid JSON only. Do not over-extract."
        ),
        user_prompt=prompt,
        ollama_model_env_var="EXTRACTOR_OLLAMA_MODEL",
        timeout_seconds=_extractor_llm_timeout_seconds(),
        max_retries=_extractor_llm_max_retries(),
    )


def extract_meeting(
    transcript: str,
    turns: list[dict[str, Any]] | None = None,
    participants: list[str] | None = None,
) -> Meeting:
    turns = turns or []
    context_data = call_llm(_meeting_context_prompt(transcript))
    topic_seed_data = call_llm(_topic_seed_prompt(transcript, context_data))
    decisions_data = call_llm(_decisions_prompt(transcript, topic_seed_data, context_data))
    action_items_data = call_llm(
        _action_items_prompt(transcript, topic_seed_data, context_data)
    )
    open_questions_data = call_llm(
        _open_questions_prompt(transcript, topic_seed_data, context_data)
    )
    validated_data = call_llm(
        _validation_prompt(
            transcript=transcript,
            context_data=context_data,
            decisions=_as_list(decisions_data.get("decisions")),
            action_items=_as_list(action_items_data.get("action_items")),
            open_questions=_as_list(open_questions_data.get("open_questions")),
        )
    )
    decisions = [
        _parse_decision(item) for item in _as_list(validated_data.get("decisions"))
    ]
    action_items = [
        _parse_action_item(item)
        for item in _as_list(validated_data.get("action_items"))
    ]
    open_questions = [
        _parse_open_question(item)
        for item in _as_list(validated_data.get("open_questions"))
    ]

    decisions = _resolve_support_for_items(decisions, turns, "text")
    action_items = _resolve_support_for_items(action_items, turns, "task")
    open_questions = _resolve_support_for_items(open_questions, turns, "question")
    action_items = _recover_action_items_from_decisions(action_items, decisions)
    open_questions = _recover_open_questions_from_turns(open_questions, turns)
    decisions = _filter_decisions(_drop_empty(decisions, "text"))
    action_items = _filter_action_items(_drop_empty(action_items, "task"))
    open_questions = _filter_open_questions(
        _drop_empty(open_questions, "question"), turns
    )

    final_topics_data = call_llm(
        _topic_normalization_prompt(
            transcript=transcript,
            context_data=context_data,
            topic_seed_data=topic_seed_data,
            decisions=decisions,
            action_items=action_items,
            open_questions=open_questions,
        )
    )
    topics = [_parse_topic(item) for item in _as_list(final_topics_data.get("topics"))]
    summary_data = call_llm(
        _summary_synthesis_prompt(
            transcript=transcript,
            context_data=context_data,
            topics=topics,
            decisions=decisions,
            action_items=action_items,
            open_questions=open_questions,
        )
    )

    return Meeting(
        summary=_clean_text(summary_data.get("summary", "")),
        topics=_dedupe_topics(topics),
        decisions=decisions,
        action_items=action_items,
        open_questions=open_questions,
        participants=_dedupe_strings(
            participants or _as_list(topic_seed_data.get("participants"))
        ),
    )


def _meeting_context_prompt(transcript: str) -> str:
    return f"""
Classify the meeting and define extraction guardrails.

Return JSON with this shape:
{{
  "meeting_type": "hiring|planning|incident_review|brainstorm|status_update|one_on_one|discovery|other",
  "purpose": "short factual sentence",
  "contains_explicit_decisions": true,
  "contains_explicit_action_items": false,
  "contains_explicit_unresolved_questions": false,
  "decision_guardrail": "what counts as a decision here",
  "open_question_guardrail": "what counts as an unresolved question here"
}}

Rules:
- Classify the meeting based on what actually happens in the transcript, not generic labels.
- Be conservative. Background context and company state are not decisions.
- Brainstorming, discovery, and interview questions are not open questions unless the transcript explicitly leaves them unresolved.
- Return JSON only.

Transcript:
{transcript}
""".strip()


def _topic_seed_prompt(transcript: str, context_data: dict[str, Any]) -> str:
    anchor_hints = _explicit_topic_anchor_hints(transcript)
    return f"""
Extract durable topic candidates from the transcript below.

Meeting context:
{json.dumps(context_data, indent=2)}

Explicit anchor candidates from transcript surface forms:
{json.dumps(anchor_hints, indent=2)}

Return JSON with this shape:
{{
  "participants": ["Name 1", "Name 2"],
  "topics": [
    {{"name": "topic name", "summary": "one sentence"}}
  ]
}}

Rules:
- Include only real participants mentioned in the transcript.
- Topics should be meaningful and durable, not every tangent.
- If the transcript contains multiple durable threads, keep them as separate topics instead of collapsing them.
- Prefer topic names anchored to concrete nouns from the transcript such as company names, projects, policies, launch dates, incidents, or role expectations.
- When the transcript explicitly names a project, initiative, product, workflow, or program, preserve that exact surface name as a topic when it is durable.
- Avoid generic labels like "Overview", "Discussion", "Career Transition", or "General Update" when a more specific label is available.

Transcript:
{transcript}
""".strip()


def _decisions_prompt(
    transcript: str, topic_data: dict[str, Any], context_data: dict[str, Any]
) -> str:
    return f"""
Extract only actual decisions made in this meeting.

Topic candidates:
{json.dumps(topic_data, indent=2)}

Meeting context:
{json.dumps(context_data, indent=2)}

Return JSON with this shape:
{{
  "decisions": [
    {{
      "text": "decision that was made",
      "topic": "related topic",
      "status": "made",
      "timestamp": "meeting timestamp or null",
      "evidence": "short supporting quote or paraphrase"
    }}
  ]
}}

Rules:
- Do not include proposals, brainstorms, or unresolved discussions.
- Only include decisions that were explicitly stated or clearly agreed.
- A current company fact, historical action, existing initiative, or management philosophy is not a decision unless participants explicitly choose, approve, commit, or change course during this meeting.
- Strong decision cues include phrases like "agreed", "let's", "we'll", "decided", "move forward", "approve", "keep", "delay", or "fast track".
- In hiring conversations, phrases like "let's move forward", "we're good", or "have HR or another person follow up" usually indicate a decision to advance the candidate or process.
- Each decision must include direct evidence from the transcript.
- If no decisions were made, return {{"decisions": []}}.
- Keep each decision as a single clear statement.

Transcript:
{transcript}
""".strip()


def _action_items_prompt(
    transcript: str, topic_data: dict[str, Any], context_data: dict[str, Any]
) -> str:
    return f"""
Extract concrete action items from this meeting.

Topic candidates:
{json.dumps(topic_data, indent=2)}

Meeting context:
{json.dumps(context_data, indent=2)}

Return JSON with this shape:
{{
  "action_items": [
    {{
      "task": "what needs to be done",
      "owner": "person or null",
      "status": "open",
      "due_date": "date or null",
      "timestamp": "meeting timestamp or null",
      "evidence": "short supporting quote"
    }}
  ]
}}

Rules:
- Include only explicit follow-up work that someone agreed to do or was assigned.
- Exclude role expectations, responsibilities, aspirations, advice, and generic future goals.
- Prefer an empty list over a weak or inferred action item.
- Do not invent owners or due dates.
- Each action item must include evidence from the transcript.
- If no action items exist, return {{"action_items": []}}.

Transcript:
{transcript}
""".strip()


def _open_questions_prompt(
    transcript: str, topic_data: dict[str, Any], context_data: dict[str, Any]
) -> str:
    return f"""
Extract unresolved questions that remain open after this meeting.

Topic candidates:
{json.dumps(topic_data, indent=2)}

Meeting context:
{json.dumps(context_data, indent=2)}

Return JSON with this shape:
{{
  "open_questions": [
    {{
      "question": "what is still unresolved",
      "topic": "related topic",
      "owner": "person or null",
      "timestamp": "meeting timestamp or null",
      "evidence": "short supporting quote"
    }}
  ]
}}

Rules:
- Include only questions that were left unresolved.
- A question asked during the meeting is not automatically an open question.
- Keep only questions explicitly marked unresolved, still open, pending, not yet answered, or clearly left for follow-up by the end of the meeting.
- Exclude questions that were answered in the meeting, rhetorical questions, and inferred strategic questions.
- Prefer an empty list over a speculative open question.
- Do not include answered questions.
- Each open question must include evidence that it remained unresolved.
- If nothing remains open, return {{"open_questions": []}}.

Transcript:
{transcript}
""".strip()


def _validation_prompt(
    transcript: str,
    context_data: dict[str, Any],
    decisions: list[Any],
    action_items: list[Any],
    open_questions: list[Any],
) -> str:
    candidates = {
        "meeting_context": context_data,
        "decisions": decisions,
        "action_items": action_items,
        "open_questions": open_questions,
    }
    return f"""
Validate the extracted meeting items against the transcript.

Candidate items:
{json.dumps(candidates, indent=2)}

Return JSON with this shape:
{{
  "decisions": [
    {{
      "text": "validated decision",
      "topic": "related topic or null",
      "status": "made",
      "timestamp": null,
      "evidence": "exact quote or tight paraphrase from transcript"
    }}
  ],
  "action_items": [
    {{
      "task": "validated task",
      "owner": "person or null",
      "status": "open",
      "due_date": "date or null",
      "timestamp": null,
      "evidence": "exact quote or tight paraphrase from transcript"
    }}
  ],
  "open_questions": [
    {{
      "question": "validated unresolved question",
      "topic": "related topic or null",
      "owner": "person or null",
      "timestamp": null,
      "evidence": "exact quote or tight paraphrase from transcript"
    }}
  ]
}}

Rules:
- Remove any candidate that is not explicitly supported by the transcript.
- You may add a missing item if it is explicit, durable, and strongly supported by the transcript.
- Do not add participants or people lists.
- Preserve only durable items.
- For decisions, keep only choices, approvals, commitments, or changes made during this meeting.
- Do not treat background facts, current company strategy, previously launched initiatives, or role descriptions as decisions.
- A single utterance can support both a decision and an action item. If a speaker says a decision and also assigns or commits follow-up work in the same turn, include both items.
- In hiring conversations, a closing statement like "let's move forward" should usually be preserved as a hiring-process decision even if the same line also assigns follow-up work.
- For action items, keep only explicit assignments or commitments.
- For open questions, keep only items that are unresolved by the end and are explicitly still open, pending, or not yet answered.
- Prefer empty arrays over weak or inferred items.
- Do not invent timestamps. Use null if you are unsure.
- When an item is supported, include a short evidence quote or close paraphrase grounded in the transcript.
- You may rewrite text, topic, and owner to make them more accurate.
- Pay special attention to closing turns, where decisions and next steps are often made explicit.

Transcript:
{transcript}
""".strip()


def _topic_normalization_prompt(
    transcript: str,
    context_data: dict[str, Any],
    topic_seed_data: dict[str, Any],
    decisions: list[Decision],
    action_items: list[ActionItem],
    open_questions: list[OpenQuestion],
) -> str:
    anchor_hints = _explicit_topic_anchor_hints(transcript)
    transcript_excerpt = _focused_transcript_excerpt(
        transcript,
        anchor_terms=[
            *anchor_hints,
            *[topic.get("name") for topic in _as_list(topic_seed_data.get("topics")) if isinstance(topic, dict)],
            *[decision.text for decision in decisions],
            *[action_item.task for action_item in action_items],
            *[question.question for question in open_questions],
        ],
    )
    structured_data = {
        "decisions": [decision.to_dict() for decision in decisions],
        "action_items": [action_item.to_dict() for action_item in action_items],
        "open_questions": [question.to_dict() for question in open_questions],
    }
    return f"""
Normalize the durable meeting topics using the transcript and validated meeting entities.

Meeting context:
{json.dumps(context_data, indent=2)}

Topic candidates:
{json.dumps(topic_seed_data, indent=2)}

Explicit anchor candidates from transcript surface forms:
{json.dumps(anchor_hints, indent=2)}

Validated entities:
{json.dumps(structured_data, indent=2)}

Return JSON with this shape:
{{
  "topics": [
    {{
      "name": "durable topic name",
      "summary": "one sentence describing the current state of that topic"
    }}
  ]
}}

Rules:
- Produce 1 to 5 durable topics.
- Ensure that every validated decision, action item, or open question fits naturally under at least one topic.
- Prefer concrete, reusable topic names anchored to transcript nouns such as projects, launches, incidents, policies, hiring steps, or role expectations.
- If the transcript explicitly names a durable initiative or project, keep that exact name instead of replacing it with a broader abstraction.
- Separate background context from operational topics when both are durable.
- Avoid generic names like "Task Assignments", "Discussion", "Overview", or "General Update" unless the transcript truly has no more specific anchor.
- Prefer fewer, clearer topics over many overlapping ones.
- Return JSON only.

Focused transcript excerpts:
{transcript_excerpt}
""".strip()


def _summary_synthesis_prompt(
    transcript: str,
    context_data: dict[str, Any],
    topics: list[Topic],
    decisions: list[Decision],
    action_items: list[ActionItem],
    open_questions: list[OpenQuestion],
) -> str:
    transcript_excerpt = _focused_transcript_excerpt(
        transcript,
        anchor_terms=[
            *[topic.name for topic in topics],
            *[decision.text for decision in decisions],
            *[action_item.task for action_item in action_items],
            *[question.question for question in open_questions],
        ],
    )
    structured_data = {
        "topics": [topic.to_dict() for topic in topics],
        "decisions": [decision.to_dict() for decision in decisions],
        "action_items": [action_item.to_dict() for action_item in action_items],
        "open_questions": [question.to_dict() for question in open_questions],
    }
    return f"""
Write a concise factual summary of the meeting using the validated structured data below.

Meeting context:
{json.dumps(context_data, indent=2)}

Validated structured data:
{json.dumps(structured_data, indent=2)}

Return JSON with this shape:
{{
  "summary": "short paragraph"
}}

Rules:
- Base the summary on the validated structured data first, then use the transcript only to fill in concise context.
- Mention the most important durable context, decisions, action items, and unresolved questions when present.
- Do not mention items that are not in the validated structured data.
- Keep the summary concise and factual.
- Return JSON only.

Focused transcript excerpts:
{transcript_excerpt}
""".strip()


def _parse_topic(item: Any) -> Topic:
    if isinstance(item, str):
        return Topic(name=_clean_text(item))

    data = item or {}
    return Topic(
        name=_clean_text(data.get("name") or data.get("topic") or ""),
        summary=_clean_text(data.get("summary") or data.get("description") or ""),
    )


def _parse_decision(item: Any) -> Decision:
    data = item or {}
    return Decision(
        text=_clean_text(data.get("text") or data.get("decision") or ""),
        topic=_optional_text(data.get("topic")),
        status=_clean_text(data.get("status") or "made"),
        timestamp=_optional_text(data.get("timestamp")),
        evidence=_optional_text(data.get("evidence") or data.get("source")),
    )


def _parse_action_item(item: Any) -> ActionItem:
    data = item or {}
    return ActionItem(
        task=_clean_text(data.get("task") or data.get("text") or ""),
        owner=_optional_text(data.get("owner") or data.get("assignee")),
        status=_clean_text(data.get("status") or "open"),
        due_date=_optional_text(data.get("due_date") or data.get("deadline")),
        timestamp=_optional_text(data.get("timestamp")),
        evidence=_optional_text(data.get("evidence") or data.get("source")),
    )


def _parse_open_question(item: Any) -> OpenQuestion:
    data = item or {}
    return OpenQuestion(
        question=_clean_text(data.get("question") or data.get("text") or ""),
        topic=_optional_text(data.get("topic")),
        owner=_optional_text(data.get("owner")),
        timestamp=_optional_text(data.get("timestamp")),
        evidence=_optional_text(data.get("evidence") or data.get("source")),
    )


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    return []


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _parse_json_response(content: str) -> dict[str, Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        stripped = content.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if len(lines) >= 3:
                stripped = "\n".join(lines[1:-1]).strip()
        return json.loads(stripped)


def _optional_text(value: Any) -> str | None:
    text = _clean_text(value)
    return text or None


def _extractor_llm_timeout_seconds() -> float | None:
    raw = str(os.getenv("EXTRACTOR_LLM_TIMEOUT_SECONDS", "25")).strip()
    if not raw:
        return None
    try:
        return max(1.0, float(raw))
    except ValueError:
        return 25.0


def _extractor_llm_max_retries() -> int:
    raw = str(os.getenv("EXTRACTOR_LLM_MAX_RETRIES", "1")).strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 1


def _explicit_topic_anchor_hints(transcript: str) -> list[str]:
    hints: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        cleaned = _clean_text(value)
        normalized = _normalize(cleaned)
        if not cleaned or not normalized or normalized in seen:
            return
        seen.add(normalized)
        hints.append(cleaned)

    for match in re.finditer(r"\b(Project\s+[A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+){0,3})\b", transcript):
        add(match.group(1))
    for match in re.finditer(r"\b([A-Z]{2,6})\b", transcript):
        token = match.group(1)
        if token in {"I", "HR"}:
            continue
        add(token)
    return hints[:12]


def _dedupe_topics(topics: list[Topic]) -> list[Topic]:
    seen: set[str] = set()
    deduped: list[Topic] = []
    for topic in topics:
        if not topic.name:
            continue
        key = topic.name.casefold()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(topic)
    return deduped


def _dedupe_strings(values: list[Any]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        text = _clean_text(value)
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(text)
    return deduped


def _focused_transcript_excerpt(
    transcript: str,
    *,
    anchor_terms: list[str] | None = None,
    max_chars: int = 4500,
) -> str:
    cleaned = _clean_text(transcript)
    if len(cleaned) <= max_chars:
        return cleaned

    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if len(lines) <= 1:
        return cleaned[:max_chars]

    normalized_terms = [
        _normalize_for_match(term)
        for term in (anchor_terms or [])
        if _normalize_for_match(term)
    ]
    selected_indices: set[int] = set()

    for index in range(min(3, len(lines))):
        selected_indices.add(index)
    for index in range(max(0, len(lines) - 3), len(lines)):
        selected_indices.add(index)

    scored_lines: list[tuple[int, int]] = []
    for index, line in enumerate(lines):
        normalized_line = _normalize_for_match(line)
        score = 0
        for term in normalized_terms:
            if term and term in normalized_line:
                score += 5
        if _decision_fragment_has_cue(line):
            score += 3
        if _action_text_has_commitment_cue(line):
            score += 3
        if "?" in line:
            score += 1
        if score > 0:
            scored_lines.append((score, index))

    for _, index in sorted(scored_lines, reverse=True):
        selected_indices.add(index)
        excerpt = "\n".join(lines[i] for i in sorted(selected_indices))
        if len(excerpt) >= max_chars:
            break

    ordered_lines = [lines[index] for index in sorted(selected_indices)]
    excerpt_lines: list[str] = []
    total_chars = 0
    for line in ordered_lines:
        projected = total_chars + len(line) + (1 if excerpt_lines else 0)
        if projected > max_chars:
            break
        excerpt_lines.append(line)
        total_chars = projected

    if not excerpt_lines:
        return cleaned[:max_chars]
    return "\n".join(excerpt_lines)


def _drop_empty(items: list[Any], field_name: str) -> list[Any]:
    return [item for item in items if getattr(item, field_name)]


def _filter_decisions(decisions: list[Decision]) -> list[Decision]:
    filtered: list[Decision] = []
    seen: set[str] = set()
    for decision in decisions:
        text = _normalize_space(decision.text)
        if not text:
            continue
        if not decision.evidence:
            continue
        if not _decision_has_decision_cue(decision):
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        decision.text = text
        filtered.append(decision)
    return filtered


def _filter_action_items(action_items: list[ActionItem]) -> list[ActionItem]:
    weak_starts = (
        "drive ",
        "improve ",
        "support ",
        "help ",
        "focus on ",
        "challenge ",
        "be ",
        "act as ",
    )
    filtered: list[ActionItem] = []
    seen: set[str] = set()

    for item in action_items:
        task = _normalize_space(item.task)
        if not task:
            continue
        task_lower = task.casefold()
        if item.owner is None and task_lower.startswith(weak_starts):
            continue
        if not item.evidence:
            continue
        if not _action_item_has_commitment_signal(item):
            continue
        key = f"{task.casefold()}|{(item.owner or '').casefold()}"
        if key in seen:
            continue
        seen.add(key)
        item.task = task
        filtered.append(item)

    return _collapse_action_item_variants(filtered)


def _filter_open_questions(
    open_questions: list[OpenQuestion], turns: list[dict[str, Any]]
) -> list[OpenQuestion]:
    weak_patterns = (
        "what specific steps",
        "how will success",
        "what does success look like",
        "should we",
    )
    filtered: list[OpenQuestion] = []
    seen: set[str] = set()

    for item in open_questions:
        question = _normalize_space(item.question)
        if not question:
            continue
        question_lower = question.casefold()
        if any(pattern in question_lower for pattern in weak_patterns) and not item.evidence:
            continue
        if any(pattern in question_lower for pattern in weak_patterns):
            continue
        if not item.evidence:
            continue
        if not _open_question_has_unresolved_signal(item, turns):
            continue
        key = question.casefold()
        if key in seen:
            continue
        seen.add(key)
        item.question = question
        filtered.append(item)

    return filtered


def _recover_open_questions_from_turns(
    open_questions: list[OpenQuestion], turns: list[dict[str, Any]]
) -> list[OpenQuestion]:
    recovered = list(open_questions)

    for index, turn in enumerate(turns):
        message = _clean_text(turn.get("message"))
        if not message:
            continue

        normalized = _normalize_for_match(message)
        if not _turn_contains_open_question_cue(normalized):
            continue

        candidate_text = _question_text_from_turn(message)
        if not candidate_text:
            continue

        if _list_contains_similar_question(recovered, candidate_text):
            continue

        if not _turn_or_followup_is_unresolved(turns, index):
            continue

        recovered.append(
            OpenQuestion(
                question=candidate_text,
                topic=None,
                owner=None,
                timestamp=_optional_text(turn.get("timestamp")),
                evidence=_format_turn_evidence(turn),
            )
        )

    return recovered


def _normalize_space(text: str) -> str:
    return " ".join(text.split())


def _normalize(text: str) -> str:
    return _normalize_for_match(_clean_text(text))


def _decision_has_decision_cue(decision: Decision) -> bool:
    decision_cues = (
        "agreed",
        "agree",
        "decided",
        "decide",
        "let s",
        "move forward",
        "proceed",
        "approve",
        "approved",
        "keep ",
        "we ll",
        "we will",
        "fast track",
        "go with",
        "choose",
        "chosen",
    )
    normalized = _normalize_for_match(f"{decision.text} {decision.evidence or ''}")
    return any(cue in normalized for cue in decision_cues)


def _open_question_has_unresolved_signal(
    item: OpenQuestion, turns: list[dict[str, Any]]
) -> bool:
    unresolved_cues = (
        "open question",
        "unresolved",
        "still open",
        "not yet",
        "pending",
        "need to confirm",
        "to be decided",
        "left open",
    )
    evidence_norm = _normalize_for_match(item.evidence or "")
    if any(cue in evidence_norm for cue in unresolved_cues):
        return True

    if not turns:
        return False

    matched_turn = _find_best_turn_match(item, turns, "question")
    if not matched_turn:
        return False

    matched_index = turns.index(matched_turn)
    window_turns = turns[matched_index : matched_index + 4]
    window_text = " ".join(
        _normalize_for_match(turn.get("message", "")) for turn in window_turns
    )
    return any(cue in window_text for cue in unresolved_cues)


def _turn_contains_open_question_cue(normalized_message: str) -> bool:
    cues = (
        "open question",
        "unresolved question",
        "still open",
        "leave that open",
        "leave this open",
        "remains open",
        "unresolved",
        "pending",
        "not yet answered",
        "need their answer",
    )
    return any(cue in normalized_message for cue in cues)


def _question_text_from_turn(message: str) -> str:
    text = _clean_text(message)
    lowered = text.casefold()
    extractors = (
        "one unresolved question is whether ",
        "the unresolved question is whether ",
        "an unresolved question is whether ",
        "open question is whether ",
        "question is whether ",
        "whether ",
    )
    for prefix in extractors:
        marker_index = lowered.find(prefix)
        if marker_index == -1:
            continue
        extracted = text[marker_index + len(prefix) :]
        extracted = extracted.strip().rstrip(".")
        if not extracted:
            continue
        if not extracted.casefold().startswith("whether "):
            extracted = f"Whether {extracted}"
        else:
            extracted = extracted[0].upper() + extracted[1:]
        return extracted.rstrip("?") + "?"

    if "?" in text:
        return text.strip()
    return ""


def _list_contains_similar_question(
    open_questions: list[OpenQuestion], candidate_text: str
) -> bool:
    candidate_norm = _normalize_for_match(candidate_text)
    for item in open_questions:
        existing_norm = _normalize_for_match(item.question)
        if not existing_norm:
            continue
        if candidate_norm == existing_norm:
            return True
        if difflib.SequenceMatcher(None, candidate_norm, existing_norm).ratio() >= 0.88:
            return True
    return False


def _turn_or_followup_is_unresolved(turns: list[dict[str, Any]], turn_index: int) -> bool:
    if not turns:
        return False
    current_turn_text = _normalize_for_match(turns[turn_index].get("message", ""))
    unresolved_cues = (
        "unresolved",
        "still open",
        "leave that open",
        "leave this open",
        "remains open",
        "pending",
        "need their answer",
        "not yet answered",
    )
    if any(cue in current_turn_text for cue in unresolved_cues):
        return True

    followup_window = turns[turn_index + 1 : turn_index + 4]
    for followup_turn in followup_window:
        followup_text = _normalize_for_match(followup_turn.get("message", ""))
        if any(cue in followup_text for cue in unresolved_cues):
            return True
    return False


def _format_turn_evidence(turn: dict[str, Any]) -> str:
    speaker = _clean_text(turn.get("speaker"))
    message = _clean_text(turn.get("message"))
    if speaker and message:
        return f'{speaker}: "{message}"'
    return message


def _recover_action_items_from_decisions(
    action_items: list[ActionItem], decisions: list[Decision]
) -> list[ActionItem]:
    recovered = list(action_items)
    seen: set[str] = set()

    for item in action_items:
        seen.add(_action_item_identity(item))

    for decision in decisions:
        derived = _action_item_from_decision(decision)
        if not derived:
            continue
        key = _action_item_identity(derived)
        if key in seen:
            continue
        seen.add(key)
        recovered.append(derived)

    return recovered


def _action_item_from_decision(decision: Decision) -> ActionItem | None:
    message = _extract_message_from_evidence(decision.evidence)
    if not message:
        return None

    sentences = _split_sentences(message)
    if len(sentences) < 2:
        return None

    for sentence in sentences[1:]:
        if not _sentence_looks_like_action_item(sentence):
            continue
        task = _sentence_to_action_task(sentence)
        if not task:
            continue
        if _texts_are_near_duplicates(task, decision.text):
            continue
        return ActionItem(
            task=task,
            owner=_owner_from_sentence(sentence, decision.evidence),
            status="open",
            due_date=None,
            timestamp=decision.timestamp,
            evidence=decision.evidence,
        )

    return None


def _action_item_identity(item: ActionItem) -> str:
    return "|".join(
        [
            _normalize_for_match(item.task or ""),
            _normalize_for_match(item.owner or ""),
            _normalize_for_match(item.timestamp or ""),
        ]
    )


def _extract_message_from_evidence(evidence: str | None) -> str:
    text = _clean_text(evidence)
    if not text:
        return ""
    fragments = _extract_quoted_fragments(text)
    if fragments:
        return fragments[0]
    return _strip_speaker_prefix(text)


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part.strip().strip('"') for part in parts if part.strip()]


def _sentence_looks_like_action_item(sentence: str) -> bool:
    return _action_text_has_commitment_cue(sentence)


def _sentence_to_action_task(sentence: str) -> str:
    task = sentence.strip().strip('"')
    replacements = (
        ("I'll ", ""),
        ("I will ", ""),
        ("We'll ", ""),
        ("We will ", ""),
        ("Let me ", ""),
    )
    for prefix, replacement in replacements:
        if task.startswith(prefix):
            task = replacement + task[len(prefix) :]
            break

    task = task.rstrip(".!?").strip()
    if not task:
        return ""
    return task[0].upper() + task[1:] + "."


def _owner_from_sentence(sentence: str, evidence: str | None) -> str | None:
    normalized = _normalize_for_match(sentence)
    if normalized.startswith("i ll ") or normalized.startswith("i will "):
        return _speaker_from_evidence(evidence)
    if normalized.startswith("let me "):
        return _speaker_from_evidence(evidence)
    return None


def _speaker_from_evidence(evidence: str | None) -> str | None:
    text = _clean_text(evidence)
    if ":" not in text:
        return None
    speaker = text.split(":", 1)[0].strip()
    return speaker or None


def _texts_are_near_duplicates(left: str, right: str) -> bool:
    left_norm = _normalize_for_match(left)
    right_norm = _normalize_for_match(right)
    if not left_norm or not right_norm:
        return False
    similarity = difflib.SequenceMatcher(None, left_norm, right_norm).ratio()
    return similarity >= 0.88


def _resolve_support_for_items(
    items: list[Any], turns: list[dict[str, Any]], text_field: str
) -> list[Any]:
    if not turns:
        return items

    resolved: list[Any] = []
    for item in items:
        match = _find_best_turn_match(item, turns, text_field)
        if not match:
            continue

        item.timestamp = match.get("timestamp") or item.timestamp
        item.evidence = f'{match.get("speaker")}: "{match.get("message")}"'

        if isinstance(item, ActionItem) and not item.owner:
            item.owner = _infer_action_item_owner(item, match)

        resolved.append(item)

    return resolved


def _find_best_turn_match(
    item: Any, turns: list[dict[str, Any]], text_field: str
) -> dict[str, Any] | None:
    fragments = _candidate_fragments(item, text_field)
    best_turn: dict[str, Any] | None = None
    best_score = 0.0
    expected_speaker = _speaker_from_evidence(getattr(item, "evidence", None))

    for fragment in fragments:
        for turn in turns:
            score = _match_score(fragment, turn.get("message", ""))
            score *= _anchor_alignment_factor(item, fragment, turn, expected_speaker=expected_speaker)
            if score > best_score:
                best_score = score
                best_turn = turn

    threshold = 0.7 if isinstance(item, Decision) else 0.55
    if best_score < threshold:
        return None
    return best_turn


def _candidate_fragments(item: Any, text_field: str) -> list[str]:
    fragments: list[str] = []
    primary_text = _clean_text(getattr(item, text_field, ""))
    evidence = _clean_text(getattr(item, "evidence", ""))

    if evidence:
        fragments.extend(_extract_quoted_fragments(evidence))
        fragments.append(_strip_speaker_prefix(evidence))
    if primary_text:
        fragments.append(primary_text)

    deduped: list[str] = []
    seen: set[str] = set()
    for fragment in fragments:
        cleaned = _normalize_space(fragment)
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(cleaned)
    return deduped


def _extract_quoted_fragments(text: str) -> list[str]:
    quoted = re.findall(r'"([^"]+)"', text)
    if quoted:
        return quoted
    return []


def _strip_speaker_prefix(text: str) -> str:
    if ":" not in text:
        return text
    return text.split(":", 1)[1].strip()


def _match_score(fragment: str, message: str) -> float:
    fragment_norm = _normalize_for_match(fragment)
    message_norm = _normalize_for_match(message)
    if not fragment_norm or not message_norm:
        return 0.0

    if fragment_norm in message_norm or message_norm in fragment_norm:
        ratio = min(len(fragment_norm), len(message_norm)) / max(
            len(fragment_norm), len(message_norm)
        )
        return max(0.8, ratio)

    fragment_tokens = set(fragment_norm.split())
    message_tokens = set(message_norm.split())
    if not fragment_tokens or not message_tokens:
        return 0.0

    overlap = len(fragment_tokens & message_tokens) / max(len(fragment_tokens), 1)
    sequence = difflib.SequenceMatcher(None, fragment_norm, message_norm).ratio()
    return max(overlap, sequence)


def _anchor_alignment_factor(
    item: Any,
    fragment: str,
    turn: dict[str, Any],
    *,
    expected_speaker: str | None,
) -> float:
    factor = 1.0
    turn_speaker = _clean_text(turn.get("speaker"))
    if expected_speaker and turn_speaker and expected_speaker.casefold() != turn_speaker.casefold():
        factor *= 0.25
    message = _clean_text(turn.get("message"))
    if isinstance(item, Decision) and _decision_fragment_has_cue(fragment) and not _turn_has_decision_cue(message):
        factor *= 0.25
    if isinstance(item, ActionItem) and _action_fragment_has_cue(fragment) and not _turn_has_action_cue(message):
        factor *= 0.35
    return factor


def _decision_fragment_has_cue(text: str) -> bool:
    return any(
        cue in _normalize_for_match(text)
        for cue in ("move forward", "let s", "we ll", "we will", "approve", "approved", "fast track", "go with")
    )


def _turn_has_decision_cue(text: str) -> bool:
    return _decision_fragment_has_cue(text)


def _action_fragment_has_cue(text: str) -> bool:
    return _action_text_has_commitment_cue(text)


def _turn_has_action_cue(text: str) -> bool:
    return _action_text_has_commitment_cue(text)


def _normalize_for_match(text: str) -> str:
    lowered = text.casefold()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return _normalize_space(cleaned)


def _infer_action_item_owner(
    item: ActionItem, matched_turn: dict[str, Any]
) -> str | None:
    message = _clean_text(matched_turn.get("message"))
    speaker = _optional_text(matched_turn.get("speaker"))
    if not message or not speaker:
        return None

    message_norm = _normalize_for_match(message)
    if message_norm.startswith("i ll ") or message_norm.startswith("i will "):
        return speaker
    if message_norm.startswith("let me "):
        return speaker
    if message_norm.startswith("i can ") or message_norm.startswith("we can "):
        return speaker
    return None


def _action_item_has_commitment_signal(item: ActionItem) -> bool:
    evidence_text = _extract_message_from_evidence(item.evidence)
    combined = " ".join(part for part in (item.task, evidence_text) if part)
    if not _action_text_has_commitment_cue(combined):
        return False
    evidence_norm = _normalize_for_match(evidence_text)
    if evidence_norm in {"and", "okay", "ok", "yep", "yeah"}:
        return False
    return True


def _collapse_action_item_variants(action_items: list[ActionItem]) -> list[ActionItem]:
    grouped: dict[str, list[ActionItem]] = {}
    for item in action_items:
        key = "|".join(
            [
                _normalize_for_match(item.evidence or ""),
                _normalize_for_match(item.timestamp or ""),
            ]
        )
        grouped.setdefault(key, []).append(item)

    collapsed: list[ActionItem] = []
    for group in grouped.values():
        if len(group) == 1:
            collapsed.extend(group)
            continue
        scored = sorted(
            (
                (_action_item_quality_score(item), item)
                for item in group
            ),
            key=lambda pair: pair[0],
            reverse=True,
        )
        best_score = scored[0][0]
        for score, item in scored:
            if score < best_score - 2:
                continue
            collapsed.append(item)
    return collapsed


def _action_item_quality_score(item: ActionItem) -> int:
    task_norm = _normalize_for_match(item.task or "")
    score = 0
    if item.owner:
        score += 3
    if task_norm and not re.search(r"\b(i|we|you|he|she|they)\b", task_norm):
        score += 2
    if task_norm and not re.search(r"\b(i ll|i will|we ll|we will|you ll|he ll|they ll)\b", task_norm):
        score += 2
    if re.search(r"\b(probably|maybe|might|could|should)\b", task_norm):
        score -= 3
    if re.search(r"\b(i ll|i will|we ll|we will|you ll|he ll|they ll)\b", task_norm):
        score -= 3
    if len(task_norm.split()) >= 4:
        score += 1
    return score


def _action_text_has_commitment_cue(text: str) -> bool:
    normalized = _normalize_for_match(text)
    if not normalized:
        return False
    sentence_starts = (
        "i ll ",
        "i will ",
        "we ll ",
        "we will ",
        "let me ",
        "please ",
        "have ",
        "ask ",
        "i can ",
        "we can ",
    )
    if normalized.startswith(sentence_starts):
        return True
    sentence_cues = (
        " i ll ",
        " i will ",
        " we ll ",
        " we will ",
        " let me ",
        " i can ",
        " we can ",
        " i ll make sure ",
        " i will make sure ",
        " we can probably ",
        " i can send ",
        " i will send ",
        " i ll send ",
        " i will email ",
        " i ll email ",
        " i will tell ",
        " i ll tell ",
        " i will have ",
        " i ll have ",
        " i will ask ",
        " i ll ask ",
        " reach out ",
        " follow up ",
        " fast track ",
        " get on that ",
    )
    padded = f" {normalized} "
    return any(cue in padded for cue in sentence_cues)

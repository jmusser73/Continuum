from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class MemorySchemaModel(BaseModel):
    def to_dict(self) -> dict[str, Any]:
        if hasattr(self, "model_dump"):
            return self.model_dump()
        return self.dict()


class SourceRef(MemorySchemaModel):
    meeting_id: str
    source_id: str | None = None
    source_type: str = "meeting"
    timestamp: str | None = None
    evidence: str | None = None


class TimelineEvent(MemorySchemaModel):
    kind: str
    text: str
    meeting_id: str
    timestamp: str | None = None
    evidence: str | None = None


class SupportingMeetingMemory(MemorySchemaModel):
    meeting_id: str
    source_id: str | None = None
    source_type: str = "meeting"
    inherited: bool = False
    topic_summary: str | None = None
    participants: list[str] = Field(default_factory=list)
    context_notes: list[str] = Field(default_factory=list)
    key_points: list[str] = Field(default_factory=list)
    decision_context: list[str] = Field(default_factory=list)
    relevant_decisions: list[str] = Field(default_factory=list)
    relevant_action_items: list[str] = Field(default_factory=list)
    relevant_open_questions: list[str] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)


class MemoryDecision(MemorySchemaModel):
    text: str
    status: str = "active"
    sources: list[SourceRef] = Field(default_factory=list)
    first_seen_in: str
    last_seen_in: str
    superseded_by: str | None = None
    resolved_in: str | None = None
    resolution_note: str | None = None


class MemoryActionItem(MemorySchemaModel):
    task: str
    owner: str | None = None
    status: str = "open"
    due_date: str | None = None
    sources: list[SourceRef] = Field(default_factory=list)
    first_seen_in: str
    last_seen_in: str
    resolved_in: str | None = None
    resolution_note: str | None = None


class MemoryOpenQuestion(MemorySchemaModel):
    question: str
    status: str = "open"
    owner: str | None = None
    sources: list[SourceRef] = Field(default_factory=list)
    first_seen_in: str
    last_seen_in: str
    resolved_in: str | None = None
    resolution_note: str | None = None


class RecentChange(MemorySchemaModel):
    kind: str
    text: str
    meeting_id: str
    timestamp: str | None = None


class MemoryIdentity(MemorySchemaModel):
    kind: str = "communication_thread"
    canonical_name: str
    role_hint: str | None = None
    source_signals: list[str] = Field(default_factory=list)
    provenance: str = "deterministic"
    confidence: str | None = None


class TopicMemory(MemorySchemaModel):
    topic_id: str | None = None
    topic: str
    identity: MemoryIdentity | None = None
    topic_role: str = "domain"
    memory_status: str = "active"
    parent_topic_id: str | None = None
    child_topic_ids: list[str] = Field(default_factory=list)
    related_topic_ids: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    background: str = ""
    current_state: str = ""
    change_highlights: list[str] = Field(default_factory=list)
    key_points: list[str] = Field(default_factory=list)
    decisions: list[MemoryDecision] = Field(default_factory=list)
    action_items: list[MemoryActionItem] = Field(default_factory=list)
    open_questions: list[MemoryOpenQuestion] = Field(default_factory=list)
    recent_changes: list[RecentChange] = Field(default_factory=list)
    timeline: list[TimelineEvent] = Field(default_factory=list)
    supporting_meetings: list[SupportingMeetingMemory] = Field(default_factory=list)
    participants: list[str] = Field(default_factory=list)
    source_meetings: list[str] = Field(default_factory=list)
    source_types: list[str] = Field(default_factory=lambda: ["meeting"])
    last_updated: str | None = None

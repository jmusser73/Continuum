from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SchemaModel(BaseModel):
    def to_dict(self) -> dict[str, Any]:
        if hasattr(self, "model_dump"):
            return self.model_dump()
        return self.dict()


class Topic(SchemaModel):
    name: str
    summary: str = ""


class Decision(SchemaModel):
    text: str
    topic: str | None = None
    status: str = "made"
    timestamp: str | None = None
    evidence: str | None = None
    resolution_note: str | None = None


class ActionItem(SchemaModel):
    task: str
    owner: str | None = None
    status: str = "open"
    due_date: str | None = None
    timestamp: str | None = None
    evidence: str | None = None
    resolution_note: str | None = None


class OpenQuestion(SchemaModel):
    question: str
    topic: str | None = None
    owner: str | None = None
    status: str = "open"
    timestamp: str | None = None
    evidence: str | None = None
    resolution_note: str | None = None


class Meeting(SchemaModel):
    summary: str = ""
    topics: list[Topic] = Field(default_factory=list)
    decisions: list[Decision] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    open_questions: list[OpenQuestion] = Field(default_factory=list)
    participants: list[str] = Field(default_factory=list)

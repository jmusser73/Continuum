from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class FactSchemaModel(BaseModel):
    def to_dict(self) -> dict[str, Any]:
        if hasattr(self, "model_dump"):
            return self.model_dump()
        return self.dict()


class FactSourceRef(FactSchemaModel):
    source_id: str
    source_type: str = "meeting"
    timestamp: str | None = None
    speaker: str | None = None
    evidence: str | None = None


class SourceDocument(FactSchemaModel):
    source_id: str
    source_type: str = "meeting"
    title: str | None = None
    summary: str = ""
    participants: list[str] = Field(default_factory=list)
    turn_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class SourceTurn(FactSchemaModel):
    turn_id: str
    source_id: str
    source_type: str = "meeting"
    ordinal: int
    timestamp: str | None = None
    speaker: str | None = None
    text: str


class ClaimFact(FactSchemaModel):
    fact_id: str
    source_id: str
    source_type: str = "meeting"
    claim_type: str
    text: str
    topic_hint: str | None = None
    status: str | None = None
    owner: str | None = None
    due_date: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_refs: list[FactSourceRef] = Field(default_factory=list)


class FactBundle(FactSchemaModel):
    source_document: SourceDocument
    turns: list[SourceTurn] = Field(default_factory=list)
    claims: list[ClaimFact] = Field(default_factory=list)


class ThreadView(FactSchemaModel):
    thread_id: str
    display_name: str
    thread_type: str
    provenance: str = "derived"
    source_ids: list[str] = Field(default_factory=list)
    claim_ids: list[str] = Field(default_factory=list)
    participants: list[str] = Field(default_factory=list)
    status_snapshot: dict[str, Any] = Field(default_factory=dict)
    current_claims: list[dict[str, Any]] = Field(default_factory=list)
    history: list[dict[str, Any]] = Field(default_factory=list)
    unresolved_claim_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

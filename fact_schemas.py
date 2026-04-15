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
    fragment_id: str | None = None
    timestamp: str | None = None
    speaker: str | None = None
    evidence: str | None = None
    source_url: str | None = None


class SourceDocument(FactSchemaModel):
    source_id: str
    source_type: str = "meeting"
    external_id: str | None = None
    workspace_id: str | None = None
    title: str | None = None
    summary: str = ""
    participants: list[str] = Field(default_factory=list)
    turn_count: int = 0
    created_at: str | None = None
    updated_at: str | None = None
    source_url: str | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    payload_schema_version: str = "1"
    typed_payload: dict[str, Any] = Field(default_factory=dict)
    content_hash: str | None = None
    status: str = "active"
    metadata: dict[str, Any] = Field(default_factory=dict)


class SourceTurn(FactSchemaModel):
    turn_id: str
    source_id: str
    source_type: str = "meeting"
    fragment_id: str | None = None
    ordinal: int
    timestamp: str | None = None
    speaker: str | None = None
    text: str
    source_url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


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

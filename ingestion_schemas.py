from __future__ import annotations

from typing import Any

from pydantic import Field

from fact_schemas import FactSchemaModel, SourceDocument


class IngestionConnectorState(FactSchemaModel):
    connector_name: str
    source_type: str
    workspace_id: str
    cursor: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class IngestionRun(FactSchemaModel):
    run_id: str
    connector_name: str
    source_type: str
    workspace_id: str
    stage: str
    status: str
    source_document_ids: list[str] = Field(default_factory=list)
    raw_artifact_ids: list[str] = Field(default_factory=list)
    attempt_count: int = 1
    retryable: bool = False
    error_class: str | None = None
    error_message: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RawArtifact(FactSchemaModel):
    artifact_id: str
    connector_name: str
    source_type: str
    workspace_id: str
    external_id: str
    source_url: str | None = None
    fetched_at: str | None = None
    content_hash: str
    payload_schema_version: str = "1"
    raw_payload: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SourceFragment(FactSchemaModel):
    fragment_id: str
    source_document_id: str
    source_type: str
    fragment_type: str
    ordinal: int
    external_id: str | None = None
    author: str | None = None
    timestamp: str | None = None
    text: str
    source_url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class NormalizedSource(FactSchemaModel):
    source_document: SourceDocument
    fragments: list[SourceFragment] = Field(default_factory=list)


class ExtractionResult(FactSchemaModel):
    source_document: SourceDocument
    fragments: list[SourceFragment] = Field(default_factory=list)
    transcript_text: str
    turns: list[dict[str, Any]] = Field(default_factory=list)
    extraction_profile: str
    metadata: dict[str, Any] = Field(default_factory=dict)

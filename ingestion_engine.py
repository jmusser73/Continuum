from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from derive_memory_views import derive_thread_views
from extractor import extract_meeting
from fact_builder import build_fact_bundle
from fact_schemas import FactBundle, SourceDocument, ThreadView
from ingestion_file_adapters import RawFileAdapter
from ingestion_schemas import (
    ExtractionResult,
    IngestionConnectorState,
    IngestionRun,
    NormalizedSource,
    RawArtifact,
    SourceFragment,
)
from llm_backend import LLMBackendError
from postgres_store import PostgresMemoryStore


class SourceConnector(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def source_type(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def workspace_id(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def list_changes(self, cursor: str | None, *, limit: int = 100) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def fetch_item(self, ref: str) -> RawArtifact:
        raise NotImplementedError

    def fetch_batch(self, cursor: str | None, *, limit: int = 100) -> tuple[list[RawArtifact], str | None]:
        refs = self.list_changes(cursor, limit=limit)
        artifacts = [self.fetch_item(ref) for ref in refs]
        next_cursor = refs[-1] if refs else cursor
        return artifacts, next_cursor


class SourceNormalizer(ABC):
    @property
    @abstractmethod
    def source_type(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def normalize(self, artifact: RawArtifact) -> NormalizedSource:
        raise NotImplementedError


class ExtractionProfile(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def supports(self, source_document: SourceDocument) -> bool:
        raise NotImplementedError

    @abstractmethod
    def extract(
        self,
        source_document: SourceDocument,
        fragments: list[SourceFragment],
    ) -> ExtractionResult:
        raise NotImplementedError


class DirectoryImportConnector(SourceConnector):
    def __init__(
        self,
        *,
        name: str,
        source_type: str,
        workspace_id: str,
        input_dir: str | Path,
    ) -> None:
        self._name = name
        self._source_type = source_type
        self._workspace_id = workspace_id
        self.input_dir = Path(input_dir)

    @property
    def name(self) -> str:
        return self._name

    @property
    def source_type(self) -> str:
        return self._source_type

    @property
    def workspace_id(self) -> str:
        return self._workspace_id

    def list_changes(self, cursor: str | None, *, limit: int = 100) -> list[str]:
        refs = sorted(str(path) for path in self.input_dir.glob("*.json") if path.is_file())
        if cursor:
            refs = [ref for ref in refs if ref > cursor]
        return refs[:limit]

    def fetch_item(self, ref: str) -> RawArtifact:
        path = Path(ref)
        payload = json.loads(path.read_text(encoding="utf-8"))
        external_id = str(payload.get("id") or path.stem)
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return RawArtifact(
            artifact_id=_stable_id("artifact", self.name, self.source_type, self.workspace_id, external_id, _content_hash(serialized)),
            connector_name=self.name,
            source_type=self.source_type,
            workspace_id=self.workspace_id,
            external_id=external_id,
            source_url=f"file://{path}",
            fetched_at=_iso_now(),
            content_hash=_content_hash(serialized),
            raw_payload=payload,
            metadata={"path": str(path)},
        )


class FileImportConnector(SourceConnector):
    def __init__(
        self,
        *,
        name: str,
        source_type: str,
        workspace_id: str,
        file_paths: list[str | Path],
        adapter: RawFileAdapter,
    ) -> None:
        self._name = name
        self._source_type = source_type
        self._workspace_id = workspace_id
        self.file_paths = [Path(path) for path in file_paths]
        self.adapter = adapter

    @property
    def name(self) -> str:
        return self._name

    @property
    def source_type(self) -> str:
        return self._source_type

    @property
    def workspace_id(self) -> str:
        return self._workspace_id

    def list_changes(self, cursor: str | None, *, limit: int = 100) -> list[str]:
        refs = sorted(str(path) for path in self.file_paths if path.is_file())
        return refs[:limit]

    def fetch_item(self, ref: str) -> RawArtifact:
        return self.adapter.build_artifact(
            connector_name=self.name,
            workspace_id=self.workspace_id,
            path=Path(ref),
        )


class TranscriptSourceNormalizer(SourceNormalizer):
    source_type = "meeting_transcript"

    def normalize(self, artifact: RawArtifact) -> NormalizedSource:
        payload = artifact.raw_payload
        conversation = payload.get("conversation") or []
        if not isinstance(conversation, list):
            raise ValueError("meeting_transcript payload must contain a conversation list")
        participants = _collect_people(str(item.get("speaker") or "") for item in conversation if isinstance(item, dict))
        title = str(payload.get("title") or payload.get("meeting_title") or artifact.external_id).strip() or artifact.external_id
        source_document = SourceDocument(
            source_id=_stable_id("source", artifact.connector_name, artifact.source_type, artifact.workspace_id, artifact.external_id),
            source_type=artifact.source_type,
            external_id=artifact.external_id,
            workspace_id=artifact.workspace_id,
            title=title,
            participants=participants,
            created_at=_optional_text(payload.get("created_at")),
            updated_at=_optional_text(payload.get("updated_at")),
            source_url=artifact.source_url,
            provenance={"connector_name": artifact.connector_name, "artifact_id": artifact.artifact_id},
            payload_schema_version=artifact.payload_schema_version,
            typed_payload=payload,
            content_hash=artifact.content_hash,
            status="active",
            metadata={"artifact_id": artifact.artifact_id},
        )
        fragments = [
            SourceFragment(
                fragment_id=_stable_id("fragment", source_document.source_id, str(index), str(item.get("timestamp") or ""), str(item.get("speaker") or ""), str(item.get("message") or "")),
                source_document_id=source_document.source_id,
                source_type=artifact.source_type,
                fragment_type="transcript_turn",
                ordinal=index,
                external_id=_optional_text(item.get("id")),
                author=_optional_text(item.get("speaker")),
                timestamp=_optional_text(item.get("timestamp")),
                text=str(item.get("message") or "").strip(),
                source_url=artifact.source_url,
                metadata={"raw_timestamp": item.get("timestamp")},
            )
            for index, item in enumerate(conversation)
            if isinstance(item, dict) and str(item.get("message") or "").strip()
        ]
        return NormalizedSource(source_document=source_document, fragments=fragments)


class SlackThreadNormalizer(SourceNormalizer):
    source_type = "slack_thread"

    def normalize(self, artifact: RawArtifact) -> NormalizedSource:
        payload = artifact.raw_payload
        messages = payload.get("messages") or payload.get("thread") or []
        if not isinstance(messages, list):
            raise ValueError("slack_thread payload must contain a messages list")
        channel_name = _clean_text(payload.get("channel_name") or payload.get("channel") or "Slack thread")
        thread_title = _clean_text(payload.get("title") or payload.get("thread_title") or channel_name or artifact.external_id)
        participants = _collect_people(
            _clean_text(item.get("user") or item.get("author") or item.get("speaker") or "")
            for item in messages
            if isinstance(item, dict)
        )
        source_document = SourceDocument(
            source_id=_stable_id("source", artifact.connector_name, artifact.source_type, artifact.workspace_id, artifact.external_id),
            source_type=artifact.source_type,
            external_id=artifact.external_id,
            workspace_id=artifact.workspace_id,
            title=thread_title,
            participants=participants,
            created_at=_optional_text(payload.get("created_at")),
            updated_at=_optional_text(payload.get("updated_at")),
            source_url=_optional_text(payload.get("thread_url") or artifact.source_url),
            provenance={"connector_name": artifact.connector_name, "artifact_id": artifact.artifact_id},
            payload_schema_version=artifact.payload_schema_version,
            typed_payload=payload,
            content_hash=artifact.content_hash,
            status="active",
            metadata={"artifact_id": artifact.artifact_id, "channel_name": channel_name},
        )
        fragments = []
        for index, item in enumerate(messages):
            if not isinstance(item, dict):
                continue
            text = _clean_text(item.get("text") or item.get("message"))
            if not text:
                continue
            author = _optional_text(item.get("user") or item.get("author") or item.get("speaker"))
            fragments.append(
                SourceFragment(
                    fragment_id=_stable_id("fragment", source_document.source_id, str(index), str(item.get("ts") or ""), str(author or ""), text),
                    source_document_id=source_document.source_id,
                    source_type=artifact.source_type,
                    fragment_type="slack_message",
                    ordinal=index,
                    external_id=_optional_text(item.get("id") or item.get("ts")),
                    author=author,
                    timestamp=_optional_text(item.get("ts") or item.get("timestamp")),
                    text=text,
                    source_url=_optional_text(item.get("permalink") or source_document.source_url),
                    metadata={"reactions": item.get("reactions") or []},
                )
            )
        return NormalizedSource(source_document=source_document, fragments=fragments)


class DocumentSourceNormalizer(SourceNormalizer):
    source_type = "doc"

    def normalize(self, artifact: RawArtifact) -> NormalizedSource:
        payload = artifact.raw_payload
        title = _clean_text(payload.get("title") or artifact.external_id)
        participants = _collect_people(payload.get("authors") or [])
        sections = payload.get("sections") or []
        if not sections and _clean_text(payload.get("content")):
            sections = [{"heading": title or "Document", "text": _clean_text(payload.get("content"))}]
        if not isinstance(sections, list):
            raise ValueError("doc payload must contain sections or content")
        source_document = SourceDocument(
            source_id=_stable_id("source", artifact.connector_name, artifact.source_type, artifact.workspace_id, artifact.external_id),
            source_type=artifact.source_type,
            external_id=artifact.external_id,
            workspace_id=artifact.workspace_id,
            title=title,
            participants=participants,
            created_at=_optional_text(payload.get("created_at")),
            updated_at=_optional_text(payload.get("updated_at")),
            source_url=_optional_text(payload.get("source_url") or artifact.source_url),
            provenance={"connector_name": artifact.connector_name, "artifact_id": artifact.artifact_id},
            payload_schema_version=artifact.payload_schema_version,
            typed_payload=payload,
            content_hash=artifact.content_hash,
            status="active",
            metadata={"artifact_id": artifact.artifact_id},
        )
        fragments = []
        for index, item in enumerate(sections):
            if not isinstance(item, dict):
                continue
            heading = _clean_text(item.get("heading") or item.get("title") or f"Section {index + 1}")
            text = _clean_text(item.get("text") or item.get("content"))
            if not text:
                continue
            fragments.append(
                SourceFragment(
                    fragment_id=_stable_id("fragment", source_document.source_id, str(index), heading, text),
                    source_document_id=source_document.source_id,
                    source_type=artifact.source_type,
                    fragment_type="doc_section",
                    ordinal=index,
                    external_id=_optional_text(item.get("id")),
                    author=_optional_text(item.get("author")),
                    text=f"{heading}: {text}" if heading else text,
                    source_url=_optional_text(item.get("source_url") or source_document.source_url),
                    metadata={"heading": heading},
                )
            )
        return NormalizedSource(source_document=source_document, fragments=fragments)


class TicketSourceNormalizer(SourceNormalizer):
    source_type = "ticket"

    def normalize(self, artifact: RawArtifact) -> NormalizedSource:
        payload = artifact.raw_payload
        title = _clean_text(payload.get("title") or artifact.external_id)
        participants = _collect_people(
            list(payload.get("participants") or [])
            + [_clean_text(payload.get("assignee"))]
            + [_clean_text(item.get("author")) for item in payload.get("comments") or [] if isinstance(item, dict)]
        )
        source_document = SourceDocument(
            source_id=_stable_id("source", artifact.connector_name, artifact.source_type, artifact.workspace_id, artifact.external_id),
            source_type=artifact.source_type,
            external_id=artifact.external_id,
            workspace_id=artifact.workspace_id,
            title=title,
            participants=participants,
            created_at=_optional_text(payload.get("created_at")),
            updated_at=_optional_text(payload.get("updated_at")),
            source_url=_optional_text(payload.get("source_url") or artifact.source_url),
            provenance={"connector_name": artifact.connector_name, "artifact_id": artifact.artifact_id},
            payload_schema_version=artifact.payload_schema_version,
            typed_payload=payload,
            content_hash=artifact.content_hash,
            status=_clean_text(payload.get("status") or "active"),
            metadata={"artifact_id": artifact.artifact_id, "assignee": _optional_text(payload.get("assignee"))},
        )
        fragments = _build_ticket_like_fragments(source_document, payload, artifact.source_type)
        return NormalizedSource(source_document=source_document, fragments=fragments)


class PullRequestSourceNormalizer(SourceNormalizer):
    source_type = "pull_request"

    def normalize(self, artifact: RawArtifact) -> NormalizedSource:
        payload = artifact.raw_payload
        title = _clean_text(payload.get("title") or artifact.external_id)
        participants = _collect_people(
            [_clean_text(payload.get("author"))]
            + [_clean_text(item.get("author")) for item in payload.get("comments") or [] if isinstance(item, dict)]
            + [_clean_text(item.get("author")) for item in payload.get("reviews") or [] if isinstance(item, dict)]
        )
        source_document = SourceDocument(
            source_id=_stable_id("source", artifact.connector_name, artifact.source_type, artifact.workspace_id, artifact.external_id),
            source_type=artifact.source_type,
            external_id=artifact.external_id,
            workspace_id=artifact.workspace_id,
            title=title,
            participants=participants,
            created_at=_optional_text(payload.get("created_at")),
            updated_at=_optional_text(payload.get("updated_at")),
            source_url=_optional_text(payload.get("source_url") or artifact.source_url),
            provenance={"connector_name": artifact.connector_name, "artifact_id": artifact.artifact_id},
            payload_schema_version=artifact.payload_schema_version,
            typed_payload=payload,
            content_hash=artifact.content_hash,
            status=_clean_text(payload.get("status") or "open"),
            metadata={"artifact_id": artifact.artifact_id, "number": payload.get("number")},
        )
        fragments = _build_pull_request_fragments(source_document, payload)
        return NormalizedSource(source_document=source_document, fragments=fragments)


class EmailSourceNormalizer(SourceNormalizer):
    source_type = "email"

    def normalize(self, artifact: RawArtifact) -> NormalizedSource:
        payload = artifact.raw_payload
        messages = payload.get("messages") or []
        title = _clean_text(payload.get("subject") or artifact.external_id)
        participants = _collect_people(
            [_clean_text(payload.get("sender"))]
            + list(payload.get("recipients") or [])
            + [_clean_text(item.get("sender")) for item in messages if isinstance(item, dict)]
        )
        source_document = SourceDocument(
            source_id=_stable_id("source", artifact.connector_name, artifact.source_type, artifact.workspace_id, artifact.external_id),
            source_type=artifact.source_type,
            external_id=artifact.external_id,
            workspace_id=artifact.workspace_id,
            title=title,
            participants=participants,
            created_at=_optional_text(payload.get("created_at")),
            updated_at=_optional_text(payload.get("updated_at")),
            source_url=_optional_text(payload.get("thread_url") or artifact.source_url),
            provenance={"connector_name": artifact.connector_name, "artifact_id": artifact.artifact_id},
            payload_schema_version=artifact.payload_schema_version,
            typed_payload=payload,
            content_hash=artifact.content_hash,
            status="active",
            metadata={"artifact_id": artifact.artifact_id},
        )
        fragments = []
        if messages:
            iterable = messages
        else:
            iterable = [
                {
                    "sender": payload.get("sender"),
                    "timestamp": payload.get("created_at"),
                    "body": payload.get("body"),
                    "permalink": payload.get("source_url") or artifact.source_url,
                }
            ]
        for index, item in enumerate(iterable):
            if not isinstance(item, dict):
                continue
            body = _clean_text(item.get("body") or item.get("text"))
            if not body:
                continue
            fragments.append(
                SourceFragment(
                    fragment_id=_stable_id("fragment", source_document.source_id, str(index), str(item.get("timestamp") or ""), str(item.get("sender") or ""), body),
                    source_document_id=source_document.source_id,
                    source_type=artifact.source_type,
                    fragment_type="email_message",
                    ordinal=index,
                    external_id=_optional_text(item.get("id") or item.get("message_id")),
                    author=_optional_text(item.get("sender")),
                    timestamp=_optional_text(item.get("timestamp")),
                    text=body,
                    source_url=_optional_text(item.get("permalink") or source_document.source_url),
                    metadata={"subject": title},
                )
            )
        return NormalizedSource(source_document=source_document, fragments=fragments)


class ConversationLikeProfile(ExtractionProfile):
    name = "conversation_like"

    def supports(self, source_document: SourceDocument) -> bool:
        return source_document.source_type in {"meeting_transcript", "slack_thread", "email"}

    def extract(self, source_document: SourceDocument, fragments: list[SourceFragment]) -> ExtractionResult:
        turns = []
        lines = []
        for fragment in fragments:
            speaker = fragment.author or "Unknown"
            prefix = f"[{fragment.timestamp}] " if fragment.timestamp else ""
            lines.append(f"{prefix}{speaker}: {fragment.text}")
            turns.append(
                {
                    "fragment_id": fragment.fragment_id,
                    "timestamp": fragment.timestamp,
                    "speaker": speaker,
                    "message": fragment.text,
                    "source_url": fragment.source_url,
                    "metadata": fragment.metadata,
                }
            )
        return ExtractionResult(
            source_document=source_document,
            fragments=fragments,
            transcript_text="\n".join(lines),
            turns=turns,
            extraction_profile=self.name,
            metadata={"fragment_count": len(fragments)},
        )


class DocumentLikeProfile(ExtractionProfile):
    name = "document_like"

    def supports(self, source_document: SourceDocument) -> bool:
        return source_document.source_type == "doc"

    def extract(self, source_document: SourceDocument, fragments: list[SourceFragment]) -> ExtractionResult:
        turns = []
        lines = []
        for fragment in fragments:
            lines.append(fragment.text)
            turns.append(
                {
                    "fragment_id": fragment.fragment_id,
                    "speaker": fragment.author or source_document.title or "Document",
                    "message": fragment.text,
                    "source_url": fragment.source_url,
                    "metadata": {"fragment_type": fragment.fragment_type, **fragment.metadata},
                }
            )
        return ExtractionResult(
            source_document=source_document,
            fragments=fragments,
            transcript_text="\n".join(lines),
            turns=turns,
            extraction_profile=self.name,
            metadata={"fragment_count": len(fragments)},
        )


class MixedWorkItemProfile(ExtractionProfile):
    name = "mixed_work_item"

    def supports(self, source_document: SourceDocument) -> bool:
        return source_document.source_type in {"ticket", "pull_request"}

    def extract(self, source_document: SourceDocument, fragments: list[SourceFragment]) -> ExtractionResult:
        turns = []
        lines = []
        header_parts = [source_document.title or source_document.source_id]
        assignee = _optional_text(source_document.metadata.get("assignee"))
        if assignee:
            header_parts.append(f"Assignee: {assignee}")
        if source_document.status:
            header_parts.append(f"Status: {source_document.status}")
        lines.append(" | ".join(header_parts))
        for fragment in fragments:
            prefix = f"{fragment.fragment_type.replace('_', ' ')}"
            author = fragment.author or "System"
            lines.append(f"{prefix} by {author}: {fragment.text}")
            turns.append(
                {
                    "fragment_id": fragment.fragment_id,
                    "timestamp": fragment.timestamp,
                    "speaker": author,
                    "message": f"{prefix}: {fragment.text}",
                    "source_url": fragment.source_url,
                    "metadata": {"fragment_type": fragment.fragment_type, **fragment.metadata},
                }
            )
        return ExtractionResult(
            source_document=source_document,
            fragments=fragments,
            transcript_text="\n".join(lines),
            turns=turns,
            extraction_profile=self.name,
            metadata={"fragment_count": len(fragments)},
        )


class IngestionOrchestrator:
    def __init__(
        self,
        *,
        store: PostgresMemoryStore,
        connectors: list[SourceConnector],
        normalizers: list[SourceNormalizer],
        extraction_profiles: list[ExtractionProfile] | None = None,
        max_retries: int = 2,
    ) -> None:
        self.store = store
        self.connectors = {connector.name: connector for connector in connectors}
        self.normalizers = {normalizer.source_type: normalizer for normalizer in normalizers}
        self.extraction_profiles = extraction_profiles or [
            ConversationLikeProfile(),
            DocumentLikeProfile(),
            MixedWorkItemProfile(),
        ]
        self.max_retries = max(1, max_retries)

    def run_connector(self, connector_name: str, *, limit: int = 100) -> dict[str, Any]:
        connector = self.connectors[connector_name]
        state = self.store.get_connector_state(
            connector_name=connector.name,
            source_type=connector.source_type,
            workspace_id=connector.workspace_id,
        ) or IngestionConnectorState(
            connector_name=connector.name,
            source_type=connector.source_type,
            workspace_id=connector.workspace_id,
        )
        fetched_artifacts, computed_cursor = self._run_stage(
            connector=connector,
            stage="fetch",
            source_document_ids=[],
            raw_artifact_ids=[],
            func=lambda: connector.fetch_batch(state.cursor, limit=limit),
            retryable=True,
        )
        touched_source_ids: list[str] = []
        changed_artifacts = 0
        unchanged_artifacts = 0
        for artifact in fetched_artifacts:
            raw_changed = self._run_stage(
                connector=connector,
                stage="fetch",
                source_document_ids=[],
                raw_artifact_ids=[artifact.artifact_id],
                func=lambda artifact=artifact: self.store.upsert_raw_artifact(artifact),
                retryable=False,
            )
            if not raw_changed:
                unchanged_artifacts += 1
                continue
            changed_artifacts += 1
            normalizer = self.normalizers.get(artifact.source_type)
            if normalizer is None:
                raise ValueError(f"No normalizer registered for source type {artifact.source_type}")
            normalized = self._run_stage(
                connector=connector,
                stage="normalize",
                source_document_ids=[],
                raw_artifact_ids=[artifact.artifact_id],
                func=lambda artifact=artifact, normalizer=normalizer: normalizer.normalize(artifact),
                retryable=False,
            )
            self.store.upsert_normalized_source(normalized)
            source_document_id = normalized.source_document.source_id
            touched_source_ids.append(source_document_id)
            profile = self._run_stage(
                connector=connector,
                stage="classify",
                source_document_ids=[source_document_id],
                raw_artifact_ids=[artifact.artifact_id],
                func=lambda normalized=normalized: self._select_profile(normalized.source_document),
                retryable=False,
            )
            extraction = self._run_stage(
                connector=connector,
                stage="extract",
                source_document_ids=[source_document_id],
                raw_artifact_ids=[artifact.artifact_id],
                func=lambda profile=profile, normalized=normalized: self._extract_structured_source(
                    profile,
                    normalized,
                ),
                retryable=True,
            )
            bundle = self._run_stage(
                connector=connector,
                stage="build_facts",
                source_document_ids=[source_document_id],
                raw_artifact_ids=[artifact.artifact_id],
                func=lambda extraction=extraction: self._build_bundle(extraction["meeting"], extraction["prepared"]),
                retryable=True,
            )
            self.store.upsert_fact_bundle(bundle)

        derived_views = self._run_stage(
            connector=connector,
            stage="derive_views",
            source_document_ids=touched_source_ids,
            raw_artifact_ids=[artifact.artifact_id for artifact in fetched_artifacts],
            func=lambda: self.rebuild_views_for_sources(touched_source_ids),
            retryable=False,
        )
        self._run_stage(
            connector=connector,
            stage="index",
            source_document_ids=touched_source_ids,
            raw_artifact_ids=[artifact.artifact_id for artifact in fetched_artifacts],
            func=lambda: {"skipped": True, "reason": "vector index integration not configured"},
            retryable=False,
        )
        state.cursor = computed_cursor or state.cursor
        self.store.upsert_connector_state(state)
        return {
            "connector_name": connector.name,
            "source_type": connector.source_type,
            "workspace_id": connector.workspace_id,
            "fetched_artifacts": len(fetched_artifacts),
            "changed_artifacts": changed_artifacts,
            "unchanged_artifacts": unchanged_artifacts,
            "touched_source_documents": len(set(touched_source_ids)),
            "derived_views": len(derived_views),
            "cursor": state.cursor,
        }

    def normalize_artifact(self, artifact_id: str) -> NormalizedSource:
        artifact = self.store.load_raw_artifact(artifact_id)
        if artifact is None:
            raise ValueError(f"Unknown raw artifact: {artifact_id}")
        normalizer = self.normalizers.get(artifact.source_type)
        if normalizer is None:
            raise ValueError(f"No normalizer registered for source type {artifact.source_type}")
        normalized = normalizer.normalize(artifact)
        self.store.upsert_normalized_source(normalized)
        return normalized

    def rebuild_sources(
        self,
        *,
        source_document_ids: list[str] | None = None,
        source_type: str | None = None,
    ) -> dict[str, Any]:
        documents = self.store.load_source_documents(
            source_type=source_type,
            source_document_ids=source_document_ids,
        )
        rebuilt: list[str] = []
        for document in documents:
            fragments = self.store.load_source_fragments(document.source_id)
            profile = self._select_profile(document)
            extraction = self._extract_structured_source(
                profile,
                NormalizedSource(source_document=document, fragments=fragments),
            )
            bundle = self._build_bundle(extraction["meeting"], extraction["prepared"])
            self.store.upsert_fact_bundle(bundle)
            rebuilt.append(document.source_id)
        derived_views = self.rebuild_views_for_sources(rebuilt)
        return {
            "rebuilt_sources": rebuilt,
            "derived_views": len(derived_views),
        }

    def rebuild_views_for_sources(self, source_ids: list[str]) -> list[ThreadView]:
        if not source_ids:
            return []
        prior_thread_ids = self.store.impacted_thread_ids(source_ids)
        all_bundles = self.store.load_fact_bundles()
        all_views = derive_thread_views(all_bundles)
        impacted_views = [
            view
            for view in all_views
            if set(view.source_ids) & set(source_ids) or view.thread_id in prior_thread_ids
        ]
        self.store.replace_thread_views_partial(
            impacted_views,
            source_ids=source_ids,
            prior_thread_ids=prior_thread_ids,
        )
        return impacted_views

    def _build_bundle(self, meeting: Any, extraction: ExtractionResult) -> FactBundle:
        bundle_metadata = dict(extraction.source_document.metadata)
        bundle_metadata["ingestion"] = {
            "extraction_profile": extraction.extraction_profile,
            **dict(extraction.metadata),
        }
        return build_fact_bundle(
            source_id=extraction.source_document.source_id,
            source_type=extraction.source_document.source_type,
            source_document=extraction.source_document,
            meeting=meeting,
            turns=extraction.turns,
            title=extraction.source_document.title,
            metadata=bundle_metadata,
        )

    def _extract_structured_source(
        self,
        profile: ExtractionProfile,
        normalized: NormalizedSource,
    ) -> dict[str, Any]:
        prepared = profile.extract(normalized.source_document, normalized.fragments)
        meeting = extract_meeting(
            prepared.transcript_text,
            turns=prepared.turns,
            participants=prepared.source_document.participants,
        )
        return {"prepared": prepared, "meeting": meeting}

    def _select_profile(self, source_document: SourceDocument) -> ExtractionProfile:
        for profile in self.extraction_profiles:
            if profile.supports(source_document):
                return profile
        raise ValueError(f"No extraction profile supports source type {source_document.source_type}")

    def _run_stage(
        self,
        *,
        connector: SourceConnector,
        stage: str,
        source_document_ids: list[str],
        raw_artifact_ids: list[str],
        func: Any,
        retryable: bool,
    ) -> Any:
        run_id = _stable_id("run", connector.name, connector.source_type, connector.workspace_id, stage, _iso_now(), ",".join(source_document_ids), ",".join(raw_artifact_ids))
        started_at = _iso_now()
        attempt = 0
        while True:
            attempt += 1
            try:
                result = func()
                self.store.record_ingestion_run(
                    IngestionRun(
                        run_id=run_id,
                        connector_name=connector.name,
                        source_type=connector.source_type,
                        workspace_id=connector.workspace_id,
                        stage=stage,
                        status="succeeded",
                        source_document_ids=source_document_ids,
                        raw_artifact_ids=raw_artifact_ids,
                        attempt_count=attempt,
                        retryable=retryable,
                        started_at=started_at,
                        finished_at=_iso_now(),
                        metadata={"retryable": retryable},
                    )
                )
                return result
            except Exception as exc:
                should_retry = retryable and attempt < self.max_retries and self._is_retryable_exception(exc)
                self.store.record_ingestion_run(
                    IngestionRun(
                        run_id=run_id,
                        connector_name=connector.name,
                        source_type=connector.source_type,
                        workspace_id=connector.workspace_id,
                        stage=stage,
                        status="failed" if not should_retry else "partial",
                        source_document_ids=source_document_ids,
                        raw_artifact_ids=raw_artifact_ids,
                        attempt_count=attempt,
                        retryable=should_retry,
                        error_class=exc.__class__.__name__,
                        error_message=str(exc),
                        started_at=started_at,
                        finished_at=_iso_now(),
                        metadata={"retryable": retryable},
                    )
                )
                if should_retry:
                    continue
                raise

    def _is_retryable_exception(self, exc: Exception) -> bool:
        return isinstance(exc, (TimeoutError, OSError, LLMBackendError))


def default_normalizers() -> list[SourceNormalizer]:
    return [
        TranscriptSourceNormalizer(),
        SlackThreadNormalizer(),
        DocumentSourceNormalizer(),
        TicketSourceNormalizer(),
        PullRequestSourceNormalizer(),
        EmailSourceNormalizer(),
    ]


def _build_ticket_like_fragments(
    source_document: SourceDocument,
    payload: dict[str, Any],
    source_type: str,
) -> list[SourceFragment]:
    fragments: list[SourceFragment] = []
    description = _clean_text(payload.get("description") or payload.get("body"))
    if description:
        fragments.append(
            SourceFragment(
                fragment_id=_stable_id("fragment", source_document.source_id, "description", description),
                source_document_id=source_document.source_id,
                source_type=source_type,
                fragment_type="work_item_description",
                ordinal=0,
                author=_optional_text(payload.get("author") or payload.get("reporter")),
                text=description,
                source_url=source_document.source_url,
                metadata={"status": payload.get("status"), "assignee": payload.get("assignee")},
            )
        )
    for index, item in enumerate(payload.get("comments") or [], start=1):
        if not isinstance(item, dict):
            continue
        text = _clean_text(item.get("text") or item.get("body"))
        if not text:
            continue
        fragments.append(
            SourceFragment(
                fragment_id=_stable_id("fragment", source_document.source_id, "comment", str(index), text),
                source_document_id=source_document.source_id,
                source_type=source_type,
                fragment_type="comment",
                ordinal=index,
                external_id=_optional_text(item.get("id")),
                author=_optional_text(item.get("author")),
                timestamp=_optional_text(item.get("timestamp")),
                text=text,
                source_url=_optional_text(item.get("source_url") or source_document.source_url),
                metadata={},
            )
        )
    return fragments


def _build_pull_request_fragments(
    source_document: SourceDocument,
    payload: dict[str, Any],
) -> list[SourceFragment]:
    fragments = _build_ticket_like_fragments(source_document, payload, "pull_request")
    ordinal = len(fragments)
    for review in payload.get("reviews") or []:
        if not isinstance(review, dict):
            continue
        text = _clean_text(review.get("summary") or review.get("body") or review.get("decision"))
        if not text:
            continue
        fragments.append(
            SourceFragment(
                fragment_id=_stable_id("fragment", source_document.source_id, "review", str(ordinal), text),
                source_document_id=source_document.source_id,
                source_type="pull_request",
                fragment_type="review",
                ordinal=ordinal,
                external_id=_optional_text(review.get("id")),
                author=_optional_text(review.get("author")),
                timestamp=_optional_text(review.get("timestamp")),
                text=text,
                source_url=_optional_text(review.get("source_url") or source_document.source_url),
                metadata={"decision": review.get("decision"), "linked_issue_refs": review.get("linked_issue_refs") or []},
            )
        )
        ordinal += 1
    return fragments


def _stable_id(*parts: str) -> str:
    payload = "||".join(_clean_text(part) for part in parts if _clean_text(part))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _content_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()


def _clean_text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _optional_text(value: Any) -> str | None:
    text = _clean_text(value)
    return text or None


def _collect_people(values: Any) -> list[str]:
    if values is None:
        values = []
    elif isinstance(values, str):
        values = [values]
    elif not isinstance(values, list):
        values = list(values)
    people: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = _canonicalize_person_label(_clean_text(value))
        key = text.casefold()
        if not text or key in seen:
            continue
        seen.add(key)
        people.append(text)
    return people


def _canonicalize_person_label(value: str) -> str:
    text = str(value or "").replace("\xa0", " ").strip()
    if not text:
        return ""
    text = text.strip("\"'")
    text = text.removeprefix("From: ").removeprefix("To: ").removeprefix("Cc: ").removeprefix("Bcc: ")
    text = text.strip("\"'")
    text = text.replace('" <', ' <').replace("' <", " <")
    text = text.replace('<"', '<').replace(">'", ">")
    return " ".join(text.split())


def _iso_now() -> str:
    return datetime.now(UTC).isoformat()

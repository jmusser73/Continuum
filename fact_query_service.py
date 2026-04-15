from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from fact_query import ask_fact_memory, list_threads, load_fact_bundles, load_thread_views
from ingestion_engine import IngestionOrchestrator, default_normalizers
from postgres_store import PostgresMemoryStore
from vector_index import load_vector_index


class FactQueryService:
    def __init__(
        self,
        *,
        views_dir: str | Path,
        fact_dir: str | Path,
        postgres_dsn: str | None = None,
        vector_index_dir: str | Path | None = None,
        default_query_mode: str | None = None,
    ) -> None:
        self.views_dir = Path(views_dir)
        self.fact_dir = Path(fact_dir)
        self.postgres_dsn = postgres_dsn or os.getenv("FACT_MEMORY_POSTGRES_DSN", "").strip() or None
        self.vector_index_dir = Path(vector_index_dir) if vector_index_dir else None
        self.default_query_mode = default_query_mode or os.getenv("FACT_QUERY_MODE", "exact")
        self.views = []
        self.bundles = []
        self.vector_index: dict[str, Any] | None = None
        self.store = PostgresMemoryStore(self.postgres_dsn) if self.postgres_dsn else None
        self._storage_revision: dict[str, Any] | None = None
        self.reload()

    def reload(self) -> dict[str, Any]:
        start = time.perf_counter()
        self.views = load_thread_views(self.views_dir, postgres_dsn=self.postgres_dsn)
        self.bundles = load_fact_bundles(self.fact_dir, postgres_dsn=self.postgres_dsn)
        self.vector_index = self._load_vector_index()
        self._storage_revision = self.store.current_storage_revision() if self.store else None
        reload_ms = (time.perf_counter() - start) * 1000.0
        return {
            "views": len(self.views),
            "bundles": len(self.bundles),
            "vector_loaded": bool(self.vector_index),
            "storage_backend": "postgres" if self.postgres_dsn else "files",
            "reload_ms": round(reload_ms, 3),
        }

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any]:
        command = str(request.get("command") or "").strip().lower()
        request_id = request.get("request_id")
        if command in {"ping", "list_sources", "get_source", "list_threads", "ask"}:
            self._refresh_if_storage_changed()
        if command == "ping":
            return self._response(
                request_id,
                {
                    "status": "ok",
                    "query_mode": self.default_query_mode,
                    "views": len(self.views),
                    "bundles": len(self.bundles),
                    "vector_loaded": bool(self.vector_index),
                },
            )
        if command == "reload":
            return self._response(request_id, {"status": "reloaded", **self.reload()})
        if command == "list_sources":
            return self._response(
                request_id,
                {
                    "sources": self._list_sources(
                        source_type=str(request.get("source_type") or "").strip() or None,
                    ),
                },
            )
        if command == "get_source":
            source_id = str(request.get("source_id") or "").strip()
            if not source_id:
                return self._response(request_id, error="`source_id` is required for `get_source`.")
            result = self._get_source(source_id)
            if result is None:
                return self._response(request_id, error=f"No source matched `{source_id}`.")
            return self._response(request_id, result)
        if command == "rebuild":
            if not self.store:
                return self._response(request_id, error="`rebuild` requires Postgres-backed storage.")
            source_type = str(request.get("source_type") or "").strip() or None
            source_document_ids = request.get("source_document_ids") or []
            if source_document_ids and not isinstance(source_document_ids, list):
                return self._response(request_id, error="`source_document_ids` must be an array when provided.")
            orchestrator = IngestionOrchestrator(
                store=self.store,
                connectors=[],
                normalizers=default_normalizers(),
            )
            result = orchestrator.rebuild_sources(
                source_document_ids=[str(item) for item in source_document_ids] or None,
                source_type=source_type,
            )
            reload_result = self.reload()
            return self._response(request_id, {"status": "rebuilt", **result, "reload": reload_result})
        if command == "ingestion_status":
            if not self.store:
                return self._response(request_id, error="`ingestion_status` requires Postgres-backed storage.")
            limit = int(request.get("limit") or 10)
            return self._response(request_id, {"runs": self.store.load_ingestion_runs(limit=limit)})
        if command == "list_threads":
            return self._response(
                request_id,
                {
                    "query_mode": self.default_query_mode,
                    "threads": list_threads(self.views),
                },
            )
        if command == "ask":
            question = str(request.get("question") or "").strip()
            if not question:
                return self._response(request_id, error="`question` is required for `ask`.")
            requested_mode = str(request.get("query_mode") or "").strip().lower() or None
            return self._response(
                request_id,
                self._run_query(question=question, query_mode=requested_mode),
            )
        if command == "shutdown":
            return self._response(request_id, {"status": "shutting_down", "shutdown": True})
        return self._response(request_id, error=f"Unknown command: {command or '<empty>'}")

    def _refresh_if_storage_changed(self) -> None:
        if not self.store:
            return
        current_revision = self.store.current_storage_revision()
        if current_revision == self._storage_revision:
            return
        self.reload()

    def serve_forever(self) -> None:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError as exc:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": f"Invalid JSON request: {exc}",
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                continue
            if not isinstance(request, dict):
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": "JSON request must be an object.",
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                continue
            response = self.handle_request(request)
            print(json.dumps(response, ensure_ascii=False), flush=True)
            if bool((response.get("result") or {}).get("shutdown")):
                return

    def _run_query(self, *, question: str, query_mode: str | None) -> dict[str, Any]:
        prior_mode = os.getenv("FACT_QUERY_MODE")
        os.environ["FACT_QUERY_MODE"] = query_mode or self.default_query_mode
        try:
            result = ask_fact_memory(
                self.views,
                question,
                bundles=self.bundles,
                vector_index=self.vector_index,
            )
            result["query_mode"] = os.getenv("FACT_QUERY_MODE", self.default_query_mode)
            return result
        finally:
            if prior_mode is None:
                os.environ.pop("FACT_QUERY_MODE", None)
            else:
                os.environ["FACT_QUERY_MODE"] = prior_mode

    def _load_vector_index(self) -> dict[str, Any] | None:
        if self.vector_index_dir is None:
            return None
        return load_vector_index(self.vector_index_dir)

    def _list_sources(self, *, source_type: str | None = None) -> list[dict[str, Any]]:
        if self.store:
            documents = self.store.load_source_documents(source_type=source_type)
            return [
                {
                    "source_id": document.source_id,
                    "source_type": document.source_type,
                    "title": document.title,
                    "workspace_id": document.workspace_id,
                    "updated_at": document.updated_at,
                    "status": document.status,
                    "participants": list(document.participants),
                    "source_url": document.source_url,
                }
                for document in documents
            ]
        bundles = self.bundles
        if source_type:
            bundles = [bundle for bundle in bundles if bundle.source_document.source_type == source_type]
        return [
            {
                "source_id": bundle.source_document.source_id,
                "source_type": bundle.source_document.source_type,
                "title": bundle.source_document.title,
                "participants": list(bundle.source_document.participants),
            }
            for bundle in bundles
        ]

    def _get_source(self, source_id: str) -> dict[str, Any] | None:
        if self.store:
            document = self.store.load_source_document(source_id)
            if document is None:
                return None
            fragments = [fragment.to_dict() for fragment in self.store.load_source_fragments(source_id)]
            bundle = next(
                (bundle for bundle in self.bundles if bundle.source_document.source_id == source_id),
                None,
            )
            return {
                "source_document": document.to_dict(),
                "fragments": fragments,
                "bundle": bundle.to_dict() if bundle else None,
            }
        bundle = next(
            (bundle for bundle in self.bundles if bundle.source_document.source_id == source_id),
            None,
        )
        if bundle is None:
            return None
        return {
            "source_document": bundle.source_document.to_dict(),
            "fragments": [turn.to_dict() for turn in bundle.turns],
            "bundle": bundle.to_dict(),
        }

    def _response(
        self,
        request_id: Any,
        result: dict[str, Any] | None = None,
        *,
        error: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"ok": error is None}
        if request_id is not None:
            payload["request_id"] = request_id
        if error is not None:
            payload["error"] = error
            return payload
        payload["result"] = result or {}
        return payload

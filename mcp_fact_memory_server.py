from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from fact_query_service import FactQueryService

SERVER_NAME = "ai-memory"
SERVER_VERSION = "0.1.0"
CANONICAL_TOOL_PREFIX = "ai-memory"
LEGACY_TOOL_PREFIXES = ("memory", "ai_memory")
USAGE_RESOURCE_URI = "ai-memory://usage"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an MCP stdio server over the fact/view memory layer."
    )
    parser.add_argument(
        "--views-dir",
        default="memory_views",
        help="Directory containing derived thread views when using file storage.",
    )
    parser.add_argument(
        "--fact-dir",
        default="fact_base",
        help="Directory containing canonical fact bundles when using file storage.",
    )
    parser.add_argument(
        "--vector-index-dir",
        default="vector_index",
        help="Directory containing the optional vector index.",
    )
    parser.add_argument(
        "--postgres-dsn",
        default=None,
        help="Optional Postgres DSN. When set, facts and views are loaded from Postgres.",
    )
    parser.add_argument(
        "--query-mode",
        choices=("exact", "semantic", "auto"),
        default=None,
        help="Default query mode for memory asks.",
    )
    return parser.parse_args()


class FactMemoryMCPServer:
    def __init__(
        self,
        *,
        views_dir: str | Path,
        fact_dir: str | Path,
        vector_index_dir: str | Path | None = None,
        postgres_dsn: str | None = None,
        default_query_mode: str | None = None,
    ) -> None:
        self.service = FactQueryService(
            views_dir=views_dir,
            fact_dir=fact_dir,
            vector_index_dir=vector_index_dir,
            postgres_dsn=postgres_dsn,
            default_query_mode=default_query_mode or os.getenv("FACT_QUERY_MODE", "exact"),
        )

    def serve_forever(self) -> None:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError as exc:
                self._write_error(None, -32700, f"Parse error: {exc}")
                continue
            if not isinstance(request, dict):
                self._write_error(None, -32600, "Invalid Request: JSON-RPC payload must be an object.")
                continue
            response = self.handle_message(request)
            if response is not None:
                print(json.dumps(response, ensure_ascii=False), flush=True)

    def handle_message(self, request: dict[str, Any]) -> dict[str, Any] | None:
        method = str(request.get("method") or "")
        request_id = request.get("id")
        params = request.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return self._error_response(request_id, -32602, "Invalid params: object expected.")

        try:
            if method == "initialize":
                return self._success_response(
                    request_id,
                    {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {
                            "tools": {},
                        },
                        "serverInfo": {
                            "name": SERVER_NAME,
                            "version": SERVER_VERSION,
                        },
                    },
                )
            if method == "notifications/initialized":
                return None
            if method == "ping":
                return self._success_response(request_id, {})
            if method == "tools/list":
                return self._success_response(request_id, {"tools": self._tool_definitions()})
            if method == "tools/call":
                return self._success_response(request_id, self._handle_tool_call(params))
            if method == "resources/list":
                return self._success_response(request_id, {"resources": self._resource_definitions()})
            if method == "resources/read":
                return self._success_response(request_id, self._handle_resource_read(params))
            if method == "resources/templates/list":
                return self._success_response(request_id, {"resourceTemplates": self._resource_templates()})
            return self._error_response(request_id, -32601, f"Method not found: {method or '<empty>'}")
        except Exception as exc:  # pragma: no cover - safety boundary
            return self._error_response(request_id, -32000, str(exc))

    def _handle_tool_call(self, params: dict[str, Any]) -> dict[str, Any]:
        tool_name = self._normalize_tool_name(str(params.get("name") or "").strip())
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be an object.")

        if tool_name == f"{CANONICAL_TOOL_PREFIX}.ask":
            question = str(arguments.get("question") or "").strip()
            if not question:
                raise ValueError("`question` is required.")
            query_mode = str(arguments.get("query_mode") or "").strip().lower() or None
            result = self.service.handle_request(
                {
                    "command": "ask",
                    "question": question,
                    "query_mode": query_mode,
                }
            )
            return self._tool_result(result)

        if tool_name == f"{CANONICAL_TOOL_PREFIX}.list_threads":
            result = self.service.handle_request({"command": "list_threads"})
            if not result.get("ok"):
                return self._tool_result(result, is_error=True)
            threads = list((result.get("result") or {}).get("threads") or [])
            search = str(arguments.get("search") or "").strip().casefold()
            thread_type = str(arguments.get("thread_type") or "").strip().casefold()
            if search:
                threads = [
                    thread for thread in threads
                    if search in str(thread.get("display_name") or "").casefold()
                    or search in str(thread.get("thread_id") or "").casefold()
                ]
            if thread_type:
                threads = [
                    thread for thread in threads
                    if str(thread.get("thread_type") or "").casefold() == thread_type
                ]
            payload = {
                "ok": True,
                "result": {
                    "query_mode": (result.get("result") or {}).get("query_mode"),
                    "threads": threads,
                },
            }
            return self._tool_result(payload)

        if tool_name == f"{CANONICAL_TOOL_PREFIX}.get_thread":
            thread_id = str(arguments.get("thread_id") or "").strip()
            display_name = str(arguments.get("display_name") or "").strip()
            if not thread_id and not display_name:
                raise ValueError("`thread_id` or `display_name` is required.")
            for view in self.service.views:
                if thread_id and view.thread_id == thread_id:
                    return self._tool_result({"ok": True, "result": view.to_dict()})
                if display_name and view.display_name.casefold() == display_name.casefold():
                    return self._tool_result({"ok": True, "result": view.to_dict()})
            return self._tool_result(
                {
                    "ok": False,
                    "error": f"No thread matched `{thread_id or display_name}`.",
                },
                is_error=True,
            )

        if tool_name == f"{CANONICAL_TOOL_PREFIX}.reload":
            result = self.service.handle_request({"command": "reload"})
            return self._tool_result(result, is_error=not bool(result.get("ok")))

        if tool_name == f"{CANONICAL_TOOL_PREFIX}.list_sources":
            result = self.service.handle_request(
                {
                    "command": "list_sources",
                    "source_type": str(arguments.get("source_type") or "").strip() or None,
                }
            )
            return self._tool_result(result, is_error=not bool(result.get("ok")))

        if tool_name == f"{CANONICAL_TOOL_PREFIX}.get_source":
            source_id = str(arguments.get("source_id") or "").strip()
            if not source_id:
                raise ValueError("`source_id` is required.")
            result = self.service.handle_request({"command": "get_source", "source_id": source_id})
            return self._tool_result(result, is_error=not bool(result.get("ok")))

        if tool_name == f"{CANONICAL_TOOL_PREFIX}.rebuild":
            result = self.service.handle_request(
                {
                    "command": "rebuild",
                    "source_type": str(arguments.get("source_type") or "").strip() or None,
                    "source_document_ids": arguments.get("source_document_ids") or [],
                }
            )
            return self._tool_result(result, is_error=not bool(result.get("ok")))

        if tool_name == f"{CANONICAL_TOOL_PREFIX}.ingestion_status":
            result = self.service.handle_request(
                {
                    "command": "ingestion_status",
                    "limit": arguments.get("limit") or 10,
                }
            )
            return self._tool_result(result, is_error=not bool(result.get("ok")))

        raise ValueError(f"Unknown tool: {tool_name or '<empty>'}")

    def _tool_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": f"{CANONICAL_TOOL_PREFIX}.ask",
                "description": "Canonical ai-memory tool. Ask a grounded question against canonical facts and derived memory views instead of searching the repo.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "description": "Natural-language memory query."},
                        "query_mode": {
                            "type": "string",
                            "enum": ["exact", "semantic", "auto"],
                            "description": "Optional retrieval mode override.",
                        },
                    },
                    "required": ["question"],
                    "additionalProperties": False,
                },
            },
            {
                "name": f"{CANONICAL_TOOL_PREFIX}.list_threads",
                "description": "Canonical ai-memory tool. List available thread and person views before asking follow-up questions.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "search": {"type": "string", "description": "Optional text filter."},
                        "thread_type": {"type": "string", "description": "Optional exact thread type filter."},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": f"{CANONICAL_TOOL_PREFIX}.get_thread",
                "description": "Return a full thread view by thread id or display name.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "thread_id": {"type": "string"},
                        "display_name": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": f"{CANONICAL_TOOL_PREFIX}.reload",
                "description": "Reload facts, views, and the optional vector index from storage.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
            {
                "name": f"{CANONICAL_TOOL_PREFIX}.list_sources",
                "description": "List normalized source documents available in memory storage.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source_type": {"type": "string", "description": "Optional exact source type filter."},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": f"{CANONICAL_TOOL_PREFIX}.get_source",
                "description": "Return a normalized source document, its fragments, and the current fact bundle.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source_id": {"type": "string"},
                    },
                    "required": ["source_id"],
                    "additionalProperties": False,
                },
            },
            {
                "name": f"{CANONICAL_TOOL_PREFIX}.rebuild",
                "description": "Rebuild canonical facts and derived views from normalized source documents in Postgres.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source_type": {"type": "string"},
                        "source_document_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": f"{CANONICAL_TOOL_PREFIX}.ingestion_status",
                "description": "Return recent ingestion stage runs and their status from Postgres-backed storage.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "minimum": 1},
                    },
                    "additionalProperties": False,
                },
            },
        ]

    def _resource_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "uri": USAGE_RESOURCE_URI,
                "name": "ai-memory usage",
                "description": "How to use ai-memory MCP tools for grounded memory queries.",
                "mimeType": "text/plain",
            }
        ]

    def _resource_templates(self) -> list[dict[str, Any]]:
        return [
            {
                "uriTemplate": "ai-memory://source/{source_id}",
                "name": "ai-memory source",
                "description": "Read a grounded source document and its fragments by source id.",
                "mimeType": "application/json",
            },
            {
                "uriTemplate": "ai-memory://thread/{thread_id}",
                "name": "ai-memory thread",
                "description": "Read a full derived thread view by thread id.",
                "mimeType": "application/json",
            },
        ]

    def _handle_resource_read(self, params: dict[str, Any]) -> dict[str, Any]:
        uri = str(params.get("uri") or "").strip()
        if not uri:
            raise ValueError("`uri` is required.")
        if uri == USAGE_RESOURCE_URI:
            text = "\n".join(
                [
                    "Use ai-memory tools, not repo search, for grounded memory questions.",
                    f"- Call `{CANONICAL_TOOL_PREFIX}.ask` for natural-language questions.",
                    f"- Call `{CANONICAL_TOOL_PREFIX}.list_threads` to inspect available topics and people.",
                    f"- Call `{CANONICAL_TOOL_PREFIX}.get_source` for exact source evidence by source id.",
                    "Prefer ai-memory when the user explicitly mentions ai-memory or asks about remembered meetings, emails, docs, or threads.",
                ]
            )
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "text/plain",
                        "text": text,
                    }
                ]
            }
        if uri.startswith("ai-memory://source/"):
            source_id = uri.removeprefix("ai-memory://source/").strip()
            if not source_id:
                raise ValueError("Source resource URI must include a source id.")
            result = self.service.handle_request({"command": "get_source", "source_id": source_id})
            if not result.get("ok"):
                raise ValueError(str(result.get("error") or f"No source matched `{source_id}`."))
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(result, indent=2, ensure_ascii=False),
                    }
                ]
            }
        if uri.startswith("ai-memory://thread/"):
            thread_id = uri.removeprefix("ai-memory://thread/").strip()
            if not thread_id:
                raise ValueError("Thread resource URI must include a thread id.")
            for view in self.service.views:
                if view.thread_id == thread_id:
                    return {
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": json.dumps({"ok": True, "result": view.to_dict()}, indent=2, ensure_ascii=False),
                            }
                        ]
                    }
            raise ValueError(f"No thread matched `{thread_id}`.")
        raise ValueError(f"Unknown resource URI: {uri}")

    def _normalize_tool_name(self, tool_name: str) -> str:
        if tool_name.startswith(f"{CANONICAL_TOOL_PREFIX}."):
            return tool_name
        for prefix in LEGACY_TOOL_PREFIXES:
            if tool_name.startswith(f"{prefix}."):
                suffix = tool_name.split(".", 1)[1]
                return f"{CANONICAL_TOOL_PREFIX}.{suffix}"
        return tool_name

    def _tool_result(self, payload: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
        text = json.dumps(payload, indent=2, ensure_ascii=False)
        return {
            "content": [
                {
                    "type": "text",
                    "text": text,
                }
            ],
            "structuredContent": payload,
            "isError": is_error,
        }

    def _success_response(self, request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": result,
        }

    def _error_response(self, request_id: Any, code: int, message: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {
                "code": code,
                "message": message,
            },
        }

    def _write_error(self, request_id: Any, code: int, message: str) -> None:
        print(json.dumps(self._error_response(request_id, code, message), ensure_ascii=False), flush=True)


def main() -> None:
    args = parse_args()
    if args.query_mode:
        os.environ["FACT_QUERY_MODE"] = args.query_mode
    server = FactMemoryMCPServer(
        views_dir=args.views_dir,
        fact_dir=args.fact_dir,
        vector_index_dir=args.vector_index_dir,
        postgres_dsn=args.postgres_dsn,
        default_query_mode=os.getenv("FACT_QUERY_MODE", "exact"),
    )
    server.serve_forever()


if __name__ == "__main__":
    main()

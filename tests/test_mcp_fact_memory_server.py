from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from mcp_fact_memory_server import FactMemoryMCPServer


class MCPFactMemoryServerTests(unittest.TestCase):
    def test_initialize_returns_server_capabilities(self) -> None:
        with patch("mcp_fact_memory_server.FactQueryService") as service_cls:
            service_cls.return_value = Mock()
            server = FactMemoryMCPServer(views_dir="memory_views", fact_dir="fact_base")

        response = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {},
            }
        )

        self.assertEqual("2.0", response["jsonrpc"])
        self.assertEqual(1, response["id"])
        self.assertEqual("ai-memory", response["result"]["serverInfo"]["name"])
        self.assertIn("tools", response["result"]["capabilities"])

    def test_tools_list_exposes_memory_tools(self) -> None:
        with patch("mcp_fact_memory_server.FactQueryService") as service_cls:
            service_cls.return_value = Mock()
            server = FactMemoryMCPServer(views_dir="memory_views", fact_dir="fact_base")

        response = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": {},
            }
        )

        tool_names = [tool["name"] for tool in response["result"]["tools"]]
        self.assertIn("ai-memory.ask", tool_names)
        self.assertIn("ai-memory.list_threads", tool_names)
        self.assertIn("ai-memory.get_thread", tool_names)
        self.assertIn("ai-memory.reload", tool_names)
        self.assertIn("ai-memory.list_sources", tool_names)
        self.assertIn("ai-memory.get_source", tool_names)
        self.assertIn("ai-memory.rebuild", tool_names)
        self.assertIn("ai-memory.ingestion_status", tool_names)

    def test_memory_ask_calls_underlying_query_service(self) -> None:
        service = Mock()
        service.handle_request.return_value = {
            "ok": True,
            "result": {
                "answer": "Project A: Feature A will use the rollout flag.",
                "retrieval_path": "exact_thread",
            },
        }
        with patch("mcp_fact_memory_server.FactQueryService", return_value=service):
            server = FactMemoryMCPServer(views_dir="memory_views", fact_dir="fact_base")

        response = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "ai-memory.ask",
                    "arguments": {
                        "question": "How are we implementing Feature A for Project A?",
                        "query_mode": "auto",
                    },
                },
            }
        )

        service.handle_request.assert_called_once_with(
            {
                "command": "ask",
                "question": "How are we implementing Feature A for Project A?",
                "query_mode": "auto",
            }
        )
        self.assertFalse(response["result"]["isError"])
        self.assertEqual(
            "Project A: Feature A will use the rollout flag.",
            response["result"]["structuredContent"]["result"]["answer"],
        )

    def test_memory_get_source_calls_underlying_query_service(self) -> None:
        service = Mock()
        service.handle_request.return_value = {
            "ok": True,
            "result": {
                "source_document": {"source_id": "src-1", "source_type": "doc", "title": "Project A Plan"},
                "fragments": [{"fragment_id": "frag-1", "text": "Implementation: use a rollout flag."}],
                "bundle": None,
            },
        }
        with patch("mcp_fact_memory_server.FactQueryService", return_value=service):
            server = FactMemoryMCPServer(views_dir="memory_views", fact_dir="fact_base")

        response = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "ai-memory.get_source",
                    "arguments": {"source_id": "src-1"},
                },
            }
        )

        service.handle_request.assert_called_once_with({"command": "get_source", "source_id": "src-1"})
        self.assertFalse(response["result"]["isError"])
        self.assertEqual("src-1", response["result"]["structuredContent"]["result"]["source_document"]["source_id"])

    def test_memory_rebuild_calls_underlying_query_service(self) -> None:
        service = Mock()
        service.handle_request.return_value = {
            "ok": True,
            "result": {"status": "rebuilt", "rebuilt_sources": ["src-1"]},
        }
        with patch("mcp_fact_memory_server.FactQueryService", return_value=service):
            server = FactMemoryMCPServer(views_dir="memory_views", fact_dir="fact_base")

        response = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "ai-memory.rebuild",
                    "arguments": {"source_document_ids": ["src-1"]},
                },
            }
        )

        service.handle_request.assert_called_once_with(
            {"command": "rebuild", "source_type": None, "source_document_ids": ["src-1"]}
        )
        self.assertFalse(response["result"]["isError"])

    def test_resources_list_and_templates_expose_usage_and_uri_patterns(self) -> None:
        with patch("mcp_fact_memory_server.FactQueryService") as service_cls:
            service_cls.return_value = Mock()
            server = FactMemoryMCPServer(views_dir="memory_views", fact_dir="fact_base")

        resources = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "resources/list",
                "params": {},
            }
        )
        templates = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "resources/templates/list",
                "params": {},
            }
        )

        self.assertEqual("ai-memory://usage", resources["result"]["resources"][0]["uri"])
        template_uris = [item["uriTemplate"] for item in templates["result"]["resourceTemplates"]]
        self.assertIn("ai-memory://source/{source_id}", template_uris)
        self.assertIn("ai-memory://thread/{thread_id}", template_uris)

    def test_resources_read_usage_returns_guidance(self) -> None:
        with patch("mcp_fact_memory_server.FactQueryService") as service_cls:
            service_cls.return_value = Mock()
            server = FactMemoryMCPServer(views_dir="memory_views", fact_dir="fact_base")

        response = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "resources/read",
                "params": {"uri": "ai-memory://usage"},
            }
        )

        text = response["result"]["contents"][0]["text"]
        self.assertIn("Use ai-memory tools", text)
        self.assertIn("ai-memory.ask", text)

    def test_legacy_memory_tool_alias_still_works(self) -> None:
        service = Mock()
        service.handle_request.return_value = {
            "ok": True,
            "result": {
                "answer": "Shield Base is a compliance automation platform.",
            },
        }
        with patch("mcp_fact_memory_server.FactQueryService", return_value=service):
            server = FactMemoryMCPServer(views_dir="memory_views", fact_dir="fact_base")

        response = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "memory.ask",
                    "arguments": {"question": "What is Shield Base?"},
                },
            }
        )

        self.assertFalse(response["result"]["isError"])
        service.handle_request.assert_called_once()


if __name__ == "__main__":
    unittest.main()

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
        self.assertEqual("ai-knowledge-base-memory", response["result"]["serverInfo"]["name"])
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
        self.assertIn("memory.ask", tool_names)
        self.assertIn("memory.list_threads", tool_names)
        self.assertIn("memory.get_thread", tool_names)
        self.assertIn("memory.reload", tool_names)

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
                    "name": "memory.ask",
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


if __name__ == "__main__":
    unittest.main()

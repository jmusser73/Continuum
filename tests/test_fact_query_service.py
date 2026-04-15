from __future__ import annotations

import unittest
from unittest.mock import patch

from fact_query_service import FactQueryService


class FakeStore:
    def __init__(self) -> None:
        self.revision = {
            "fact_updated_at": "2026-04-14T10:00:00+00:00",
            "view_updated_at": "2026-04-14T10:00:00+00:00",
            "fact_count": 1,
            "view_count": 1,
        }

    def current_storage_revision(self) -> dict[str, object]:
        return dict(self.revision)


class FactQueryServiceTests(unittest.TestCase):
    def test_postgres_backed_ask_auto_reloads_when_storage_changes(self) -> None:
        store = FakeStore()
        views_by_call = [["old-view"], ["new-view"]]
        bundles_by_call = [["old-bundle"], ["new-bundle"]]

        def fake_load_thread_views(*args, **kwargs):
            return views_by_call.pop(0)

        def fake_load_fact_bundles(*args, **kwargs):
            return bundles_by_call.pop(0)

        captured = {}

        def fake_ask(views, question, *, bundles=None, vector_index=None):
            captured["views"] = views
            captured["bundles"] = bundles
            captured["question"] = question
            return {"answer": "ok", "retrieval_path": "exact_thread"}

        with (
            patch("fact_query_service.PostgresMemoryStore", return_value=store),
            patch("fact_query_service.load_thread_views", side_effect=fake_load_thread_views),
            patch("fact_query_service.load_fact_bundles", side_effect=fake_load_fact_bundles),
            patch("fact_query_service.ask_fact_memory", side_effect=fake_ask),
        ):
            service = FactQueryService(
                views_dir="memory_views",
                fact_dir="fact_base",
                postgres_dsn="postgresql://example",
            )
            store.revision["fact_updated_at"] = "2026-04-14T10:05:00+00:00"
            store.revision["view_updated_at"] = "2026-04-14T10:05:00+00:00"
            response = service.handle_request({"command": "ask", "question": "What changed?"})

        self.assertTrue(response["ok"])
        self.assertEqual(["new-view"], captured["views"])
        self.assertEqual(["new-bundle"], captured["bundles"])
        self.assertEqual("What changed?", captured["question"])

    def test_postgres_backed_get_source_auto_reloads_bundle_when_storage_changes(self) -> None:
        store = FakeStore()

        class FakeDocument:
            def to_dict(self):
                return {"source_id": "src-1"}

        class FakeFragment:
            def to_dict(self):
                return {"fragment_id": "frag-1"}

        class FakeBundle:
            def __init__(self, source_id: str) -> None:
                self.source_document = type("Source", (), {"source_id": source_id})()

            def to_dict(self):
                return {"source_id": self.source_document.source_id}

        store.load_source_document = lambda source_id: FakeDocument()
        store.load_source_fragments = lambda source_id: [FakeFragment()]

        bundles_by_call = [[FakeBundle("src-0")], [FakeBundle("src-1")]]

        with (
            patch("fact_query_service.PostgresMemoryStore", return_value=store),
            patch("fact_query_service.load_thread_views", return_value=[]),
            patch("fact_query_service.load_fact_bundles", side_effect=lambda *args, **kwargs: bundles_by_call.pop(0)),
        ):
            service = FactQueryService(
                views_dir="memory_views",
                fact_dir="fact_base",
                postgres_dsn="postgresql://example",
            )
            store.revision["fact_updated_at"] = "2026-04-14T10:05:00+00:00"
            response = service.handle_request({"command": "get_source", "source_id": "src-1"})

        self.assertTrue(response["ok"])
        self.assertEqual(
            {"source_id": "src-1"},
            response["result"]["bundle"],
        )


if __name__ == "__main__":
    unittest.main()

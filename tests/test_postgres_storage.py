from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from fact_query import load_fact_bundles, load_thread_views
from fact_query_service import FactQueryService
from fact_schemas import FactBundle, SourceDocument, ThreadView


class PostgresStorageIntegrationTests(unittest.TestCase):
    def test_load_thread_views_prefers_postgres_when_dsn_is_provided(self) -> None:
        expected = [
            ThreadView(
                thread_id="thread-1",
                display_name="Project A",
                thread_type="explicit_topic",
            )
        ]
        store = Mock()
        store.load_thread_views.return_value = expected

        with patch("fact_query.PostgresMemoryStore", return_value=store) as store_cls:
            result = load_thread_views(postgres_dsn="postgresql://memory")

        store_cls.assert_called_once_with("postgresql://memory")
        store.load_thread_views.assert_called_once_with()
        self.assertEqual(expected, result)

    def test_load_fact_bundles_prefers_postgres_when_dsn_is_provided(self) -> None:
        expected = [
            FactBundle(
                source_document=SourceDocument(source_id="source-1"),
            )
        ]
        store = Mock()
        store.load_fact_bundles.return_value = expected

        with patch("fact_query.PostgresMemoryStore", return_value=store) as store_cls:
            result = load_fact_bundles(postgres_dsn="postgresql://memory")

        store_cls.assert_called_once_with("postgresql://memory")
        store.load_fact_bundles.assert_called_once_with()
        self.assertEqual(expected, result)

    def test_query_service_reload_reads_from_postgres_when_configured(self) -> None:
        store = Mock()
        store.load_thread_views.return_value = [
            ThreadView(thread_id="thread-1", display_name="Feature A", thread_type="explicit_topic")
        ]
        store.load_fact_bundles.return_value = [
            FactBundle(source_document=SourceDocument(source_id="source-1"))
        ]

        with patch("fact_query_service.load_vector_index", return_value=None):
            with patch("fact_query_service.load_thread_views", return_value=store.load_thread_views()) as load_views:
                with patch("fact_query_service.load_fact_bundles", return_value=store.load_fact_bundles()) as load_bundles:
                    service = FactQueryService(
                        views_dir="memory_views",
                        fact_dir="fact_base",
                        postgres_dsn="postgresql://memory",
                    )

        self.assertEqual(1, len(service.views))
        self.assertEqual(1, len(service.bundles))
        load_views.assert_called_with(service.views_dir, postgres_dsn="postgresql://memory")
        load_bundles.assert_called_with(service.fact_dir, postgres_dsn="postgresql://memory")


if __name__ == "__main__":
    unittest.main()

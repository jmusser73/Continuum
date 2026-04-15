from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ingestion_engine import DirectoryImportConnector, FileImportConnector, IngestionOrchestrator, default_normalizers
from ingestion_file_adapters import select_file_adapter
from postgres_store import PostgresMemoryStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest raw communication artifacts into canonical sources, facts, and views."
    )
    parser.add_argument(
        "--postgres-dsn",
        default=None,
        help="Optional Postgres DSN. Defaults to FACT_MEMORY_POSTGRES_DSN.",
    )
    parser.add_argument(
        "--workspace-id",
        default="default",
        help="Workspace identifier for single-user or future multi-workspace isolation.",
    )
    parser.add_argument(
        "--init-postgres",
        action="store_true",
        help="Create Postgres tables before ingesting.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run a connector pipeline.")
    run_parser.add_argument("connector", help="Connector name.")
    run_parser.add_argument(
        "--source-type",
        required=True,
        choices=("meeting_transcript", "slack_thread", "doc", "ticket", "pull_request", "email"),
        help="Source type handled by the connector.",
    )
    run_parser.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing raw JSON artifacts for the connector.",
    )
    run_parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Maximum number of changed artifacts to process.",
    )

    normalize_parser = subparsers.add_parser("normalize", help="Normalize a single raw artifact already stored in Postgres.")
    normalize_parser.add_argument("artifact_id", help="Raw artifact id.")

    file_parser = subparsers.add_parser("ingest-file", help="Ingest one raw file through a source-type-aware file adapter.")
    file_parser.add_argument(
        "--source-type",
        required=True,
        choices=("meeting_transcript", "slack_thread", "doc", "ticket", "pull_request", "email"),
        help="Ingestion type used to select the raw file adapter.",
    )
    file_parser.add_argument(
        "--file",
        required=True,
        help="Path to a raw file for the chosen source type.",
    )
    file_parser.add_argument(
        "--connector-name",
        default="local-file",
        help="Logical connector name recorded in ingestion provenance.",
    )

    rebuild_parser = subparsers.add_parser("rebuild", help="Rebuild facts/views from normalized source documents.")
    rebuild_parser.add_argument(
        "--source-document-id",
        action="append",
        default=[],
        help="Specific source document id to rebuild. Can be provided multiple times.",
    )
    rebuild_parser.add_argument(
        "--source-type",
        choices=("meeting_transcript", "slack_thread", "doc", "ticket", "pull_request", "email"),
        help="Rebuild all normalized documents of a given source type.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    postgres_dsn = args.postgres_dsn or os.getenv("FACT_MEMORY_POSTGRES_DSN", "").strip() or None
    if not postgres_dsn:
        raise SystemExit("Provide --postgres-dsn or set FACT_MEMORY_POSTGRES_DSN.")
    store = PostgresMemoryStore(postgres_dsn)
    if args.init_postgres:
        store.ensure_schema()

    orchestrator = IngestionOrchestrator(
        store=store,
        connectors=[],
        normalizers=default_normalizers(),
    )

    if args.command == "normalize":
        normalized = orchestrator.normalize_artifact(args.artifact_id)
        print(json.dumps(normalized.to_dict(), indent=2, ensure_ascii=False))
        return

    if args.command == "ingest-file":
        path = Path(args.file).expanduser().resolve()
        if not path.is_file():
            raise SystemExit(f"Raw file not found: {path}")
        adapter = select_file_adapter(args.source_type, path)
        connector = FileImportConnector(
            name=args.connector_name,
            source_type=args.source_type,
            workspace_id=args.workspace_id,
            file_paths=[path],
            adapter=adapter,
        )
        orchestrator = IngestionOrchestrator(
            store=store,
            connectors=[connector],
            normalizers=default_normalizers(),
        )
        result = orchestrator.run_connector(connector.name, limit=1)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    if args.command == "rebuild":
        result = orchestrator.rebuild_sources(
            source_document_ids=args.source_document_id or None,
            source_type=args.source_type,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    connector = DirectoryImportConnector(
        name=args.connector,
        source_type=args.source_type,
        workspace_id=args.workspace_id,
        input_dir=Path(args.input_dir),
    )
    orchestrator = IngestionOrchestrator(
        store=store,
        connectors=[connector],
        normalizers=default_normalizers(),
    )
    result = orchestrator.run_connector(args.connector, limit=args.limit)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import os

from fact_query_service import FactQueryService
from fact_query import ask_fact_memory, list_threads, load_fact_bundles, load_thread_views
from vector_index import load_vector_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query conservative thread views derived from canonical fact bundles."
    )
    parser.add_argument(
        "--views-dir",
        default="memory_views",
        help="Directory containing derived thread views.",
    )
    parser.add_argument(
        "--fact-dir",
        default="fact_base",
        help="Directory containing canonical fact bundles for source-local fallback.",
    )
    parser.add_argument(
        "--query-mode",
        choices=("exact", "semantic", "auto"),
        default=None,
        help="Read-time query mode. Defaults to FACT_QUERY_MODE or exact.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "text"),
        default="json",
        help="Output format.",
    )
    parser.add_argument(
        "--vector-index-dir",
        default="vector_index",
        help="Directory containing the optional vector index.",
    )
    parser.add_argument(
        "--postgres-dsn",
        default=None,
        help="Optional Postgres DSN. When set, facts and views are loaded from Postgres instead of files.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list-threads", help="List available thread views.")
    subparsers.add_parser("serve", help="Run a long-lived JSONL query service on stdin/stdout.")

    ask_parser = subparsers.add_parser("ask", help="Ask a question against the derived thread views.")
    ask_parser.add_argument("question", help="Natural-language question.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.query_mode:
        os.environ["FACT_QUERY_MODE"] = args.query_mode
    if args.command == "serve":
        service = FactQueryService(
            views_dir=args.views_dir,
            fact_dir=args.fact_dir,
            postgres_dsn=args.postgres_dsn,
            vector_index_dir=args.vector_index_dir,
            default_query_mode=os.getenv("FACT_QUERY_MODE", "exact"),
        )
        service.serve_forever()
        return

    views = load_thread_views(args.views_dir, postgres_dsn=args.postgres_dsn)
    bundles = load_fact_bundles(args.fact_dir, postgres_dsn=args.postgres_dsn)
    vector_index = load_vector_index(args.vector_index_dir)

    if args.command == "list-threads":
        result = {"query_mode": os.getenv("FACT_QUERY_MODE", "exact"), "threads": list_threads(views)}
    else:
        result = ask_fact_memory(views, args.question, bundles=bundles, vector_index=vector_index)
        result["query_mode"] = os.getenv("FACT_QUERY_MODE", "exact")

    if args.format == "json":
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    if args.command == "list-threads":
        for thread in result["threads"]:
            print(f"- {thread['display_name']} ({thread['thread_type']})")
        return

    print(result.get("answer", ""))
    if result.get("retrieval_path"):
        print()
        print(
            f"Retrieval: {result.get('retrieval_path')} "
            f"(confidence={result.get('retrieval_confidence', 'unknown')}, "
            f"escalated={str(result.get('escalated', False)).lower()})"
        )
    if result.get("timing_ms"):
        total_ms = result["timing_ms"].get("total")
        if total_ms is not None:
            print(f"Latency: {total_ms:.1f} ms")
    if result.get("gate_recommendation"):
        print(f"Gate recommendation: {result['gate_recommendation']}")
    if result.get("matched_threads"):
        print()
        print("Matched threads:")
        for thread in result["matched_threads"]:
            print(f"- {thread['display_name']}")
    if result.get("matched_sources"):
        print()
        print("Matched sources:")
        for source in result["matched_sources"]:
            print(f"- {source['source_id']}")


if __name__ == "__main__":
    main()

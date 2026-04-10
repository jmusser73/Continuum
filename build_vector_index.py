from __future__ import annotations

import argparse

from fact_query import load_fact_bundles, load_thread_views
from vector_index import build_vector_index, write_vector_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an embedding-backed vector index over thread views and fact bundles."
    )
    parser.add_argument(
        "--views-dir",
        default="memory_views",
        help="Directory containing derived thread views.",
    )
    parser.add_argument(
        "--fact-dir",
        default="fact_base",
        help="Directory containing canonical fact bundles.",
    )
    parser.add_argument(
        "--output-dir",
        default="vector_index",
        help="Directory to write the vector index.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    views = load_thread_views(args.views_dir)
    bundles = load_fact_bundles(args.fact_dir)
    index = build_vector_index(views, bundles)
    path = write_vector_index(index, args.output_dir)
    print(f"Built vector index with {len(index.get('documents', []))} document(s) at {path}")


if __name__ == "__main__":
    main()

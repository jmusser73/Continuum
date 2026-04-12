from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from fact_builder import build_fact_bundle, load_meeting, write_fact_bundle
from postgres_store import PostgresMemoryStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an append-only fact base from extracted communication JSON files."
    )
    parser.add_argument(
        "input_dir",
        help="Directory containing extracted communication JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        default="fact_base",
        help="Directory to write fact bundles.",
    )
    parser.add_argument(
        "--raw-source-dir",
        help="Optional directory containing raw source JSON files with conversation turns.",
    )
    parser.add_argument(
        "--postgres-dsn",
        default=None,
        help="Optional Postgres DSN. When set, built fact bundles are also persisted to Postgres.",
    )
    parser.add_argument(
        "--init-postgres",
        action="store_true",
        help="Create Postgres tables before writing bundles.",
    )
    parser.add_argument(
        "--skip-file-output",
        action="store_true",
        help="Do not write bundle JSON files when persisting to Postgres.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    postgres_dsn = args.postgres_dsn or os.getenv("FACT_MEMORY_POSTGRES_DSN", "").strip() or None
    if args.skip_file_output and not postgres_dsn:
        raise SystemExit("`--skip-file-output` requires `--postgres-dsn` or FACT_MEMORY_POSTGRES_DSN.")
    output_dir = Path(args.output_dir)
    raw_source_dir = Path(args.raw_source_dir) if args.raw_source_dir else None
    store = PostgresMemoryStore(postgres_dsn) if postgres_dsn else None
    if store and args.init_postgres:
        store.ensure_schema()
    if not args.skip_file_output:
        output_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for path in sorted(input_dir.glob("*.json")):
        if not path.is_file():
            continue
        meeting = load_meeting(path)
        bundle = build_fact_bundle(
            source_id=path.stem,
            meeting=meeting,
            metadata={"source_path": str(path)},
            turns=_load_raw_turns(raw_source_dir, path.name),
        )
        if not args.skip_file_output:
            write_fact_bundle(bundle, output_dir)
        if store:
            store.upsert_fact_bundle(bundle)
        count += 1

    if not args.skip_file_output:
        index_path = output_dir / "index.json"
        index_path.write_text(
            json.dumps(
                sorted(path.name for path in output_dir.glob("*.json") if path.name != "index.json"),
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    destinations: list[str] = []
    if not args.skip_file_output:
        destinations.append(str(output_dir))
    if store:
        destinations.append("postgres")
    print(f"Built {count} fact bundle(s) in {', '.join(destinations) or 'no destination'}")


def _load_raw_turns(raw_source_dir: Path | None, filename: str) -> list[dict[str, object]] | None:
    if raw_source_dir is None:
        return None
    path = raw_source_dir / filename
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    conversation = data.get("conversation")
    if not isinstance(conversation, list):
        return None
    return conversation


if __name__ == "__main__":
    main()

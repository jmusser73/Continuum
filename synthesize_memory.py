from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from memory_synthesizer import load_meeting_record, synthesize_topic_memories, write_topic_memories


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthesize a communication memory graph from extracted JSON files."
    )
    parser.add_argument(
        "input_dir",
        help="Directory containing extracted meeting JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        default="topic_memories",
        help="Directory to write synthesized memory-node JSON files.",
    )
    parser.add_argument(
        "--index-file",
        default="topic_memories/index.json",
        help="Path to write a combined memory-graph index file.",
    )
    parser.add_argument(
        "--reconciliation-mode",
        choices=("exact", "semantic"),
        default=os.getenv("MEMORY_RECONCILIATION_MODE", "exact"),
        help="How to reconcile new memory candidates against existing threads.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    index_file = Path(args.index_file)
    os.environ["MEMORY_RECONCILIATION_MODE"] = args.reconciliation_mode

    if args.reconciliation_mode == "semantic":
        backend = os.getenv("LLM_BACKEND", "").strip().lower()
        has_ollama = bool(os.getenv("OLLAMA_MODEL"))
        has_openai = bool(os.getenv("OPENAI_API_KEY"))
        if not has_openai and not has_ollama and backend != "ollama":
            raise SystemExit(
                "Semantic reconciliation requires an LLM backend. "
                "Set OLLAMA_MODEL for Ollama or OPENAI_API_KEY for OpenAI."
            )

    meeting_paths = sorted(path for path in input_dir.glob("*.json") if path.is_file())
    records = [load_meeting_record(path) for path in meeting_paths]
    memories = synthesize_topic_memories(records)

    write_topic_memories(memories, output_dir)
    index_file.parent.mkdir(parents=True, exist_ok=True)
    index_file.write_text(
        json.dumps([memory.to_dict() for memory in memories], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Synthesized {len(memories)} memory node(s) from {len(records)} extracted file(s).")
    print(f"Wrote memory nodes to {output_dir}")
    print(f"Wrote graph index to {index_file}")
    print(f"Reconciliation mode: {args.reconciliation_mode}")


if __name__ == "__main__":
    main()

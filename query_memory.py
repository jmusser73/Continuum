from __future__ import annotations

import argparse
import json

from memory_query import (
    ask_memory,
    get_action_items,
    get_decisions,
    get_open_questions,
    get_topic_state,
    load_topic_memories,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query the synthesized communication memory graph."
    )
    parser.add_argument(
        "--memory-dir",
        default="topic_memories",
        help="Directory containing synthesized topic memory JSON files.",
    )
    parser.add_argument(
        "--index-file",
        help="Optional memory graph index JSON file. Overrides --memory-dir when provided.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "text"),
        default="json",
        help="Output format.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    topic_state_parser = subparsers.add_parser("topic-state", help="Get the current state of a topic.")
    topic_state_parser.add_argument("query", help="Topic query.")

    decisions_parser = subparsers.add_parser("decisions", help="List decisions.")
    decisions_parser.add_argument("--topic", help="Optional topic query.")
    decisions_parser.add_argument("--status", help="Optional decision status filter.")

    action_items_parser = subparsers.add_parser("action-items", help="List action items.")
    action_items_parser.add_argument("--topic", help="Optional topic query.")
    action_items_parser.add_argument("--status", help="Optional action-item status filter.")
    action_items_parser.add_argument("--owner", help="Optional owner filter.")

    open_questions_parser = subparsers.add_parser("open-questions", help="List open questions.")
    open_questions_parser.add_argument("--topic", help="Optional topic query.")
    open_questions_parser.add_argument("--status", help="Optional question status filter.")

    ask_parser = subparsers.add_parser("ask", help="Ask a memory question.")
    ask_parser.add_argument("question", help="Natural-language memory question.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    memories = load_topic_memories(index_file=args.index_file, memory_dir=args.memory_dir)

    if args.command == "topic-state":
        result = get_topic_state(memories, args.query)
    elif args.command == "decisions":
        result = get_decisions(memories, topic_query=args.topic, status=args.status)
    elif args.command == "action-items":
        result = get_action_items(
            memories,
            topic_query=args.topic,
            status=args.status,
            owner=args.owner,
        )
    elif args.command == "open-questions":
        result = get_open_questions(memories, topic_query=args.topic, status=args.status)
    else:
        result = ask_memory(memories, args.question)

    if args.format == "json":
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    print(result.get("answer", ""))
    if result.get("matched_topics"):
        print()
        print("Matched topics:")
        for item in result["matched_topics"]:
            print(f"- {item['topic']}")
    if result.get("sources"):
        print()
        print("Sources:")
        for source in result["sources"]:
            timestamp = f" @ {source['timestamp']}" if source.get("timestamp") else ""
            print(f"- {source['meeting_id']}{timestamp}")


if __name__ == "__main__":
    main()

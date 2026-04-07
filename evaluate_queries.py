from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from memory_query import ask_memory
from memory_synthesizer import MeetingRecord, synthesize_topic_memories
from schemas import Meeting


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the local query layer against deterministic query cases."
    )
    parser.add_argument(
        "--dataset-file",
        default="query_eval_dataset/cases.json",
        help="Path to the query evaluation dataset file.",
    )
    parser.add_argument(
        "--source-meetings-dir",
        default="eval_dataset/expected",
        help="Directory containing extracted meeting JSON fixtures.",
    )
    parser.add_argument(
        "--report-file",
        help="Optional path to write the JSON report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = json.loads(Path(args.dataset_file).read_text(encoding="utf-8"))
    source_meetings_dir = Path(args.source_meetings_dir)

    case_reports: list[dict[str, Any]] = []
    topic_hits = 0.0
    intent_hits = 0.0
    answer_coverages = 0.0
    source_coverages = 0.0

    for case in dataset.get("cases", []):
        memories = synthesize_topic_memories(
            [_load_meeting_record(source_meetings_dir / meeting_name) for meeting_name in case["meetings"]]
        )
        response = ask_memory(memories, case["question"])
        matched_topics = [item["topic"] for item in response.get("matched_topics", [])]
        topic_hit = _topic_hit(matched_topics, case.get("expected_topics", []))
        intent_hit = 1.0 if response.get("intent") == case.get("expected_intent") else 0.0
        answer_coverage = _keyword_coverage(response.get("answer", ""), case.get("required_keywords", []))
        source_coverage = _source_meeting_coverage(
            response.get("sources", []), case.get("required_source_meetings", [])
        )

        case_reports.append(
            {
                "name": case["name"],
                "question": case["question"],
                "expected_intent": case.get("expected_intent"),
                "actual_intent": response.get("intent"),
                "expected_topics": case.get("expected_topics", []),
                "matched_topics": matched_topics,
                "topic_hit": topic_hit,
                "intent_hit": intent_hit,
                "answer_keyword_coverage": answer_coverage,
                "source_meeting_coverage": source_coverage,
                "answer": response.get("answer", ""),
            }
        )
        topic_hits += topic_hit
        intent_hits += intent_hit
        answer_coverages += answer_coverage
        source_coverages += source_coverage

    case_count = len(case_reports)
    report = {
        "dataset_file": args.dataset_file,
        "source_meetings_dir": str(source_meetings_dir),
        "cases_evaluated": case_count,
        "summary": {
            "topic_hit_rate": _safe_divide(topic_hits, case_count),
            "intent_hit_rate": _safe_divide(intent_hits, case_count),
            "answer_keyword_coverage": _safe_divide(answer_coverages, case_count),
            "source_meeting_coverage": _safe_divide(source_coverages, case_count),
        },
        "cases": case_reports,
    }

    print(_format_report(report))
    if args.report_file:
        report_path = Path(args.report_file)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def _load_meeting_record(path: Path) -> MeetingRecord:
    meeting = Meeting(**json.loads(path.read_text(encoding="utf-8")))
    return MeetingRecord(meeting_id=path.stem, meeting=meeting)


def _topic_hit(matched_topics: list[str], expected_topics: list[str]) -> float:
    if not expected_topics:
        return 1.0
    normalized_matched = {_normalize_text(topic) for topic in matched_topics}
    matched = sum(1 for topic in expected_topics if _normalize_text(topic) in normalized_matched)
    return matched / len(expected_topics)


def _keyword_coverage(text: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    normalized_text = _normalize_text(text)
    matched = sum(1 for keyword in keywords if _normalize_text(keyword) in normalized_text)
    return matched / len(keywords)


def _source_meeting_coverage(sources: list[dict[str, Any]], required_meetings: list[str]) -> float:
    if not required_meetings:
        return 1.0
    predicted = {_normalize_text(source.get("meeting_id")) for source in sources}
    required = [_normalize_text(meeting_id) for meeting_id in required_meetings]
    matched = sum(1 for meeting_id in required if meeting_id in predicted)
    return matched / len(required)


def _safe_divide(numerator: float, denominator: int) -> float:
    if denominator == 0:
        return 1.0
    return numerator / denominator


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", str(value).casefold())
    return " ".join(cleaned.split())


def _format_report(report: dict[str, Any]) -> str:
    lines = [
        f"Dataset: {report['dataset_file']}",
        f"Source meetings: {report['source_meetings_dir']}",
        f"Cases evaluated: {report['cases_evaluated']}",
        "",
        "Aggregate metrics:",
        f"- topic hit rate: {report['summary']['topic_hit_rate']:.3f}",
        f"- intent hit rate: {report['summary']['intent_hit_rate']:.3f}",
        f"- answer keyword coverage: {report['summary']['answer_keyword_coverage']:.3f}",
        f"- source meeting coverage: {report['summary']['source_meeting_coverage']:.3f}",
        "",
        "Per-case metrics:",
    ]

    for case in report["cases"]:
        lines.append(
            (
                f"- {case['name']}: topic_hit={case['topic_hit']:.3f}, "
                f"intent_hit={case['intent_hit']:.3f}, "
                f"answer_cov={case['answer_keyword_coverage']:.3f}, "
                f"source_cov={case['source_meeting_coverage']:.3f}"
            )
        )

    return "\n".join(lines)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import os
import re
import math
from pathlib import Path
from typing import Any

from derive_memory_views import derive_thread_views
from fact_builder import build_fact_bundle, load_meeting
from fact_query import ask_fact_memory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the fact/view query layer against deterministic query cases."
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
        "--raw-source-dir",
        default="eval_dataset/cases",
        help="Optional directory containing raw source JSON with conversation turns.",
    )
    parser.add_argument(
        "--report-file",
        help="Optional path to write the JSON report.",
    )
    parser.add_argument(
        "--query-mode",
        choices=("exact", "semantic", "auto"),
        default=None,
        help="Fact query mode to evaluate. Defaults to FACT_QUERY_MODE or exact.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.query_mode:
        os.environ["FACT_QUERY_MODE"] = args.query_mode
    dataset = json.loads(Path(args.dataset_file).read_text(encoding="utf-8"))
    source_meetings_dir = Path(args.source_meetings_dir)
    raw_source_dir = Path(args.raw_source_dir) if args.raw_source_dir else None
    active_query_mode = os.getenv("FACT_QUERY_MODE", "exact")

    case_reports: list[dict[str, Any]] = []
    thread_hits = 0.0
    source_hits = 0.0
    intent_hits = 0.0
    answer_coverages = 0.0
    source_coverages = 0.0
    gate_hits = 0.0
    exact_gate_hits = 0.0
    exact_gate_predictions = 0.0
    semantic_gate_hits = 0.0
    semantic_gate_targets = 0.0
    vector_index_loaded_hits = 0.0
    vector_narrowing_hits = 0.0
    vector_thread_reduction_total = 0.0
    vector_source_reduction_total = 0.0
    semantic_cache_hits = 0.0
    semantic_cache_opportunities = 0.0
    total_latencies: list[float] = []
    semantic_thread_latencies: list[float] = []
    semantic_source_latencies: list[float] = []

    for case in dataset.get("cases", []):
        bundles = [
            build_fact_bundle(
                source_id=meeting_name.removesuffix(".json"),
                meeting=load_meeting(source_meetings_dir / meeting_name),
                metadata={"fixture": meeting_name},
                turns=_load_raw_turns(raw_source_dir, meeting_name),
            )
            for meeting_name in case["meetings"]
        ]
        views = derive_thread_views(bundles)
        response = ask_fact_memory(views, case["question"], bundles=bundles)

        matched_threads = [item["display_name"] for item in response.get("matched_threads", [])]
        matched_sources = [item["source_id"] for item in response.get("matched_sources", [])]
        thread_hit = _topic_hit(matched_threads, case.get("expected_topics", []))
        source_hit = 1.0 if matched_sources else 0.0
        intent_hit = 1.0 if _intent_equivalent(response.get("intent"), case.get("expected_intent")) else 0.0
        answer_coverage = _keyword_coverage(response.get("answer", ""), case.get("required_keywords", []))
        source_coverage = _source_meeting_coverage(
            response.get("sources", []), case.get("required_source_meetings", [])
        )
        gate_target = _expected_gate_target(
            response.get("retrieval_path"),
            thread_hit=thread_hit,
            intent_hit=intent_hit,
            answer_coverage=answer_coverage,
            source_coverage=source_coverage,
        )

        case_reports.append(
            {
                "name": case["name"],
                "question": case["question"],
                "expected_intent": case.get("expected_intent"),
                "actual_intent": response.get("intent"),
                "expected_topics": case.get("expected_topics", []),
                "matched_threads": matched_threads,
                "matched_sources": matched_sources,
                "retrieval_path": response.get("retrieval_path"),
                "retrieval_confidence": response.get("retrieval_confidence"),
                "gate_recommendation": response.get("gate_recommendation"),
                "gate_target": gate_target,
                "route_diagnostics": response.get("route_diagnostics"),
                "timing_ms": response.get("timing_ms"),
                "vector_index_loaded": _vector_index_loaded(response.get("route_diagnostics")),
                "vector_narrowed": _vector_narrowed(response.get("route_diagnostics")),
                "semantic_cache_hit": _semantic_cache_hit(response.get("route_diagnostics")),
                "thread_hit": thread_hit,
                "source_hit": source_hit,
                "intent_hit": intent_hit,
                "answer_keyword_coverage": answer_coverage,
                "source_meeting_coverage": source_coverage,
                "answer": response.get("answer", ""),
            }
        )
        thread_hits += thread_hit
        source_hits += source_hit
        intent_hits += intent_hit
        answer_coverages += answer_coverage
        source_coverages += source_coverage
        if response.get("gate_recommendation") == gate_target:
            gate_hits += 1.0
        if response.get("gate_recommendation") == "exact_thread":
            exact_gate_predictions += 1.0
        if response.get("gate_recommendation") == "exact_thread" and gate_target == "exact_thread":
            exact_gate_hits += 1.0
        if gate_target == "semantic":
            semantic_gate_targets += 1.0
        if response.get("gate_recommendation") == "semantic" and gate_target == "semantic":
            semantic_gate_hits += 1.0
        if _vector_index_loaded(response.get("route_diagnostics")):
            vector_index_loaded_hits += 1.0
        if _vector_narrowed(response.get("route_diagnostics")):
            vector_narrowing_hits += 1.0
        vector_thread_reduction_total += _vector_reduction(response.get("route_diagnostics"), "semantic_thread")
        vector_source_reduction_total += _vector_reduction(response.get("route_diagnostics"), "semantic_source")
        if _semantic_cache_opportunity(response.get("route_diagnostics")):
            semantic_cache_opportunities += 1.0
        if _semantic_cache_hit(response.get("route_diagnostics")):
            semantic_cache_hits += 1.0
        timing = response.get("timing_ms") or {}
        if isinstance(timing.get("total"), (int, float)):
            total_latencies.append(float(timing["total"]))
        if isinstance(timing.get("semantic_thread_selection"), (int, float)) and timing.get("semantic_thread_selection", 0) > 0:
            semantic_thread_latencies.append(float(timing["semantic_thread_selection"]))
        if isinstance(timing.get("semantic_source_selection"), (int, float)) and timing.get("semantic_source_selection", 0) > 0:
            semantic_source_latencies.append(float(timing["semantic_source_selection"]))

    case_count = len(case_reports)
    report = {
        "dataset_file": args.dataset_file,
        "source_meetings_dir": str(source_meetings_dir),
        "raw_source_dir": str(raw_source_dir) if raw_source_dir else None,
        "query_mode": active_query_mode,
        "cases_evaluated": case_count,
        "summary": {
            "thread_hit_rate": _safe_divide(thread_hits, case_count),
            "source_match_rate": _safe_divide(source_hits, case_count),
            "intent_hit_rate": _safe_divide(intent_hits, case_count),
            "answer_keyword_coverage": _safe_divide(answer_coverages, case_count),
            "source_meeting_coverage": _safe_divide(source_coverages, case_count),
            "gate_alignment_rate": _safe_divide(gate_hits, case_count),
            "exact_gate_precision": _safe_divide(exact_gate_hits, int(exact_gate_predictions)),
            "semantic_gate_recall": _safe_divide(semantic_gate_hits, int(semantic_gate_targets)),
            "vector_index_loaded_rate": _safe_divide(vector_index_loaded_hits, case_count),
            "vector_narrowing_rate": _safe_divide(vector_narrowing_hits, case_count),
            "avg_vector_thread_reduction": _safe_divide(vector_thread_reduction_total, case_count),
            "avg_vector_source_reduction": _safe_divide(vector_source_reduction_total, case_count),
            "semantic_cache_hit_rate": _safe_divide(semantic_cache_hits, case_count),
            "semantic_cache_conversion_rate": _ratio_or_zero(
                semantic_cache_hits,
                int(semantic_cache_opportunities),
            ),
            "latency_p50_ms": _percentile(total_latencies, 50),
            "latency_p95_ms": _percentile(total_latencies, 95),
            "semantic_thread_p50_ms": _percentile(semantic_thread_latencies, 50),
            "semantic_source_p50_ms": _percentile(semantic_source_latencies, 50),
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


def _topic_hit(matched_threads: list[str], expected_topics: list[str]) -> float:
    if not expected_topics:
        return 1.0
    normalized_matched = {_normalize_text(topic) for topic in matched_threads}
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
    predicted = {_normalize_text(source.get("source_id") or source.get("meeting_id")) for source in sources}
    required = [_normalize_text(meeting_id) for meeting_id in required_meetings]
    matched = sum(1 for meeting_id in required if meeting_id in predicted)
    return matched / len(required)


def _safe_divide(numerator: float, denominator: int) -> float:
    if denominator == 0:
        return 1.0
    return numerator / denominator


def _ratio_or_zero(numerator: float, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _percentile(values: list[float], percentile: int) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil((percentile / 100) * len(ordered)) - 1))
    return ordered[index]


def _vector_index_loaded(diagnostics: dict[str, Any] | None) -> bool:
    return bool(((diagnostics or {}).get("vector_index") or {}).get("loaded"))


def _vector_narrowed(diagnostics: dict[str, Any] | None) -> bool:
    diagnostics = diagnostics or {}
    for key in ("semantic_thread", "semantic_source"):
        detail = diagnostics.get(key) or {}
        before = detail.get("candidate_count_before")
        after = detail.get("candidate_count_after")
        if isinstance(before, int) and isinstance(after, int) and after < before:
            return True
    return False


def _vector_reduction(diagnostics: dict[str, Any] | None, key: str) -> float:
    detail = ((diagnostics or {}).get(key) or {})
    before = detail.get("candidate_count_before")
    after = detail.get("candidate_count_after")
    if not isinstance(before, int) or before <= 0 or not isinstance(after, int):
        return 0.0
    return max(0.0, (before - after) / before)


def _semantic_cache_hit(diagnostics: dict[str, Any] | None) -> bool:
    diagnostics = diagnostics or {}
    for key in ("semantic_thread", "semantic_source"):
        if bool((diagnostics.get(key) or {}).get("cache_hit")):
            return True
    return False


def _semantic_cache_opportunity(diagnostics: dict[str, Any] | None) -> bool:
    diagnostics = diagnostics or {}
    for key in ("semantic_thread", "semantic_source"):
        detail = diagnostics.get(key) or {}
        if detail.get("cache_hit"):
            return True
        before = detail.get("candidate_count_before")
        if isinstance(before, int) and before > 0:
            return True
    return False


def _expected_gate_target(
    retrieval_path: Any,
    *,
    thread_hit: float,
    intent_hit: float,
    answer_coverage: float,
    source_coverage: float,
) -> str:
    acceptable = intent_hit >= 1.0 and answer_coverage >= 0.75 and source_coverage >= 0.75
    thread_acceptable = thread_hit >= 1.0 or (answer_coverage >= 1.0 and source_coverage >= 1.0)
    if retrieval_path == "exact_thread" and thread_acceptable and acceptable:
        return "exact_thread"
    if retrieval_path == "exact_source" and acceptable:
        return "exact_source"
    return "semantic"


def _intent_equivalent(actual: Any, expected: Any) -> bool:
    actual_normalized = _normalize_text(actual)
    expected_normalized = _normalize_text(expected)
    if actual_normalized == expected_normalized:
        return True
    aliases = {
        "thread state": "topic state",
        "topic state": "thread state",
    }
    return aliases.get(actual_normalized) == expected_normalized


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", str(value).casefold())
    return " ".join(cleaned.split())


def _load_raw_turns(raw_source_dir: Path | None, meeting_name: str) -> list[dict[str, Any]] | None:
    if raw_source_dir is None:
        return None
    path = raw_source_dir / meeting_name
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    conversation = data.get("conversation")
    if not isinstance(conversation, list):
        return None
    return conversation


def _format_report(report: dict[str, Any]) -> str:
    lines = [
        f"Dataset: {report['dataset_file']}",
        f"Source meetings: {report['source_meetings_dir']}",
        f"Raw sources: {report['raw_source_dir']}",
        f"Query mode: {report['query_mode']}",
        f"Cases evaluated: {report['cases_evaluated']}",
        "",
        "Aggregate metrics:",
        f"- thread hit rate: {report['summary']['thread_hit_rate']:.3f}",
        f"- source match rate: {report['summary']['source_match_rate']:.3f}",
        f"- intent hit rate: {report['summary']['intent_hit_rate']:.3f}",
        f"- answer keyword coverage: {report['summary']['answer_keyword_coverage']:.3f}",
        f"- source meeting coverage: {report['summary']['source_meeting_coverage']:.3f}",
        f"- gate alignment rate: {report['summary']['gate_alignment_rate']:.3f}",
        f"- exact gate precision: {report['summary']['exact_gate_precision']:.3f}",
        f"- semantic gate recall: {report['summary']['semantic_gate_recall']:.3f}",
        f"- vector index loaded rate: {report['summary']['vector_index_loaded_rate']:.3f}",
        f"- vector narrowing rate: {report['summary']['vector_narrowing_rate']:.3f}",
        f"- avg vector thread reduction: {report['summary']['avg_vector_thread_reduction']:.3f}",
        f"- avg vector source reduction: {report['summary']['avg_vector_source_reduction']:.3f}",
        f"- semantic cache hit rate: {report['summary']['semantic_cache_hit_rate']:.3f}",
        f"- semantic cache conversion rate: {report['summary']['semantic_cache_conversion_rate']:.3f}",
        f"- latency p50 ms: {report['summary']['latency_p50_ms']:.1f}",
        f"- latency p95 ms: {report['summary']['latency_p95_ms']:.1f}",
        f"- semantic thread p50 ms: {report['summary']['semantic_thread_p50_ms']:.1f}",
        f"- semantic source p50 ms: {report['summary']['semantic_source_p50_ms']:.1f}",
        "",
        "Per-case metrics:",
    ]

    for case in report["cases"]:
        lines.append(
            (
                f"- {case['name']}: thread_hit={case['thread_hit']:.3f}, "
                f"source_hit={case['source_hit']:.3f}, "
                f"intent_hit={case['intent_hit']:.3f}, "
                f"answer_cov={case['answer_keyword_coverage']:.3f}, "
                f"source_cov={case['source_meeting_coverage']:.3f}, "
                f"gate={case.get('gate_recommendation')}, "
                f"vector_loaded={str(case.get('vector_index_loaded', False)).lower()}, "
                f"vector_narrowed={str(case.get('vector_narrowed', False)).lower()}, "
                f"cache_hit={str(case.get('semantic_cache_hit', False)).lower()}, "
                f"latency_ms={((case.get('timing_ms') or {}).get('total') or 0):.1f}"
            )
        )

    return "\n".join(lines)


if __name__ == "__main__":
    main()

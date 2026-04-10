from __future__ import annotations

import argparse
import json
import os
from itertools import product
from pathlib import Path
from typing import Any

from derive_memory_views import derive_thread_views
from evaluate_fact_queries import (
    _intent_equivalent,
    _keyword_coverage,
    _normalize_text,
    _source_meeting_coverage,
    _topic_hit,
    _load_raw_turns,
)
from fact_builder import build_fact_bundle, load_meeting
from fact_query import ask_fact_memory, recommend_query_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate the exact-vs-semantic gate for fact queries.")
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
        help="Optional directory containing raw source JSON with conversation turns.",
    )
    parser.add_argument(
        "--output-config",
        default="query_gate_config.json",
        help="Path to write the calibrated gate config JSON.",
    )
    parser.add_argument(
        "--report-file",
        help="Optional path to write the calibration report JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = json.loads(Path(args.dataset_file).read_text(encoding="utf-8"))
    source_meetings_dir = Path(args.source_meetings_dir)
    raw_source_dir = Path(args.raw_source_dir) if args.raw_source_dir else None

    original_mode = os.getenv("FACT_QUERY_MODE")
    os.environ["FACT_QUERY_MODE"] = "exact"
    try:
        case_observations = [
            _build_case_observation(case, source_meetings_dir, raw_source_dir)
            for case in dataset.get("cases", [])
        ]
    finally:
        if original_mode is None:
            os.environ.pop("FACT_QUERY_MODE", None)
        else:
            os.environ["FACT_QUERY_MODE"] = original_mode

    best = _search_best_gate(case_observations)
    config = {
        "default": best["config"],
        "by_intent": {},
    }
    Path(args.output_config).write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report = {
        "dataset_file": args.dataset_file,
        "source_meetings_dir": str(source_meetings_dir),
        "raw_source_dir": str(raw_source_dir) if raw_source_dir else None,
        "best_accuracy": best["accuracy"],
        "best_exact_precision": best["exact_precision"],
        "best_semantic_recall": best["semantic_recall"],
        "config": config,
        "cases": [
            {
                "name": case["name"],
                "target": case["target"],
                "recommended": recommend_query_path(
                    case["intent"],
                    case["route_diagnostics"],
                    config=config,
                ),
                "retrieval_path": case["retrieval_path"],
                "route_diagnostics": case["route_diagnostics"],
            }
            for case in case_observations
        ],
    }

    print(_format_report(report))
    if args.report_file:
        report_path = Path(args.report_file)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _build_case_observation(case: dict[str, Any], source_meetings_dir: Path, raw_source_dir: Path | None) -> dict[str, Any]:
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
    thread_hit = _topic_hit(matched_threads, case.get("expected_topics", []))
    intent_hit = 1.0 if _intent_equivalent(response.get("intent"), case.get("expected_intent")) else 0.0
    answer_coverage = _keyword_coverage(response.get("answer", ""), case.get("required_keywords", []))
    source_coverage = _source_meeting_coverage(response.get("sources", []), case.get("required_source_meetings", []))

    target = _target_path(
        response.get("retrieval_path"),
        thread_hit=thread_hit,
        intent_hit=intent_hit,
        answer_coverage=answer_coverage,
        source_coverage=source_coverage,
    )
    return {
        "name": case["name"],
        "intent": _normalize_text(case.get("expected_intent") or response.get("intent")),
        "target": target,
        "retrieval_path": response.get("retrieval_path"),
        "route_diagnostics": response.get("route_diagnostics") or {},
    }


def _target_path(
    retrieval_path: str | None,
    *,
    thread_hit: float,
    intent_hit: float,
    answer_coverage: float,
    source_coverage: float,
) -> str:
    acceptable = intent_hit >= 1.0 and answer_coverage >= 0.75 and source_coverage >= 0.75
    thread_acceptable = thread_hit >= 1.0 or (answer_coverage >= 1.0 and source_coverage >= 1.0)
    if retrieval_path == "exact_thread" and acceptable and thread_acceptable:
        return "exact_thread"
    if retrieval_path == "exact_source" and acceptable:
        return "exact_source"
    return "semantic"


def _search_best_gate(cases: list[dict[str, Any]]) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    for values in product(
        ("medium", "high"),
        (0, 1, 2),
        (False, True),
        (False, True),
        ("medium", "high"),
        (0, 1, 2),
        (False, True),
    ):
        config = {
            "thread_min_confidence": values[0],
            "thread_min_gap": values[1],
            "require_thread_support": values[2],
            "require_thread_sources": values[3],
            "source_min_confidence": values[4],
            "source_min_gap": values[5],
            "require_source_grounding": values[6],
        }
        recommendations = [
            recommend_query_path(case["intent"], case["route_diagnostics"], config={"default": config, "by_intent": {}})
            for case in cases
        ]
        correct = sum(1 for case, recommendation in zip(cases, recommendations) if case["target"] == recommendation)
        exact_predictions = sum(1 for recommendation in recommendations if recommendation == "exact_thread")
        exact_correct = sum(
            1
            for case, recommendation in zip(cases, recommendations)
            if recommendation == "exact_thread" and case["target"] == "exact_thread"
        )
        semantic_targets = sum(1 for case in cases if case["target"] == "semantic")
        semantic_correct = sum(
            1
            for case, recommendation in zip(cases, recommendations)
            if case["target"] == "semantic" and recommendation == "semantic"
        )
        accuracy = correct / len(cases) if cases else 1.0
        exact_precision = exact_correct / exact_predictions if exact_predictions else 1.0
        semantic_recall = semantic_correct / semantic_targets if semantic_targets else 1.0
        candidate = {
            "config": config,
            "accuracy": accuracy,
            "exact_precision": exact_precision,
            "semantic_recall": semantic_recall,
        }
        if best is None or _candidate_better(candidate, best):
            best = candidate
    assert best is not None
    return best


def _candidate_better(candidate: dict[str, Any], incumbent: dict[str, Any]) -> bool:
    candidate_key = (
        candidate["accuracy"],
        candidate["exact_precision"],
        candidate["semantic_recall"],
        candidate["config"]["thread_min_confidence"] == "high",
        candidate["config"]["require_thread_support"],
        candidate["config"]["require_thread_sources"],
    )
    incumbent_key = (
        incumbent["accuracy"],
        incumbent["exact_precision"],
        incumbent["semantic_recall"],
        incumbent["config"]["thread_min_confidence"] == "high",
        incumbent["config"]["require_thread_support"],
        incumbent["config"]["require_thread_sources"],
    )
    return candidate_key > incumbent_key


def _format_report(report: dict[str, Any]) -> str:
    lines = [
        f"Dataset: {report['dataset_file']}",
        f"Source meetings: {report['source_meetings_dir']}",
        f"Raw sources: {report['raw_source_dir']}",
        "",
        "Best gate:",
        json.dumps(report["config"], indent=2, ensure_ascii=False),
        "",
        "Calibration metrics:",
        f"- accuracy: {report['best_accuracy']:.3f}",
        f"- exact precision: {report['best_exact_precision']:.3f}",
        f"- semantic recall: {report['best_semantic_recall']:.3f}",
        "",
        "Per-case targets:",
    ]
    for case in report["cases"]:
        lines.append(
            f"- {case['name']}: target={case['target']}, recommended={case['recommended']}, retrieval_path={case['retrieval_path']}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    main()

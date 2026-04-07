from __future__ import annotations

import argparse
import difflib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from memory_synthesizer import MeetingRecord, synthesize_topic_memories, write_topic_memories
from schemas import Meeting


@dataclass
class CountMetrics:
    true_positives: int
    predicted_total: int
    gold_total: int

    def to_dict(self) -> dict[str, Any]:
        if self.predicted_total == 0 and self.gold_total == 0:
            return {
                "true_positives": self.true_positives,
                "predicted_total": self.predicted_total,
                "gold_total": self.gold_total,
                "precision": 1.0,
                "recall": 1.0,
                "f1": 1.0,
            }
        precision = _safe_divide(self.true_positives, self.predicted_total)
        recall = _safe_divide(self.true_positives, self.gold_total)
        return {
            "true_positives": self.true_positives,
            "predicted_total": self.predicted_total,
            "gold_total": self.gold_total,
            "precision": precision,
            "recall": recall,
            "f1": _f1(precision, recall),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Phase 3 memory synthesis against topic-memory rubrics."
    )
    parser.add_argument(
        "--dataset-dir",
        default="memory_eval_dataset",
        help="Directory containing scenarios/ and rubric/.",
    )
    parser.add_argument(
        "--source-meetings-dir",
        default="eval_dataset/expected",
        help="Directory containing extracted meeting JSON fixtures used as synthesis inputs.",
    )
    parser.add_argument(
        "--write-predictions-dir",
        help="Optional directory to write synthesized topic memory outputs keyed by scenario.",
    )
    parser.add_argument(
        "--report-file",
        help="Optional path to write the JSON report.",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        dest="scenarios",
        help="Optional scenario filename to run. Can be passed multiple times.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    source_meetings_dir = Path(args.source_meetings_dir)
    scenario_paths = _load_scenario_paths(dataset_dir, args.scenarios)

    if not scenario_paths:
        raise SystemExit("No memory evaluation scenarios found.")

    write_predictions_dir = (
        Path(args.write_predictions_dir) if args.write_predictions_dir else None
    )
    if write_predictions_dir:
        write_predictions_dir.mkdir(parents=True, exist_ok=True)

    scenario_reports: list[dict[str, Any]] = []
    aggregate = _empty_aggregate()

    for scenario_path in scenario_paths:
        scenario = _read_json(scenario_path)
        rubric = _read_json(dataset_dir / "rubric" / scenario_path.name)
        records = [
            _load_meeting_record(source_meetings_dir / meeting_name)
            for meeting_name in scenario.get("meetings", [])
        ]
        memories = synthesize_topic_memories(records)

        if write_predictions_dir:
            scenario_dir = write_predictions_dir / scenario_path.stem
            write_topic_memories(memories, scenario_dir)
            (scenario_dir / "index.json").write_text(
                json.dumps([memory.to_dict() for memory in memories], indent=2, ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )

        scenario_report = evaluate_scenario(
            scenario_name=scenario_path.name,
            memories=[memory.to_dict() for memory in memories],
            rubric=rubric,
        )
        scenario_reports.append(scenario_report)
        _accumulate(aggregate, scenario_report)

    report = {
        "dataset_dir": str(dataset_dir),
        "source_meetings_dir": str(source_meetings_dir),
        "scenarios_evaluated": len(scenario_reports),
        "summary": _finalize_aggregate(aggregate, len(scenario_reports)),
        "scenarios": scenario_reports,
    }

    print(_format_report(report))

    if args.report_file:
        report_path = Path(args.report_file)
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def evaluate_scenario(
    scenario_name: str,
    memories: list[dict[str, Any]],
    rubric: dict[str, Any],
) -> dict[str, Any]:
    topic_specs = rubric.get("topics", [])
    topic_matches = _match_topics(memories, topic_specs)
    topic_metrics = CountMetrics(
        true_positives=len(topic_matches),
        predicted_total=len(memories),
        gold_total=len(topic_specs),
    ).to_dict()

    context_coverages: list[float] = []
    current_state_coverages: list[float] = []
    change_coverages: list[float] = []
    support_source_present = 0
    support_source_scored = 0
    source_meeting_coverages: list[float] = []
    supporting_meeting_satisfaction: list[float] = []
    parent_link_rates: list[float] = []
    linked_memory_rates: list[float] = []

    for predicted_index, spec_index in topic_matches:
        memory = memories[predicted_index]
        spec = topic_specs[spec_index]

        context_coverages.append(
            _keyword_coverage(_memory_context_blob(memory), spec.get("required_context_keywords", []))
        )
        current_state_coverages.append(
            _keyword_coverage(memory.get("current_state", ""), spec.get("required_state_keywords", []))
        )
        change_coverages.append(
            _keyword_coverage(
                " ".join(memory.get("change_highlights", [])),
                spec.get("required_change_keywords", []),
            )
        )
        source_meeting_coverages.append(
            _source_meeting_coverage(
                memory.get("source_meetings", []), spec.get("required_source_meetings", [])
            )
        )
        supporting_meeting_satisfaction.append(
            _supporting_meeting_satisfaction(
                memory.get("supporting_meetings", []), spec.get("min_supporting_meetings")
            )
        )
        parent_link_rates.append(_operational_parent_link_rate([memory]))
        linked_memory_rates.append(_linked_memory_rate([memory]))

        expected_claims = (
            len(spec.get("expected_decisions", []))
            + len(spec.get("expected_action_items", []))
            + len(spec.get("expected_open_questions", []))
        )
        if expected_claims:
            support_source_scored += 1
            if _memory_has_support_sources(memory):
                support_source_present += 1

    decision_report = _evaluate_entity_group(
        memories=memories,
        topic_specs=topic_specs,
        entity_key="decisions",
        text_field="text",
    )
    action_item_report = _evaluate_entity_group(
        memories=memories,
        topic_specs=topic_specs,
        entity_key="action_items",
        text_field="task",
    )
    open_question_report = _evaluate_entity_group(
        memories=memories,
        topic_specs=topic_specs,
        entity_key="open_questions",
        text_field="question",
    )

    return {
        "scenario": scenario_name,
        "topics": {
            **topic_metrics,
            "context_keyword_coverage": _average(context_coverages),
            "current_state_keyword_coverage": _average(current_state_coverages),
            "change_keyword_coverage": _average(change_coverages),
            "source_meeting_coverage": _average(source_meeting_coverages),
            "supporting_meeting_satisfaction": _average(supporting_meeting_satisfaction),
            "operational_parent_link_rate": _average(parent_link_rates),
            "linked_memory_rate": _average(linked_memory_rates),
            "support_source_presence_rate": _safe_divide(
                support_source_present, support_source_scored
            ),
            "support_source_present_count": support_source_present,
            "support_source_scored_topics": support_source_scored,
        },
        "decisions": decision_report,
        "action_items": action_item_report,
        "open_questions": open_question_report,
        "duplication": {
            "cross_topic_duplicate_text_ratio": _cross_topic_duplicate_text_ratio(memories),
        },
        "predicted_topic_count": len(memories),
        "gold_topic_count": len(topic_specs),
    }


def _evaluate_entity_group(
    memories: list[dict[str, Any]],
    topic_specs: list[dict[str, Any]],
    entity_key: str,
    text_field: str,
) -> dict[str, Any]:
    predicted_items = _flatten_entities(memories, entity_key, text_field)
    gold_specs = _flatten_gold_entities(topic_specs, entity_key)
    matches = _match_topic_entities(predicted_items, gold_specs)

    metrics = CountMetrics(
        true_positives=len(matches),
        predicted_total=len(predicted_items),
        gold_total=len(gold_specs),
    ).to_dict()

    source_backed = 0
    timestamp_exact = 0
    status_exact = 0
    status_scored = 0

    for predicted_index, gold_index in matches:
        predicted = predicted_items[predicted_index]
        gold = gold_specs[gold_index]
        if predicted.get("sources"):
            source_backed += 1
        if _normalize_text(predicted.get("timestamp")) == _normalize_text(gold.get("timestamp")):
            timestamp_exact += 1
        gold_status = _normalize_text(gold.get("status"))
        if gold_status:
            status_scored += 1
            if _normalize_text(predicted.get("status")) == gold_status:
                status_exact += 1

    matched_items = len(matches)
    return {
        **metrics,
        "source_backed_rate": _safe_divide(source_backed, matched_items),
        "timestamp_exact_rate": _safe_divide(timestamp_exact, matched_items),
        "status_exact_rate": _safe_divide(status_exact, status_scored),
        "source_backed_count": source_backed,
        "timestamp_exact_count": timestamp_exact,
        "status_exact_count": status_exact,
        "status_scored_items": status_scored,
        "matched_items": matched_items,
    }


def _flatten_entities(
    memories: list[dict[str, Any]],
    entity_key: str,
    text_field: str,
) -> list[dict[str, Any]]:
    flattened: list[dict[str, Any]] = []
    for memory in memories:
        for item in memory.get(entity_key, []):
            first_source = item.get("sources", [{}])[0] if item.get("sources") else {}
            flattened.append(
                {
                    "topic": memory.get("topic", ""),
                    "text": item.get(text_field, ""),
                    "sources": item.get("sources", []),
                    "timestamp": first_source.get("timestamp"),
                    "status": item.get("status", ""),
                }
            )
    return flattened


def _flatten_gold_entities(topic_specs: list[dict[str, Any]], entity_key: str) -> list[dict[str, Any]]:
    flattened: list[dict[str, Any]] = []
    entity_spec_key = {
        "decisions": "expected_decisions",
        "action_items": "expected_action_items",
        "open_questions": "expected_open_questions",
    }[entity_key]
    for spec in topic_specs:
        for item in spec.get(entity_spec_key, []):
            flattened.append(
                {
                    "topic": spec.get("topic", ""),
                    "topic_aliases": spec.get("aliases", []),
                    "text": item.get("text") or item.get("task") or item.get("question") or "",
                    "aliases": item.get("aliases", []),
                    "timestamp": item.get("timestamp"),
                    "status": item.get("status", ""),
                }
            )
    return flattened


def _match_topic_entities(
    predicted_items: list[dict[str, Any]],
    gold_specs: list[dict[str, Any]],
) -> list[tuple[int, int]]:
    used_predictions: set[int] = set()
    matches: list[tuple[int, int]] = []

    for gold_index, gold in enumerate(gold_specs):
        best_prediction_index: int | None = None
        best_score = 0.0
        for predicted_index, predicted in enumerate(predicted_items):
            if predicted_index in used_predictions:
                continue
            text_score = _best_text_match_score(
                predicted.get("text", ""),
                [gold.get("text", ""), *gold.get("aliases", [])],
            )
            if text_score < 0.88:
                continue
            if not _topic_name_matches(
                predicted.get("topic", ""),
                [gold.get("topic", ""), *gold.get("topic_aliases", [])],
            ):
                continue
            if text_score > best_score:
                best_score = text_score
                best_prediction_index = predicted_index

        if best_prediction_index is not None:
            used_predictions.add(best_prediction_index)
            matches.append((best_prediction_index, gold_index))

    return matches


def _match_topics(
    memories: list[dict[str, Any]],
    topic_specs: list[dict[str, Any]],
) -> list[tuple[int, int]]:
    used_predictions: set[int] = set()
    matches: list[tuple[int, int]] = []
    for spec_index, spec in enumerate(topic_specs):
        best_prediction_index: int | None = None
        best_rank: tuple[int, float] = (-1, 0.0)
        for predicted_index, memory in enumerate(memories):
            if predicted_index in used_predictions:
                continue
            rank = _topic_match_rank(
                memory.get("topic", ""),
                spec.get("topic", ""),
                spec.get("aliases", []),
            )
            if rank > best_rank and rank[0] >= 0:
                best_rank = rank
                best_prediction_index = predicted_index
        if best_prediction_index is not None:
            used_predictions.add(best_prediction_index)
            matches.append((best_prediction_index, spec_index))
    return matches


def _topic_match_rank(
    predicted_topic: str,
    primary_topic: str,
    aliases: list[str],
) -> tuple[int, float]:
    primary_score = _best_text_match_score(predicted_topic, [primary_topic])
    alias_score = _best_text_match_score(predicted_topic, aliases)
    if primary_score >= 0.999:
        return (3, primary_score)
    if primary_score >= 0.86:
        return (2, primary_score)
    if alias_score >= 0.999:
        return (1, alias_score)
    if alias_score >= 0.86:
        return (0, alias_score)
    return (-1, 0.0)


def _memory_context_blob(memory: dict[str, Any]) -> str:
    parts: list[str] = [memory.get("background", ""), memory.get("current_state", "")]
    parts.extend(memory.get("key_points", []))
    for supporting in memory.get("supporting_meetings", []):
        parts.append(supporting.get("topic_summary", ""))
        parts.extend(supporting.get("context_notes", []))
        parts.extend(supporting.get("decision_context", []))
        parts.extend(supporting.get("key_points", []))
        parts.extend(supporting.get("relevant_decisions", []))
        parts.extend(supporting.get("relevant_action_items", []))
        parts.extend(supporting.get("relevant_open_questions", []))
    return " ".join(_clean_text(part) for part in parts if _clean_text(part))


def _memory_has_support_sources(memory: dict[str, Any]) -> bool:
    for supporting in memory.get("supporting_meetings", []):
        if supporting.get("sources"):
            return True
    return False


def _source_meeting_coverage(
    predicted_meetings: list[str], required_meetings: list[str]
) -> float:
    if not required_meetings:
        return 1.0
    predicted_norm = {_normalize_text(meeting) for meeting in predicted_meetings}
    required_norm = [_normalize_text(meeting) for meeting in required_meetings]
    matched = sum(1 for meeting in required_norm if meeting in predicted_norm)
    return matched / len(required_norm)


def _supporting_meeting_satisfaction(
    supporting_meetings: list[dict[str, Any]], minimum_required: int | None
) -> float:
    if not minimum_required:
        return 1.0
    return 1.0 if len(supporting_meetings) >= minimum_required else 0.0


def _operational_parent_link_rate(memories: list[dict[str, Any]]) -> float:
    operational = [
        memory
        for memory in memories
        if memory.get("topic_role") in {
            "operational_readiness",
            "monitoring",
            "controls",
            "policy_or_finance",
        }
    ]
    if not operational:
        return 1.0
    linked = [memory for memory in operational if memory.get("parent_topic_id")]
    return len(linked) / len(operational)


def _linked_memory_rate(memories: list[dict[str, Any]]) -> float:
    if not memories:
        return 1.0
    linked = 0
    for memory in memories:
        if memory.get("parent_topic_id") or memory.get("child_topic_ids") or memory.get(
            "related_topic_ids"
        ):
            linked += 1
    return linked / len(memories)


def _cross_topic_duplicate_text_ratio(memories: list[dict[str, Any]]) -> float:
    topic_texts: dict[str, set[str]] = {}
    for memory in memories:
        values: set[str] = set()
        for value in memory.get("key_points", []):
            values.add(_normalize_text(value))
        for supporting in memory.get("supporting_meetings", []):
            for value in supporting.get("context_notes", []):
                values.add(_normalize_text(value))
            for value in supporting.get("key_points", []):
                values.add(_normalize_text(value))
        topic_texts[memory.get("topic", "")] = {value for value in values if value}

    all_values: list[str] = []
    for values in topic_texts.values():
        all_values.extend(values)
    if not all_values:
        return 0.0

    duplicate_count = 0
    seen: dict[str, int] = {}
    for value in all_values:
        seen[value] = seen.get(value, 0) + 1
    for count in seen.values():
        if count > 1:
            duplicate_count += count
    return duplicate_count / len(all_values)


def _best_text_match_score(predicted_text: str, candidates: list[str]) -> float:
    predicted_norm = _normalize_text(predicted_text)
    best_score = 0.0
    for candidate in candidates:
        candidate_norm = _normalize_text(candidate)
        if not candidate_norm:
            continue
        if predicted_norm == candidate_norm:
            return 1.0
        score = difflib.SequenceMatcher(None, predicted_norm, candidate_norm).ratio()
        if score > best_score:
            best_score = score
    return best_score


def _topic_name_matches(predicted_topic: str, candidates: list[str]) -> bool:
    return _best_text_match_score(predicted_topic, candidates) >= 0.86


def _load_meeting_record(path: Path) -> MeetingRecord:
    data = _read_json(path)
    meeting = Meeting(**data)
    return MeetingRecord(meeting_id=path.stem, meeting=meeting)


def _load_scenario_paths(dataset_dir: Path, requested: list[str] | None) -> list[Path]:
    scenario_dir = dataset_dir / "scenarios"
    scenario_paths = sorted(path for path in scenario_dir.glob("*.json") if path.is_file())
    if not requested:
        return scenario_paths
    requested_set = set(requested)
    return [path for path in scenario_paths if path.name in requested_set]


def _empty_aggregate() -> dict[str, float]:
    return {
        "topic_precision": 0.0,
        "topic_recall": 0.0,
        "topic_f1": 0.0,
        "context_keyword_coverage": 0.0,
        "current_state_keyword_coverage": 0.0,
        "change_keyword_coverage": 0.0,
        "source_meeting_coverage": 0.0,
        "supporting_meeting_satisfaction": 0.0,
        "operational_parent_link_rate": 0.0,
        "linked_memory_rate": 0.0,
        "support_source_presence_rate": 0.0,
        "decision_f1": 0.0,
        "decision_source_backed_rate": 0.0,
        "decision_status_exact_count": 0.0,
        "decision_status_scored_items": 0.0,
        "action_item_f1": 0.0,
        "action_item_source_backed_rate": 0.0,
        "action_item_status_exact_count": 0.0,
        "action_item_status_scored_items": 0.0,
        "open_question_f1": 0.0,
        "open_question_source_backed_rate": 0.0,
        "open_question_status_exact_count": 0.0,
        "open_question_status_scored_items": 0.0,
        "duplication_ratio": 0.0,
    }


def _accumulate(aggregate: dict[str, float], scenario_report: dict[str, Any]) -> None:
    aggregate["topic_precision"] += scenario_report["topics"]["precision"]
    aggregate["topic_recall"] += scenario_report["topics"]["recall"]
    aggregate["topic_f1"] += scenario_report["topics"]["f1"]
    aggregate["context_keyword_coverage"] += scenario_report["topics"]["context_keyword_coverage"]
    aggregate["current_state_keyword_coverage"] += scenario_report["topics"][
        "current_state_keyword_coverage"
    ]
    aggregate["change_keyword_coverage"] += scenario_report["topics"][
        "change_keyword_coverage"
    ]
    aggregate["source_meeting_coverage"] += scenario_report["topics"][
        "source_meeting_coverage"
    ]
    aggregate["supporting_meeting_satisfaction"] += scenario_report["topics"][
        "supporting_meeting_satisfaction"
    ]
    aggregate["operational_parent_link_rate"] += scenario_report["topics"][
        "operational_parent_link_rate"
    ]
    aggregate["linked_memory_rate"] += scenario_report["topics"]["linked_memory_rate"]
    aggregate["support_source_presence_rate"] += scenario_report["topics"][
        "support_source_presence_rate"
    ]
    aggregate["decision_f1"] += scenario_report["decisions"]["f1"]
    aggregate["decision_source_backed_rate"] += scenario_report["decisions"][
        "source_backed_rate"
    ]
    aggregate["decision_status_exact_count"] += scenario_report["decisions"]["status_exact_count"]
    aggregate["decision_status_scored_items"] += scenario_report["decisions"][
        "status_scored_items"
    ]
    aggregate["action_item_f1"] += scenario_report["action_items"]["f1"]
    aggregate["action_item_source_backed_rate"] += scenario_report["action_items"][
        "source_backed_rate"
    ]
    aggregate["action_item_status_exact_count"] += scenario_report["action_items"][
        "status_exact_count"
    ]
    aggregate["action_item_status_scored_items"] += scenario_report["action_items"][
        "status_scored_items"
    ]
    aggregate["open_question_f1"] += scenario_report["open_questions"]["f1"]
    aggregate["open_question_source_backed_rate"] += scenario_report["open_questions"][
        "source_backed_rate"
    ]
    aggregate["open_question_status_exact_count"] += scenario_report["open_questions"][
        "status_exact_count"
    ]
    aggregate["open_question_status_scored_items"] += scenario_report["open_questions"][
        "status_scored_items"
    ]
    aggregate["duplication_ratio"] += scenario_report["duplication"][
        "cross_topic_duplicate_text_ratio"
    ]


def _finalize_aggregate(aggregate: dict[str, float], scenarios_evaluated: int) -> dict[str, float]:
    if scenarios_evaluated == 0:
        return {}
    summary = {
        key: value / scenarios_evaluated
        for key, value in aggregate.items()
        if not key.endswith("_count") and not key.endswith("_items")
    }
    summary["decision_status_exact_rate"] = _safe_divide(
        aggregate["decision_status_exact_count"], aggregate["decision_status_scored_items"]
    )
    summary["action_item_status_exact_rate"] = _safe_divide(
        aggregate["action_item_status_exact_count"], aggregate["action_item_status_scored_items"]
    )
    summary["open_question_status_exact_rate"] = _safe_divide(
        aggregate["open_question_status_exact_count"],
        aggregate["open_question_status_scored_items"],
    )
    return summary


def _format_report(report: dict[str, Any]) -> str:
    lines = [
        f"Dataset: {report['dataset_dir']}",
        f"Source meetings: {report['source_meetings_dir']}",
        f"Scenarios evaluated: {report['scenarios_evaluated']}",
        "",
        "Aggregate metrics:",
        (
            f"- topics: precision={report['summary']['topic_precision']:.3f} "
            f"recall={report['summary']['topic_recall']:.3f} "
            f"f1={report['summary']['topic_f1']:.3f}"
        ),
        f"- context keyword coverage: {report['summary']['context_keyword_coverage']:.3f}",
        (
            f"- current state keyword coverage: "
            f"{report['summary']['current_state_keyword_coverage']:.3f}"
        ),
        f"- change keyword coverage: {report['summary']['change_keyword_coverage']:.3f}",
        f"- source meeting coverage: {report['summary']['source_meeting_coverage']:.3f}",
        (
            f"- supporting meeting satisfaction: "
            f"{report['summary']['supporting_meeting_satisfaction']:.3f}"
        ),
        (
            f"- operational parent-link rate: "
            f"{report['summary']['operational_parent_link_rate']:.3f}"
        ),
        f"- linked memory rate: {report['summary']['linked_memory_rate']:.3f}",
        (
            f"- topic support source presence rate: "
            f"{report['summary']['support_source_presence_rate']:.3f}"
        ),
        f"- decisions f1: {report['summary']['decision_f1']:.3f}",
        f"- decision source-backed rate: {report['summary']['decision_source_backed_rate']:.3f}",
        f"- decision status exact rate: {report['summary']['decision_status_exact_rate']:.3f}",
        f"- action items f1: {report['summary']['action_item_f1']:.3f}",
        (
            f"- action item source-backed rate: "
            f"{report['summary']['action_item_source_backed_rate']:.3f}"
        ),
        (
            f"- action item status exact rate: "
            f"{report['summary']['action_item_status_exact_rate']:.3f}"
        ),
        f"- open questions f1: {report['summary']['open_question_f1']:.3f}",
        (
            f"- open question source-backed rate: "
            f"{report['summary']['open_question_source_backed_rate']:.3f}"
        ),
        (
            f"- open question status exact rate: "
            f"{report['summary']['open_question_status_exact_rate']:.3f}"
        ),
        f"- cross-topic duplicate text ratio: {report['summary']['duplication_ratio']:.3f}",
        "",
        "Per-scenario metrics:",
    ]

    for scenario in report["scenarios"]:
        lines.append(
            (
                f"- {scenario['scenario']}: topics_f1={scenario['topics']['f1']:.3f}, "
                f"context_cov={scenario['topics']['context_keyword_coverage']:.3f}, "
                f"state_cov={scenario['topics']['current_state_keyword_coverage']:.3f}, "
                f"change_cov={scenario['topics']['change_keyword_coverage']:.3f}, "
                f"source_cov={scenario['topics']['source_meeting_coverage']:.3f}, "
                f"supporting_ok={scenario['topics']['supporting_meeting_satisfaction']:.3f}, "
                f"parent_link={scenario['topics']['operational_parent_link_rate']:.3f}, "
                f"linked={scenario['topics']['linked_memory_rate']:.3f}, "
                f"decisions_f1={scenario['decisions']['f1']:.3f}, "
                f"action_items_f1={scenario['action_items']['f1']:.3f}, "
                f"open_questions_f1={scenario['open_questions']['f1']:.3f}, "
                f"dup_ratio={scenario['duplication']['cross_topic_duplicate_text_ratio']:.3f}"
            )
        )

    return "\n".join(lines)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _keyword_coverage(text: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    normalized_text = _normalize_text(text)
    matched = 0
    for keyword in keywords:
        if _normalize_text(keyword) in normalized_text:
            matched += 1
    return matched / len(keywords)


def _average(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _safe_divide(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0:
        return 1.0
    return numerator / denominator


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", str(value).casefold())
    return " ".join(cleaned.split())


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import difflib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from extractor import extract_meeting
from transcript_loader import load_transcript


@dataclass
class CountMetrics:
    true_positives: int
    predicted_total: int
    gold_total: int

    def to_dict(self) -> dict[str, Any]:
        if self.predicted_total == 0 and self.gold_total == 0:
            precision = 1.0
            recall = 1.0
            f1 = 1.0
            return {
                "true_positives": self.true_positives,
                "predicted_total": self.predicted_total,
                "gold_total": self.gold_total,
                "precision": precision,
                "recall": recall,
                "f1": f1,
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
        description="Evaluate structured extraction against a gold dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        default="eval_dataset",
        help="Directory containing cases/, expected/, and rubric/.",
    )
    parser.add_argument(
        "--predictions-dir",
        help="Directory of precomputed predicted outputs keyed by case filename.",
    )
    parser.add_argument(
        "--write-predictions-dir",
        help="Optional directory to write fresh predictions into.",
    )
    parser.add_argument(
        "--use-expected-as-predictions",
        action="store_true",
        help="Dry-run the evaluator by scoring gold outputs against themselves.",
    )
    parser.add_argument(
        "--report-file",
        help="Optional path to write the JSON report.",
    )
    parser.add_argument(
        "--case",
        action="append",
        dest="cases",
        help="Optional case filename to run. Can be passed multiple times.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    case_paths = _load_case_paths(dataset_dir, args.cases)

    if not case_paths:
        raise SystemExit("No evaluation cases found.")

    write_predictions_dir = (
        Path(args.write_predictions_dir) if args.write_predictions_dir else None
    )
    if write_predictions_dir:
        write_predictions_dir.mkdir(parents=True, exist_ok=True)

    case_reports: list[dict[str, Any]] = []
    aggregate = _empty_aggregate()

    for case_path in case_paths:
        expected_path = dataset_dir / "expected" / case_path.name
        rubric_path = dataset_dir / "rubric" / case_path.name

        transcript_document = load_transcript(case_path)
        expected = _read_json(expected_path)
        rubric = _read_json(rubric_path)
        prediction = _load_prediction(
            case_path=case_path,
            transcript_document=transcript_document,
            predictions_dir=Path(args.predictions_dir) if args.predictions_dir else None,
            use_expected_as_predictions=args.use_expected_as_predictions,
        )

        if write_predictions_dir:
            output_path = write_predictions_dir / case_path.name
            output_path.write_text(
                json.dumps(prediction, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        case_report = evaluate_case(
            case_name=case_path.name,
            transcript_document=transcript_document,
            predicted=prediction,
            expected=expected,
            rubric=rubric,
        )
        case_reports.append(case_report)
        _accumulate(aggregate, case_report)

    report = {
        "dataset_dir": str(dataset_dir),
        "cases_evaluated": len(case_reports),
        "summary": _finalize_aggregate(aggregate, len(case_reports)),
        "cases": case_reports,
    }

    print(_format_report(report))

    if args.report_file:
        report_path = Path(args.report_file)
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def evaluate_case(
    case_name: str,
    transcript_document: dict[str, Any],
    predicted: dict[str, Any],
    expected: dict[str, Any],
    rubric: dict[str, Any],
) -> dict[str, Any]:
    participants_metrics = _evaluate_exact_list(
        predicted_items=predicted.get("participants", []),
        gold_items=expected.get("participants", []),
    )

    summary_coverage = _keyword_coverage(
        predicted.get("summary", ""),
        rubric.get("summary", {}).get("required_keywords", []),
    )

    topic_metrics, topic_keyword_coverage = _evaluate_topics(
        predicted_topics=predicted.get("topics", []),
        topic_specs=rubric.get("topics", []),
    )

    decision_report = _evaluate_entity_group(
        predicted_items=predicted.get("decisions", []),
        specs=rubric.get("decisions", []),
        text_field="text",
        owner_field=None,
    )
    action_item_report = _evaluate_entity_group(
        predicted_items=predicted.get("action_items", []),
        specs=rubric.get("action_items", []),
        text_field="task",
        owner_field="owner",
    )
    open_question_report = _evaluate_entity_group(
        predicted_items=predicted.get("open_questions", []),
        specs=rubric.get("open_questions", []),
        text_field="question",
        owner_field="owner",
    )

    return {
        "case": case_name,
        "participants": participants_metrics.to_dict(),
        "summary": {
            "required_keyword_coverage": summary_coverage,
        },
        "topics": {
            **topic_metrics.to_dict(),
            "keyword_coverage": topic_keyword_coverage,
        },
        "decisions": decision_report,
        "action_items": action_item_report,
        "open_questions": open_question_report,
        "predicted_counts": {
            "participants": len(predicted.get("participants", [])),
            "topics": len(predicted.get("topics", [])),
            "decisions": len(predicted.get("decisions", [])),
            "action_items": len(predicted.get("action_items", [])),
            "open_questions": len(predicted.get("open_questions", [])),
        },
        "gold_counts": {
            "participants": len(expected.get("participants", [])),
            "topics": len(rubric.get("topics", [])),
            "decisions": len(rubric.get("decisions", [])),
            "action_items": len(rubric.get("action_items", [])),
            "open_questions": len(rubric.get("open_questions", [])),
        },
        "transcript_turns": len(transcript_document.get("turns", [])),
    }


def _evaluate_entity_group(
    predicted_items: list[dict[str, Any]],
    specs: list[dict[str, Any]],
    text_field: str,
    owner_field: str | None,
) -> dict[str, Any]:
    matches = _match_entities(predicted_items, specs, text_field=text_field)
    metrics = CountMetrics(
        true_positives=len(matches),
        predicted_total=len(predicted_items),
        gold_total=len(specs),
    ).to_dict()

    timestamp_exact = 0
    evidence_valid = 0
    owner_exact = 0
    owner_scored = 0

    for predicted_index, spec_index in matches:
        predicted_item = predicted_items[predicted_index]
        spec = specs[spec_index]

        if _normalize_text(predicted_item.get("timestamp")) == _normalize_text(
            spec.get("timestamp")
        ):
            timestamp_exact += 1

        if _evidence_is_valid(predicted_item.get("evidence"), spec.get("evidence_substrings", [])):
            evidence_valid += 1

        if owner_field and spec.get(owner_field) is not None:
            owner_scored += 1
            if _normalize_text(predicted_item.get(owner_field)) == _normalize_text(spec.get(owner_field)):
                owner_exact += 1

    matched_count = len(matches)
    report = {
        **metrics,
        "timestamp_exact_rate": _safe_divide(timestamp_exact, matched_count),
        "evidence_valid_rate": _safe_divide(evidence_valid, matched_count),
        "timestamp_exact_count": timestamp_exact,
        "evidence_valid_count": evidence_valid,
        "matched_items": matched_count,
    }
    if owner_field:
        report["owner_exact_rate"] = _safe_divide(owner_exact, owner_scored)
        report["owner_exact_count"] = owner_exact
        report["owner_scored_items"] = owner_scored
    return report


def _evaluate_topics(
    predicted_topics: list[dict[str, Any]], topic_specs: list[dict[str, Any]]
) -> tuple[CountMetrics, float]:
    matches = _greedy_match(
        predicted_items=predicted_topics,
        specs=topic_specs,
        score_fn=_topic_match_score,
        threshold=0.72,
    )
    matched_keyword_coverages: list[float] = []
    for predicted_index, spec_index in matches:
        topic = predicted_topics[predicted_index]
        spec = topic_specs[spec_index]
        matched_keyword_coverages.append(
            _keyword_coverage(
                f'{topic.get("name", "")} {topic.get("summary", "")}',
                spec.get("required_keywords", []),
            )
        )

    metrics = CountMetrics(
        true_positives=len(matches),
        predicted_total=len(predicted_topics),
        gold_total=len(topic_specs),
    )
    return metrics, _average(matched_keyword_coverages)


def _evaluate_exact_list(
    predicted_items: list[str], gold_items: list[str]
) -> CountMetrics:
    predicted_normalized = {_normalize_text(item) for item in predicted_items if _normalize_text(item)}
    gold_normalized = {_normalize_text(item) for item in gold_items if _normalize_text(item)}
    true_positives = len(predicted_normalized & gold_normalized)
    return CountMetrics(
        true_positives=true_positives,
        predicted_total=len(predicted_normalized),
        gold_total=len(gold_normalized),
    )


def _match_entities(
    predicted_items: list[dict[str, Any]],
    specs: list[dict[str, Any]],
    text_field: str,
) -> list[tuple[int, int]]:
    return _greedy_match(
        predicted_items=predicted_items,
        specs=specs,
        score_fn=lambda predicted_item, spec: _entity_match_score(
            predicted_item, spec, text_field=text_field
        ),
        threshold=0.78,
    )


def _greedy_match(
    predicted_items: list[Any],
    specs: list[dict[str, Any]],
    score_fn: Any,
    threshold: float,
) -> list[tuple[int, int]]:
    scored_pairs: list[tuple[float, int, int]] = []
    for predicted_index, predicted_item in enumerate(predicted_items):
        for spec_index, spec in enumerate(specs):
            score = float(score_fn(predicted_item, spec))
            if score >= threshold:
                scored_pairs.append((score, predicted_index, spec_index))

    scored_pairs.sort(reverse=True)
    matched_predictions: set[int] = set()
    matched_specs: set[int] = set()
    matches: list[tuple[int, int]] = []

    for _, predicted_index, spec_index in scored_pairs:
        if predicted_index in matched_predictions or spec_index in matched_specs:
            continue
        matched_predictions.add(predicted_index)
        matched_specs.add(spec_index)
        matches.append((predicted_index, spec_index))

    return matches


def _topic_match_score(predicted_topic: dict[str, Any], spec: dict[str, Any]) -> float:
    name = str(predicted_topic.get("name") or "")
    summary = str(predicted_topic.get("summary") or "")
    combined_text = f"{name} {summary}".strip()
    alias_score = _best_similarity(name, spec.get("acceptable_names", []))
    keyword_score = _keyword_coverage(combined_text, spec.get("required_keywords", []))
    return max(alias_score, keyword_score)


def _entity_match_score(
    predicted_item: dict[str, Any], spec: dict[str, Any], text_field: str
) -> float:
    predicted_text = str(predicted_item.get(text_field) or "")
    alias_score = _best_similarity(predicted_text, spec.get("acceptable_texts", []))
    keyword_score = _keyword_coverage(predicted_text, spec.get("match_terms", []))
    base_score = max(alias_score, keyword_score)
    timestamp_match = _normalize_text(predicted_item.get("timestamp")) == _normalize_text(
        spec.get("timestamp")
    )
    evidence_match = _evidence_is_valid(
        predicted_item.get("evidence"), spec.get("evidence_substrings", [])
    )

    if evidence_match and timestamp_match:
        return max(base_score, 0.95)
    if evidence_match and keyword_score >= 0.5:
        return max(base_score, 0.88)
    return base_score


def _best_similarity(text: str, candidates: list[str]) -> float:
    normalized_text = _normalize_text(text)
    if not normalized_text or not candidates:
        return 0.0

    best = 0.0
    for candidate in candidates:
        normalized_candidate = _normalize_text(candidate)
        if not normalized_candidate:
            continue
        best = max(
            best,
            difflib.SequenceMatcher(None, normalized_text, normalized_candidate).ratio(),
        )
    return best


def _keyword_coverage(text: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0

    normalized_text = _normalize_text(text)
    if not normalized_text:
        return 0.0

    covered = 0
    for keyword in keywords:
        if _normalize_text(keyword) in normalized_text:
            covered += 1
    return covered / len(keywords)


def _evidence_is_valid(evidence: Any, evidence_substrings: list[str]) -> bool:
    normalized_evidence = _normalize_text(evidence)
    if not normalized_evidence:
        return False
    if not evidence_substrings:
        return True
    return any(
        _normalize_text(substring) in normalized_evidence
        for substring in evidence_substrings
    )


def _load_case_paths(dataset_dir: Path, selected_cases: list[str] | None) -> list[Path]:
    case_dir = dataset_dir / "cases"
    paths = sorted(case_dir.glob("*.json"))
    if selected_cases:
        selected = {case_name for case_name in selected_cases}
        paths = [path for path in paths if path.name in selected]
    return paths


def _load_prediction(
    case_path: Path,
    transcript_document: dict[str, Any],
    predictions_dir: Path | None,
    use_expected_as_predictions: bool,
) -> dict[str, Any]:
    if use_expected_as_predictions:
        return _read_json(case_path.parent.parent / "expected" / case_path.name)

    if predictions_dir:
        return _read_json(predictions_dir / case_path.name)

    meeting = extract_meeting(
        transcript_document["text"],
        turns=transcript_document["turns"],
        participants=transcript_document["participants"],
    )
    return meeting.to_dict()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    lowered = str(value).casefold()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return " ".join(cleaned.split())


def _empty_aggregate() -> dict[str, Any]:
    return {
        "participants": {"tp": 0, "pred": 0, "gold": 0},
        "topics": {"tp": 0, "pred": 0, "gold": 0, "keyword_coverage": []},
        "decisions": {
            "tp": 0,
            "pred": 0,
            "gold": 0,
            "timestamp_exact": 0,
            "timestamp_scored": 0,
            "evidence_valid": 0,
            "evidence_scored": 0,
        },
        "action_items": {
            "tp": 0,
            "pred": 0,
            "gold": 0,
            "timestamp_exact": 0,
            "timestamp_scored": 0,
            "evidence_valid": 0,
            "evidence_scored": 0,
            "owner_exact": 0,
            "owner_scored": 0,
        },
        "open_questions": {
            "tp": 0,
            "pred": 0,
            "gold": 0,
            "timestamp_exact": 0,
            "timestamp_scored": 0,
            "evidence_valid": 0,
            "evidence_scored": 0,
            "owner_exact": 0,
            "owner_scored": 0,
        },
        "summary_keyword_coverage": [],
    }


def _accumulate(aggregate: dict[str, Any], case_report: dict[str, Any]) -> None:
    for key in ("participants", "topics", "decisions", "action_items", "open_questions"):
        aggregate[key]["tp"] += case_report[key]["true_positives"]
        aggregate[key]["pred"] += case_report[key]["predicted_total"]
        aggregate[key]["gold"] += case_report[key]["gold_total"]

    aggregate["summary_keyword_coverage"].append(
        case_report["summary"]["required_keyword_coverage"]
    )
    aggregate["topics"]["keyword_coverage"].append(case_report["topics"]["keyword_coverage"])
    for key in ("decisions", "action_items", "open_questions"):
        aggregate[key]["timestamp_exact"] += case_report[key]["timestamp_exact_count"]
        aggregate[key]["timestamp_scored"] += case_report[key]["matched_items"]
        aggregate[key]["evidence_valid"] += case_report[key]["evidence_valid_count"]
        aggregate[key]["evidence_scored"] += case_report[key]["matched_items"]

    for key in ("action_items", "open_questions"):
        aggregate[key]["owner_exact"] += case_report[key]["owner_exact_count"]
        aggregate[key]["owner_scored"] += case_report[key]["owner_scored_items"]


def _finalize_aggregate(aggregate: dict[str, Any], case_count: int) -> dict[str, Any]:
    summary = {
        "summary_keyword_coverage": _average(aggregate["summary_keyword_coverage"]),
    }
    for key in ("participants", "topics", "decisions", "action_items", "open_questions"):
        counts = CountMetrics(
            true_positives=aggregate[key]["tp"],
            predicted_total=aggregate[key]["pred"],
            gold_total=aggregate[key]["gold"],
        ).to_dict()
        summary[key] = counts

    summary["topics"]["keyword_coverage"] = _average(aggregate["topics"]["keyword_coverage"])
    summary["decisions"]["timestamp_exact_rate"] = _safe_divide(
        aggregate["decisions"]["timestamp_exact"],
        aggregate["decisions"]["timestamp_scored"],
    )
    summary["decisions"]["evidence_valid_rate"] = _safe_divide(
        aggregate["decisions"]["evidence_valid"],
        aggregate["decisions"]["evidence_scored"],
    )
    summary["action_items"]["timestamp_exact_rate"] = _safe_divide(
        aggregate["action_items"]["timestamp_exact"],
        aggregate["action_items"]["timestamp_scored"],
    )
    summary["action_items"]["evidence_valid_rate"] = _safe_divide(
        aggregate["action_items"]["evidence_valid"],
        aggregate["action_items"]["evidence_scored"],
    )
    summary["action_items"]["owner_exact_rate"] = _safe_divide(
        aggregate["action_items"]["owner_exact"],
        aggregate["action_items"]["owner_scored"],
    )
    summary["open_questions"]["timestamp_exact_rate"] = _safe_divide(
        aggregate["open_questions"]["timestamp_exact"],
        aggregate["open_questions"]["timestamp_scored"],
    )
    summary["open_questions"]["evidence_valid_rate"] = _safe_divide(
        aggregate["open_questions"]["evidence_valid"],
        aggregate["open_questions"]["evidence_scored"],
    )
    summary["open_questions"]["owner_exact_rate"] = _safe_divide(
        aggregate["open_questions"]["owner_exact"],
        aggregate["open_questions"]["owner_scored"],
    )
    summary["case_count"] = case_count
    return summary


def _format_report(report: dict[str, Any]) -> str:
    lines = [
        f'Dataset: {report["dataset_dir"]}',
        f'Cases evaluated: {report["cases_evaluated"]}',
        "",
        "Aggregate metrics:",
    ]

    for key in ("participants", "topics", "decisions", "action_items", "open_questions"):
        metrics = report["summary"][key]
        lines.append(
            f"- {key}: precision={metrics['precision']:.3f} "
            f"recall={metrics['recall']:.3f} f1={metrics['f1']:.3f}"
        )

    lines.extend(
        [
            f"- summary keyword coverage: {report['summary']['summary_keyword_coverage']:.3f}",
            f"- topic keyword coverage: {report['summary']['topics']['keyword_coverage']:.3f}",
            f"- decision timestamp exact rate: {report['summary']['decisions']['timestamp_exact_rate']:.3f}",
            f"- decision evidence valid rate: {report['summary']['decisions']['evidence_valid_rate']:.3f}",
            f"- action item owner exact rate: {report['summary']['action_items']['owner_exact_rate']:.3f}",
            f"- action item timestamp exact rate: {report['summary']['action_items']['timestamp_exact_rate']:.3f}",
            f"- open question timestamp exact rate: {report['summary']['open_questions']['timestamp_exact_rate']:.3f}",
            "",
            "Per-case metrics:",
        ]
    )

    for case_report in report["cases"]:
        lines.append(
            f"- {case_report['case']}: "
            f"participants_f1={case_report['participants']['f1']:.3f}, "
            f"topics_f1={case_report['topics']['f1']:.3f}, "
            f"decisions_f1={case_report['decisions']['f1']:.3f}, "
            f"action_items_f1={case_report['action_items']['f1']:.3f}, "
            f"open_questions_f1={case_report['open_questions']['f1']:.3f}"
        )

    return "\n".join(lines)


def _safe_divide(numerator: int | float, denominator: int | float) -> float:
    if not denominator:
        return 0.0
    return float(numerator) / float(denominator)


def _f1(precision: float, recall: float) -> float:
    if not precision or not recall:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _average(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


if __name__ == "__main__":
    main()

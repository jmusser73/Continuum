from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from fact_builder import build_fact_bundle, load_meeting


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate fact-layer person role, relationship, and authority extraction."
    )
    parser.add_argument(
        "--dataset-file",
        default="relation_eval_dataset/cases.json",
        help="JSON dataset describing expected role/relationship/authority facts.",
    )
    parser.add_argument(
        "--extracted-dir",
        default="eval_dataset/expected",
        help="Directory containing extracted meeting JSON files.",
    )
    parser.add_argument(
        "--raw-source-dir",
        default="eval_dataset/cases",
        help="Directory containing raw source JSON files.",
    )
    parser.add_argument(
        "--report-file",
        help="Optional file to write the full JSON report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = json.loads(Path(args.dataset_file).read_text(encoding="utf-8"))
    extracted_dir = Path(args.extracted_dir)
    raw_source_dir = Path(args.raw_source_dir)

    category_totals: dict[str, dict[str, int]] = {
        "roles": {"tp": 0, "fp": 0, "fn": 0},
        "relationships": {"tp": 0, "fp": 0, "fn": 0},
        "authority": {"tp": 0, "fp": 0, "fn": 0},
    }
    per_case: list[dict[str, Any]] = []

    for case in dataset.get("cases", []):
        case_id = str(case.get("case_id") or "")
        extracted_file = str(case.get("extracted_file") or "")
        raw_file = str(case.get("raw_file") or extracted_file)
        meeting = load_meeting(extracted_dir / extracted_file)
        raw_turns = _load_raw_turns(raw_source_dir / raw_file)
        bundle = build_fact_bundle(
            source_id=Path(extracted_file).stem,
            meeting=meeting,
            turns=raw_turns,
        )

        predicted_roles = _extract_role_tuples(bundle)
        expected_roles = {_role_tuple(item) for item in case.get("expected_roles", [])}

        predicted_relationships = _extract_relationship_tuples(bundle)
        expected_relationships = {
            _relationship_tuple(item) for item in case.get("expected_relationships", [])
        }

        predicted_authority = _extract_authority_tuples(bundle)
        expected_authority = {_authority_tuple(item) for item in case.get("expected_authority", [])}

        roles_metrics = _update_counts(category_totals["roles"], predicted_roles, expected_roles)
        relationship_metrics = _update_counts(
            category_totals["relationships"], predicted_relationships, expected_relationships
        )
        authority_metrics = _update_counts(
            category_totals["authority"], predicted_authority, expected_authority
        )

        per_case.append(
            {
                "case_id": case_id,
                "roles": roles_metrics,
                "relationships": relationship_metrics,
                "authority": authority_metrics,
                "predicted": {
                    "roles": sorted(predicted_roles),
                    "relationships": sorted(predicted_relationships),
                    "authority": sorted(predicted_authority),
                },
            }
        )

    aggregate = {
        category: _metrics_from_counts(counts) for category, counts in category_totals.items()
    }
    report = {
        "dataset_file": args.dataset_file,
        "extracted_dir": args.extracted_dir,
        "raw_source_dir": args.raw_source_dir,
        "aggregate": aggregate,
        "per_case": per_case,
    }

    if args.report_file:
        report_path = Path(args.report_file)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Dataset: {args.dataset_file}")
    print(f"Extracted meetings: {args.extracted_dir}")
    print(f"Raw sources: {args.raw_source_dir}")
    print(f"Cases evaluated: {len(per_case)}")
    print("")
    print("Aggregate metrics:")
    for category in ("roles", "relationships", "authority"):
        metrics = aggregate[category]
        print(
            f"- {category}: precision={metrics['precision']:.3f} "
            f"recall={metrics['recall']:.3f} f1={metrics['f1']:.3f}"
        )
    print("")
    print("Per-case metrics:")
    for item in per_case:
        print(
            f"- {item['case_id']}: "
            f"roles_f1={item['roles']['f1']:.3f}, "
            f"relationships_f1={item['relationships']['f1']:.3f}, "
            f"authority_f1={item['authority']['f1']:.3f}"
        )


def _load_raw_turns(path: Path) -> list[dict[str, Any]] | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    conversation = data.get("conversation")
    if not isinstance(conversation, list):
        return None
    return conversation


def _extract_role_tuples(bundle: Any) -> set[tuple[str, str, str, str]]:
    result: set[tuple[str, str, str, str]] = set()
    for claim in bundle.claims:
        if claim.claim_type != "person_role":
            continue
        result.add(
            (
                str(claim.metadata.get("person_name") or ""),
                str(claim.metadata.get("role_title") or ""),
                str(claim.metadata.get("organization") or ""),
                str(claim.metadata.get("authority_level") or ""),
            )
        )
    return result


def _extract_relationship_tuples(bundle: Any) -> set[tuple[str, str, str]]:
    result: set[tuple[str, str, str]] = set()
    for claim in bundle.claims:
        if claim.claim_type != "person_relationship":
            continue
        result.add(
            (
                str(claim.metadata.get("person_name") or ""),
                str(claim.metadata.get("relationship_type") or ""),
                str(claim.metadata.get("related_person") or ""),
            )
        )
    return result


def _extract_authority_tuples(bundle: Any) -> set[tuple[str, str]]:
    result: set[tuple[str, str]] = set()
    for claim in bundle.claims:
        if claim.claim_type != "person_authority":
            continue
        result.add(
            (
                str(claim.metadata.get("person_name") or ""),
                str(claim.metadata.get("authority_kind") or ""),
            )
        )
    return result


def _role_tuple(item: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(item.get("person_name") or ""),
        str(item.get("role_title") or ""),
        str(item.get("organization") or ""),
        str(item.get("authority_level") or ""),
    )


def _relationship_tuple(item: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(item.get("person_name") or ""),
        str(item.get("relationship_type") or ""),
        str(item.get("related_person") or ""),
    )


def _authority_tuple(item: dict[str, Any]) -> tuple[str, str]:
    return (
        str(item.get("person_name") or ""),
        str(item.get("authority_kind") or ""),
    )


def _update_counts(
    totals: dict[str, int],
    predicted: set[tuple[Any, ...]],
    expected: set[tuple[Any, ...]],
) -> dict[str, float]:
    tp = len(predicted & expected)
    fp = len(predicted - expected)
    fn = len(expected - predicted)
    totals["tp"] += tp
    totals["fp"] += fp
    totals["fn"] += fn
    return _metrics_from_counts({"tp": tp, "fp": fp, "fn": fn})


def _metrics_from_counts(counts: dict[str, int]) -> dict[str, float]:
    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


if __name__ == "__main__":
    main()

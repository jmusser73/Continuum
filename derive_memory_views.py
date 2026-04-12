from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from fact_schemas import ClaimFact, FactBundle, ThreadView
from postgres_store import PostgresMemoryStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Derive conservative memory views from append-only fact bundles."
    )
    parser.add_argument(
        "fact_dir",
        nargs="?",
        help="Directory containing fact bundle JSON files. Optional when loading bundles from Postgres.",
    )
    parser.add_argument(
        "--output-dir",
        default="memory_views",
        help="Directory to write derived thread views.",
    )
    parser.add_argument(
        "--postgres-dsn",
        default=None,
        help="Optional Postgres DSN. When set, views are also persisted to Postgres.",
    )
    parser.add_argument(
        "--init-postgres",
        action="store_true",
        help="Create Postgres tables before writing views.",
    )
    parser.add_argument(
        "--skip-file-output",
        action="store_true",
        help="Do not write view JSON files when persisting to Postgres.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    postgres_dsn = args.postgres_dsn or os.getenv("FACT_MEMORY_POSTGRES_DSN", "").strip() or None
    if args.skip_file_output and not postgres_dsn:
        raise SystemExit("`--skip-file-output` requires `--postgres-dsn` or FACT_MEMORY_POSTGRES_DSN.")
    if not args.fact_dir and not postgres_dsn:
        raise SystemExit("Provide `fact_dir` or configure Postgres storage.")
    store = PostgresMemoryStore(postgres_dsn) if postgres_dsn else None
    if store and args.init_postgres:
        store.ensure_schema()
    output_dir = Path(args.output_dir)
    bundles = _load_fact_bundles(Path(args.fact_dir)) if args.fact_dir else store.load_fact_bundles()
    views = derive_thread_views(bundles)

    if not args.skip_file_output:
        output_dir.mkdir(parents=True, exist_ok=True)
        for view in views:
            path = output_dir / f"{view.thread_id}.json"
            path.write_text(json.dumps(view.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        (output_dir / "index.json").write_text(
            json.dumps([view.to_dict() for view in views], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if store:
        store.replace_thread_views(views)

    destinations: list[str] = []
    if not args.skip_file_output:
        destinations.append(str(output_dir))
    if store:
        destinations.append("postgres")
    print(f"Derived {len(views)} memory view(s) into {', '.join(destinations) or 'no destination'}")


def derive_thread_views(bundles: list[FactBundle]) -> list[ThreadView]:
    views: dict[str, ThreadView] = {}
    for bundle in bundles:
        participants = bundle.source_document.participants
        local_topics = [claim for claim in bundle.claims if claim.claim_type == "topic_summary" and claim.topic_hint]
        for claim in bundle.claims:
            if claim.claim_type in {"person_role", "person_relationship", "person_authority"}:
                continue
            thread_id, display_name, thread_type, note = _thread_for_claim(
                claim,
                bundle.source_document.source_id,
                local_topics,
            )
            view = views.get(thread_id)
            if not view:
                view = ThreadView(
                    thread_id=thread_id,
                    display_name=display_name,
                    thread_type=thread_type,
                    provenance="derived_from_facts",
                )
                views[thread_id] = view

            if bundle.source_document.source_id not in view.source_ids:
                view.source_ids.append(bundle.source_document.source_id)
            if claim.fact_id not in view.claim_ids:
                view.claim_ids.append(claim.fact_id)
            for participant in participants:
                if participant not in view.participants:
                    view.participants.append(participant)
            if note and note not in view.notes:
                view.notes.append(note)

            _merge_claim_into_view(view, claim)

        _merge_person_views(views, bundle, local_topics)

    return sorted(views.values(), key=lambda item: item.display_name.casefold())


def _merge_claim_into_view(view: ThreadView, claim: ClaimFact) -> None:
    record = {
        "claim_id": claim.fact_id,
        "claim_type": claim.claim_type,
        "text": claim.text,
        "status": claim.status,
        "owner": claim.owner,
        "due_date": claim.due_date,
        "topic_hint": claim.topic_hint,
        "source_refs": [ref.to_dict() for ref in claim.source_refs],
        "metadata": claim.metadata,
    }
    view.history.append(record)

    if claim.claim_type == "decision":
        _remove_matching_current_claims(view, claim)
        if claim.status != "superseded":
            view.current_claims.append(record)
    elif claim.claim_type == "action_item":
        _remove_matching_current_claims(view, claim)
        if claim.status in {None, "open", "blocked"}:
            view.current_claims.append(record)
            if claim.fact_id not in view.unresolved_claim_ids:
                view.unresolved_claim_ids.append(claim.fact_id)
        else:
            _remove_unresolved_match(view, claim)
    elif claim.claim_type == "open_question":
        _remove_matching_current_claims(view, claim)
        if claim.status in {None, "open"}:
            view.current_claims.append(record)
            if claim.fact_id not in view.unresolved_claim_ids:
                view.unresolved_claim_ids.append(claim.fact_id)
        else:
            _remove_unresolved_match(view, claim)
    elif claim.claim_type == "topic_summary":
        view.current_claims = [
            current for current in view.current_claims if current.get("claim_type") != "topic_summary"
        ]
        view.current_claims.append(record)

    snapshot = view.status_snapshot
    snapshot["decision_count"] = snapshot.get("decision_count", 0) + (1 if claim.claim_type == "decision" else 0)
    snapshot["action_item_count"] = snapshot.get("action_item_count", 0) + (1 if claim.claim_type == "action_item" else 0)
    snapshot["open_question_count"] = snapshot.get("open_question_count", 0) + (1 if claim.claim_type == "open_question" else 0)


def _thread_for_claim(
    claim: ClaimFact,
    source_id: str,
    local_topics: list[ClaimFact],
) -> tuple[str, str, str, str | None]:
    local_hint = claim.topic_hint or _infer_local_topic_hint(claim, local_topics)
    if local_hint:
        thread_id = _slugify(local_hint)
        return thread_id, local_hint, "explicit_topic", None

    if claim.topic_hint:
        topic_name = claim.metadata.get("topic_name") or claim.text
        thread_id = _slugify(str(topic_name))
        return thread_id, str(topic_name), "explicit_topic", None

    display_name = {
        "decision": "Source decisions",
        "action_item": "Source follow-up actions",
        "open_question": "Source unresolved questions",
        "source_summary": "Source context",
    }.get(claim.claim_type, "Source context")
    thread_id = f"{source_id}-{_slugify(display_name)}"
    note = (
        "This view is a conservative source-local fallback because the claim did not carry "
        "a stable thread identity."
    )
    return thread_id, display_name, "source_local_fallback", note


def _merge_person_views(
    views: dict[str, ThreadView],
    bundle: FactBundle,
    local_topics: list[ClaimFact],
) -> None:
    participants = list(bundle.source_document.participants)
    for participant in participants:
        thread_id = f"person-{_slugify(participant)}"
        view = views.get(thread_id)
        if not view:
            view = ThreadView(
                thread_id=thread_id,
                display_name=participant,
                thread_type="person",
                provenance="derived_from_facts",
            )
            views[thread_id] = view

        if bundle.source_document.source_id not in view.source_ids:
            view.source_ids.append(bundle.source_document.source_id)
        for other_participant in participants:
            if other_participant not in view.participants:
                view.participants.append(other_participant)

        for record in _person_context_records(bundle, participant, local_topics):
            if record["claim_id"] in view.claim_ids:
                continue
            view.claim_ids.append(record["claim_id"])
            view.history.append(record)
            if not any(_claim_match_key(current.get("text")) == _claim_match_key(record.get("text")) for current in view.current_claims):
                view.current_claims.append(record)

        snapshot = view.status_snapshot
        snapshot["person_context_count"] = len(view.current_claims)
        if not view.notes:
            view.notes.append("This person view is derived from participant mentions and person-linked context in source materials.")


def _infer_local_topic_hint(claim: ClaimFact, local_topics: list[ClaimFact]) -> str | None:
    if claim.claim_type not in {"decision", "action_item", "open_question"}:
        return None
    if not local_topics:
        return None

    claim_terms = set(_meaningful_terms(" ".join(
        [
            claim.text,
            " ".join(ref.evidence or "" for ref in claim.source_refs),
            claim.metadata.get("resolution_note") or "",
        ]
    )))
    if not claim_terms:
        return None

    scored: list[tuple[int, ClaimFact]] = []
    for topic in local_topics:
        topic_terms = set(_meaningful_terms(" ".join([topic.topic_hint or "", topic.text])))
        overlap = len(claim_terms & topic_terms)
        if overlap <= 0:
            continue
        scored.append((overlap, topic))

    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_topic = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else -1
    if best_score < 1 or best_score == second_score:
        return None
    return best_topic.topic_hint


def _person_context_records(
    bundle: FactBundle,
    participant: str,
    local_topics: list[ClaimFact],
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    seen: set[str] = set()
    normalized_name = _claim_match_key(participant)
    first_name = normalized_name.split()[0] if normalized_name else ""
    possessive_first = f"{first_name} s" if first_name else ""

    def add_record(text: str, source_refs: list[dict[str, object]] | None = None, *, metadata: dict[str, object] | None = None) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        key = _claim_match_key(cleaned)
        if not key or key in seen:
            return
        seen.add(key)
        records.append(
            {
                "claim_id": f"{bundle.source_document.source_id}-{_slugify(participant)}-{len(records) + 1}",
                "claim_type": "person_context",
                "text": cleaned,
                "status": None,
                "owner": None,
                "due_date": None,
                "topic_hint": participant,
                "source_refs": source_refs or [],
                "metadata": metadata or {},
            }
        )

    source_summary_claim = next((claim for claim in bundle.claims if claim.claim_type == "source_summary"), None)
    if source_summary_claim:
        add_record(
            f"Participant in this communication. Source summary: {source_summary_claim.text.strip()}",
            [ref.to_dict() for ref in source_summary_claim.source_refs],
            metadata={"source_kind": "source_summary"},
        )
    elif bundle.source_document.summary.strip():
        add_record(
            f"Participant in this communication. Source summary: {bundle.source_document.summary.strip()}",
            [
                {
                    "source_id": bundle.source_document.source_id,
                    "source_type": bundle.source_document.source_type,
                    "timestamp": None,
                    "speaker": None,
                    "evidence": bundle.source_document.summary.strip(),
                }
            ],
            metadata={"source_kind": "source_summary"},
        )

    for topic in local_topics:
        topic_name = _claim_match_key(topic.topic_hint or "")
        if normalized_name and normalized_name in topic_name or (possessive_first and possessive_first in topic_name):
            text = topic.text.strip()
            label = topic.topic_hint or participant
            add_record(
                f"{label}: {text}",
                [ref.to_dict() for ref in topic.source_refs],
                metadata={"source_kind": "topic_summary"},
            )

    for claim in bundle.claims:
        if claim.claim_type in {"person_role", "person_authority"}:
            person_name = _claim_match_key(claim.metadata.get("person_name"))
            if person_name != normalized_name:
                continue
            add_record(
                claim.text,
                [ref.to_dict() for ref in claim.source_refs],
                metadata={
                    "source_kind": claim.claim_type,
                    "authority_level": claim.metadata.get("authority_level"),
                    "authority_kind": claim.metadata.get("authority_kind"),
                    "role_title": claim.metadata.get("role_title"),
                    "organization": claim.metadata.get("organization"),
                    "related_person": claim.metadata.get("related_person"),
                    "relationship_type": claim.metadata.get("relationship_type"),
                },
            )
            continue
        if claim.claim_type == "person_relationship":
            person_name = _claim_match_key(claim.metadata.get("person_name"))
            related_person = _claim_match_key(claim.metadata.get("related_person"))
            if person_name == normalized_name:
                add_record(
                    claim.text,
                    [ref.to_dict() for ref in claim.source_refs],
                    metadata={
                        "source_kind": claim.claim_type,
                        "relationship_direction": "outbound",
                        "authority_level": claim.metadata.get("authority_level"),
                        "authority_kind": claim.metadata.get("authority_kind"),
                        "role_title": claim.metadata.get("role_title"),
                        "organization": claim.metadata.get("organization"),
                        "related_person": claim.metadata.get("related_person"),
                        "relationship_type": claim.metadata.get("relationship_type"),
                    },
                )
            elif related_person == normalized_name:
                add_record(
                    claim.text,
                    [ref.to_dict() for ref in claim.source_refs],
                    metadata={
                        "source_kind": claim.claim_type,
                        "relationship_direction": "inbound",
                        "authority_level": claim.metadata.get("authority_level"),
                        "authority_kind": claim.metadata.get("authority_kind"),
                        "role_title": claim.metadata.get("role_title"),
                        "organization": claim.metadata.get("organization"),
                        "related_person": claim.metadata.get("person_name"),
                        "relationship_type": claim.metadata.get("relationship_type"),
                    },
                )
            continue

        if claim.claim_type not in {"decision", "action_item", "open_question"}:
            continue
        haystacks = [
            claim.text,
            claim.topic_hint or "",
            " ".join(ref.evidence or "" for ref in claim.source_refs),
        ]
        haystack = _claim_match_key(" ".join(haystacks))
        if normalized_name and normalized_name not in haystack and first_name and first_name not in haystack:
            continue
        add_record(
            claim.text,
            [ref.to_dict() for ref in claim.source_refs],
            metadata={"source_kind": claim.claim_type, "status": claim.status},
        )

    return records


def _load_fact_bundles(fact_dir: Path) -> list[FactBundle]:
    bundles: list[FactBundle] = []
    for path in sorted(fact_dir.glob("*.json")):
        if not path.is_file() or path.name == "index.json":
            continue
        bundles.append(FactBundle(**json.loads(path.read_text(encoding="utf-8"))))
    return bundles


def _slugify(value: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "-" for ch in value.strip())
    collapsed = "-".join(part for part in cleaned.split("-") if part)
    return collapsed or "thread"


def _remove_matching_current_claims(view: ThreadView, claim: ClaimFact) -> None:
    claim_type = claim.claim_type
    claim_key = _claim_match_key(claim.text)
    if not claim_key:
        return
    view.current_claims = [
        current
        for current in view.current_claims
        if not (
            current.get("claim_type") == claim_type
            and _claim_match_key(current.get("text")) == claim_key
        )
    ]


def _remove_unresolved_match(view: ThreadView, claim: ClaimFact) -> None:
    claim_key = _claim_match_key(claim.text)
    if not claim_key:
        return
    retained_ids: list[str] = []
    for claim_id in view.unresolved_claim_ids:
        matching_current = next(
            (current for current in view.current_claims if current.get("claim_id") == claim_id),
            None,
        )
        if matching_current and _claim_match_key(matching_current.get("text")) == claim_key:
            continue
        retained_ids.append(claim_id)
    view.unresolved_claim_ids = retained_ids


def _claim_match_key(value: str | None) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (value or "").casefold())
    return " ".join(cleaned.split())


def _meaningful_terms(value: str) -> list[str]:
    normalized = _claim_match_key(value)
    stop_words = {
        "the", "a", "an", "and", "or", "to", "of", "for", "on", "in", "is", "was", "were",
        "will", "this", "that", "with", "after", "before", "during", "now", "still", "their",
        "they", "team", "from", "into", "until", "back", "week", "today", "friday", "tuesday",
    }
    return [term for term in normalized.split() if term not in stop_words]


if __name__ == "__main__":
    main()

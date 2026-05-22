from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from fact_schemas import FactBundle, ThreadView
from llm_backend import call_json_llm
from postgres_store import PostgresMemoryStore
from vector_index import load_vector_index, search_vector_index

CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}
DEFAULT_GATE_CONFIG: dict[str, Any] = {
    "default": {
        "thread_min_confidence": "high",
        "thread_min_gap": 1,
        "require_thread_support": True,
        "require_thread_sources": True,
        "source_min_confidence": "medium",
        "source_min_gap": 0,
        "require_source_grounding": True,
    },
    "by_intent": {
        "changes": {"thread_min_gap": 0},
        "thread_state": {
            "thread_min_confidence": "medium",
            "thread_min_gap": 0,
            "require_thread_sources": False,
        },
        "action_items": {"thread_min_confidence": "medium", "thread_min_gap": 0},
        "decisions": {"thread_min_confidence": "medium", "thread_min_gap": 0},
        "open_questions": {"thread_min_confidence": "medium", "thread_min_gap": 0},
    },
}


def load_thread_views(
    views_dir: str | Path | None = None,
    *,
    postgres_dsn: str | None = None,
) -> list[ThreadView]:
    dsn = postgres_dsn or postgres_memory_dsn()
    if dsn:
        return PostgresMemoryStore(dsn).load_thread_views()
    if views_dir is None:
        raise ValueError("`views_dir` is required when Postgres storage is not configured.")
    directory = Path(views_dir)
    index_path = directory / "index.json"
    if index_path.is_file():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        return [ThreadView(**item) for item in data]

    views: list[ThreadView] = []
    for path in sorted(directory.glob("*.json")):
        if not path.is_file() or path.name == "index.json":
            continue
        views.append(ThreadView(**json.loads(path.read_text(encoding="utf-8"))))
    return views


def load_fact_bundles(
    fact_dir: str | Path | None = None,
    *,
    postgres_dsn: str | None = None,
) -> list[FactBundle]:
    dsn = postgres_dsn or postgres_memory_dsn()
    if dsn:
        return PostgresMemoryStore(dsn).load_fact_bundles()
    if fact_dir is None:
        raise ValueError("`fact_dir` is required when Postgres storage is not configured.")
    directory = Path(fact_dir)
    bundles: list[FactBundle] = []
    for path in sorted(directory.glob("*.json")):
        if not path.is_file() or path.name == "index.json":
            continue
        bundles.append(FactBundle(**json.loads(path.read_text(encoding="utf-8"))))
    return bundles


def classify_query_intent(question: str) -> str:
    normalized = _normalize(question)
    if any(
        phrase in normalized
        for phrase in ("what changed", "what s changed", "latest changes", "latest update", "changed")
    ):
        return "changes"
    if any(
        phrase in normalized
        for phrase in (
            "action item",
            "action items",
            "follow up",
            "follow-up",
            "todo",
            "to do",
            "task",
            "tasks",
            "still open",
            "assigned",
            "work is assigned",
        )
    ):
        return "action_items"
    if any(
        phrase in normalized
        for phrase in (
            "status",
            "what happened",
            "what is going on",
            "what s going on",
            "what is happening",
            "where do things stand",
        )
    ) and not any(
        phrase in normalized
        for phrase in (
            "what decisions",
            "what action items",
            "what open questions",
            "what questions",
        )
    ):
        return "thread_state"
    if any(term in normalized for term in ("decision", "decisions", "decided", "approve", "approved")):
        return "decisions"
    if any(term in normalized for term in ("open question", "open questions", "unresolved", "question", "questions")):
        return "open_questions"
    return "thread_state"


def query_mode() -> str:
    return os.getenv("FACT_QUERY_MODE", "exact").strip().lower() or "exact"


def vector_index_dir() -> str:
    return os.getenv("FACT_VECTOR_INDEX_DIR", "vector_index")


def semantic_cache_dir() -> str:
    return os.getenv("FACT_QUERY_CACHE_DIR", "fact_query_cache")


def postgres_memory_dsn() -> str | None:
    value = os.getenv("FACT_MEMORY_POSTGRES_DSN", "").strip()
    return value or None


def load_query_gate_config(config_path: str | Path | None = None) -> dict[str, Any]:
    if config_path is None:
        env_path = os.getenv("FACT_QUERY_GATE_CONFIG")
        if env_path:
            config_path = env_path
        else:
            config_path = Path(__file__).with_name("query_gate_config.json")

    path = Path(config_path)
    if not path.is_file():
        return json.loads(json.dumps(DEFAULT_GATE_CONFIG))

    data = json.loads(path.read_text(encoding="utf-8"))
    merged = json.loads(json.dumps(DEFAULT_GATE_CONFIG))
    merged["default"].update(data.get("default", {}))
    merged["by_intent"].update(data.get("by_intent", {}))
    return merged


def list_threads(views: list[ThreadView]) -> list[dict[str, Any]]:
    return [
        {
            "thread_id": view.thread_id,
            "display_name": view.display_name,
            "thread_type": view.thread_type,
            "source_ids": list(view.source_ids),
        }
        for view in views
    ]


def ask_fact_memory(
    views: list[ThreadView],
    question: str,
    bundles: list[FactBundle] | None = None,
    vector_index: dict[str, Any] | None = None,
) -> dict[str, Any]:
    intent = classify_query_intent(question)
    route = route_query(views, bundles or [], question, intent, vector_index=vector_index)
    if route["path"] == "thread":
        primary: ThreadView = route["thread"]
        matched: list[ThreadView] = route["matched_threads"]
        primary_bundles: list[FactBundle] = route["primary_bundles"]
        supplemental_bundles: list[FactBundle] = route["supplemental_bundles"]
        return {
            "query": question,
            "intent": intent,
            "retrieval_path": route["path_mode"],
            "retrieval_confidence": route["confidence"],
            "escalated": route["escalated"],
            "routing_reasons": route["reasons"],
            "gate_recommendation": route.get("gate_recommendation"),
            "route_diagnostics": route.get("diagnostics"),
            "timing_ms": route.get("timing_ms"),
            "matched_threads": [thread_summary(view) for view in matched],
            "matched_sources": [source_bundle_summary(bundle) for bundle in supplemental_bundles],
            "answer": render_thread_answer(primary, question, intent, primary_bundles, supplemental_bundles),
            "context_payload": build_thread_context_payload(
                primary,
                question,
                intent,
                primary_bundles,
                supplemental_bundles,
            ),
            "sources": collect_thread_sources(primary, question, intent, primary_bundles, supplemental_bundles),
        }

    if route["path"] == "source":
        source_matches: list[FactBundle] = route["source_bundles"]
        return {
            "query": question,
            "intent": intent,
            "retrieval_path": route["path_mode"],
            "retrieval_confidence": route["confidence"],
            "escalated": route["escalated"],
            "routing_reasons": route["reasons"],
            "gate_recommendation": route.get("gate_recommendation"),
            "route_diagnostics": route.get("diagnostics"),
            "timing_ms": route.get("timing_ms"),
            "matched_threads": [],
            "matched_sources": [source_bundle_summary(bundle) for bundle in source_matches],
            "answer": render_source_bundle_answer(source_matches, question, intent),
            "context_payload": build_source_context_payload(source_matches, question, intent),
            "sources": collect_source_bundle_sources(source_matches, question, intent),
        }

    return {
        "query": question,
        "intent": intent,
        "retrieval_path": "none",
        "retrieval_confidence": "low",
        "escalated": route["escalated"],
        "routing_reasons": route["reasons"],
        "gate_recommendation": route.get("gate_recommendation"),
        "route_diagnostics": route.get("diagnostics"),
        "timing_ms": route.get("timing_ms"),
        "matched_threads": [],
        "matched_sources": [],
        "answer": "No matching thread view found. Use the thread list to inspect available thread names.",
        "context_payload": {
            "entity_type": "unknown",
            "query_intent": intent,
            "direct_state": [],
            "broader_context": [],
            "authority_signals": [],
            "evidence": [],
        },
        "sources": [],
    }


def route_query(
    views: list[ThreadView],
    bundles: list[FactBundle],
    question: str,
    intent: str,
    vector_index: dict[str, Any] | None = None,
) -> dict[str, Any]:
    route_start = time.perf_counter()
    mode = query_mode()
    vector_index_load_ms = 0.0

    exact_thread_start = time.perf_counter()
    exact_thread_candidates = score_exact_thread_candidates(views, question, intent)
    exact_thread_ms = (time.perf_counter() - exact_thread_start) * 1000.0
    exact_source_start = time.perf_counter()
    exact_source_candidates = score_exact_source_candidates(bundles, question, intent)
    exact_source_ms = (time.perf_counter() - exact_source_start) * 1000.0
    diagnostics = build_route_diagnostics(exact_thread_candidates, exact_source_candidates)
    diagnostics["vector_index"] = {
        "enabled": mode in {"semantic", "auto"},
        "loaded": False,
        "document_count": len((vector_index or {}).get("documents", [])),
    }
    diagnostics["timing_ms"] = {
        "vector_index_load": round(vector_index_load_ms, 3),
        "exact_thread_scoring": round(exact_thread_ms, 3),
        "exact_source_scoring": round(exact_source_ms, 3),
        "semantic_thread_selection": 0.0,
        "semantic_source_selection": 0.0,
        "total": 0.0,
    }
    gate_recommendation = recommend_query_path(intent, diagnostics)

    exact_thread = exact_thread_candidates[0] if exact_thread_candidates else None
    exact_source = exact_source_candidates[0] if exact_source_candidates else None

    if _prefer_exact_source_over_thread(question, exact_thread, exact_source):
        explicit_only = bool(exact_source.get("explicit_scope_bonus"))
        selected_bundles = _selected_exact_source_bundles(exact_source_candidates, explicit_only=explicit_only)
        if explicit_only:
            preference_reason = "Question explicitly scoped retrieval to a source document."
        else:
            preference_reason = "Question asked for a speaker-specific statement and this source contains the best grounded turn."
        return {
            "path": "source",
            "path_mode": "exact_source",
            "confidence": exact_source["confidence"],
            "escalated": False,
            "reasons": exact_source["reasons"] + [preference_reason],
            "gate_recommendation": gate_recommendation,
            "diagnostics": diagnostics,
            "source_bundles": selected_bundles,
            "timing_ms": _finalize_timing(diagnostics, route_start),
        }

    if exact_thread and exact_thread["confidence"] == "high" and mode != "auto":
        matched = [item["view"] for item in exact_thread_candidates[:3]]
        primary_bundles = _bundles_for_view(bundles, exact_thread["view"])
        supplemental = select_supplemental_bundles(bundles, exact_thread["view"], question, intent)
        return {
            "path": "thread",
            "path_mode": "exact_thread",
            "confidence": exact_thread["confidence"],
            "escalated": False,
            "reasons": exact_thread["reasons"],
            "gate_recommendation": gate_recommendation,
            "diagnostics": diagnostics,
            "thread": exact_thread["view"],
            "matched_threads": matched,
            "primary_bundles": primary_bundles,
            "supplemental_bundles": supplemental,
            "timing_ms": _finalize_timing(diagnostics, route_start),
        }

    if mode == "auto":
        if gate_recommendation == "exact_thread" and exact_thread:
            matched = [item["view"] for item in exact_thread_candidates[:3]]
            primary_bundles = _bundles_for_view(bundles, exact_thread["view"])
            supplemental = select_supplemental_bundles(bundles, exact_thread["view"], question, intent)
            return {
                "path": "thread",
                "path_mode": "exact_thread",
                "confidence": exact_thread["confidence"],
                "escalated": False,
                "reasons": exact_thread["reasons"] + ["Calibrated gate accepted the exact thread match."],
                "gate_recommendation": gate_recommendation,
                "diagnostics": diagnostics,
                "thread": exact_thread["view"],
                "matched_threads": matched,
                "primary_bundles": primary_bundles,
                "supplemental_bundles": supplemental,
                "timing_ms": _finalize_timing(diagnostics, route_start),
            }
        if gate_recommendation == "exact_source" and exact_source:
            return {
                "path": "source",
                "path_mode": "exact_source",
                "confidence": exact_source["confidence"],
                "escalated": False,
                "reasons": exact_source["reasons"] + ["Calibrated gate accepted the exact source fallback."],
                "gate_recommendation": gate_recommendation,
                "diagnostics": diagnostics,
                "source_bundles": _selected_exact_source_bundles(exact_source_candidates),
                "timing_ms": _finalize_timing(diagnostics, route_start),
            }
        mode = "semantic"

    if mode == "exact":
        if exact_thread:
            matched = [item["view"] for item in exact_thread_candidates[:3]]
            primary_bundles = _bundles_for_view(bundles, exact_thread["view"])
            supplemental = select_supplemental_bundles(bundles, exact_thread["view"], question, intent)
            return {
                "path": "thread",
                "path_mode": "exact_thread",
                "confidence": exact_thread["confidence"],
                "escalated": False,
                "reasons": exact_thread["reasons"],
                "gate_recommendation": gate_recommendation,
                "diagnostics": diagnostics,
                "thread": exact_thread["view"],
                "matched_threads": matched,
                "primary_bundles": primary_bundles,
                "supplemental_bundles": supplemental,
                "timing_ms": _finalize_timing(diagnostics, route_start),
            }
        if exact_source:
            return {
                "path": "source",
                "path_mode": "exact_source",
                "confidence": exact_source["confidence"],
                "escalated": False,
                "reasons": exact_source["reasons"],
                "gate_recommendation": gate_recommendation,
                "diagnostics": diagnostics,
                "source_bundles": _selected_exact_source_bundles(exact_source_candidates),
                "timing_ms": _finalize_timing(diagnostics, route_start),
            }
        return {
            "path": "none",
            "escalated": False,
            "gate_recommendation": gate_recommendation,
            "diagnostics": diagnostics,
            "reasons": ["No exact thread or source candidate met the minimum threshold."],
            "timing_ms": _finalize_timing(diagnostics, route_start),
        }

    if mode == "semantic":
        if _semantic_mode_accepts_exact_thread(gate_recommendation, exact_thread):
            matched = [item["view"] for item in exact_thread_candidates[:3]]
            primary_bundles = _bundles_for_view(bundles, exact_thread["view"])
            supplemental = select_supplemental_bundles(bundles, exact_thread["view"], question, intent)
            return {
                "path": "thread",
                "path_mode": "exact_thread",
                "confidence": exact_thread["confidence"],
                "escalated": False,
                "reasons": (
                    exact_thread["reasons"]
                    + ["Semantic mode preserved the structurally strong exact thread match."]
                ),
                "gate_recommendation": gate_recommendation,
                "diagnostics": diagnostics,
                "thread": exact_thread["view"],
                "matched_threads": matched,
                "primary_bundles": primary_bundles,
                "supplemental_bundles": supplemental,
                "timing_ms": _finalize_timing(diagnostics, route_start),
            }
        if _semantic_mode_accepts_exact_source(gate_recommendation, exact_source):
            return {
                "path": "source",
                "path_mode": "exact_source",
                "confidence": exact_source["confidence"],
                "escalated": False,
                "reasons": (
                    exact_source["reasons"]
                    + ["Semantic mode preserved the structurally strong exact source fallback."]
                ),
                "gate_recommendation": gate_recommendation,
                "diagnostics": diagnostics,
                "source_bundles": _selected_exact_source_bundles(exact_source_candidates),
                "timing_ms": _finalize_timing(diagnostics, route_start),
            }

    if mode in {"semantic", "auto"} and vector_index is None:
        vector_load_start = time.perf_counter()
        vector_index = load_vector_index(vector_index_dir())
        vector_index_load_ms = (time.perf_counter() - vector_load_start) * 1000.0
        diagnostics["timing_ms"]["vector_index_load"] = round(vector_index_load_ms, 3)
        diagnostics["vector_index"]["loaded"] = bool(vector_index)
        diagnostics["vector_index"]["document_count"] = len((vector_index or {}).get("documents", []))

    semantic_thread_start = time.perf_counter()
    semantic_thread_result = _semantic_select_threads(views, question, intent, limit=3, vector_index=vector_index)
    diagnostics["timing_ms"]["semantic_thread_selection"] = round(
        (time.perf_counter() - semantic_thread_start) * 1000.0,
        3,
    )
    diagnostics["semantic_thread"] = semantic_thread_result["diagnostics"]
    semantic_threads = semantic_thread_result["selected"]
    if semantic_threads:
        primary = semantic_threads[0]
        primary_bundles = _bundles_for_view(bundles, primary)
        supplemental = select_supplemental_bundles(bundles, primary, question, intent)
        return {
            "path": "thread",
            "path_mode": "semantic_thread",
            "confidence": "medium",
            "escalated": True,
            "reasons": _semantic_routing_reasons(exact_thread, exact_source, "thread"),
            "gate_recommendation": gate_recommendation,
            "diagnostics": diagnostics,
            "thread": primary,
            "matched_threads": semantic_threads,
            "primary_bundles": primary_bundles,
            "supplemental_bundles": supplemental,
            "timing_ms": _finalize_timing(diagnostics, route_start),
        }

    if exact_thread and gate_recommendation == "exact_thread":
        matched = [item["view"] for item in exact_thread_candidates[:3]]
        primary_bundles = _bundles_for_view(bundles, exact_thread["view"])
        supplemental = select_supplemental_bundles(bundles, exact_thread["view"], question, intent)
        return {
            "path": "thread",
            "path_mode": "exact_thread",
            "confidence": exact_thread["confidence"],
            "escalated": True,
            "reasons": (
                exact_thread["reasons"]
                + ["Semantic thread selection found nothing stronger, so the grounded exact thread match was kept."]
            ),
            "gate_recommendation": gate_recommendation,
            "diagnostics": diagnostics,
            "thread": exact_thread["view"],
            "matched_threads": matched,
            "primary_bundles": primary_bundles,
            "supplemental_bundles": supplemental,
            "timing_ms": _finalize_timing(diagnostics, route_start),
        }

    semantic_source_start = time.perf_counter()
    semantic_source_result = _semantic_select_source_bundles(bundles, question, intent, vector_index=vector_index)
    diagnostics["timing_ms"]["semantic_source_selection"] = round(
        (time.perf_counter() - semantic_source_start) * 1000.0,
        3,
    )
    diagnostics["semantic_source"] = semantic_source_result["diagnostics"]
    semantic_sources = semantic_source_result["selected"]
    if semantic_sources:
        return {
            "path": "source",
            "path_mode": "semantic_source",
            "confidence": "medium",
            "escalated": True,
            "reasons": _semantic_routing_reasons(exact_thread, exact_source, "source"),
            "gate_recommendation": gate_recommendation,
            "diagnostics": diagnostics,
            "source_bundles": semantic_sources,
            "timing_ms": _finalize_timing(diagnostics, route_start),
        }

    if exact_thread:
        matched = [item["view"] for item in exact_thread_candidates[:3]]
        primary_bundles = _bundles_for_view(bundles, exact_thread["view"])
        supplemental = select_supplemental_bundles(bundles, exact_thread["view"], question, intent)
        return {
            "path": "thread",
            "path_mode": "exact_thread",
            "confidence": exact_thread["confidence"],
            "escalated": True,
            "reasons": (exact_thread["reasons"] + ["Semantic escalation produced no stronger thread match."]),
            "gate_recommendation": gate_recommendation,
            "diagnostics": diagnostics,
            "thread": exact_thread["view"],
            "matched_threads": matched,
            "primary_bundles": primary_bundles,
            "supplemental_bundles": supplemental,
            "timing_ms": _finalize_timing(diagnostics, route_start),
        }

    if exact_source:
        return {
            "path": "source",
            "path_mode": "exact_source",
            "confidence": exact_source["confidence"],
            "escalated": True,
            "reasons": (exact_source["reasons"] + ["Semantic escalation produced no stronger source match."]),
            "gate_recommendation": gate_recommendation,
            "diagnostics": diagnostics,
            "source_bundles": _selected_exact_source_bundles(exact_source_candidates),
            "timing_ms": _finalize_timing(diagnostics, route_start),
        }

    return {
        "path": "none",
        "escalated": True,
        "gate_recommendation": gate_recommendation,
        "diagnostics": diagnostics,
        "reasons": ["No exact candidate was strong enough and semantic escalation found nothing usable."],
        "timing_ms": _finalize_timing(diagnostics, route_start),
    }


def _finalize_timing(diagnostics: dict[str, Any], route_start: float) -> dict[str, float]:
    timing = diagnostics.get("timing_ms") or {}
    timing["total"] = round((time.perf_counter() - route_start) * 1000.0, 3)
    diagnostics["timing_ms"] = timing
    return timing


def build_route_diagnostics(
    exact_thread_candidates: list[dict[str, Any]],
    exact_source_candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "exact_thread": _candidate_diagnostics(exact_thread_candidates, candidate_type="thread"),
        "exact_source": _candidate_diagnostics(exact_source_candidates, candidate_type="source"),
    }


def recommend_query_path(intent: str, diagnostics: dict[str, Any], config: dict[str, Any] | None = None) -> str:
    config = config or load_query_gate_config()
    thresholds = dict(config.get("default", {}))
    thresholds.update(config.get("by_intent", {}).get(intent, {}))

    thread_diag = diagnostics.get("exact_thread") or {}
    source_diag = diagnostics.get("exact_source") or {}

    if _thread_gate_accepts(thread_diag, thresholds):
        return "exact_thread"
    if _source_gate_accepts(source_diag, thresholds):
        return "exact_source"
    return "semantic"


def score_exact_thread_candidates(
    views: list[ThreadView],
    question: str,
    intent: str,
) -> list[dict[str, Any]]:
    normalized_question = _normalize(question)
    candidates: list[dict[str, Any]] = []
    for view in views:
        rank = _thread_match_rank(view, normalized_question, intent)
        if rank < 0:
            continue
        identity_bonus = _identity_thread_type_bonus(view, normalized_question, intent)
        support_bonus = 2 if _thread_has_current_support(view, intent) else 0
        source_bonus = 1 if _thread_has_sources(view, intent) else 0
        score = rank + identity_bonus + support_bonus + source_bonus
        candidates.append(
            {
                "view": view,
                "score": score,
                "match_rank": rank,
                "identity_bonus": identity_bonus,
                "support_bonus": support_bonus,
                "source_bonus": source_bonus,
                "confidence": "medium",
                "reasons": _exact_thread_reasons(view, rank, identity_bonus, support_bonus, source_bonus),
            }
        )
    candidates.sort(
        key=lambda item: (
            item["score"],
            item.get("identity_bonus", 0),
            item.get("match_rank", 0),
            item.get("support_bonus", 0),
            item.get("source_bonus", 0),
            1 if item["view"].thread_type == "explicit_topic" else 0,
        ),
        reverse=True,
    )
    if candidates:
        top_score = candidates[0]["score"]
        close_count = sum(1 for item in candidates if item["score"] >= top_score - 1)
        for item in candidates:
            item["confidence"] = _score_to_confidence(item["score"], ambiguous=close_count > 1)
    return candidates


def score_exact_source_candidates(
    bundles: list[FactBundle],
    question: str,
    intent: str,
) -> list[dict[str, Any]]:
    normalized_question = _normalize(question)
    candidates: list[dict[str, Any]] = []
    for bundle in bundles:
        rank = _bundle_match_score(bundle, normalized_question)
        if rank <= 0:
            continue
        explicit_scope_bonus = 3 if _question_explicitly_targets_source_bundle(question, bundle) else 0
        source_bonus = 1 if _bundle_has_sources(bundle, question, intent) else 0
        speaker_turn_bonus = _source_grounded_turn_bonus(bundle, question)
        score = rank + source_bonus + explicit_scope_bonus + speaker_turn_bonus
        candidates.append(
            {
                "bundle": bundle,
                "score": score,
                "explicit_scope_bonus": explicit_scope_bonus,
                "source_bonus": source_bonus,
                "speaker_turn_bonus": speaker_turn_bonus,
                "confidence": "medium",
                "reasons": _exact_source_reasons(bundle, rank, source_bonus, explicit_scope_bonus, speaker_turn_bonus),
            }
        )
    candidates.sort(key=lambda item: item["score"], reverse=True)
    if candidates:
        top_score = candidates[0]["score"]
        close_count = sum(1 for item in candidates if item["score"] >= top_score - 1)
        for item in candidates:
            item["confidence"] = _score_to_confidence(item["score"], ambiguous=close_count > 1)
    return candidates


def select_threads(views: list[ThreadView], question: str, limit: int = 3) -> list[ThreadView]:
    normalized_question = _normalize(question)
    intent = classify_query_intent(question)
    matches: list[tuple[int, ThreadView]] = []
    for view in views:
        match_rank = _thread_match_rank(view, normalized_question, intent)
        if match_rank < 0:
            continue
        matches.append((match_rank, view))
    matches.sort(key=lambda item: item[0], reverse=True)
    if matches:
        return [view for _, view in matches[:limit]]

    if query_mode() != "semantic":
        return []
    return _semantic_select_threads(views, question, intent, limit=limit).get("selected", [])


def thread_summary(view: ThreadView) -> dict[str, Any]:
    return {
        "thread_id": view.thread_id,
        "display_name": view.display_name,
        "thread_type": view.thread_type,
        "source_ids": list(view.source_ids),
    }


def source_bundle_summary(bundle: FactBundle) -> dict[str, Any]:
    return {
        "source_id": bundle.source_document.source_id,
        "source_type": bundle.source_document.source_type,
        "title": bundle.source_document.title,
        "participants": list(bundle.source_document.participants),
        "provenance_label": _render_source_bundle_label(bundle),
    }


def build_thread_context_payload(
    view: ThreadView,
    question: str,
    intent: str,
    primary_bundles: list[FactBundle] | None = None,
    supplemental_bundles: list[FactBundle] | None = None,
) -> dict[str, Any]:
    primary_bundles = primary_bundles or []
    supplemental_bundles = supplemental_bundles or []
    if view.thread_type == "person":
        return _build_person_context_payload(view, primary_bundles, supplemental_bundles, question)

    current = _prioritized_current_claims(view)
    direct_state = [_render_claim_with_status(claim) for claim in current[:6]]
    broader_context: list[str] = []
    summary = next(
        (
            bundle.source_document.summary.strip()
            for bundle in reversed(primary_bundles)
            if bundle.source_document.summary.strip()
        ),
        "",
    )
    if summary:
        broader_context.append(summary)
    related_signals = _same_source_related_claims(primary_bundles, view, limit=3)
    broader_context.extend(_claim_text_with_status(claim) for claim in related_signals)
    evidence = collect_thread_sources(view, question, intent, primary_bundles, supplemental_bundles)
    return {
        "entity_type": "thread",
        "thread_type": view.thread_type,
        "display_name": view.display_name,
        "query_intent": intent,
        "direct_state": _dedupe_texts(direct_state),
        "broader_context": _dedupe_texts(broader_context),
        "authority_signals": [],
        "evidence": [_annotate_source_payload(item) for item in evidence[:6]],
    }


def build_source_context_payload(
    bundles: list[FactBundle],
    question: str,
    intent: str,
) -> dict[str, Any]:
    relevant = _collect_relevant_bundle_claims(bundles, question, intent)
    broader_context = [
        bundle.source_document.summary.strip()
        for bundle in bundles
        if bundle.source_document.summary.strip()
    ]
    return {
        "entity_type": "source_fallback",
        "query_intent": intent,
        "direct_state": _dedupe_texts([_claim_text_with_status(claim) for claim in relevant[:6]]),
        "broader_context": _dedupe_texts(broader_context),
        "authority_signals": [],
        "evidence": [_annotate_source_payload(item) for item in collect_source_bundle_sources(bundles, question, intent)[:6]],
    }


def render_thread_answer(
    view: ThreadView,
    question: str,
    intent: str,
    primary_bundles: list[FactBundle] | None = None,
    supplemental_bundles: list[FactBundle] | None = None,
) -> str:
    primary_bundles = primary_bundles or []
    supplemental_bundles = supplemental_bundles or []
    if view.thread_type == "person" and intent == "thread_state":
        return _render_person_thread_answer(view, primary_bundles, supplemental_bundles, question)
    if intent == "decisions":
        decisions = [claim for claim in view.current_claims if claim.get("claim_type") == "decision"]
        if not decisions:
            if supplemental_bundles:
                return render_source_bundle_answer(supplemental_bundles, question, intent)
            return "No current decisions found for this thread."
        answer = "Decisions: " + "; ".join(claim["text"] for claim in decisions[:6]) + "."
        return _append_supplemental_context(answer, primary_bundles, supplemental_bundles, question, intent)

    if intent == "action_items":
        items = [claim for claim in view.current_claims if claim.get("claim_type") == "action_item"]
        if not items:
            if supplemental_bundles:
                return render_source_bundle_answer(supplemental_bundles, question, intent)
            return "No open or active action items found for this thread."
        answer = "Action items: " + "; ".join(
            _render_claim_with_status(claim) for claim in items[:6]
        ) + "."
        return _append_supplemental_context(answer, primary_bundles, supplemental_bundles, question, intent)

    if intent == "open_questions":
        questions = [claim for claim in view.current_claims if claim.get("claim_type") == "open_question"]
        if not questions:
            if supplemental_bundles:
                return render_source_bundle_answer(supplemental_bundles, question, intent)
            return "No unresolved questions found for this thread."
        answer = "Open questions: " + "; ".join(
            _render_claim_with_status(claim) for claim in questions[:6]
        ) + "."
        return _append_supplemental_context(answer, primary_bundles, supplemental_bundles, question, intent)

    if intent == "changes":
        recent = view.history[-6:]
        if not recent:
            if supplemental_bundles:
                return render_source_bundle_answer(supplemental_bundles, question, intent)
            return "No recorded changes for this thread."
        answer = "Recent changes: " + "; ".join(_render_history_claim(claim) for claim in recent) + "."
        return _append_supplemental_context(answer, primary_bundles, supplemental_bundles, question, intent)

    current = _prioritized_current_claims(view)
    if current:
        if _is_sparse_thread_state(current):
            return _render_sparse_thread_state_answer(
                view,
                current,
                primary_bundles,
                supplemental_bundles,
                question,
            )
        answer = f"{view.display_name}: " + "; ".join(_render_claim_with_status(claim) for claim in current) + "."
        evidence = _first_evidence_snippet(current)
        if evidence:
            answer += f" Evidence: {evidence}."
        return _append_supplemental_context(answer, primary_bundles, supplemental_bundles, question, intent)
    if view.notes:
        answer = f"{view.display_name}: {' '.join(view.notes)}"
        return _append_supplemental_context(answer, primary_bundles, supplemental_bundles, question, intent)
    answer = f"{view.display_name}: No current claims."
    return _append_supplemental_context(answer, primary_bundles, supplemental_bundles, question, intent)


def collect_thread_sources(
    view: ThreadView,
    question: str,
    intent: str,
    primary_bundles: list[FactBundle] | None = None,
    supplemental_bundles: list[FactBundle] | None = None,
) -> list[dict[str, Any]]:
    primary_bundles = primary_bundles or []
    supplemental_bundles = supplemental_bundles or []
    collected: list[dict[str, Any]] = []
    claims = _prioritized_current_claims(view) if intent != "changes" else view.history[-6:]
    seen: set[tuple[str, str | None, str | None, str | None]] = set()
    if view.thread_type == "person" and intent != "changes":
        person_claims = _sorted_person_claims(
            [claim for claim in view.current_claims if claim.get("claim_type") == "person_context"]
        )
        for claim in person_claims:
            for source in claim.get("source_refs", []):
                key = _source_ref_key(source)
                if key in seen:
                    continue
                seen.add(key)
                collected.append(_annotate_source_payload(source))
    for claim in claims:
        for source in claim.get("source_refs", []):
            key = _source_ref_key(source)
            if key in seen:
                continue
            seen.add(key)
            collected.append(_annotate_source_payload(source))
    if (collected and not supplemental_bundles) or intent == "changes":
        return collected

    for claim in reversed(view.history):
        for source in claim.get("source_refs", []):
            key = _source_ref_key(source)
            if key in seen:
                continue
            seen.add(key)
            collected.append(_annotate_source_payload(source))
            if len(collected) >= 3:
                return _extend_with_context_sources(
                    collected,
                    seen,
                    primary_bundles,
                    supplemental_bundles,
                    question,
                    intent,
                )
    return _extend_with_context_sources(
        collected,
        seen,
        primary_bundles,
        supplemental_bundles,
        question,
        intent,
    )


def _render_sparse_thread_state_answer(
    view: ThreadView,
    current: list[dict[str, Any]],
    primary_bundles: list[FactBundle],
    supplemental_bundles: list[FactBundle],
    question: str,
) -> str:
    thread_summary = next(
        (str(claim.get("text") or "").strip() for claim in current if claim.get("claim_type") == "topic_summary"),
        "",
    )
    broader_context = next(
        (
            bundle.source_document.summary.strip()
            for bundle in reversed(primary_bundles)
            if bundle.source_document.summary.strip()
        ),
        "",
    )
    related_signals = _same_source_related_claims(primary_bundles, view, limit=3)

    fragments: list[str] = []
    if thread_summary:
        fragments.append(f"{view.display_name}: {thread_summary}")
    else:
        fragments.append(f"{view.display_name}: No direct thread-local state was extracted")

    if broader_context and _normalize(broader_context) != _normalize(thread_summary):
        fragments.append(f"In the same source, the broader context was {broader_context}")

    if related_signals:
        fragments.append(
            "Related signals from the same source included "
            + "; ".join(_claim_text_with_status(claim) for claim in related_signals)
        )
    else:
        fragments.append(
            "No thread-specific decisions, action items, or unresolved questions were attached to this thread"
        )

    evidence = _first_evidence_snippet(current)
    if evidence:
        fragments.append(f"Evidence: {evidence}")

    answer = _join_sentences(fragments)
    supplemental = _supplemental_context_snippets(primary_bundles, supplemental_bundles, question, "thread_state")
    if supplemental:
        supplemental = [snippet for snippet in supplemental if _normalize(snippet) not in _normalize(answer)]
    if supplemental:
        answer = _join_sentences([answer, "Additional source-local context: " + "; ".join(supplemental[:3])])
    return answer


def _render_person_thread_answer(
    view: ThreadView,
    primary_bundles: list[FactBundle],
    supplemental_bundles: list[FactBundle],
    question: str,
) -> str:
    current = [claim for claim in view.current_claims if claim.get("claim_type") == "person_context"]
    if not current:
        answer = f"{view.display_name}: No person-specific context has been extracted yet."
        return _append_supplemental_context(answer, primary_bundles, supplemental_bundles, question, "thread_state")

    sorted_current = _sorted_person_claims(current)
    role_attributes = _person_role_attributes(sorted_current)
    role_summaries = [_render_person_role_summary(attribute) for attribute in role_attributes]
    relationship_attributes = _person_relationship_attributes(sorted_current)
    relationship_summaries = [
        _clean_text(attribute.get("summary"))
        for attribute in relationship_attributes
        if _clean_text(attribute.get("summary"))
    ]
    identity_summary_claims = _person_identity_summary_claims(sorted_current)
    identity_summaries = [_render_person_identity_summary_claim(claim) for claim in identity_summary_claims]
    if role_summaries:
        primary_statement = role_summaries[0]
    elif relationship_summaries:
        primary_statement = relationship_summaries[0]
    elif identity_summaries:
        primary_statement = identity_summaries[0]
    else:
        primary_statement = sorted_current[0]["text"]
    fragments = [f"{view.display_name}: {primary_statement}"]
    remaining_relationship_summaries = [
        summary for summary in relationship_summaries if _normalize(summary) != _normalize(primary_statement)
    ]
    if remaining_relationship_summaries:
        fragments.append("Relationships: " + "; ".join(remaining_relationship_summaries[:3]))
    remaining_identity_summaries = [
        summary for summary in identity_summaries if _normalize(summary) != _normalize(primary_statement)
    ]
    if remaining_identity_summaries:
        fragments.append("Context: " + "; ".join(remaining_identity_summaries[:2]))
    if not role_summaries and not relationship_summaries:
        topic_context = [
            snippet
            for snippet in _primary_bundle_topic_context(primary_bundles)
            if _normalize(snippet) not in {_normalize(primary_statement), *[_normalize(text) for text in remaining_identity_summaries]}
        ]
        if topic_context:
            fragments.append("Topic context: " + "; ".join(topic_context[:1]))
    additional = []
    relationship_summary_keys = {
        _normalize(_clean_text(attribute.get("summary")))
        for attribute in relationship_attributes
        if _clean_text(attribute.get("summary"))
    }
    identity_summary_keys = {_normalize(summary) for summary in identity_summaries if summary}
    for claim in sorted_current:
        rendered = _render_person_claim_for_context(claim)
        normalized_rendered = _normalize(rendered)
        if claim in identity_summary_claims:
            rendered = _render_person_identity_summary_claim(claim)
            normalized_rendered = _normalize(rendered)
        if normalized_rendered == _normalize(primary_statement):
            continue
        if normalized_rendered in relationship_summary_keys:
            continue
        if normalized_rendered in identity_summary_keys:
            continue
        additional.append(rendered)
    if not role_summaries and not relationship_summaries and not identity_summaries:
        existing_additional = {_normalize(text) for text in additional}
        for snippet in _primary_bundle_topic_context(primary_bundles):
            normalized_snippet = _normalize(snippet)
            if normalized_snippet in existing_additional:
                continue
            existing_additional.add(normalized_snippet)
            additional.append(snippet)
    if additional and not (role_summaries or relationship_summaries):
        fragments.append("Additional context: " + "; ".join(additional[:2]))
    answer = _join_sentences(fragments)
    if not (role_summaries or relationship_summaries):
        supplemental = _supplemental_context_snippets(primary_bundles, supplemental_bundles, question, "thread_state")
        if supplemental:
            supplemental = [snippet for snippet in supplemental if _normalize(snippet) not in _normalize(answer)]
        if supplemental:
            answer = _join_sentences([answer, "Additional source-local context: " + "; ".join(supplemental[:2])])
    return answer


def _build_person_context_payload(
    view: ThreadView,
    primary_bundles: list[FactBundle],
    supplemental_bundles: list[FactBundle],
    question: str,
) -> dict[str, Any]:
    current = [claim for claim in view.current_claims if claim.get("claim_type") == "person_context"]
    sorted_current = _sorted_person_claims(current)
    role_attributes = _person_role_attributes(sorted_current)
    role_signals = [_render_person_role_summary(attribute) for attribute in role_attributes]
    relationship_attributes = _person_relationship_attributes(sorted_current)
    relationship_signals = [_clean_text(attribute.get("summary")) for attribute in relationship_attributes]
    identity_summary_signals = [
        _render_person_identity_summary_claim(claim)
        for claim in _person_identity_summary_claims(sorted_current)
    ]
    extraction_status = _person_extraction_status(primary_bundles)
    broader_context = [
        _render_person_claim_for_context(claim)
        for claim in sorted_current
        if str((claim.get("metadata") or {}).get("source_kind") or "") in {"source_summary", "topic_summary"}
    ]
    evidence = collect_thread_sources(view, question, "thread_state", primary_bundles, supplemental_bundles)
    authority_events = _person_authority_events(sorted_current)
    authority_signals: list[str] = []
    for claim in sorted_current:
        metadata = claim.get("metadata") or {}
        source_kind = str(metadata.get("source_kind") or "")
        if source_kind == "person_authority":
            authority_kind = str(metadata.get("authority_kind") or "authority_signal")
            authority_signals.append(f"{authority_kind}: {_render_person_claim_for_context(claim)}")
        elif source_kind == "decision":
            authority_signals.append(f"Decision-linked mention: {_render_person_claim_for_context(claim)}")
        elif source_kind == "action_item":
            authority_signals.append(f"Action-item linkage: {_render_person_claim_for_context(claim)}")
    return {
        "entity_type": "person",
        "display_name": view.display_name,
        "query_intent": "thread_state",
        "direct_state": _dedupe_texts(
            role_signals[:2]
            + relationship_signals[:2]
            + identity_summary_signals[:2]
            + [_render_person_claim_for_context(claim) for claim in sorted_current[:2]]
        ),
        "role_attributes": role_attributes[:4],
        "relationship_attributes": relationship_attributes[:6],
        "relationship_extraction": extraction_status,
        "broader_context": _dedupe_texts(broader_context[:3]),
        "authority_signals": _dedupe_texts(authority_signals[:4]),
        "authority_events": authority_events[:6],
        "evidence": evidence[:6],
    }


def _person_role_attributes(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    attributes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for claim in claims:
        metadata = claim.get("metadata") or {}
        if str(metadata.get("source_kind") or "") != "person_role":
            continue
        title = _humanize_role_title(_clean_text(metadata.get("role_title")))
        organization = _clean_text(metadata.get("organization"))
        authority_level = _clean_text(metadata.get("authority_level"))
        normalized_key = _normalize("||".join([title, organization, authority_level, str(claim.get("text") or "")]))
        if not normalized_key or normalized_key in seen:
            continue
        seen.add(normalized_key)
        attributes.append(
            {
                "title": title or None,
                "organization": organization or None,
                "authority_level": authority_level or None,
                "summary": _render_person_role_from_metadata(metadata, claim.get("text")),
                "supporting_text": _clean_text(claim.get("text")) or None,
            }
        )
    return attributes


def _render_person_role_summary(attribute: dict[str, Any]) -> str:
    return _clean_text(attribute.get("summary")) or _clean_text(attribute.get("supporting_text"))


def _person_identity_summary_claims(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        claim
        for claim in claims
        if str((claim.get("metadata") or {}).get("source_kind") or "") in {"source_summary", "topic_summary"}
    ]


def _render_person_identity_summary_claim(claim: dict[str, Any]) -> str:
    text = _clean_text(claim.get("text"))
    prefixes = (
        "Participant in this communication. Source summary: ",
        "Participant in this communication. ",
        "Source summary: ",
    )
    for prefix in prefixes:
        if text.startswith(prefix):
            return text[len(prefix) :].strip()
    return text


def _person_authority_events(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    seen: set[str] = set()
    for claim in claims:
        metadata = claim.get("metadata") or {}
        source_kind = str(metadata.get("source_kind") or "")
        if source_kind not in {"person_authority", "decision", "action_item"}:
            continue
        summary = _render_person_claim_for_context(claim)
        kind = str(metadata.get("authority_kind") or source_kind)
        key = _normalize(f"{kind}||{summary}")
        if not key or key in seen:
            continue
        seen.add(key)
        first_source = next(iter(claim.get("source_refs") or []), {})
        events.append(
            {
                "kind": kind,
                "summary": summary,
                "status": claim.get("status"),
                "owner": claim.get("owner"),
                "timestamp": first_source.get("timestamp"),
                "speaker": first_source.get("speaker"),
            }
        )
    return events


def _person_extraction_status(primary_bundles: list[FactBundle]) -> dict[str, Any]:
    statuses: list[dict[str, Any]] = []
    for bundle in primary_bundles:
        status = bundle.source_document.metadata.get("relationship_extraction")
        if isinstance(status, dict):
            statuses.append(status)
    if not statuses:
        return {}
    attempted = any(bool(status.get("attempted")) for status in statuses)
    backend_configured = any(bool(status.get("backend_configured")) for status in statuses)
    success = any(bool(status.get("success")) for status in statuses)
    extracted_count = sum(int(status.get("extracted_count") or 0) for status in statuses)
    reasons = [str(status.get("reason") or "") for status in statuses if str(status.get("reason") or "")]
    error_codes = [str(status.get("error_code") or "") for status in statuses if str(status.get("error_code") or "")]
    max_attempt_count = max(int(status.get("attempt_count") or 0) for status in statuses)
    result = {
        "attempted": attempted,
        "backend_configured": backend_configured,
        "success": success,
        "extracted_count": extracted_count,
    }
    if reasons:
        result["reasons"] = _dedupe_texts(reasons)
    if error_codes:
        result["error_codes"] = _dedupe_texts(error_codes)
    if max_attempt_count > 0:
        result["attempt_count"] = max_attempt_count
    if any(bool(status.get("transient")) for status in statuses):
        result["transient_failure"] = True
    return result


def _person_relationship_attributes(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    attributes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for claim in claims:
        metadata = claim.get("metadata") or {}
        if str(metadata.get("source_kind") or "") != "person_relationship":
            continue
        related_person = _clean_text(metadata.get("related_person"))
        relationship_type = _clean_text(metadata.get("relationship_type"))
        summary = _render_person_relationship_from_metadata(metadata, claim.get("text"))
        key = _normalize(f"{related_person}||{relationship_type}||{summary}")
        if not key or key in seen:
            continue
        seen.add(key)
        attributes.append(
            {
                "related_person": related_person or None,
                "relationship_type": relationship_type or None,
                "direction": _clean_text(metadata.get("relationship_direction")) or "outbound",
                "summary": summary,
                "supporting_text": _clean_text(claim.get("text")) or None,
            }
        )
    return sorted(attributes, key=_person_relationship_attribute_priority, reverse=True)


def _person_relationship_attribute_priority(attribute: dict[str, Any]) -> tuple[int, int, str]:
    relationship_type = _clean_text(attribute.get("relationship_type"))
    direction = _clean_text(attribute.get("direction")) or "outbound"
    type_priority = {
        "reports_to": 7,
        "manager_of": 7,
        "hired_by": 6,
        "mentor": 6,
        "approver": 5,
        "assigner": 4,
        "collaborator": 3,
        "friend": 2,
    }.get(relationship_type, 1)
    direction_priority = 1 if direction == "outbound" else 0
    related_person = _normalize(attribute.get("related_person"))
    return (type_priority, direction_priority, related_person)


def _render_person_claim_for_context(claim: dict[str, Any]) -> str:
    metadata = claim.get("metadata") or {}
    if str(metadata.get("source_kind") or "") == "person_role":
        return _render_person_role_from_metadata(metadata, claim.get("text"))
    if str(metadata.get("source_kind") or "") == "person_relationship":
        return _render_person_relationship_from_metadata(metadata, claim.get("text"))
    return _clean_text(claim.get("text"))


def _render_person_role_from_metadata(metadata: dict[str, Any], fallback_text: Any) -> str:
    title = _humanize_role_title(_clean_text(metadata.get("role_title")))
    organization = _clean_text(metadata.get("organization"))
    authority_level = _clean_text(metadata.get("authority_level")).replace("_", " ")
    if title and organization:
        summary = f"{title} at {organization}"
    elif title:
        summary = title
    else:
        summary = _clean_text(fallback_text)
    if authority_level and authority_level not in _normalize(summary):
        return f"{summary} ({authority_level})"
    return summary


def _render_person_relationship_from_metadata(metadata: dict[str, Any], fallback_text: Any) -> str:
    related_person = _clean_text(metadata.get("related_person"))
    relationship_type = _clean_text(metadata.get("relationship_type"))
    direction = _clean_text(metadata.get("relationship_direction")) or "outbound"
    if relationship_type == "collaborator" and related_person:
        return f"Has worked closely with {related_person}."
    if relationship_type == "hired_by" and related_person and direction == "inbound":
        return f"Hired {related_person}."
    if relationship_type == "hired_by" and related_person:
        return f"Was hired by {related_person}."
    if relationship_type == "mentor" and related_person and direction == "inbound":
        return f"Mentored {related_person}."
    if relationship_type == "mentor" and related_person:
        return f"Describes {related_person} as a mentor."
    if relationship_type == "manager_of" and related_person and direction == "inbound":
        return f"Reports to {related_person}."
    if relationship_type == "manager_of" and related_person:
        return f"Manages {related_person}."
    if relationship_type == "reports_to" and related_person and direction == "inbound":
        return f"Manages {related_person}."
    if relationship_type == "reports_to" and related_person:
        return f"Reports to {related_person}."
    if relationship_type == "approver" and related_person and direction == "inbound":
        return f"Has work approved by {related_person}."
    if relationship_type == "approver" and related_person:
        return f"Approves {related_person}'s requests."
    if relationship_type == "assigner" and related_person and direction == "inbound":
        return f"Was assigned work by {related_person}."
    if relationship_type == "assigner" and related_person:
        return f"Assigned work to {related_person}."
    if relationship_type == "friend" and related_person:
        return f"Describes {related_person} as a friend."
    return _clean_text(fallback_text)


def _humanize_role_title(value: str) -> str:
    if not value:
        return ""
    acronym_map = {
        "vp": "VP",
        "cto": "CTO",
        "ceo": "CEO",
        "cfo": "CFO",
        "coo": "COO",
    }
    lowercase_words = {"of", "and", "at", "for", "to", "in"}
    words = []
    for index, word in enumerate(value.split()):
        normalized = word.casefold()
        if normalized in acronym_map:
            words.append(acronym_map[normalized])
        elif index > 0 and normalized in lowercase_words:
            words.append(normalized)
        else:
            words.append(word.capitalize())
    return " ".join(words)


def select_source_bundles(
    bundles: list[FactBundle],
    question: str,
    intent: str,
) -> list[FactBundle]:
    if not bundles:
        return []

    if query_mode() == "semantic":
        selected = _semantic_select_source_bundles(bundles, question, intent).get("selected", [])
        if selected:
            return selected

    normalized_question = _normalize(question)
    scores: list[tuple[int, FactBundle]] = []
    for bundle in bundles:
        score = _bundle_match_score(bundle, normalized_question)
        if score > 0:
            scores.append((score, bundle))
    scores.sort(key=lambda item: (item[0], item[1].source_document.source_id), reverse=True)
    return [bundle for _, bundle in scores[:3]]


def render_source_bundle_answer(bundles: list[FactBundle], question: str, intent: str) -> str:
    if not bundles:
        return "No matching source-local facts found."

    relevant = _collect_relevant_bundle_claims(bundles, question, intent)
    matched_claims = _collect_query_matched_bundle_claims(bundles, question, intent)
    turn_snippets = _relevant_turn_snippets(bundles, question, limit=3)
    source_ids = [bundle.source_document.source_id for bundle in bundles]
    source_label = ", ".join(source_ids)
    if intent == "changes":
        if relevant:
            return (
                f"No stable thread view matched yet. Source-local changes from {source_label}: "
                + "; ".join(_claim_text_with_status(claim) for claim in relevant[:6])
                + "."
            )
        return f"No stable thread view matched yet. No material source-local changes were found in {source_label}."

    if intent == "decisions":
        if relevant:
            return (
                f"No stable thread view matched yet. Source-local decisions from {source_label}: "
                + "; ".join(_claim_text_with_status(claim) for claim in relevant[:6])
                + "."
            )
        return f"No stable thread view matched yet. No source-local decisions were found in {source_label}."

    if intent == "action_items":
        if relevant:
            return (
                f"No stable thread view matched yet. Source-local action items from {source_label}: "
                + "; ".join(_claim_text_with_status(claim) for claim in relevant[:6])
                + "."
            )
        return f"No stable thread view matched yet. No source-local action items were found in {source_label}."

    if intent == "open_questions":
        if relevant:
            return (
                f"No stable thread view matched yet. Source-local open questions from {source_label}: "
                + "; ".join(_claim_text_with_status(claim) for claim in relevant[:6])
                + "."
            )
        return f"No stable thread view matched yet. No source-local open questions were found in {source_label}."

    latest_summary = next(
        (bundle.source_document.summary.strip() for bundle in reversed(bundles) if bundle.source_document.summary.strip()),
        "",
    )
    if turn_snippets:
        if _question_requests_speaker_statement(question) and turn_snippets[0].get("speaker_match"):
            return (
                f"No stable thread view matched yet. Grounded source turn from {source_label}: "
                f"{_render_turn_snippet(turn_snippets[0])}."
            )
        grounded = "; ".join(_render_turn_snippet(turn) for turn in turn_snippets[:3])
        details = matched_claims or relevant
        if details:
            fact_details = "; ".join(_claim_text_with_status(claim) for claim in details[:3])
            return (
                f"No stable thread view matched yet. Grounded source turns from {source_label}: "
                f"{grounded} Additional current facts: {fact_details}."
            )
        if latest_summary:
            return (
                f"No stable thread view matched yet. Grounded source turns from {source_label}: "
                f"{grounded} Source summary: {latest_summary}"
            )
        return f"No stable thread view matched yet. Grounded source turns from {source_label}: {grounded}."
    if relevant:
        details = "; ".join(_claim_text_with_status(claim) for claim in relevant[:4])
        if latest_summary:
            return (
                f"No stable thread view matched yet. Source-local context from {source_label}: "
                f"{latest_summary} Current facts: {details}."
            )
        return (
            f"No stable thread view matched yet. Source-local context from {source_label}: "
            + details
            + "."
        )
    if latest_summary:
        return f"No stable thread view matched yet. Source-local context from {source_label}: {latest_summary}"
    return f"No stable thread view matched yet. No source-local context was found in {source_label}."


def collect_source_bundle_sources(bundles: list[FactBundle], question: str, intent: str) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    seen: set[tuple[str, str | None, str | None, str | None]] = set()
    for claim in _collect_relevant_bundle_claims(bundles, question, intent):
        for source in claim.source_refs:
            source_dict = source.to_dict()
            key = _source_ref_key(source_dict)
            if key in seen:
                continue
            seen.add(key)
            collected.append(_annotate_source_payload(source_dict))
    return collected


def _thread_match_rank(view: ThreadView, normalized_question: str, intent: str) -> int:
    display = _normalize(view.display_name)
    if not display:
        return -1
    if view.thread_type == "source_local_fallback":
        return -1
    if not _thread_supports_intent(view, intent):
        return -1
    if (
        view.thread_type == "person"
        and not _question_requests_identity(normalized_question)
        and not _question_requests_speaker_statement(normalized_question)
        and not _question_mentions_display_name(normalized_question, display)
    ):
        return -1
    question_terms = set(_meaningful_terms(normalized_question))
    display_tokens = set(display.split())
    if normalized_question == display:
        return 4
    if display in normalized_question:
        return 3
    question_tokens = set(normalized_question.split())
    if display_tokens and display_tokens.issubset(question_tokens):
        return 2
    if question_terms and question_terms.issubset(display_tokens):
        return 2
    thread_terms = _thread_match_terms(view)
    overlap = len(question_terms & thread_terms)
    if overlap >= 3:
        return 3
    if _content_overlap_supports_exact_thread(question_terms, overlap):
        return 1
    return -1


def _identity_thread_type_bonus(view: ThreadView, normalized_question: str, intent: str) -> int:
    if intent != "thread_state" or not _question_requests_identity(normalized_question):
        return 0
    if view.thread_type == "person":
        return 2
    if view.thread_type == "explicit_topic":
        return -1
    return 0


def _semantic_select_threads(
    views: list[ThreadView],
    question: str,
    intent: str,
    limit: int = 3,
    vector_index: dict[str, Any] | None = None,
) -> dict[str, Any]:
    candidates = [
        view
        for view in views
        if view.thread_type != "source_local_fallback" and _thread_supports_intent(view, intent)
    ]
    diagnostics = {
        "candidate_count_before": len(candidates),
        "candidate_count_after": len(candidates),
        "vector_used": False,
        "vector_hit_count": 0,
        "cache_hit": False,
    }
    if not candidates:
        return {"selected": [], "diagnostics": diagnostics}
    cache_candidates = [
        {
            "id": view.thread_id,
            "name": view.display_name,
            "type": view.thread_type,
            "current": [claim.get("text") for claim in view.current_claims[:4]],
            "history": [claim.get("text") for claim in view.history[:6]],
        }
        for view in candidates
    ]
    cache_key = _semantic_cache_key(
        kind="thread",
        question=question,
        intent=intent,
        candidates=cache_candidates,
    )
    cached = _load_semantic_cache(cache_key)
    if cached is not None:
        candidate_map = {view.thread_id: view for view in candidates}
        selected = _cached_thread_selection(cached, candidate_map, intent, limit)
        if _thread_cache_entry_is_safe(cached, question, selected):
            diagnostics["cache_hit"] = True
            diagnostics["selected_count"] = len(selected)
            return {"selected": selected, "diagnostics": diagnostics}
    if vector_index:
        try:
            vector_hits = search_vector_index(
                vector_index,
                question=question,
                kind="thread",
                limit=max(limit + 2, 6),
                min_score=0.25,
            )
            diagnostics["vector_used"] = True
            diagnostics["vector_hit_count"] = len(vector_hits)
        except RuntimeError:
            vector_hits = []
    else:
        vector_hits = []
    vector_hit_map = {
        str(item["ref_id"]): {
            "rank": index,
            "score": float(item.get("score") or 0.0),
        }
        for index, item in enumerate(vector_hits)
    }
    shortlisted = _shortlist_semantic_thread_candidates(
        candidates,
        question,
        intent,
        vector_hit_map=vector_hit_map,
        limit=max(limit + 3, 6),
    )
    diagnostics["candidate_count_after"] = len(shortlisted)
    diagnostics["shortlist_count"] = len(shortlisted)
    if not shortlisted:
        return {"selected": [], "diagnostics": diagnostics}
    candidates = [item["view"] for item in shortlisted]
    shortlist_signals = {item["view"].thread_id: item for item in shortlisted}

    payload = [
        {
            "thread_id": view.thread_id,
            "display_name": view.display_name,
            "thread_type": view.thread_type,
            "notes": list(view.notes[:2]),
            "current_claim_texts": [claim.get("text") for claim in view.current_claims[:4]],
            "history_claim_texts": [claim.get("text") for claim in view.history[:6]],
            "relevance_signals": {
                "shortlist_score": shortlist_signals[view.thread_id]["score"],
                "term_overlap": shortlist_signals[view.thread_id]["term_overlap"],
                "display_overlap": shortlist_signals[view.thread_id]["display_overlap"],
                "phrase_overlap": shortlist_signals[view.thread_id]["phrase_overlap"],
                "vector_rank": shortlist_signals[view.thread_id].get("vector_rank"),
                "vector_score": shortlist_signals[view.thread_id].get("vector_score"),
            },
        }
        for view in candidates
    ]

    try:
        response = call_json_llm(
            system_prompt=(
                "Select the most relevant existing communication thread views for the user's question. "
                "Prefer no match over a weak match. Only use the candidate thread ids provided. "
                "Use the relevance signals as hints, but only select candidates that clearly match the same "
                "topic, entity, or thread continuity as the user's request. Reject generic overlap and reject "
                "person threads unless the user is asking about that person or their quoted statement. "
                "Return JSON with keys: thread_ids (array), confidence (low|medium|high), rationale."
            ),
            user_prompt=json.dumps(
                {
                    "question": question,
                    "intent": intent,
                    "candidates": payload,
                },
                indent=2,
                ensure_ascii=False,
            ),
        )
    except RuntimeError:
        return {"selected": [], "diagnostics": diagnostics}

    confidence = _normalize(response.get("confidence"))
    _write_semantic_cache(
        cache_key,
        {
            "thread_ids": list(response.get("thread_ids", [])),
            "confidence": response.get("confidence"),
            "rationale": response.get("rationale"),
            "query_terms": _meaningful_terms(_normalize(question)),
        },
    )
    if confidence not in {"high", "medium"}:
        return {"selected": [], "diagnostics": diagnostics}

    candidate_map = {view.thread_id: view for view in candidates}
    selected: list[ThreadView] = []
    for thread_id in response.get("thread_ids", []):
        view = candidate_map.get(str(thread_id))
        if not view:
            continue
        if not _thread_supports_intent(view, intent):
            continue
        if not _semantic_thread_selection_is_valid(
            view,
            question,
            shortlist_signals.get(view.thread_id),
        ):
            continue
        selected.append(view)
        if len(selected) >= limit:
            break
    diagnostics["selected_count"] = len(selected)
    return {"selected": selected, "diagnostics": diagnostics}


def _semantic_select_source_bundles(
    bundles: list[FactBundle],
    question: str,
    intent: str,
    vector_index: dict[str, Any] | None = None,
) -> dict[str, Any]:
    candidates = list(bundles)
    diagnostics = {
        "candidate_count_before": len(candidates),
        "candidate_count_after": len(candidates),
        "vector_used": False,
        "vector_hit_count": 0,
        "cache_hit": False,
    }
    cache_candidates = [
        {
            "id": bundle.source_document.source_id,
            "summary": bundle.source_document.summary,
            "claims": [
                {
                    "claim_type": claim.claim_type,
                    "text": claim.text,
                    "status": claim.status,
                    "topic_hint": claim.topic_hint,
                }
                for claim in bundle.claims[:12]
            ],
        }
        for bundle in candidates
    ]
    cache_key = _semantic_cache_key(
        kind="source",
        question=question,
        intent=intent,
        candidates=cache_candidates,
    )
    cached = _load_semantic_cache(cache_key)
    if cached is not None:
        bundle_map = {bundle.source_document.source_id: bundle for bundle in candidates}
        selected = _cached_source_selection(cached, bundle_map, intent, 3)
        if _source_cache_entry_is_safe(cached, question, selected):
            diagnostics["cache_hit"] = True
            diagnostics["selected_count"] = len(selected)
            return {"selected": selected, "diagnostics": diagnostics}
    if vector_index:
        try:
            vector_hits = search_vector_index(
                vector_index,
                question=question,
                kind="source",
                limit=6,
                min_score=0.2,
            )
            diagnostics["vector_used"] = True
            diagnostics["vector_hit_count"] = len(vector_hits)
        except RuntimeError:
            vector_hits = []
    else:
        vector_hits = []
    vector_hit_map = {
        str(item["ref_id"]): {
            "rank": index,
            "score": float(item.get("score") or 0.0),
        }
        for index, item in enumerate(vector_hits)
    }
    shortlisted = _shortlist_semantic_source_candidates(
        candidates,
        question,
        intent,
        vector_hit_map=vector_hit_map,
        limit=6,
    )
    diagnostics["candidate_count_after"] = len(shortlisted)
    diagnostics["shortlist_count"] = len(shortlisted)
    if not shortlisted:
        return {"selected": [], "diagnostics": diagnostics}
    candidates = [item["bundle"] for item in shortlisted]
    shortlist_signals = {item["bundle"].source_document.source_id: item for item in shortlisted}

    payload = [
        {
            "source_id": bundle.source_document.source_id,
            "summary": bundle.source_document.summary,
            "participants": list(bundle.source_document.participants),
            "claims": [
                {
                    "claim_type": claim.claim_type,
                    "text": claim.text,
                    "status": claim.status,
                    "topic_hint": claim.topic_hint,
                }
                for claim in bundle.claims[:12]
            ],
            "relevance_signals": {
                "shortlist_score": shortlist_signals[bundle.source_document.source_id]["score"],
                "term_overlap": shortlist_signals[bundle.source_document.source_id]["term_overlap"],
                "phrase_overlap": shortlist_signals[bundle.source_document.source_id]["phrase_overlap"],
                "vector_rank": shortlist_signals[bundle.source_document.source_id].get("vector_rank"),
                "vector_score": shortlist_signals[bundle.source_document.source_id].get("vector_score"),
            },
        }
        for bundle in candidates
    ]

    try:
        response = call_json_llm(
            system_prompt=(
                "Choose up to three most relevant source documents for the user's question when no stable thread view matched. "
                "Prefer no match over a weak match. Only use the provided source ids. "
                "Use the relevance signals as hints, but only select sources that actually carry the same topic or "
                "entity continuity as the user question. Reject generic overlap. "
                "Return JSON with keys: source_ids (array), confidence (low|medium|high), rationale."
            ),
            user_prompt=json.dumps(
                {
                    "question": question,
                    "intent": intent,
                    "sources": payload,
                },
                indent=2,
                ensure_ascii=False,
            ),
        )
    except RuntimeError:
        return {"selected": [], "diagnostics": diagnostics}

    confidence = _normalize(response.get("confidence"))
    _write_semantic_cache(
        cache_key,
        {
            "source_ids": list(response.get("source_ids", [])),
            "confidence": response.get("confidence"),
            "rationale": response.get("rationale"),
            "query_terms": _meaningful_terms(_normalize(question)),
        },
    )
    if confidence not in {"high", "medium"}:
        return {"selected": [], "diagnostics": diagnostics}

    bundle_map = {bundle.source_document.source_id: bundle for bundle in candidates}
    selected: list[FactBundle] = []
    for source_id in response.get("source_ids", []):
        bundle = bundle_map.get(str(source_id))
        if not bundle or not _bundle_claims_for_intent(bundle, intent):
            continue
        if not _semantic_source_selection_is_valid(
            bundle,
            intent,
            shortlist_signals.get(bundle.source_document.source_id),
        ):
            continue
        selected.append(bundle)
        if len(selected) >= 3:
            break
    diagnostics["selected_count"] = len(selected)
    return {"selected": selected, "diagnostics": diagnostics}


def _bundle_match_score(bundle: FactBundle, normalized_question: str) -> int:
    title = _normalize(bundle.source_document.title)
    summary = _normalize(bundle.source_document.summary)
    if normalized_question and title and normalized_question in title:
        return 4
    if normalized_question and summary and normalized_question in summary:
        return 3

    question_terms = _meaningful_terms(normalized_question)
    if not question_terms:
        return 0

    bundle_text = _bundle_match_text(bundle)
    bundle_terms = _bundle_match_terms(bundle)
    matched = len(set(question_terms) & bundle_terms)
    phrase_bonus = 2 if _query_phrase_overlap(bundle_text, question_terms) else 0
    if not _content_overlap_supports_exact_source(question_terms, matched, phrase_bonus > 0):
        return 0
    return matched + phrase_bonus


def _source_grounded_turn_bonus(bundle: FactBundle, question: str) -> int:
    if not _question_requests_speaker_statement(question):
        return 0
    ordered_question_terms = _meaningful_terms(_normalize(question))
    question_terms = set(ordered_question_terms)
    if not ordered_question_terms:
        return 0

    best_score = 0
    for turn in bundle.turns:
        speaker_terms = set(_meaningful_terms(_normalize(turn.speaker or "")))
        speaker_overlap = len(question_terms & speaker_terms)
        if speaker_overlap <= 0:
            continue
        turn_text = _normalize(turn.text or "")
        if not turn_text:
            continue
        content_overlap = len(question_terms & set(_meaningful_terms(turn_text)))
        if content_overlap <= 0:
            continue
        phrase_bonus = 1 if _query_phrase_overlap(turn_text, ordered_question_terms) else 0
        best_score = max(best_score, content_overlap + phrase_bonus + speaker_overlap)

    if best_score >= 4:
        return 3
    if best_score >= 2:
        return 2
    return 0


def _bundle_claims_for_intent(bundle: FactBundle, intent: str) -> list[Any]:
    if intent == "decisions":
        return [claim for claim in bundle.claims if claim.claim_type == "decision" and claim.status != "superseded"]
    if intent == "action_items":
        return [claim for claim in bundle.claims if claim.claim_type == "action_item" and claim.status in {None, "open", "blocked"}]
    if intent == "open_questions":
        return [claim for claim in bundle.claims if claim.claim_type == "open_question" and claim.status in {None, "open"}]
    if intent == "changes":
        return [claim for claim in bundle.claims if claim.claim_type in {"decision", "action_item", "open_question", "topic_summary"}]

    relevant = [claim for claim in bundle.claims if claim.claim_type in {"topic_summary", "decision", "action_item", "open_question"}]
    if relevant:
        return relevant
    return [claim for claim in bundle.claims if claim.claim_type == "source_summary"]


def _collect_relevant_bundle_claims(bundles: list[FactBundle], question: str, intent: str) -> list[Any]:
    question_terms = set(_meaningful_terms(_normalize(question)))
    scored: list[tuple[int, int, Any]] = []
    total = len(bundles)
    for reverse_index, bundle in enumerate(reversed(bundles)):
        bundle_rank = total - reverse_index
        for claim in _bundle_claims_for_intent(bundle, intent):
            claim_terms = set(
                _meaningful_terms(
                    " ".join(
                        [
                            getattr(claim, "text", ""),
                            getattr(claim, "topic_hint", "") or "",
                            str(getattr(claim, "metadata", {}).get("topic_name") or ""),
                            str(getattr(claim, "metadata", {}).get("resolution_note") or ""),
                        ]
                    )
                )
            )
            overlap = len(question_terms & claim_terms)
            claim_type = getattr(claim, "claim_type", "")
            type_bonus = 2 if claim_type in {"decision", "action_item", "open_question"} else 1
            scored.append((overlap * 10 + type_bonus, bundle_rank, claim))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    collected: list[Any] = []
    seen: set[str] = set()
    positive_matches = [item for item in scored if item[0] > 1]
    pool = positive_matches if positive_matches else scored
    for _, _, claim in pool:
        fact_id = getattr(claim, "fact_id", None)
        if fact_id and fact_id in seen:
            continue
        if fact_id:
            seen.add(fact_id)
        collected.append(claim)
        if len(collected) >= 8:
            break
    return collected


def _collect_query_matched_bundle_claims(bundles: list[FactBundle], question: str, intent: str) -> list[Any]:
    question_terms = set(_meaningful_terms(_normalize(question)))
    scored: list[tuple[int, int, Any]] = []
    total = len(bundles)
    for reverse_index, bundle in enumerate(reversed(bundles)):
        bundle_rank = total - reverse_index
        for claim in _bundle_claims_for_intent(bundle, intent):
            claim_terms = set(
                _meaningful_terms(
                    " ".join(
                        [
                            getattr(claim, "text", ""),
                            getattr(claim, "topic_hint", "") or "",
                            str(getattr(claim, "metadata", {}).get("topic_name") or ""),
                            str(getattr(claim, "metadata", {}).get("resolution_note") or ""),
                        ]
                    )
                )
            )
            overlap = len(question_terms & claim_terms)
            if overlap <= 0:
                continue
            claim_type = getattr(claim, "claim_type", "")
            type_bonus = 2 if claim_type in {"decision", "action_item", "open_question"} else 1
            scored.append((overlap * 10 + type_bonus, bundle_rank, claim))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    collected: list[Any] = []
    seen: set[str] = set()
    for _, _, claim in scored:
        fact_id = getattr(claim, "fact_id", None)
        if fact_id and fact_id in seen:
            continue
        if fact_id:
            seen.add(fact_id)
        collected.append(claim)
        if len(collected) >= 6:
            break
    return collected


def _thread_supports_intent(view: ThreadView, intent: str) -> bool:
    if view.thread_type == "person":
        return intent == "thread_state"
    if intent == "decisions":
        return any(claim.get("claim_type") == "decision" for claim in view.current_claims + view.history)
    if intent == "action_items":
        return any(claim.get("claim_type") == "action_item" for claim in view.current_claims + view.history)
    if intent == "open_questions":
        return any(claim.get("claim_type") == "open_question" for claim in view.current_claims + view.history)
    if intent == "changes":
        return bool(view.history)
    return bool(view.current_claims or view.history or view.notes)


def _bundles_for_view(bundles: list[FactBundle], view: ThreadView) -> list[FactBundle]:
    source_ids = set(view.source_ids)
    return [bundle for bundle in bundles if bundle.source_document.source_id in source_ids]


def _thread_has_current_support(view: ThreadView, intent: str) -> bool:
    if intent == "changes":
        return bool(view.history)
    if intent == "decisions":
        return any(claim.get("claim_type") == "decision" for claim in view.current_claims)
    if intent == "action_items":
        return any(claim.get("claim_type") == "action_item" for claim in view.current_claims)
    if intent == "open_questions":
        return any(claim.get("claim_type") == "open_question" for claim in view.current_claims)
    return bool(view.current_claims)


def _thread_has_sources(view: ThreadView, intent: str) -> bool:
    claims = view.current_claims if intent != "changes" else view.history
    return any(claim.get("source_refs") for claim in claims)


def _bundle_has_sources(bundle: FactBundle, question: str, intent: str) -> bool:
    if any(claim.source_refs for claim in _collect_query_matched_bundle_claims([bundle], question, intent)):
        return True
    return bool(_relevant_turn_snippets([bundle], question, limit=1))


def _score_to_confidence(score: int, *, ambiguous: bool) -> str:
    adjusted = score - (1 if ambiguous else 0)
    if adjusted >= 6:
        return "high"
    if adjusted >= 3:
        return "medium"
    return "low"


def _candidate_diagnostics(
    candidates: list[dict[str, Any]],
    *,
    candidate_type: str,
) -> dict[str, Any]:
    if not candidates:
        return {
            "candidate_type": candidate_type,
            "present": False,
            "score": None,
            "confidence": "low",
            "gap_to_next": None,
            "ambiguous": False,
            "candidate_count": 0,
        }

    top = candidates[0]
    next_score = candidates[1]["score"] if len(candidates) > 1 else None
    gap = top["score"] - next_score if next_score is not None else top["score"]
    ambiguous = len(candidates) > 1 and next_score is not None and next_score >= top["score"] - 1
    diagnostics = {
        "candidate_type": candidate_type,
        "present": True,
        "score": top["score"],
        "confidence": top["confidence"],
        "gap_to_next": gap,
        "ambiguous": ambiguous,
        "candidate_count": len(candidates),
        "reasons": list(top.get("reasons", [])),
    }
    if candidate_type == "thread":
        diagnostics.update(
            {
                "display_name": top["view"].display_name,
                "thread_id": top["view"].thread_id,
                "match_rank": top.get("match_rank", 0),
                "support_bonus": top.get("support_bonus", 0),
                "source_bonus": top.get("source_bonus", 0),
            }
        )
    else:
        diagnostics.update(
            {
                "source_id": top["bundle"].source_document.source_id,
                "explicit_scope_bonus": top.get("explicit_scope_bonus", 0),
                "source_bonus": top.get("source_bonus", 0),
            }
        )
    return diagnostics


def _thread_gate_accepts(diagnostics: dict[str, Any], thresholds: dict[str, Any]) -> bool:
    if not diagnostics.get("present"):
        return False
    if CONFIDENCE_RANK.get(diagnostics.get("confidence", "low"), 0) < CONFIDENCE_RANK.get(
        str(thresholds.get("thread_min_confidence", "high")),
        2,
    ):
        return False
    if (diagnostics.get("gap_to_next") or 0) < int(thresholds.get("thread_min_gap", 1)):
        return False
    if thresholds.get("require_thread_support", True) and (diagnostics.get("support_bonus") or 0) <= 0:
        return False
    if thresholds.get("require_thread_sources", True) and (diagnostics.get("source_bonus") or 0) <= 0:
        return False
    return True


def _source_gate_accepts(diagnostics: dict[str, Any], thresholds: dict[str, Any]) -> bool:
    if not diagnostics.get("present"):
        return False
    if CONFIDENCE_RANK.get(diagnostics.get("confidence", "low"), 0) < CONFIDENCE_RANK.get(
        str(thresholds.get("source_min_confidence", "high")),
        2,
    ):
        return False
    if (diagnostics.get("gap_to_next") or 0) < int(thresholds.get("source_min_gap", 1)):
        return False
    if thresholds.get("require_source_grounding", True) and (diagnostics.get("source_bonus") or 0) <= 0:
        return False
    return True


def _exact_thread_reasons(
    view: ThreadView,
    rank: int,
    identity_bonus: int,
    support_bonus: int,
    source_bonus: int,
) -> list[str]:
    reasons = [f"Exact thread match score {rank} for `{view.display_name}`."]
    if identity_bonus > 0:
        reasons.append("Identity-style query prefers person threads over topic threads.")
    elif identity_bonus < 0:
        reasons.append("Identity-style query downranks explicit-topic threads.")
    if support_bonus:
        reasons.append("Matched thread contains current claims relevant to the requested intent.")
    if source_bonus:
        reasons.append("Matched thread already carries grounded source evidence.")
    if not support_bonus:
        reasons.append("Matched thread lacks strong current claims for the requested intent.")
    return reasons


def _exact_source_reasons(
    bundle: FactBundle,
    rank: int,
    source_bonus: int,
    explicit_scope_bonus: int,
    speaker_turn_bonus: int,
) -> list[str]:
    reasons = [f"Exact source match score {rank} for `{bundle.source_document.source_id}`."]
    if explicit_scope_bonus:
        reasons.append("Question explicitly names or scopes to this source document.")
    if source_bonus:
        reasons.append("Source bundle contains grounded evidence relevant to the question.")
    if speaker_turn_bonus:
        reasons.append("Source bundle contains a grounded speaker turn that matches the requested statement.")
    return reasons


def _prefer_exact_source_over_thread(
    question: str,
    exact_thread: dict[str, Any] | None,
    exact_source: dict[str, Any] | None,
) -> bool:
    if not exact_source:
        return False
    if exact_source.get("explicit_scope_bonus"):
        if not exact_thread:
            return True
        return exact_source["score"] >= exact_thread["score"]
    thread = exact_thread.get("view") if exact_thread else None
    if _question_requests_speaker_statement(question) and getattr(thread, "thread_type", "") == "person":
        if not exact_thread:
            return True
        if exact_source["score"] > exact_thread["score"]:
            return True
        if (exact_source.get("speaker_turn_bonus") or 0) > 0:
            return exact_source["score"] >= exact_thread["score"]
    return False


def _selected_exact_source_bundles(
    exact_source_candidates: list[dict[str, Any]],
    *,
    explicit_only: bool = False,
) -> list[FactBundle]:
    selected = exact_source_candidates
    if explicit_only:
        explicit = [item for item in exact_source_candidates if item.get("explicit_scope_bonus")]
        if explicit:
            selected = explicit
    return [item["bundle"] for item in selected[:3]]


def _question_explicitly_targets_source_bundle(question: str, bundle: FactBundle) -> bool:
    normalized_question = _normalize(question)
    if not normalized_question:
        return False
    source_terms = {
        "source",
        "document",
        "doc",
        "file",
        "thread",
        "email",
        "transcript",
        "meeting",
        "message",
    }
    question_terms = set(_meaningful_terms(normalized_question))
    if not question_terms & source_terms:
        return False

    title = _normalize(bundle.source_document.title)
    source_id = _normalize(bundle.source_document.source_id)
    source_type = _normalize(bundle.source_document.source_type)
    aliases = [value for value in (title, source_id, source_type) if value]
    for alias in aliases:
        alias_terms = _meaningful_terms(alias)
        if not alias_terms:
            continue
        alias_phrase = " ".join(alias_terms)
        if alias_phrase and alias_phrase in normalized_question:
            return True
        if set(alias_terms).issubset(question_terms):
            return True
    return False


def _semantic_routing_reasons(
    exact_thread: dict[str, Any] | None,
    exact_source: dict[str, Any] | None,
    chosen_path: str,
) -> list[str]:
    reasons: list[str] = []
    if exact_thread:
        reasons.append(
            f"Exact thread confidence was {exact_thread['confidence']}, so semantic escalation was allowed."
        )
    elif exact_source:
        reasons.append(
            f"No exact thread was confident enough; best exact source confidence was {exact_source['confidence']}."
        )
    else:
        reasons.append("No exact candidate was strong enough, so semantic escalation was required.")
    reasons.append(f"Semantic {chosen_path} retrieval produced the strongest available match.")
    return reasons


def _semantic_mode_accepts_exact_thread(
    gate_recommendation: str,
    exact_thread: dict[str, Any] | None,
) -> bool:
    if gate_recommendation != "exact_thread" or not exact_thread:
        return False
    if exact_thread.get("match_rank", 0) >= 3:
        return True
    if exact_thread.get("confidence") == "high":
        return True
    return (
        exact_thread.get("score", 0) >= 6
        and (exact_thread.get("support_bonus") or 0) > 0
        and (exact_thread.get("source_bonus") or 0) > 0
    )


def _semantic_mode_accepts_exact_source(
    gate_recommendation: str,
    exact_source: dict[str, Any] | None,
) -> bool:
    if gate_recommendation != "exact_source" or not exact_source:
        return False
    return bool(
        exact_source.get("explicit_scope_bonus")
        or exact_source.get("speaker_turn_bonus")
        or exact_source.get("confidence") == "high"
    )


def select_supplemental_bundles(
    bundles: list[FactBundle],
    primary_view: ThreadView,
    question: str,
    intent: str,
) -> list[FactBundle]:
    available = [
        bundle
        for bundle in bundles
        if bundle.source_document.source_id not in set(primary_view.source_ids)
    ]
    if not available:
        return []

    normalized_question = _normalize(question)
    scores: list[tuple[int, FactBundle]] = []
    for bundle in available:
        score = _bundle_match_score(bundle, normalized_question)
        if score <= 0:
            continue
        scores.append((score, bundle))
    scores.sort(key=lambda item: (item[0], item[1].source_document.source_id), reverse=True)
    return [bundle for _, bundle in scores[:2]]


def _append_supplemental_context(
    answer: str,
    primary_bundles: list[FactBundle],
    supplemental_bundles: list[FactBundle],
    question: str,
    intent: str,
) -> str:
    snippets = _supplemental_context_snippets(primary_bundles, supplemental_bundles, question, intent)
    if not snippets:
        return answer
    if any(_normalize(snippet) and _normalize(snippet) in _normalize(answer) for snippet in snippets):
        snippets = [snippet for snippet in snippets if _normalize(snippet) not in _normalize(answer)]
    if not snippets:
        return answer
    return answer + f" Additional source-local context: {'; '.join(snippets[:4])}."


def _supplemental_context_snippets(
    primary_bundles: list[FactBundle],
    supplemental_bundles: list[FactBundle],
    question: str,
    intent: str,
) -> list[str]:
    all_bundles = [*primary_bundles, *supplemental_bundles]
    if not all_bundles:
        return []
    snippets: list[str] = []
    seen: set[str] = set()
    supplemental_claims = _collect_query_matched_bundle_claims(all_bundles, question, intent)
    for claim in supplemental_claims[:3]:
        text = _claim_text_with_status(claim).strip()
        normalized = _normalize(text)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        snippets.append(text)
    for turn in _relevant_turn_snippets(all_bundles, question, limit=2):
        text = str(turn["text"]).strip()
        normalized = _normalize(text)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        snippets.append(text)
    return snippets


def _is_sparse_thread_state(current: list[dict[str, Any]]) -> bool:
    non_summary_claims = [claim for claim in current if claim.get("claim_type") != "topic_summary"]
    topic_summaries = [claim for claim in current if claim.get("claim_type") == "topic_summary"]
    return not non_summary_claims and bool(topic_summaries)


def _same_source_related_claims(
    bundles: list[FactBundle],
    view: ThreadView,
    limit: int = 3,
) -> list[Any]:
    thread_name = _normalize(view.display_name)
    related: list[Any] = []
    seen: set[str] = set()
    for bundle in bundles:
        for claim in bundle.claims:
            if claim.claim_type not in {"decision", "action_item", "open_question"}:
                continue
            normalized_text = _normalize(claim.text)
            if thread_name and _normalize(claim.topic_hint) == thread_name:
                continue
            claim_key = getattr(claim, "fact_id", None) or normalized_text
            if not claim_key or claim_key in seen:
                continue
            seen.add(claim_key)
            related.append(claim)
            if len(related) >= limit:
                return related
    return related


def _join_sentences(fragments: list[str]) -> str:
    sentences: list[str] = []
    seen: set[str] = set()
    for fragment in fragments:
        cleaned = _clean_sentence_fragment(fragment)
        normalized = _normalize(cleaned)
        if not cleaned or normalized in seen:
            continue
        seen.add(normalized)
        sentences.append(cleaned)
    return " ".join(sentences)


def _clean_sentence_fragment(value: str) -> str:
    cleaned = str(value).strip()
    cleaned = re.sub(r"[.!?]+$", "", cleaned)
    if not cleaned:
        return ""
    return f"{cleaned}."


def _clean_text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _sorted_person_claims(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(claims, key=_person_claim_priority, reverse=True)


def _person_claim_priority(claim: dict[str, Any]) -> int:
    metadata = claim.get("metadata") or {}
    source_kind = str(metadata.get("source_kind") or "")
    text = _normalize(claim.get("text"))
    if source_kind == "person_role":
        authority_level = str(metadata.get("authority_level") or "")
        if authority_level == "executive":
            return 8
        if authority_level == "management":
            return 7
        if authority_level == "senior_ic":
            return 6
        return 5
    if source_kind == "person_authority":
        return 6
    if source_kind == "person_relationship":
        relationship_type = str(metadata.get("relationship_type") or "")
        if relationship_type in {"hired_by", "mentor", "manager_of", "reports_to", "approver", "assigner"}:
            return 6
        if relationship_type in {"collaborator", "friend"}:
            return 5
        return 4
    if source_kind == "topic_summary" and any(
        term in text for term in ("director", "vice president", "vp", "manager", "engineer", "lead", "role")
    ):
        return 5
    if source_kind == "decision":
        return 4
    if source_kind == "action_item":
        return 3
    if source_kind == "topic_summary":
        return 3
    if source_kind == "source_summary":
        return 1
    return 0


def _dedupe_texts(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = _normalize(value)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(value.strip())
    return deduped


def _extend_with_context_sources(
    collected: list[dict[str, Any]],
    seen: set[tuple[str, str | None, str | None, str | None]],
    primary_bundles: list[FactBundle],
    supplemental_bundles: list[FactBundle],
    question: str,
    intent: str,
) -> list[dict[str, Any]]:
    all_bundles = [*primary_bundles, *supplemental_bundles]
    for claim in _collect_query_matched_bundle_claims(all_bundles, question, intent):
        for source in claim.source_refs:
            source_dict = source.to_dict()
            key = _source_ref_key(source_dict)
            if key in seen:
                continue
            seen.add(key)
            collected.append(_annotate_source_payload(source_dict))
            if len(collected) >= 6:
                return collected
    for turn in _relevant_turn_snippets(all_bundles, question, limit=3):
        source_dict = {
            "source_id": turn["source_id"],
            "source_type": turn["source_type"],
            "fragment_id": turn.get("fragment_id"),
            "timestamp": turn["timestamp"],
            "speaker": turn["speaker"],
            "source_url": turn.get("source_url"),
            "evidence": turn["text"],
        }
        key = _source_ref_key(source_dict)
        if key in seen:
            continue
        seen.add(key)
        collected.append(_annotate_source_payload(source_dict))
        if len(collected) >= 6:
            return collected
    for bundle in all_bundles:
        summary = bundle.source_document.summary.strip()
        if not summary:
            continue
        source_dict = {
            "source_id": bundle.source_document.source_id,
            "source_type": bundle.source_document.source_type,
            "timestamp": None,
            "speaker": None,
            "evidence": summary,
        }
        key = _source_ref_key(source_dict)
        if key in seen:
            continue
        seen.add(key)
        collected.append(_annotate_source_payload(source_dict))
        if len(collected) >= 6:
            return collected
    return collected


def _source_ref_key(source: dict[str, Any]) -> tuple[str, str | None, str | None, str | None]:
    return (
        str(source.get("source_id")),
        str(source.get("fragment_id")) if source.get("fragment_id") is not None else None,
        str(source.get("timestamp")) if source.get("timestamp") is not None else None,
        str(source.get("evidence")) if source.get("evidence") is not None else None,
    )


def _annotate_source_payload(source: dict[str, Any]) -> dict[str, Any]:
    payload = dict(source)
    payload["provenance_label"] = _render_source_provenance(payload)
    return payload


def _render_source_bundle_label(bundle: FactBundle) -> str:
    source = bundle.source_document
    title = source.title or source.source_id
    source_type = source.source_type
    if source_type == "meeting_transcript":
        return f"Meeting transcript: {title}"
    if source_type == "slack_thread":
        return f"Slack thread: {title}"
    if source_type == "doc":
        return f"Document: {title}"
    if source_type == "ticket":
        return f"Ticket: {title}"
    if source_type == "pull_request":
        return f"Pull request: {title}"
    if source_type == "email":
        return f"Email thread: {title}"
    return f"{source_type.replace('_', ' ').title()}: {title}"


def _render_source_provenance(source: dict[str, Any]) -> str:
    source_type = str(source.get("source_type") or "source")
    speaker = str(source.get("speaker") or "").strip()
    timestamp = str(source.get("timestamp") or "").strip()
    fragment_id = str(source.get("fragment_id") or "").strip()
    if source_type == "meeting_transcript":
        if timestamp and speaker:
            return f"Meeting transcript turn at {timestamp} by {speaker}"
        if timestamp:
            return f"Meeting transcript turn at {timestamp}"
        return "Meeting transcript evidence"
    if source_type == "slack_thread":
        if timestamp and speaker:
            return f"Slack message at {timestamp} by {speaker}"
        if speaker:
            return f"Slack message by {speaker}"
        return "Slack thread evidence"
    if source_type == "doc":
        if fragment_id:
            return f"Document section {fragment_id}"
        return "Document evidence"
    if source_type == "ticket":
        if speaker:
            return f"Ticket comment by {speaker}"
        return "Ticket evidence"
    if source_type == "pull_request":
        if speaker:
            return f"Pull request review or comment by {speaker}"
        return "Pull request evidence"
    if source_type == "email":
        if timestamp and speaker:
            return f"Email message at {timestamp} from {speaker}"
        if speaker:
            return f"Email message from {speaker}"
        return "Email thread evidence"
    if fragment_id:
        return f"{source_type.replace('_', ' ').title()} fragment {fragment_id}"
    return f"{source_type.replace('_', ' ').title()} evidence"


def _relevant_turn_snippets(
    bundles: list[FactBundle],
    question: str,
    limit: int = 3,
) -> list[dict[str, str | None]]:
    question_terms = set(_meaningful_terms(_normalize(question)))
    if not question_terms:
        return []

    scored: list[tuple[int, int, int, dict[str, str | None]]] = []
    total = len(bundles)
    for reverse_index, bundle in enumerate(reversed(bundles)):
        bundle_rank = total - reverse_index
        for turn in bundle.turns:
            turn_terms = set(_meaningful_terms(turn.text))
            overlap = len(question_terms & turn_terms)
            if overlap <= 0:
                continue
            speaker_overlap = len(question_terms & set(_meaningful_terms(_normalize(turn.speaker or ""))))
            scored.append(
                (
                    speaker_overlap,
                    overlap * 10 + 1 + speaker_overlap * 20,
                    bundle_rank,
                    {
                        "source_id": turn.source_id,
                        "source_type": turn.source_type,
                        "fragment_id": turn.fragment_id,
                        "timestamp": turn.timestamp,
                        "speaker": turn.speaker,
                        "speaker_match": "true" if speaker_overlap > 0 else "",
                        "source_url": turn.source_url,
                        "text": turn.text,
                    },
                )
            )

    if any(item[0] > 0 for item in scored):
        scored = [item for item in scored if item[0] > 0]
    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    selected: list[dict[str, str | None]] = []
    seen: set[tuple[str, str | None, str]] = set()
    for _, _, _, item in scored:
        key = (str(item["source_id"]), item["timestamp"], str(item["text"]))
        if key in seen:
            continue
        seen.add(key)
        selected.append(item)
        if len(selected) >= limit:
            break
    return selected


def _claim_text_with_status(claim: Any) -> str:
    status = getattr(claim, "status", None)
    text = getattr(claim, "text", "")
    if status:
        return f"{text} [{status}]"
    return str(text)


def _render_turn_snippet(turn: dict[str, str | None]) -> str:
    speaker = str(turn.get("speaker") or "").strip()
    timestamp = str(turn.get("timestamp") or "").strip()
    text = str(turn.get("text") or "").strip()
    if speaker and timestamp:
        return f"{speaker} at {timestamp}: {text}"
    if speaker:
        return f"{speaker}: {text}"
    return text


def _question_requests_speaker_statement(question: str) -> bool:
    normalized = _normalize(question)
    return any(
        phrase in normalized
        for phrase in ("what did", "what does", "what said", "say about", "said about")
    )


def _question_requests_identity(question: str) -> bool:
    normalized = _normalize(question)
    return normalized.startswith("who is ") or normalized.startswith("who s ")


def _question_mentions_display_name(normalized_question: str, normalized_display_name: str) -> bool:
    if not normalized_question or not normalized_display_name:
        return False
    if normalized_display_name in normalized_question:
        return True
    question_terms = set(_meaningful_terms(normalized_question))
    display_terms = set(_meaningful_terms(normalized_display_name))
    return bool(question_terms & display_terms)


def _primary_bundle_topic_context(primary_bundles: list[FactBundle]) -> list[str]:
    snippets: list[str] = []
    seen: set[str] = set()
    for bundle in primary_bundles:
        for claim in bundle.claims:
            if claim.claim_type != "topic_summary":
                continue
            label = _clean_text(claim.metadata.get("topic_name")) or _clean_text(claim.topic_hint) or "Topic"
            text = _clean_text(claim.text)
            snippet = f"{label}: {text}" if text else label
            normalized = _normalize(snippet)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            snippets.append(snippet)
    return snippets


def _meaningful_terms(normalized_question: str) -> list[str]:
    stop_words = {
        "what", "who", "is", "going", "on", "with", "the", "a", "an", "of", "for", "about", "still",
        "open", "status", "changed", "change", "changes", "were", "was", "are", "do", "did",
        "happened", "happen", "there", "any", "latest", "update", "updates", "tell", "me",
        "where", "we", "land", "on", "need", "needs", "done", "doing", "be", "get", "getting",
        "something", "anything", "thing", "things", "to",
    }
    terms: list[str] = []
    seen: set[str] = set()
    for term in normalized_question.split():
        if term in stop_words:
            continue
        for variant in _term_variants(term):
            if not variant or variant in seen:
                continue
            seen.add(variant)
            terms.append(variant)
    return terms


def _normalize_term(term: str) -> str:
    normalized = str(term).strip().casefold()
    if len(normalized) > 4 and normalized.endswith("ies"):
        return normalized[:-3] + "y"
    if len(normalized) > 4 and normalized.endswith("s") and not normalized.endswith(("ss", "us", "is")):
        return normalized[:-1]
    return normalized


def _term_variants(term: str) -> list[str]:
    normalized = str(term).strip().casefold()
    if not normalized:
        return []
    singular = _normalize_term(normalized)
    if singular == normalized:
        return [normalized]
    return [normalized, singular]


def _thread_match_terms(view: ThreadView) -> set[str]:
    parts = [view.display_name, " ".join(view.notes[:2])]
    for claim in view.current_claims[:6]:
        parts.append(str(claim.get("text") or ""))
        parts.append(str(claim.get("topic_hint") or ""))
    for claim in view.history[:6]:
        parts.append(str(claim.get("text") or ""))
        parts.append(str(claim.get("topic_hint") or ""))
    return set(_meaningful_terms(_normalize(" ".join(parts))))


def _bundle_match_terms(bundle: FactBundle) -> set[str]:
    return set(_meaningful_terms(_bundle_match_text(bundle)))


def _bundle_match_text(bundle: FactBundle) -> str:
    parts = [
        bundle.source_document.title or "",
        bundle.source_document.summary,
        " ".join(bundle.source_document.participants),
    ]
    parts.extend(claim.text for claim in bundle.claims if claim.text)
    parts.extend(turn.text for turn in bundle.turns if turn.text)
    return _normalize(" ".join(parts))


def _content_overlap_supports_exact_thread(question_terms: list[str], overlap: int) -> bool:
    if overlap <= 0:
        return False
    if len(question_terms) <= 1:
        return overlap >= 1
    if len(question_terms) == 2:
        return overlap >= 2
    return overlap >= 2


def _content_overlap_supports_exact_source(
    question_terms: list[str],
    overlap: int,
    has_phrase_overlap: bool,
) -> bool:
    if overlap <= 0:
        return False
    if len(question_terms) <= 1:
        return overlap >= 1
    if len(question_terms) == 2:
        return has_phrase_overlap or overlap >= 2
    if has_phrase_overlap:
        return overlap >= 2
    return overlap >= 3


def _query_phrase_overlap(haystack: str, question_terms: list[str]) -> bool:
    if not haystack:
        return False
    phrases = _query_term_phrases(question_terms)
    return any(phrase in haystack for phrase in phrases)


def _query_term_phrases(question_terms: list[str]) -> list[str]:
    if len(question_terms) < 2:
        return []
    phrases: list[str] = []
    for size in (3, 2):
        if len(question_terms) < size:
            continue
        for index in range(len(question_terms) - size + 1):
            phrase = " ".join(question_terms[index : index + size]).strip()
            if phrase:
                phrases.append(phrase)
    return phrases


def _shortlist_semantic_thread_candidates(
    candidates: list[ThreadView],
    question: str,
    intent: str,
    *,
    vector_hit_map: dict[str, dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    normalized_question = _normalize(question)
    ordered_terms = _meaningful_terms(normalized_question)
    question_terms = set(ordered_terms)
    scored: list[dict[str, Any]] = []
    for view in candidates:
        text = _normalize(_thread_cache_text(view))
        display = _normalize(view.display_name)
        thread_terms = set(_meaningful_terms(text))
        display_terms = set(_meaningful_terms(display))
        term_overlap = len(question_terms & thread_terms)
        display_overlap = len(question_terms & display_terms)
        phrase_overlap = _query_phrase_overlap(text, ordered_terms)
        vector_signal = vector_hit_map.get(view.thread_id) or {}
        vector_rank = vector_signal.get("rank")
        vector_score = float(vector_signal.get("score") or 0.0)
        anchored = term_overlap > 0 or display_overlap > 0 or phrase_overlap or vector_rank is not None
        if not anchored:
            continue
        score = term_overlap * 10 + display_overlap * 8 + (6 if phrase_overlap else 0)
        if _thread_has_current_support(view, intent):
            score += 2
        if _thread_has_sources(view, intent):
            score += 1
        if vector_rank is not None:
            score += max(0, 6 - int(vector_rank))
            score += int(round(vector_score * 10))
        scored.append(
            {
                "view": view,
                "score": score,
                "term_overlap": term_overlap,
                "display_overlap": display_overlap,
                "phrase_overlap": phrase_overlap,
                "vector_rank": vector_rank,
                "vector_score": round(vector_score, 4) if vector_rank is not None else None,
            }
        )
    scored.sort(
        key=lambda item: (
            item["score"],
            item["display_overlap"],
            item["term_overlap"],
            item["vector_score"] or 0.0,
            1 if item["view"].thread_type == "explicit_topic" else 0,
        ),
        reverse=True,
    )
    return scored[:limit]


def _shortlist_semantic_source_candidates(
    candidates: list[FactBundle],
    question: str,
    intent: str,
    *,
    vector_hit_map: dict[str, dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    normalized_question = _normalize(question)
    ordered_terms = _meaningful_terms(normalized_question)
    question_terms = set(ordered_terms)
    scored: list[dict[str, Any]] = []
    for bundle in candidates:
        text = _bundle_cache_text(bundle)
        normalized_text = _normalize(text)
        bundle_terms = set(_meaningful_terms(normalized_text))
        term_overlap = len(question_terms & bundle_terms)
        phrase_overlap = _query_phrase_overlap(normalized_text, ordered_terms)
        vector_signal = vector_hit_map.get(bundle.source_document.source_id) or {}
        vector_rank = vector_signal.get("rank")
        vector_score = float(vector_signal.get("score") or 0.0)
        anchored = term_overlap > 0 or phrase_overlap or vector_rank is not None
        if not anchored:
            continue
        score = term_overlap * 10 + (6 if phrase_overlap else 0)
        if _bundle_has_sources(bundle, question, intent):
            score += 2
        if vector_rank is not None:
            score += max(0, 6 - int(vector_rank))
            score += int(round(vector_score * 10))
        scored.append(
            {
                "bundle": bundle,
                "score": score,
                "term_overlap": term_overlap,
                "phrase_overlap": phrase_overlap,
                "vector_rank": vector_rank,
                "vector_score": round(vector_score, 4) if vector_rank is not None else None,
            }
        )
    scored.sort(
        key=lambda item: (
            item["score"],
            item["term_overlap"],
            item["vector_score"] or 0.0,
        ),
        reverse=True,
    )
    return scored[:limit]


def _render_claim_with_status(claim: dict[str, Any]) -> str:
    status = claim.get("status")
    if status:
        return f"{claim.get('text')} [{status}]"
    return str(claim.get("text", ""))


def _render_history_claim(claim: dict[str, Any]) -> str:
    text = str(claim.get("text", ""))
    claim_type = claim.get("claim_type")
    status = claim.get("status")
    if claim_type == "decision" and status == "made":
        return f"New decision: {text}"
    if claim_type == "decision" and status == "superseded":
        return f"Superseded decision: {text}"
    if claim_type == "action_item" and status == "open":
        return f"New action item: {text}"
    if claim_type == "open_question" and status == "open":
        return f"Open question: {text}"
    if status:
        return f"{text} [{status}]"
    return text


def _prioritized_current_claims(view: ThreadView) -> list[dict[str, Any]]:
    current = list(view.current_claims)
    current.sort(key=lambda claim: 1 if claim.get("claim_type") == "topic_summary" else 0)
    return current[:6]


def _first_evidence_snippet(claims: list[dict[str, Any]]) -> str | None:
    for claim in claims:
        for source in claim.get("source_refs", []):
            evidence = str(source.get("evidence") or "").strip()
            if evidence:
                return evidence
    return None


def _semantic_cache_key(
    kind: str,
    question: str,
    intent: str,
    candidates: list[dict[str, Any]],
) -> str:
    payload = {
        "kind": kind,
        "question": _normalize(question),
        "intent": intent,
        "candidates": candidates,
    }
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _semantic_cache_path(key: str) -> Path:
    return Path(semantic_cache_dir()) / f"{key}.json"


def _load_semantic_cache(key: str) -> dict[str, Any] | None:
    path = _semantic_cache_path(key)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_semantic_cache(key: str, payload: dict[str, Any]) -> None:
    path = _semantic_cache_path(key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        return


def _cached_thread_selection(
    cached: dict[str, Any],
    candidate_map: dict[str, ThreadView],
    intent: str,
    limit: int,
) -> list[ThreadView]:
    confidence = _normalize(cached.get("confidence"))
    if confidence not in {"high", "medium"}:
        return []
    selected: list[ThreadView] = []
    for thread_id in cached.get("thread_ids", []):
        view = candidate_map.get(str(thread_id))
        if not view or not _thread_supports_intent(view, intent):
            continue
        selected.append(view)
        if len(selected) >= limit:
            break
    return selected


def _cached_source_selection(
    cached: dict[str, Any],
    bundle_map: dict[str, FactBundle],
    intent: str,
    limit: int,
) -> list[FactBundle]:
    confidence = _normalize(cached.get("confidence"))
    if confidence not in {"high", "medium"}:
        return []
    selected: list[FactBundle] = []
    for source_id in cached.get("source_ids", []):
        bundle = bundle_map.get(str(source_id))
        if not bundle or not _bundle_claims_for_intent(bundle, intent):
            continue
        selected.append(bundle)
        if len(selected) >= limit:
            break
    return selected


def _semantic_thread_selection_is_valid(
    view: ThreadView,
    question: str,
    signal: dict[str, Any] | None,
) -> bool:
    if not signal:
        return False
    normalized_question = _normalize(question)
    if (
        view.thread_type == "person"
        and not _question_requests_identity(normalized_question)
        and not _question_requests_speaker_statement(normalized_question)
        and not _question_mentions_display_name(normalized_question, _normalize(view.display_name))
    ):
        return False
    return bool(
        signal.get("term_overlap")
        or signal.get("display_overlap")
        or signal.get("phrase_overlap")
        or signal.get("vector_rank") is not None
    )


def _semantic_source_selection_is_valid(
    bundle: FactBundle,
    intent: str,
    signal: dict[str, Any] | None,
) -> bool:
    if not signal or not _bundle_claims_for_intent(bundle, intent):
        return False
    return bool(
        signal.get("term_overlap")
        or signal.get("phrase_overlap")
        or signal.get("vector_rank") is not None
    )


def _thread_cache_entry_is_safe(
    cached: dict[str, Any],
    question: str,
    selected: list[ThreadView],
) -> bool:
    if not selected:
        return False
    if _has_clarification_signal(question):
        return False
    question_terms = set(_meaningful_terms(_normalize(question)))
    cached_terms = set(cached.get("query_terms") or [])
    if question_terms and cached_terms and question_terms != cached_terms:
        return False
    selected_terms = set()
    for view in selected:
        if not _semantic_thread_selection_is_valid(
            view,
            question,
            {
                "term_overlap": 1,
                "display_overlap": 1 if _question_mentions_display_name(_normalize(question), _normalize(view.display_name)) else 0,
                "phrase_overlap": False,
                "vector_rank": None,
            },
        ):
            return False
        selected_terms.update(_meaningful_terms(_thread_cache_text(view)))
    if question_terms and not (question_terms & selected_terms):
        return False
    return True


def _source_cache_entry_is_safe(
    cached: dict[str, Any],
    question: str,
    selected: list[FactBundle],
) -> bool:
    if not selected:
        return False
    if _has_clarification_signal(question):
        return False
    question_terms = set(_meaningful_terms(_normalize(question)))
    cached_terms = set(cached.get("query_terms") or [])
    if question_terms and cached_terms and question_terms != cached_terms:
        return False
    intent = classify_query_intent(question)
    selected_terms = set()
    for bundle in selected:
        if not _semantic_source_selection_is_valid(
            bundle,
            intent,
            {"term_overlap": 1, "phrase_overlap": False, "vector_rank": None},
        ):
            return False
        selected_terms.update(_meaningful_terms(_bundle_cache_text(bundle)))
    if question_terms and not (question_terms & selected_terms):
        return False
    return True


def _thread_cache_text(view: ThreadView) -> str:
    parts = [view.display_name, " ".join(view.notes[:2])]
    parts.extend(str(claim.get("text") or "") for claim in view.current_claims[:4])
    parts.extend(str(claim.get("text") or "") for claim in view.history[:6])
    return " ".join(part for part in parts if part)


def _bundle_cache_text(bundle: FactBundle) -> str:
    parts = [bundle.source_document.summary, " ".join(bundle.source_document.participants)]
    parts.extend(claim.text for claim in bundle.claims[:12] if claim.text)
    return " ".join(part for part in parts if part)


def _has_clarification_signal(question: str) -> bool:
    normalized = _normalize(question)
    clarification_phrases = (
        "i mean",
        "more specifically",
        "specifically",
        "to clarify",
        "clarify",
        "actually",
        "rather than",
        "instead",
        "not the",
        "not ",
    )
    return any(phrase in normalized for phrase in clarification_phrases)


def _normalize(value: Any) -> str:
    if value is None:
        return ""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", str(value).casefold())
    return " ".join(cleaned.split())

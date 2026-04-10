from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from fact_schemas import FactBundle, ThreadView
from llm_backend import embed_texts


def build_vector_documents(
    views: list[ThreadView],
    bundles: list[FactBundle],
) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []

    for view in views:
        text = _thread_document_text(view)
        if not text:
            continue
        documents.append(
            {
                "doc_id": f"thread::{view.thread_id}",
                "kind": "thread",
                "ref_id": view.thread_id,
                "display_name": view.display_name,
                "text": text,
            }
        )

    for bundle in bundles:
        text = _bundle_document_text(bundle)
        if not text:
            continue
        documents.append(
            {
                "doc_id": f"source::{bundle.source_document.source_id}",
                "kind": "source",
                "ref_id": bundle.source_document.source_id,
                "display_name": bundle.source_document.source_id,
                "text": text,
            }
        )

    return documents


def build_vector_index(
    views: list[ThreadView],
    bundles: list[FactBundle],
) -> dict[str, Any]:
    documents = build_vector_documents(views, bundles)
    if not documents:
        return {"documents": []}
    vectors = embed_texts([item["text"] for item in documents])
    stored = []
    for item, vector in zip(documents, vectors):
        stored.append(
            {
                "doc_id": item["doc_id"],
                "kind": item["kind"],
                "ref_id": item["ref_id"],
                "display_name": item["display_name"],
                "embedding": vector,
            }
        )
    return {"documents": stored}


def write_vector_index(index: dict[str, Any], output_dir: str | Path) -> Path:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "index.json"
    path.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_vector_index(index_dir: str | Path) -> dict[str, Any] | None:
    directory = Path(index_dir)
    path = directory / "index.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def search_vector_index(
    index: dict[str, Any] | None,
    *,
    question: str,
    kind: str,
    limit: int = 8,
    min_score: float | None = None,
) -> list[dict[str, Any]]:
    if not index:
        return []
    documents = [item for item in index.get("documents", []) if item.get("kind") == kind]
    if not documents:
        return []

    query_vector = embed_texts([question])[0]
    scored: list[tuple[float, dict[str, Any]]] = []
    for item in documents:
        vector = item.get("embedding")
        if not isinstance(vector, list) or not vector:
            continue
        score = _cosine_similarity(query_vector, vector)
        scored.append((score, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)

    results: list[dict[str, Any]] = []
    for score, item in scored:
        if min_score is not None and score < min_score:
            continue
        result = dict(item)
        result["score"] = score
        results.append(result)
        if len(results) >= limit:
            break
    return results


def _thread_document_text(view: ThreadView) -> str:
    parts = [view.display_name, " ".join(view.notes[:4])]
    parts.extend(claim.get("text", "") for claim in view.current_claims[:8])
    parts.extend(claim.get("text", "") for claim in view.history[-8:])
    return " ".join(part.strip() for part in parts if part and part.strip())


def _bundle_document_text(bundle: FactBundle) -> str:
    parts = [
        bundle.source_document.source_id,
        bundle.source_document.summary,
        " ".join(bundle.source_document.participants),
    ]
    parts.extend(claim.text for claim in bundle.claims[:20] if claim.text)
    return " ".join(part.strip() for part in parts if part and part.strip())


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a or not b:
        return -1.0
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(y * y for y in b))
    if mag_a == 0 or mag_b == 0:
        return -1.0
    return dot / (mag_a * mag_b)

from __future__ import annotations

import json
import os
from typing import Any
from urllib import request
from urllib.error import URLError


def call_json_llm(
    *,
    system_prompt: str,
    user_prompt: str,
    openai_model: str = "gpt-4.1-mini",
    ollama_model: str = "gemma4:31b-cloud",
) -> dict[str, Any]:
    backend = os.getenv("LLM_BACKEND", "").strip().lower()
    configured_ollama_model = os.getenv("OLLAMA_MODEL")

    if backend == "ollama" or configured_ollama_model:
        return _call_ollama(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            default_model=ollama_model,
        )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "No LLM backend is configured. Set OLLAMA_MODEL for Ollama or "
            "OPENAI_API_KEY for OpenAI."
        )

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "The openai package is not installed. Install it or replace the LLM backend."
        ) from exc

    client = OpenAI(api_key=api_key)
    model = os.getenv("OPENAI_MODEL", openai_model)
    response = client.chat.completions.create(
        model=model,
        timeout=_http_timeout_seconds(),
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("LLM returned an empty response.")
    return _parse_json_response(content)


def embed_texts(
    texts: list[str],
    *,
    openai_model: str = "text-embedding-3-small",
    ollama_model: str = "nomic-embed-text",
) -> list[list[float]]:
    backend = os.getenv("LLM_BACKEND", "").strip().lower()
    configured_ollama_model = os.getenv("OLLAMA_MODEL")

    if backend == "ollama" or configured_ollama_model:
        return _embed_with_ollama(texts=texts, default_model=ollama_model)

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "No embedding backend is configured. Set OLLAMA_MODEL for Ollama or "
            "OPENAI_API_KEY for OpenAI."
        )

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "The openai package is not installed. Install it or replace the embedding backend."
        ) from exc

    client = OpenAI(api_key=api_key)
    model = os.getenv("OPENAI_EMBEDDING_MODEL", openai_model)
    response = client.embeddings.create(model=model, input=texts, timeout=_http_timeout_seconds())
    return [item.embedding for item in response.data]


def _call_ollama(
    *,
    system_prompt: str,
    user_prompt: str,
    default_model: str,
) -> dict[str, Any]:
    model = os.getenv("OLLAMA_MODEL", default_model)
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "options": {"temperature": 0},
    }
    body = json.dumps(payload).encode("utf-8")
    http_request = request.Request(
        f"{base_url}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(http_request, timeout=_http_timeout_seconds()) as response:
            raw = json.loads(response.read().decode("utf-8"))
    except URLError as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {base_url}. Start Ollama and try again."
        ) from exc

    content = ((raw.get("message") or {}).get("content") or "").strip()
    if not content:
        raise RuntimeError("Ollama returned an empty response.")
    return _parse_json_response(content)


def _embed_with_ollama(
    *,
    texts: list[str],
    default_model: str,
) -> list[list[float]]:
    model = os.getenv("OLLAMA_EMBEDDING_MODEL", default_model)
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    embeddings: list[list[float]] = []
    for text in texts:
        payload = {"model": model, "prompt": text}
        body = json.dumps(payload).encode("utf-8")
        http_request = request.Request(
            f"{base_url}/api/embeddings",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(http_request, timeout=_http_timeout_seconds()) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except URLError as exc:
            raise RuntimeError(
                f"Could not reach Ollama at {base_url}. Start Ollama and try again."
            ) from exc
        vector = raw.get("embedding")
        if not isinstance(vector, list) or not vector:
            raise RuntimeError("Ollama returned an invalid embedding response.")
        embeddings.append([float(value) for value in vector])
    return embeddings


def _parse_json_response(content: str) -> dict[str, Any]:
    normalized = content.strip()
    if normalized.startswith("```"):
        lines = [line for line in normalized.splitlines() if not line.startswith("```")]
        normalized = "\n".join(lines).strip()
    try:
        data = json.loads(normalized)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"LLM returned invalid JSON: {content}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"LLM JSON root must be an object, got: {type(data).__name__}")
    return data


def _http_timeout_seconds() -> float:
    raw = os.getenv("LLM_HTTP_TIMEOUT_SECONDS", "10").strip()
    try:
        value = float(raw)
    except ValueError:
        return 10.0
    return max(1.0, value)

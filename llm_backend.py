from __future__ import annotations

import json
import os
import socket
import time
from typing import Any
from urllib import request
from urllib.error import URLError

DEFAULT_LLM_BACKEND = "ollama"
DEFAULT_OLLAMA_CHAT_MODEL = "gemma4:31b-cloud"
DEFAULT_OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"


class LLMBackendError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: str,
        backend: str,
        transient: bool = False,
        is_timeout: bool = False,
        attempt_count: int = 1,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.backend = backend
        self.transient = transient
        self.is_timeout = is_timeout
        self.attempt_count = attempt_count

    def with_attempt_count(self, attempt_count: int) -> "LLMBackendError":
        return LLMBackendError(
            str(self),
            code=self.code,
            backend=self.backend,
            transient=self.transient,
            is_timeout=self.is_timeout,
            attempt_count=attempt_count,
        )


def call_json_llm(
    *,
    system_prompt: str,
    user_prompt: str,
    openai_model: str = "gpt-4.1-mini",
    ollama_model: str = DEFAULT_OLLAMA_CHAT_MODEL,
    ollama_model_env_var: str | None = None,
    timeout_seconds: float | None = None,
    max_retries: int = 0,
    retry_backoff_seconds: float = 0.5,
) -> dict[str, Any]:
    backend = _configured_llm_backend()
    configured_ollama_model = os.getenv("OLLAMA_MODEL")

    if backend == "ollama" or configured_ollama_model:
        return _call_with_retries(
            lambda: _call_ollama(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                default_model=ollama_model,
                model_env_var=ollama_model_env_var,
                timeout_seconds=timeout_seconds,
            ),
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
        )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise LLMBackendError(
            "No LLM backend is configured. Set OLLAMA_MODEL for Ollama or "
            "OPENAI_API_KEY for OpenAI.",
            code="no_backend_configured",
            backend="none",
        )

    try:
        from openai import APIConnectionError, APIError, APITimeoutError, OpenAI
    except ImportError as exc:
        raise LLMBackendError(
            "The openai package is not installed. Install it or replace the LLM backend.",
            code="backend_not_installed",
            backend="openai",
        ) from exc

    def do_call() -> dict[str, Any]:
        client = OpenAI(api_key=api_key)
        model = os.getenv("OPENAI_MODEL", openai_model)
        try:
            response = client.chat.completions.create(
                model=model,
                timeout=_http_timeout_seconds(timeout_seconds),
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
        except APITimeoutError as exc:
            raise LLMBackendError(
                f"OpenAI request timed out after {_http_timeout_seconds(timeout_seconds):.1f}s.",
                code="timeout",
                backend="openai",
                transient=True,
                is_timeout=True,
            ) from exc
        except APIConnectionError as exc:
            raise LLMBackendError(
                "Could not reach OpenAI. Check network access and API availability.",
                code="connection_error",
                backend="openai",
                transient=True,
            ) from exc
        except APIError as exc:
            status_code = int(getattr(exc, "status_code", 0) or 0)
            transient = status_code >= 500 or status_code == 429
            code = "rate_limited" if status_code == 429 else "api_error"
            raise LLMBackendError(
                f"OpenAI request failed with status {status_code or 'unknown'}.",
                code=code,
                backend="openai",
                transient=transient,
            ) from exc

        content = response.choices[0].message.content
        if not content:
            raise LLMBackendError(
                "LLM returned an empty response.",
                code="empty_response",
                backend="openai",
            )
        return _parse_json_response(content, backend="openai")

    return _call_with_retries(
        do_call,
        max_retries=max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
    )


def embed_texts(
    texts: list[str],
    *,
    openai_model: str = "text-embedding-3-small",
    ollama_model: str = DEFAULT_OLLAMA_EMBEDDING_MODEL,
) -> list[list[float]]:
    backend = _configured_llm_backend()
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
    model_env_var: str | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    if model_env_var:
        model = os.getenv(model_env_var) or default_model or DEFAULT_OLLAMA_CHAT_MODEL
    else:
        model = os.getenv("OLLAMA_MODEL", default_model or DEFAULT_OLLAMA_CHAT_MODEL)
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
        with request.urlopen(http_request, timeout=_http_timeout_seconds(timeout_seconds)) as response:
            raw = json.loads(response.read().decode("utf-8"))
    except (TimeoutError, socket.timeout) as exc:
        raise LLMBackendError(
            f"Ollama request timed out after {_http_timeout_seconds(timeout_seconds):.1f}s.",
            code="timeout",
            backend="ollama",
            transient=True,
            is_timeout=True,
        ) from exc
    except URLError as exc:
        reason = exc.reason
        if isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in str(reason).casefold():
            raise LLMBackendError(
                f"Ollama request timed out after {_http_timeout_seconds(timeout_seconds):.1f}s.",
                code="timeout",
                backend="ollama",
                transient=True,
                is_timeout=True,
            ) from exc
        raise LLMBackendError(
            f"Could not reach Ollama at {base_url}. Start Ollama and try again.",
            code="connection_error",
            backend="ollama",
            transient=True,
        ) from exc

    content = ((raw.get("message") or {}).get("content") or "").strip()
    if not content:
        raise LLMBackendError(
            "Ollama returned an empty response.",
            code="empty_response",
            backend="ollama",
        )
    return _parse_json_response(content, backend="ollama")


def _embed_with_ollama(
    *,
    texts: list[str],
    default_model: str,
) -> list[list[float]]:
    model = os.getenv("OLLAMA_EMBEDDING_MODEL", default_model or DEFAULT_OLLAMA_EMBEDDING_MODEL)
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


def _parse_json_response(content: str, *, backend: str) -> dict[str, Any]:
    normalized = content.strip()
    if normalized.startswith("```"):
        lines = [line for line in normalized.splitlines() if not line.startswith("```")]
        normalized = "\n".join(lines).strip()
    try:
        data = json.loads(normalized)
    except json.JSONDecodeError as exc:
        raise LLMBackendError(
            f"LLM returned invalid JSON: {content}",
            code="invalid_json",
            backend=backend,
        ) from exc
    if not isinstance(data, dict):
        raise LLMBackendError(
            f"LLM JSON root must be an object, got: {type(data).__name__}",
            code="invalid_json_shape",
            backend=backend,
        )
    return data


def _http_timeout_seconds(timeout_seconds: float | None = None) -> float:
    if timeout_seconds is not None:
        return max(1.0, float(timeout_seconds))
    raw = os.getenv("LLM_HTTP_TIMEOUT_SECONDS", "10").strip()
    try:
        value = float(raw)
    except ValueError:
        return 10.0
    return max(1.0, value)


def _call_with_retries(
    func: Any,
    *,
    max_retries: int,
    retry_backoff_seconds: float,
) -> dict[str, Any]:
    attempts = max(1, int(max_retries) + 1)
    last_error: LLMBackendError | None = None
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except LLMBackendError as exc:
            last_error = exc.with_attempt_count(attempt)
            if not exc.transient or attempt >= attempts:
                raise last_error
            if retry_backoff_seconds > 0:
                time.sleep(retry_backoff_seconds * attempt)
    if last_error is not None:
        raise last_error
    raise LLMBackendError(
        "LLM call failed without a captured backend error.",
        code="backend_error",
        backend="unknown",
    )


def _configured_llm_backend() -> str:
    return os.getenv("LLM_BACKEND", DEFAULT_LLM_BACKEND).strip().lower() or DEFAULT_LLM_BACKEND

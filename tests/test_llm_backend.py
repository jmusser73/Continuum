from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from llm_backend import LLMBackendError, call_json_llm


class CallJsonLlmRetryTests(unittest.TestCase):
    @patch.dict(os.environ, {"LLM_BACKEND": "ollama", "OLLAMA_MODEL": "test-model"}, clear=False)
    def test_retries_transient_ollama_failures(self) -> None:
        attempts = {"count": 0}

        def fake_call(**_: object) -> dict[str, object]:
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise LLMBackendError(
                    "Ollama request timed out after 5.0s.",
                    code="timeout",
                    backend="ollama",
                    transient=True,
                    is_timeout=True,
                )
            return {"relationships": []}

        with patch("llm_backend._call_ollama", side_effect=fake_call):
            result = call_json_llm(
                system_prompt="system",
                user_prompt="user",
                max_retries=2,
                retry_backoff_seconds=0,
            )

        self.assertEqual({"relationships": []}, result)
        self.assertEqual(3, attempts["count"])

    @patch.dict(os.environ, {"LLM_BACKEND": "ollama", "OLLAMA_MODEL": "test-model"}, clear=False)
    def test_does_not_retry_non_transient_failures(self) -> None:
        attempts = {"count": 0}

        def fake_call(**_: object) -> dict[str, object]:
            attempts["count"] += 1
            raise LLMBackendError(
                "LLM returned invalid JSON.",
                code="invalid_json",
                backend="ollama",
                transient=False,
            )

        with patch("llm_backend._call_ollama", side_effect=fake_call):
            with self.assertRaises(LLMBackendError) as raised:
                call_json_llm(
                    system_prompt="system",
                    user_prompt="user",
                    max_retries=2,
                    retry_backoff_seconds=0,
                )

        self.assertEqual("invalid_json", raised.exception.code)
        self.assertEqual(1, raised.exception.attempt_count)
        self.assertEqual(1, attempts["count"])

    @patch.dict(
        os.environ,
        {
            "LLM_BACKEND": "ollama",
            "OLLAMA_MODEL": "local-qwen",
            "EXTRACTOR_OLLAMA_MODEL": "gemma4:31b-cloud",
        },
        clear=False,
    )
    def test_extractor_specific_ollama_model_override_wins_over_generic_model(self) -> None:
        captured: dict[str, object] = {}

        def fake_call(**kwargs: object) -> dict[str, object]:
            captured.update(kwargs)
            return {"ok": True}

        with patch("llm_backend._call_ollama", side_effect=fake_call):
            result = call_json_llm(
                system_prompt="system",
                user_prompt="user",
                ollama_model="gemma4:31b-cloud",
                ollama_model_env_var="EXTRACTOR_OLLAMA_MODEL",
            )

        self.assertEqual({"ok": True}, result)
        self.assertEqual("EXTRACTOR_OLLAMA_MODEL", captured["model_env_var"])
        self.assertEqual("gemma4:31b-cloud", captured["default_model"])


if __name__ == "__main__":
    unittest.main()

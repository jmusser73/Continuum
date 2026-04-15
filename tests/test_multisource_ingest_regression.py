from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path


@unittest.skipUnless(
    os.getenv("RUN_LIVE_MULTISOURCE_INGEST_REGRESSION") == "1",
    "Set RUN_LIVE_MULTISOURCE_INGEST_REGRESSION=1 to run live Postgres/Ollama regression.",
)
class LiveMultiSourceIngestRegressionTests(unittest.TestCase):
    def test_multisource_ingest_regression_via_gemma(self) -> None:
        script = Path(__file__).resolve().parent.parent / "run_multisource_ingest_regression.sh"
        env = dict(os.environ)
        env.setdefault("EXTRACTOR_OLLAMA_MODEL", "gemma4:31b-cloud")
        env.setdefault("FACT_MEMORY_POSTGRES_DSN", "postgresql://postgres:postgres@localhost:54329/ai_memory_live")
        proc = subprocess.run(
            [str(script)],
            cwd=script.parent,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            self.fail(
                "run_multisource_ingest_regression.sh failed\n"
                f"stdout:\n{proc.stdout}\n"
                f"stderr:\n{proc.stderr}"
            )
        self.assertIn('"source_type": "email"', proc.stdout)
        self.assertIn('"source_type": "meeting_transcript"', proc.stdout)
        self.assertIn("We should be good to go for testing on Tuesday either way.", proc.stdout)
        self.assertIn("not a big email person", proc.stdout.casefold())


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from derive_memory_views import derive_thread_views
from fact_builder import build_fact_bundle, load_meeting, write_fact_bundle
from fact_query import ask_fact_memory, load_fact_bundles, load_thread_views
from llm_backend import LLMBackendError


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_DIR = ROOT / "eval_dataset" / "expected"
RAW_DIR = ROOT / "eval_dataset" / "cases"


def _load_raw_turns(filename: str) -> list[dict[str, object]]:
    data = json.loads((RAW_DIR / filename).read_text(encoding="utf-8"))
    return list(data["conversation"])


class PersonRelationshipMemoryTests(unittest.TestCase):
    @patch.dict(os.environ, {"OLLAMA_MODEL": "test-model"}, clear=False)
    def test_build_backed_person_query_surfaces_relationships(self) -> None:
        meeting = load_meeting(EXPECTED_DIR / "case_001_hiring.json")
        raw_turns = _load_raw_turns("case_001_hiring.json")
        mocked_relationships = {
            "relationships": [
                {
                    "person_name": "Jeff Musser",
                    "related_person": "Ryan",
                    "relationship_type": "hired_by",
                    "summary": "Jeff Musser said Ryan hired him.",
                    "evidence_text": "He hired me for my first job",
                },
                {
                    "person_name": "Jeff Musser",
                    "related_person": "Ryan",
                    "relationship_type": "mentor",
                    "summary": "Jeff Musser described Ryan as a mentor.",
                    "evidence_text": "has been a mentor",
                },
            ]
        }

        with patch("fact_builder.call_json_llm", return_value=mocked_relationships):
            bundle = build_fact_bundle(
                source_id="case_001_hiring",
                meeting=meeting,
                turns=raw_turns,
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            fact_dir = temp_path / "fact_base"
            views_dir = temp_path / "memory_views"
            write_fact_bundle(bundle, fact_dir)
            (fact_dir / "index.json").write_text('["case_001_hiring.json"]\n', encoding="utf-8")

            views = derive_thread_views([bundle])
            views_dir.mkdir(parents=True, exist_ok=True)
            for view in views:
                (views_dir / f"{view.thread_id}.json").write_text(
                    json.dumps(view.to_dict(), indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            (views_dir / "index.json").write_text(
                json.dumps([view.to_dict() for view in views], indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            response = ask_fact_memory(
                load_thread_views(views_dir),
                "Who is Jeff Musser?",
                bundles=load_fact_bundles(fact_dir),
            )

        relationship_types = {
            attribute.get("relationship_type")
            for attribute in response["context_payload"]["relationship_attributes"]
        }
        extraction_status = response["context_payload"]["relationship_extraction"]
        self.assertEqual("exact_thread", response["retrieval_path"])
        self.assertEqual("Jeff Musser", response["context_payload"]["display_name"])
        self.assertIn("hired_by", relationship_types)
        self.assertIn("mentor", relationship_types)
        self.assertIn("Was hired by Ryan.", response["answer"])
        self.assertIn("mentor", response["answer"].casefold())
        self.assertTrue(extraction_status["success"])
        self.assertEqual("ok", bundle.source_document.metadata["relationship_extraction"]["reason"])
        self.assertEqual(2, bundle.source_document.metadata["relationship_extraction"]["extracted_count"])
        self.assertEqual(2, len(response["context_payload"]["relationship_attributes"]))
        self.assertEqual(2, extraction_status["extracted_count"])
        self.assertEqual(
            ["hired_by", "mentor"],
            [attribute.get("relationship_type") for attribute in response["context_payload"]["relationship_attributes"]],
        )
        self.assertEqual(
            ["Was hired by Ryan.", "Describes Ryan as a mentor."],
            [attribute.get("summary") for attribute in response["context_payload"]["relationship_attributes"]],
        )

    @patch.dict(os.environ, {"OLLAMA_MODEL": "test-model"}, clear=False)
    def test_build_records_explicit_relationship_extraction_failure(self) -> None:
        meeting = load_meeting(EXPECTED_DIR / "case_001_hiring.json")
        raw_turns = _load_raw_turns("case_001_hiring.json")
        timeout_error = LLMBackendError(
            "Ollama request timed out after 5.0s.",
            code="timeout",
            backend="ollama",
            transient=True,
            is_timeout=True,
            attempt_count=3,
        )

        with patch("fact_builder.call_json_llm", side_effect=timeout_error):
            bundle = build_fact_bundle(
                source_id="case_001_hiring",
                meeting=meeting,
                turns=raw_turns,
            )

        relationships = [claim for claim in bundle.claims if claim.claim_type == "person_relationship"]
        status = bundle.source_document.metadata["relationship_extraction"]
        views = derive_thread_views([bundle])
        response = ask_fact_memory(views, "Who is Jeff Musser?", bundles=[bundle])
        payload_status = response["context_payload"]["relationship_extraction"]

        self.assertEqual([], relationships)
        self.assertTrue(status["attempted"])
        self.assertFalse(status["success"])
        self.assertEqual("timeout", status["reason"])
        self.assertEqual("timeout", status["error_code"])
        self.assertTrue(status["transient"])
        self.assertTrue(status["timeout"])
        self.assertEqual(3, status["attempt_count"])
        self.assertEqual([], response["context_payload"]["relationship_attributes"])
        self.assertFalse(payload_status["success"])
        self.assertEqual(["timeout"], payload_status["reasons"])
        self.assertEqual(["timeout"], payload_status["error_codes"])
        self.assertEqual(3, payload_status["attempt_count"])
        self.assertTrue(payload_status["transient_failure"])

    @patch.dict(os.environ, {"OLLAMA_MODEL": "test-model"}, clear=False)
    def test_inverse_relationships_surface_for_related_participant_identity_queries(self) -> None:
        org_meeting = load_meeting(EXPECTED_DIR / "case_005_platform_org.json")
        org_raw_turns = _load_raw_turns("case_005_platform_org.json")
        release_meeting = load_meeting(EXPECTED_DIR / "case_006_platform_release.json")
        release_raw_turns = _load_raw_turns("case_006_platform_release.json")
        mocked_org_relationships = {
            "relationships": [
                {
                    "person_name": "Lena Park",
                    "related_person": "Priya Shah",
                    "relationship_type": "reports_to",
                    "summary": "Lena Park reports to Priya Shah.",
                    "evidence_text": "I report to Priya Shah",
                },
                {
                    "person_name": "Lena Park",
                    "related_person": "Marcus Lee",
                    "relationship_type": "manager_of",
                    "summary": "Lena Park manages Marcus Lee on the platform team.",
                    "evidence_text": "I manage Marcus Lee on the platform team",
                },
                {
                    "person_name": "Lena Park",
                    "related_person": "Marcus Lee",
                    "relationship_type": "assigner",
                    "summary": "Lena Park assigned Marcus Lee the rollback checklist update.",
                    "evidence_text": "I assigned Marcus Lee to update the rollback checklist",
                },
            ]
        }
        mocked_release_relationships = {
            "relationships": [
                {
                    "person_name": "Lena Park",
                    "related_person": "Marcus Lee",
                    "relationship_type": "approver",
                    "summary": "Lena Park approves Marcus Lee's production access requests.",
                    "evidence_text": "I approve Marcus Lee's production access requests",
                },
                {
                    "person_name": "Lena Park",
                    "related_person": "Dana Chen",
                    "relationship_type": "collaborator",
                    "summary": "Lena Park worked closely with Dana Chen on the migration plan.",
                    "evidence_text": "I worked closely with Dana Chen on the migration plan",
                },
                {
                    "person_name": "Lena Park",
                    "related_person": "Dana Chen",
                    "relationship_type": "assigner",
                    "summary": "Lena Park assigned Dana Chen the rollout note.",
                    "evidence_text": "I assigned Dana Chen to publish the rollout note",
                },
            ]
        }

        with patch("fact_builder.call_json_llm", side_effect=[mocked_org_relationships, mocked_release_relationships]):
            org_bundle = build_fact_bundle(
                source_id="case_005_platform_org",
                meeting=org_meeting,
                turns=org_raw_turns,
            )
            release_bundle = build_fact_bundle(
                source_id="case_006_platform_release",
                meeting=release_meeting,
                turns=release_raw_turns,
            )

        views = derive_thread_views([org_bundle, release_bundle])
        response = ask_fact_memory(views, "Who is Marcus?", bundles=[org_bundle, release_bundle])
        summaries = [attribute.get("summary") for attribute in response["context_payload"]["relationship_attributes"]]

        self.assertEqual("Marcus Lee", response["context_payload"]["display_name"])
        self.assertIn("Reports to Lena Park.", summaries)
        self.assertIn("Has work approved by Lena Park.", summaries)
        self.assertIn("Reports to Lena Park.", response["answer"])
        self.assertIn("Has work approved by Lena Park.", response["answer"])


if __name__ == "__main__":
    unittest.main()

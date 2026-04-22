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
HELDOUT_EXPECTED_DIR = ROOT / "heldout_person_eval_dataset" / "expected"
HELDOUT_RAW_DIR = ROOT / "heldout_person_eval_dataset" / "cases"


def _load_raw_turns(filename: str) -> list[dict[str, object]]:
    data = json.loads((RAW_DIR / filename).read_text(encoding="utf-8"))
    return list(data["conversation"])


class PersonRelationshipMemoryTests(unittest.TestCase):
    @patch.dict(os.environ, {"LLM_BACKEND": "openai"}, clear=True)
    def test_structural_relationship_extraction_works_without_llm_backend(self) -> None:
        meeting = load_meeting(EXPECTED_DIR / "case_005_platform_org.json")
        raw_turns = _load_raw_turns("case_005_platform_org.json")

        with patch("fact_builder.call_json_llm") as call_json_llm:
            bundle = build_fact_bundle(
                source_id="case_005_platform_org",
                meeting=meeting,
                turns=raw_turns,
            )

        call_json_llm.assert_not_called()
        relationships = [claim for claim in bundle.claims if claim.claim_type == "person_relationship"]
        relationship_tuples = {
            (
                claim.metadata.get("person_name"),
                claim.metadata.get("relationship_type"),
                claim.metadata.get("related_person"),
            )
            for claim in relationships
        }
        status = bundle.source_document.metadata["relationship_extraction"]

        self.assertEqual(
            {
                ("Lena Park", "reports_to", "Priya Shah"),
                ("Lena Park", "manager_of", "Marcus Lee"),
                ("Lena Park", "assigner", "Marcus Lee"),
            },
            relationship_tuples,
        )
        self.assertFalse(status["attempted"])
        self.assertFalse(status["backend_configured"])
        self.assertTrue(status["success"])
        self.assertEqual("ok_structural_only", status["reason"])
        self.assertEqual(3, status["extracted_count"])

    @patch.dict(os.environ, {"LLM_BACKEND": "openai"}, clear=True)
    def test_structural_relationship_extraction_handles_single_person_pronoun_turns(self) -> None:
        meeting = load_meeting(EXPECTED_DIR / "case_001_hiring.json")
        raw_turns = _load_raw_turns("case_001_hiring.json")

        with patch("fact_builder.call_json_llm") as call_json_llm:
            bundle = build_fact_bundle(
                source_id="case_001_hiring",
                meeting=meeting,
                turns=raw_turns,
            )

        call_json_llm.assert_not_called()
        relationships = [claim for claim in bundle.claims if claim.claim_type == "person_relationship"]
        relationship_tuples = {
            (
                claim.metadata.get("person_name"),
                claim.metadata.get("relationship_type"),
                claim.metadata.get("related_person"),
            )
            for claim in relationships
        }

        self.assertIn(("Jeff Musser", "hired_by", "Ryan"), relationship_tuples)
        self.assertIn(("Jeff Musser", "mentor", "Ryan"), relationship_tuples)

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
    def test_build_records_explicit_relationship_extraction_failure_with_structural_fallback(self) -> None:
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

        self.assertEqual(2, len(relationships))
        self.assertTrue(status["attempted"])
        self.assertTrue(status["success"])
        self.assertEqual("ok_structural_fallback", status["reason"])
        self.assertEqual("timeout", status["error_code"])
        self.assertTrue(status["transient"])
        self.assertTrue(status["timeout"])
        self.assertEqual(3, status["attempt_count"])
        self.assertEqual(2, len(response["context_payload"]["relationship_attributes"]))
        self.assertTrue(payload_status["success"])
        self.assertEqual(["ok_structural_fallback"], payload_status["reasons"])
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

    @patch.dict(os.environ, {"OLLAMA_MODEL": "test-model"}, clear=False)
    def test_generic_role_titles_and_structural_relationships_are_prioritized_for_identity(self) -> None:
        hiring_meeting = load_meeting(HELDOUT_EXPECTED_DIR / "case_301_growth_hiring.json")
        hiring_raw_turns = json.loads((HELDOUT_RAW_DIR / "case_301_growth_hiring.json").read_text(encoding="utf-8"))["conversation"]
        org_meeting = load_meeting(HELDOUT_EXPECTED_DIR / "case_302_data_org.json")
        org_raw_turns = json.loads((HELDOUT_RAW_DIR / "case_302_data_org.json").read_text(encoding="utf-8"))["conversation"]
        release_meeting = load_meeting(HELDOUT_EXPECTED_DIR / "case_303_data_release.json")
        release_raw_turns = json.loads((HELDOUT_RAW_DIR / "case_303_data_release.json").read_text(encoding="utf-8"))["conversation"]

        with patch(
            "fact_builder.call_json_llm",
            side_effect=[
                {
                    "relationships": [
                        {
                            "person_name": "Theo Price",
                            "related_person": "Maya",
                            "relationship_type": "hired_by",
                            "summary": "Maya hired Theo Price into his first product role.",
                            "evidence_text": "She hired me into my first product role",
                        },
                        {
                            "person_name": "Theo Price",
                            "related_person": "Maya",
                            "relationship_type": "mentor",
                            "summary": "Maya has been a mentor to Theo Price.",
                            "evidence_text": "has been a mentor ever since",
                        },
                    ]
                },
                {
                    "relationships": [
                        {
                            "person_name": "Rina Das",
                            "related_person": "Elena Ruiz",
                            "relationship_type": "reports_to",
                            "summary": "Rina Das reports to Elena Ruiz.",
                            "evidence_text": "I report to Elena Ruiz",
                        },
                        {
                            "person_name": "Rina Das",
                            "related_person": "Chris Long",
                            "relationship_type": "manager_of",
                            "summary": "Rina Das manages Chris Long on the data platform team.",
                            "evidence_text": "I manage Chris Long on the data platform team",
                        },
                    ]
                },
                {
                    "relationships": [
                        {
                            "person_name": "Rina Das",
                            "related_person": "Chris Long",
                            "relationship_type": "approver",
                            "summary": "Rina Das approves Chris Long's warehouse migration changes.",
                            "evidence_text": "I approve Chris Long's warehouse migration changes before they go live",
                        },
                        {
                            "person_name": "Rina Das",
                            "related_person": "Mina Patel",
                            "relationship_type": "assigner",
                            "summary": "Rina Das assigned Mina Patel to publish the support brief.",
                            "evidence_text": "I assigned Mina Patel to publish the support brief before Thursday",
                        },
                    ]
                },
            ],
        ):
            hiring_bundle = build_fact_bundle(
                source_id="case_301_growth_hiring",
                meeting=hiring_meeting,
                turns=hiring_raw_turns,
            )
            org_bundle = build_fact_bundle(
                source_id="case_302_data_org",
                meeting=org_meeting,
                turns=org_raw_turns,
            )
            release_bundle = build_fact_bundle(
                source_id="case_303_data_release",
                meeting=release_meeting,
                turns=release_raw_turns,
            )

        theo_roles = [claim for claim in hiring_bundle.claims if claim.claim_type == "person_role"]
        self.assertEqual(1, len(theo_roles))
        self.assertEqual("director of product", theo_roles[0].metadata["role_title"])
        self.assertEqual("Northstar", theo_roles[0].metadata["organization"])
        self.assertEqual("management", theo_roles[0].metadata["authority_level"])

        views = derive_thread_views([org_bundle, release_bundle])
        rina_response = ask_fact_memory(views, "Who is Rina?", bundles=[org_bundle, release_bundle])
        relationship_summaries = [attribute.get("summary") for attribute in rina_response["context_payload"]["relationship_attributes"]]

        self.assertEqual("Rina Das", rina_response["context_payload"]["display_name"])
        self.assertIn("Engineering Manager at Ledgerly (management).", rina_response["answer"])
        self.assertGreaterEqual(len(relationship_summaries), 2)
        self.assertEqual("Reports to Elena Ruiz.", relationship_summaries[0])
        self.assertEqual("Manages Chris Long.", relationship_summaries[1])
        self.assertIn("Reports to Elena Ruiz.", rina_response["answer"])
        self.assertIn("Manages Chris Long.", rina_response["answer"])

        theo_views = derive_thread_views([hiring_bundle])
        theo_response = ask_fact_memory(theo_views, "Who is Theo?", bundles=[hiring_bundle])

        self.assertEqual("Theo Price", theo_response["context_payload"]["display_name"])
        self.assertIn("Director of Product at Northstar (management).", theo_response["answer"])
        self.assertIn("Was hired by Maya.", theo_response["answer"])
        self.assertIn("Describes Maya as a mentor.", theo_response["answer"])

    @patch.dict(os.environ, {"LLM_BACKEND": "openai"}, clear=True)
    def test_structural_relationship_extraction_handles_rollup_language(self) -> None:
        meeting = load_meeting(HELDOUT_EXPECTED_DIR / "case_306_data_org_rollup.json")
        raw_turns = json.loads((HELDOUT_RAW_DIR / "case_306_data_org_rollup.json").read_text(encoding="utf-8"))["conversation"]

        with patch("fact_builder.call_json_llm") as call_json_llm:
            bundle = build_fact_bundle(
                source_id="case_306_data_org_rollup",
                meeting=meeting,
                turns=raw_turns,
            )

        call_json_llm.assert_not_called()
        relationships = [claim for claim in bundle.claims if claim.claim_type == "person_relationship"]
        relationship_tuples = {
            (
                claim.metadata.get("person_name"),
                claim.metadata.get("relationship_type"),
                claim.metadata.get("related_person"),
            )
            for claim in relationships
        }

        self.assertIn(("Sonia Vale", "reports_to", "Elena Ruiz"), relationship_tuples)
        self.assertIn(("Sonia Vale", "manager_of", "Chris Long"), relationship_tuples)

    @patch.dict(os.environ, {"LLM_BACKEND": "openai"}, clear=True)
    def test_structural_relationship_extraction_handles_brought_me_into_and_shes_my_mentor(self) -> None:
        meeting = load_meeting(HELDOUT_EXPECTED_DIR / "case_305_ops_hiring_nuance.json")
        raw_turns = json.loads((HELDOUT_RAW_DIR / "case_305_ops_hiring_nuance.json").read_text(encoding="utf-8"))["conversation"]

        with patch("fact_builder.call_json_llm") as call_json_llm:
            bundle = build_fact_bundle(
                source_id="case_305_ops_hiring_nuance",
                meeting=meeting,
                turns=raw_turns,
            )

        call_json_llm.assert_not_called()
        relationships = [claim for claim in bundle.claims if claim.claim_type == "person_relationship"]
        relationship_tuples = {
            (
                claim.metadata.get("person_name"),
                claim.metadata.get("relationship_type"),
                claim.metadata.get("related_person"),
            )
            for claim in relationships
        }

        self.assertIn(("Dana Holt", "hired_by", "Lena"), relationship_tuples)
        self.assertIn(("Dana Holt", "mentor", "Lena"), relationship_tuples)

    @patch.dict(os.environ, {"LLM_BACKEND": "openai"}, clear=True)
    def test_sparse_person_identity_includes_topic_summary_context(self) -> None:
        meeting = load_meeting(HELDOUT_EXPECTED_DIR / "case_309_same_name_collision.json")
        raw_turns = json.loads((HELDOUT_RAW_DIR / "case_309_same_name_collision.json").read_text(encoding="utf-8"))["conversation"]

        with patch("fact_builder.call_json_llm") as call_json_llm:
            bundle = build_fact_bundle(
                source_id="case_309_same_name_collision",
                meeting=meeting,
                turns=raw_turns,
            )

        call_json_llm.assert_not_called()
        views = derive_thread_views([bundle])
        response = ask_fact_memory(views, "Who is Alex Reed?", bundles=[bundle])

        self.assertEqual("Alex Reed", response["context_payload"]["display_name"])
        self.assertIn("Summarize the feedback.", response["answer"])
        self.assertIn("Mock feedback", response["answer"])


if __name__ == "__main__":
    unittest.main()

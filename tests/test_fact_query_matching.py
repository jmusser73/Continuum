from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

import fact_query
from fact_query import (
    _semantic_select_threads,
    _bundle_match_score,
    _question_explicitly_targets_source_bundle,
    _thread_match_rank,
    ask_fact_memory,
    route_query,
    score_exact_thread_candidates,
    select_supplemental_bundles,
)
from fact_schemas import ClaimFact, FactBundle, SourceDocument, ThreadView
from fact_schemas import SourceTurn


class FactQueryMatchingTests(unittest.TestCase):
    def test_topic_query_does_not_prefer_person_thread_without_name_match(self) -> None:
        topic_view = ThreadView(
            thread_id="billing-alert-cleanup",
            display_name="Billing alert cleanup",
            thread_type="explicit_topic",
            source_ids=["meeting-1"],
            current_claims=[
                {
                    "claim_type": "topic_summary",
                    "text": "Billing alert cleanup moved from June 6 to June 13.",
                    "source_refs": [{"source_id": "meeting-1"}],
                }
            ],
            history=[
                {
                    "claim_type": "decision",
                    "text": "Move the billing alert cleanup rollout to June 13.",
                    "source_refs": [{"source_id": "meeting-1"}],
                }
            ],
        )
        person_view = ThreadView(
            thread_id="person-iris",
            display_name="Iris",
            thread_type="person",
            source_ids=["meeting-1"],
            current_claims=[
                {
                    "claim_type": "decision",
                    "text": "Move the billing alert cleanup rollout to June 13.",
                    "source_refs": [{"source_id": "meeting-1"}],
                }
            ],
        )

        candidates = score_exact_thread_candidates(
            [person_view, topic_view],
            "What shifted on the noisy billing alert rollout?",
            "thread_state",
        )

        self.assertEqual("billing-alert-cleanup", candidates[0]["view"].thread_id)

    def test_source_local_fallback_never_scores_as_exact_thread_match(self) -> None:
        view = ThreadView(
            thread_id="meeting-1-source-context",
            display_name="Source context",
            thread_type="source_local_fallback",
            source_ids=["meeting-1"],
            history=[
                {
                    "claim_type": "topic_summary",
                    "text": "Billing alert cleanup moved from June 6 to June 13.",
                    "source_refs": [{"source_id": "meeting-1"}],
                }
            ],
        )

        rank = _thread_match_rank(
            view,
            "what changed with billing alert cleanup",
            "changes",
        )

        self.assertEqual(-1, rank)

    def test_exact_thread_does_not_match_on_single_generic_overlap(self) -> None:
        view = ThreadView(
            thread_id="person-ana",
            display_name="Ana",
            thread_type="person",
            source_ids=["case_004_brainstorm"],
            current_claims=[
                {
                    "claim_type": "person_context",
                    "text": "Ana said they would need customer data for the assistant.",
                    "source_refs": [{"source_id": "case_004_brainstorm"}],
                }
            ],
        )

        rank = _thread_match_rank(
            view,
            "what needs to be done with head full of ghosts",
            "thread_state",
        )

        self.assertEqual(-1, rank)

    def test_exact_source_requires_real_term_overlap(self) -> None:
        bundle = FactBundle(
            source_document=SourceDocument(
                source_id="meeting-1",
                source_type="meeting_transcript",
                title="Meeting with Dwight",
                summary="Discussion about engineering transformation and hiring.",
                participants=["Dwight Erskine", "Jeff Musser"],
            ),
            claims=[
                ClaimFact(
                    fact_id="claim-1",
                    source_id="meeting-1",
                    source_type="meeting_transcript",
                    claim_type="decision",
                    text="Move forward with hiring Jeff Musser.",
                )
            ],
        )

        score = _bundle_match_score(bundle, "what needs to be done with head full of ghosts")

        self.assertEqual(0, score)

    def test_exact_source_prefers_phrase_level_match_for_multi_term_query(self) -> None:
        matching_bundle = FactBundle(
            source_document=SourceDocument(
                source_id="email-1",
                source_type="email",
                title="A Head Full of Ghosts",
                summary="Setup work for the camera test.",
            ),
            claims=[
                ClaimFact(
                    fact_id="claim-1",
                    source_id="email-1",
                    source_type="email",
                    claim_type="action_item",
                    text="Add David Farley as an admin for A Head Full of Ghosts.",
                )
            ],
        )
        scattered_bundle = FactBundle(
            source_document=SourceDocument(
                source_id="meeting-1",
                source_type="meeting_transcript",
                title="Meeting with Dwight",
                summary="Discussion about putting your head in the sand and working full time on process changes.",
            ),
            claims=[],
        )

        matching_score = _bundle_match_score(
            matching_bundle,
            "what needs to be done with head full of ghosts",
        )
        scattered_score = _bundle_match_score(
            scattered_bundle,
            "what needs to be done with head full of ghosts",
        )

        self.assertGreater(matching_score, 0)
        self.assertEqual(0, scattered_score)

    def test_query_returns_no_match_when_no_thread_or_source_overlaps(self) -> None:
        views = [
            ThreadView(
                thread_id="person-ana",
                display_name="Ana",
                thread_type="person",
                source_ids=["case_004_brainstorm"],
                current_claims=[
                    {
                        "claim_type": "person_context",
                        "text": "Ana said they would need customer data for the assistant.",
                        "source_refs": [{"source_id": "case_004_brainstorm"}],
                    }
                ],
            )
        ]
        bundles = [
            FactBundle(
                source_document=SourceDocument(
                    source_id="meeting-1",
                    source_type="meeting_transcript",
                    title="Meeting with Dwight",
                    summary="Discussion about engineering transformation and hiring.",
                    participants=["Dwight Erskine", "Jeff Musser"],
                ),
                claims=[
                    ClaimFact(
                        fact_id="claim-1",
                        source_id="meeting-1",
                        source_type="meeting_transcript",
                        claim_type="decision",
                        text="Move forward with hiring Jeff Musser.",
                    )
                ],
            )
        ]

        result = ask_fact_memory(
            views,
            "What needs to be done with Head full of Ghosts?",
            bundles=bundles,
            vector_index={"documents": []},
        )

        self.assertEqual("none", result["retrieval_path"])
        self.assertEqual([], result["matched_threads"])
        self.assertEqual([], result["matched_sources"])

    def test_supplemental_bundles_ignore_accidental_head_full_overlap(self) -> None:
        primary_view = ThreadView(
            thread_id="a-head-full-of-ghosts",
            display_name="A Head Full of Ghosts",
            thread_type="explicit_topic",
            source_ids=["email-1"],
            current_claims=[
                {
                    "claim_type": "topic_summary",
                    "text": "Camera test setup for A Head Full of Ghosts.",
                    "source_refs": [{"source_id": "email-1"}],
                }
            ],
        )
        primary_bundle = FactBundle(
            source_document=SourceDocument(
                source_id="email-1",
                source_type="email",
                title="A Head Full of Ghosts",
                summary="Technical setup and access work for the camera test.",
            ),
            claims=[
                ClaimFact(
                    fact_id="claim-1",
                    source_id="email-1",
                    source_type="email",
                    claim_type="action_item",
                    text="Add David Farley as an admin for A Head Full of Ghosts.",
                )
            ],
        )
        unrelated_bundle = FactBundle(
            source_document=SourceDocument(
                source_id="meeting-1",
                source_type="meeting_transcript",
                title="Meeting with Dwight",
                summary="Discussion about keeping your head down and moving to full time work.",
                participants=["Dwight Erskine", "Jeff Musser"],
            ),
            claims=[
                ClaimFact(
                    fact_id="claim-2",
                    source_id="meeting-1",
                    source_type="meeting_transcript",
                    claim_type="decision",
                    text="Move forward with hiring Jeff Musser.",
                )
            ],
        )

        supplemental = select_supplemental_bundles(
            [primary_bundle, unrelated_bundle],
            primary_view,
            "What needs to be done with Head full of Ghosts?",
            "thread_state",
        )

        self.assertEqual([], supplemental)

    def test_explicit_source_scope_detects_named_source_reference(self) -> None:
        bundle = FactBundle(
            source_document=SourceDocument(
                source_id="email-1",
                source_type="email",
                title="Email Test",
                summary="Follow-up email thread.",
            ),
            claims=[
                ClaimFact(
                    fact_id="claim-1",
                    source_id="email-1",
                    source_type="email",
                    claim_type="topic_summary",
                    text="Jeff said they should be good to go for testing on Tuesday.",
                )
            ],
        )

        self.assertTrue(
            _question_explicitly_targets_source_bundle(
                "In the Email Test source, what did Jeff say about testing on Tuesday?",
                bundle,
            )
        )

    def test_exact_routing_prefers_explicit_source_scope_over_broader_thread_overlap(self) -> None:
        view = ThreadView(
            thread_id="communication-preferences",
            display_name="Communication Preferences",
            thread_type="explicit_topic",
            source_ids=["meeting-1"],
            current_claims=[
                {
                    "claim_type": "topic_summary",
                    "text": "Dwight prefers calls over long email threads.",
                    "source_refs": [{"source_id": "meeting-1"}],
                }
            ],
        )
        email_bundle = FactBundle(
            source_document=SourceDocument(
                source_id="email-1",
                source_type="email",
                title="Email Test",
                summary="Email thread about Tuesday testing readiness.",
            ),
            claims=[
                ClaimFact(
                    fact_id="claim-1",
                    source_id="email-1",
                    source_type="email",
                    claim_type="topic_summary",
                    text="Jeff said they should be good to go for testing on Tuesday either way.",
                )
            ],
        )
        meeting_bundle = FactBundle(
            source_document=SourceDocument(
                source_id="meeting-1",
                source_type="meeting_transcript",
                title="Meeting Transcript Test",
                summary="Dwight discussed communication expectations.",
            ),
            claims=[
                ClaimFact(
                    fact_id="claim-2",
                    source_id="meeting-1",
                    source_type="meeting_transcript",
                    claim_type="topic_summary",
                    text="Dwight prefers calls over email for communication.",
                )
            ],
        )

        route = route_query(
            [view],
            [email_bundle, meeting_bundle],
            "In the Email Test source, what did Jeff say about testing on Tuesday?",
            "thread_state",
            vector_index={"documents": []},
        )

        self.assertEqual("source", route["path"])
        self.assertEqual("exact_source", route["path_mode"])
        self.assertEqual(1, len(route["source_bundles"]))
        self.assertEqual("email-1", route["source_bundles"][0].source_document.source_id)

    def test_semantic_mode_preserves_structurally_strong_exact_thread(self) -> None:
        billing_view = ThreadView(
            thread_id="billing-alert-cleanup",
            display_name="Billing alert cleanup",
            thread_type="explicit_topic",
            source_ids=["meeting-1", "meeting-2"],
            current_claims=[
                {
                    "claim_type": "decision",
                    "text": "Open billing alert cleanup in production on June 13.",
                    "source_refs": [{"source_id": "meeting-2"}],
                }
            ],
            history=[
                {
                    "claim_type": "decision",
                    "text": "Roll out billing alert cleanup on June 6.",
                    "status": "superseded",
                    "source_refs": [{"source_id": "meeting-1"}],
                },
                {
                    "claim_type": "decision",
                    "text": "Move the billing alert cleanup rollout to June 13.",
                    "status": "made",
                    "source_refs": [{"source_id": "meeting-2"}],
                },
            ],
        )
        source_context_view = ThreadView(
            thread_id="meeting-1-source-context",
            display_name="Source context",
            thread_type="source_local_fallback",
            source_ids=["meeting-1"],
            history=[
                {
                    "claim_type": "topic_summary",
                    "text": "Billing alert cleanup moved from June 6 to June 13.",
                    "source_refs": [{"source_id": "meeting-1"}],
                }
            ],
        )
        bundles = [
            FactBundle(
                source_document=SourceDocument(
                    source_id="meeting-1",
                    source_type="meeting_transcript",
                    title="Billing Alert Cleanup Plan",
                    summary="The team planned billing alert cleanup for June 6.",
                ),
                claims=[
                    ClaimFact(
                        fact_id="claim-1",
                        source_id="meeting-1",
                        source_type="meeting_transcript",
                        claim_type="decision",
                        text="Roll out billing alert cleanup on June 6.",
                        status="made",
                    )
                ],
            ),
            FactBundle(
                source_document=SourceDocument(
                    source_id="meeting-2",
                    source_type="meeting_transcript",
                    title="Billing Alert Cleanup Review",
                    summary="The team moved billing alert cleanup from June 6 to June 13.",
                ),
                claims=[
                    ClaimFact(
                        fact_id="claim-2",
                        source_id="meeting-2",
                        source_type="meeting_transcript",
                        claim_type="decision",
                        text="Move the billing alert cleanup rollout to June 13.",
                        status="made",
                    )
                ],
            ),
        ]

        with patch.dict(os.environ, {"FACT_QUERY_MODE": "semantic"}, clear=False):
            with patch.object(
                fact_query,
                "call_json_llm",
                side_effect=AssertionError("semantic selector should not run"),
            ):
                route = route_query(
                    [billing_view, source_context_view],
                    bundles,
                    "What changed with billing alert cleanup?",
                    "changes",
                    vector_index={"documents": []},
                )

        self.assertEqual("thread", route["path"])
        self.assertEqual("exact_thread", route["path_mode"])
        self.assertFalse(route["escalated"])
        self.assertEqual(
            ["billing-alert-cleanup"],
            [view.thread_id for view in route["matched_threads"]],
        )

    def test_semantic_thread_selection_shortlists_to_anchored_candidates(self) -> None:
        relevant_view = ThreadView(
            thread_id="billing-alert-cleanup",
            display_name="Billing alert cleanup",
            thread_type="explicit_topic",
            source_ids=["meeting-1"],
            current_claims=[
                {
                    "claim_type": "topic_summary",
                    "text": "Billing alert cleanup moved from June 6 to June 13.",
                    "source_refs": [{"source_id": "meeting-1"}],
                }
            ],
        )
        unrelated_view = ThreadView(
            thread_id="incident-review",
            display_name="Incident review",
            thread_type="explicit_topic",
            source_ids=["meeting-2"],
            current_claims=[
                {
                    "claim_type": "topic_summary",
                    "text": "The team reviewed customer support escalations.",
                    "source_refs": [{"source_id": "meeting-2"}],
                }
            ],
        )
        captured: dict[str, object] = {}

        def fake_call_json_llm(*, system_prompt: str, user_prompt: str, **_: object) -> dict[str, object]:
            payload = json.loads(user_prompt)
            captured["thread_ids"] = [item["thread_id"] for item in payload["candidates"]]
            return {
                "thread_ids": ["billing-alert-cleanup"],
                "confidence": "high",
                "rationale": "Only the billing alert cleanup thread matches the rollout change request.",
            }

        with patch.object(fact_query, "_load_semantic_cache", return_value=None):
            with patch.object(fact_query, "call_json_llm", side_effect=fake_call_json_llm):
                result = _semantic_select_threads(
                    [relevant_view, unrelated_view],
                    "What shifted on the noisy billing alert rollout?",
                    "thread_state",
                    limit=3,
                    vector_index={"documents": []},
                )

        self.assertEqual(["billing-alert-cleanup"], captured["thread_ids"])
        self.assertEqual(["billing-alert-cleanup"], [view.thread_id for view in result["selected"]])

    def test_person_identity_answer_prefers_source_summary_over_action_items(self) -> None:
        person_view = ThreadView(
            thread_id="person-lena-park",
            display_name="Lena Park",
            thread_type="person",
            source_ids=["meeting-1", "meeting-2"],
            current_claims=[
                {
                    "claim_type": "person_context",
                    "text": (
                        "Participant in this communication. Source summary: Lena Park is engineering manager at Kino, "
                        "reports to Priya Shah, and manages Marcus Lee."
                    ),
                    "topic_hint": "Lena Park",
                    "metadata": {"source_kind": "source_summary"},
                    "source_refs": [],
                },
                {
                    "claim_type": "person_context",
                    "text": "Update the rollback checklist for the service migration.",
                    "topic_hint": "Lena Park",
                    "metadata": {"source_kind": "action_item", "status": "open"},
                    "source_refs": [{"source_id": "meeting-1"}],
                },
                {
                    "claim_type": "person_context",
                    "text": "Lena Park assigned or discussed follow-up work: Update the rollback checklist for the service migration.",
                    "topic_hint": "Lena Park",
                    "metadata": {"source_kind": "person_authority", "authority_kind": "action_item_speaker"},
                    "source_refs": [{"source_id": "meeting-1"}],
                },
            ],
        )

        result = ask_fact_memory(
            [person_view],
            "Who is Lena?",
            bundles=[],
            vector_index={"documents": []},
        )

        self.assertEqual("exact_thread", result["retrieval_path"])
        self.assertIn("engineering manager at Kino", result["answer"])
        self.assertIn("reports to Priya Shah", result["answer"])
        self.assertNotIn("Update the rollback checklist", result["answer"].split(".")[0])

    def test_rich_person_identity_answer_omits_source_local_appendix(self) -> None:
        person_view = ThreadView(
            thread_id="person-marcus-lee",
            display_name="Marcus Lee",
            thread_type="person",
            source_ids=["meeting-1", "meeting-2"],
            current_claims=[
                {
                    "claim_type": "person_context",
                    "text": "Manages Marcus Lee.",
                    "topic_hint": "Marcus Lee",
                    "metadata": {
                        "source_kind": "person_relationship",
                        "related_person": "Lena Park",
                        "relationship_type": "manager_of",
                        "relationship_direction": "inbound",
                    },
                    "source_refs": [{"source_id": "meeting-1"}],
                },
                {
                    "claim_type": "person_context",
                    "text": "Approves work or requests for Marcus Lee.",
                    "topic_hint": "Marcus Lee",
                    "metadata": {
                        "source_kind": "person_relationship",
                        "related_person": "Lena Park",
                        "relationship_type": "approver",
                        "relationship_direction": "inbound",
                    },
                    "source_refs": [{"source_id": "meeting-2"}],
                },
                {
                    "claim_type": "person_context",
                    "text": (
                        "Participant in this communication. Source summary: Lena Park and Marcus Lee "
                        "reviewed Marcus's platform responsibilities."
                    ),
                    "topic_hint": "Marcus Lee",
                    "metadata": {"source_kind": "source_summary"},
                    "source_refs": [{"source_id": "meeting-1"}],
                },
                {
                    "claim_type": "person_context",
                    "text": "Update the rollback checklist for the service migration.",
                    "topic_hint": "Marcus Lee",
                    "metadata": {"source_kind": "action_item", "status": "open"},
                    "source_refs": [{"source_id": "meeting-1"}],
                },
            ],
        )
        bundle = FactBundle(
            source_document=SourceDocument(
                source_id="meeting-2",
                summary="Lena Park and Marcus Lee reviewed Marcus's platform responsibilities.",
            ),
            claims=[
                ClaimFact(
                    fact_id="approval",
                    source_id="meeting-2",
                    claim_type="person_relationship",
                    text="I approve Marcus Lee's production access requests for the platform team.",
                    topic_hint="Marcus Lee",
                )
            ],
            turns=[
                SourceTurn(
                    turn_id="turn-1",
                    source_id="meeting-2",
                    ordinal=1,
                    speaker="Lena Park",
                    text="I approve Marcus Lee's production access requests for the platform team.",
                )
            ],
        )

        result = ask_fact_memory(
            [person_view],
            "Who is Marcus?",
            bundles=[bundle],
            vector_index={"documents": []},
        )

        self.assertIn("Reports to Lena Park", result["answer"])
        self.assertIn("Has work approved by Lena Park", result["answer"])
        self.assertNotIn("Additional context", result["answer"])
        self.assertNotIn("Additional source-local context", result["answer"])

    def test_ask_fact_memory_returns_source_local_answer_for_explicit_source_scope(self) -> None:
        view = ThreadView(
            thread_id="communication-preferences",
            display_name="Communication Preferences",
            thread_type="explicit_topic",
            source_ids=["meeting-1"],
            current_claims=[
                {
                    "claim_type": "topic_summary",
                    "text": "Dwight prefers calls over long email threads.",
                    "source_refs": [{"source_id": "meeting-1"}],
                }
            ],
        )
        email_bundle = FactBundle(
            source_document=SourceDocument(
                source_id="email-1",
                source_type="email",
                title="Email Test",
                summary="Email thread about Tuesday testing readiness.",
            ),
            claims=[
                ClaimFact(
                    fact_id="claim-1",
                    source_id="email-1",
                    source_type="email",
                    claim_type="topic_summary",
                    text="Jeff said they should be good to go for testing on Tuesday either way.",
                )
            ],
        )
        meeting_bundle = FactBundle(
            source_document=SourceDocument(
                source_id="meeting-1",
                source_type="meeting_transcript",
                title="Meeting Transcript Test",
                summary="Dwight discussed communication expectations.",
            ),
            claims=[
                ClaimFact(
                    fact_id="claim-2",
                    source_id="meeting-1",
                    source_type="meeting_transcript",
                    claim_type="topic_summary",
                    text="Dwight prefers calls over email for communication.",
                )
            ],
        )

        result = ask_fact_memory(
            [view],
            "In the Email Test source, what did Jeff say about testing on Tuesday?",
            bundles=[email_bundle, meeting_bundle],
            vector_index={"documents": []},
        )

        self.assertEqual("exact_source", result["retrieval_path"])
        self.assertIn("testing on Tuesday", result["answer"])
        self.assertEqual(["email-1"], [item["source_id"] for item in result["matched_sources"]])

    def test_speaker_specific_query_prefers_grounded_source_over_person_thread(self) -> None:
        view = ThreadView(
            thread_id="person-unknown",
            display_name="Unknown",
            thread_type="person",
            source_ids=["meeting-1"],
            current_claims=[
                {
                    "claim_type": "person_context",
                    "text": "Unknown is the director of engineering and is leading the hiring process.",
                    "source_refs": [{"source_id": "meeting-1", "speaker": "Dwight Erskine"}],
                }
            ],
        )
        email_bundle = FactBundle(
            source_document=SourceDocument(
                source_id="email-1",
                source_type="email",
                title="Email Test",
                summary="Email thread about Tuesday testing readiness.",
                participants=["Jeff Musser", "Brit MacRae"],
            ),
            turns=[
                SourceTurn(
                    turn_id="turn-1",
                    source_id="email-1",
                    source_type="email",
                    ordinal=1,
                    speaker="Jeff Musser",
                    text="We should be good to go for testing on Tuesday either way.",
                )
            ],
            claims=[
                ClaimFact(
                    fact_id="claim-1",
                    source_id="email-1",
                    source_type="email",
                    claim_type="topic_summary",
                    text="Jeff discussed Tuesday testing readiness.",
                )
            ],
        )
        meeting_bundle = FactBundle(
            source_document=SourceDocument(
                source_id="meeting-1",
                source_type="meeting_transcript",
                title="Meeting Transcript Test",
                summary="Dwight discussed communication expectations and hiring.",
                participants=["Dwight Erskine", "Jeff Musser"],
            ),
            turns=[
                SourceTurn(
                    turn_id="turn-2",
                    source_id="meeting-1",
                    source_type="meeting_transcript",
                    ordinal=1,
                    speaker="Dwight Erskine",
                    text="I prefer calls over long email threads.",
                )
            ],
            claims=[
                ClaimFact(
                    fact_id="claim-2",
                    source_id="meeting-1",
                    source_type="meeting_transcript",
                    claim_type="decision",
                    text="Move forward with hiring Jeff Musser.",
                )
            ],
        )

        result = ask_fact_memory(
            [view],
            "What did Jeff say about testing on Tuesday?",
            bundles=[email_bundle, meeting_bundle],
            vector_index={"documents": []},
        )

        self.assertEqual("exact_source", result["retrieval_path"])
        self.assertIn("testing on Tuesday", result["answer"])
        self.assertEqual(["email-1"], [item["source_id"] for item in result["matched_sources"]])


if __name__ == "__main__":
    unittest.main()

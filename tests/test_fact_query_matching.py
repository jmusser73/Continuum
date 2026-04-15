from __future__ import annotations

import unittest

from fact_query import (
    _bundle_match_score,
    _question_explicitly_targets_source_bundle,
    _thread_match_rank,
    ask_fact_memory,
    route_query,
    select_supplemental_bundles,
)
from fact_schemas import ClaimFact, FactBundle, SourceDocument, ThreadView
from fact_schemas import SourceTurn


class FactQueryMatchingTests(unittest.TestCase):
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

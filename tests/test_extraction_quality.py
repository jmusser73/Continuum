from __future__ import annotations

import unittest

from extractor import _filter_action_items
from extractor import _explicit_topic_anchor_hints
from extractor import _focused_transcript_excerpt
from extractor import _resolve_support_for_items
from fact_builder import _source_ref_from_turns
from fact_builder import _extract_organization, build_fact_bundle
from fact_schemas import SourceTurn
from schemas import ActionItem
from schemas import Decision, Meeting


class ExtractionQualityTests(unittest.TestCase):
    def test_role_extraction_ignores_conversational_noise(self) -> None:
        meeting = Meeting(summary="", participants=["Dwight Erskine", "Jeff Musser"])
        turns = [
            {
                "timestamp": "12:23",
                "speaker": "Dwight Erskine",
                "message": "The prior CEO was more or less the founder.",
            },
            {
                "timestamp": "55:21",
                "speaker": "Dwight Erskine",
                "message": "I proved to people, CEO down to a manager, that humans are bad at estimating time.",
            },
            {
                "timestamp": "06:53",
                "speaker": "Dwight Erskine",
                "message": "My cousin, producer, director, worked on that franchise for years.",
            },
            {
                "timestamp": "58:25",
                "speaker": "Jeff Musser",
                "message": "Jason needs me to become the subject matter expert and sort of lead essentially.",
            },
            {
                "timestamp": "02:47",
                "speaker": "Jeff Musser",
                "message": "He hired me back as his director of engineering at Northstar.",
            },
        ]

        bundle = build_fact_bundle(
            source_id="synthetic-role-noise",
            meeting=meeting,
            source_type="meeting_transcript",
            turns=turns,
        )

        role_claims = [claim for claim in bundle.claims if claim.claim_type == "person_role"]
        dwight_roles = [claim for claim in role_claims if claim.metadata.get("person_name") == "Dwight Erskine"]
        jeff_roles = [claim for claim in role_claims if claim.metadata.get("person_name") == "Jeff Musser"]

        self.assertEqual([], dwight_roles)
        self.assertEqual(["director of engineering"], [claim.metadata.get("role_title") for claim in jeff_roles])
        self.assertEqual(["Northstar"], [claim.metadata.get("organization") for claim in jeff_roles])

    def test_role_extraction_supports_hired_me_again_as_phrase(self) -> None:
        meeting = Meeting(summary="", participants=["Jeff Musser"])
        turns = [
            {
                "timestamp": "02:10",
                "speaker": "Jeff Musser",
                "message": "Ryan hired me again as Director of Engineering, and he has been a mentor ever since.",
            },
        ]

        bundle = build_fact_bundle(
            source_id="synthetic-hired-again-role",
            meeting=meeting,
            source_type="meeting_transcript",
            turns=turns,
        )

        role_claims = [claim for claim in bundle.claims if claim.claim_type == "person_role"]

        self.assertEqual(1, len(role_claims))
        self.assertEqual("director of engineering", role_claims[0].metadata.get("role_title"))

    def test_role_extraction_can_use_nearby_self_reported_organization(self) -> None:
        meeting = Meeting(summary="", participants=["Jeff Musser"])
        turns = [
            {
                "timestamp": "02:10",
                "speaker": "Jeff Musser",
                "message": "Ryan hired me again as Director of Engineering, and he has been a mentor ever since.",
            },
            {
                "timestamp": "03:45",
                "speaker": "Jeff Musser",
                "message": "I'm at Kino, a film tech startup.",
            },
        ]

        bundle = build_fact_bundle(
            source_id="synthetic-hired-again-role-org",
            meeting=meeting,
            source_type="meeting_transcript",
            turns=turns,
        )

        role_claims = [claim for claim in bundle.claims if claim.claim_type == "person_role"]

        self.assertEqual(1, len(role_claims))
        self.assertEqual("director of engineering", role_claims[0].metadata.get("role_title"))
        self.assertEqual("Kino", role_claims[0].metadata.get("organization"))

    def test_extract_organization_rejects_temporal_job_phrases(self) -> None:
        self.assertIsNone(_extract_organization("He hired me at his last job."))
        self.assertIsNone(_extract_organization("I was working at my first role."))
        self.assertEqual("Northstar", _extract_organization("I'm the director of product at Northstar."))

    def test_explicit_topic_anchor_hints_preserve_named_initiatives(self) -> None:
        transcript = (
            "We kicked off Project Atlas to move the onboarding workflow to self service. "
            "QRM still handles campaign management today."
        )
        hints = _explicit_topic_anchor_hints(transcript)

        self.assertIn("Project Atlas", hints)
        self.assertIn("QRM", hints)

    def test_focused_transcript_excerpt_preserves_anchor_lines_under_budget(self) -> None:
        transcript = "\n".join(
            [
                "00:00 Dwight: Opening context about the team.",
                "00:30 Jeff: Background on the existing workflow.",
                "15:39 Dwight: At the beginning of the year we kicked off Project Spark to move to self service.",
                "38:59 Dwight: All right, well let's get this going. I'll tell Ryan to get moving on things.",
            ]
            + [f"20:{index:02d} Noise line {index}" for index in range(80)]
            + [
                "55:00 Jeff: Closing thoughts.",
                "56:00 Dwight: Final wrap-up.",
            ]
        )

        excerpt = _focused_transcript_excerpt(
            transcript,
            anchor_terms=["Project Spark", "move forward"],
            max_chars=900,
        )

        self.assertLessEqual(len(excerpt), 900)
        self.assertIn("Project Spark", excerpt)
        self.assertIn("let's get this going", excerpt)
        self.assertIn("Opening context", excerpt)
        self.assertIn("Final wrap-up", excerpt)

    def test_decision_support_prefers_turn_with_decision_cue(self) -> None:
        decision = Decision(
            text="Move forward with hiring Jeff Musser for the engineering role.",
            evidence='Dwight Erskine: "Let\'s get this going. I\'ll tell Ryan to get moving on things."',
        )
        turns = [
            {
                "timestamp": "05:24",
                "speaker": "Jeff Musser",
                "message": "We can do it. We've done it before.",
            },
            {
                "timestamp": "01:07:00",
                "speaker": "Dwight Erskine",
                "message": "All right, well let's get this going. I'll tell Ryan to get moving on things.",
            },
        ]

        resolved = _resolve_support_for_items([decision], turns, "text")

        self.assertEqual(1, len(resolved))
        self.assertEqual("01:07:00", resolved[0].timestamp)
        self.assertIn("Dwight Erskine", resolved[0].evidence or "")

    def test_filter_action_items_drops_trivial_or_ungrounded_evidence(self) -> None:
        kept = _filter_action_items(
            [
                ActionItem(
                    task="Send Fireflies meeting summary to Jeff Musser",
                    owner="Dwight Erskine",
                    status="open",
                    timestamp="12:07",
                    evidence='Dwight Erskine: "I can send you Fireflies and follow up after this call."',
                ),
                ActionItem(
                    task="Coordinate job application paperwork and potential contractor conversion for Jeff Musser",
                    owner="Dwight Erskine",
                    status="open",
                    timestamp="11:40",
                    evidence='Jeff Musser: "And."',
                ),
            ]
        )

        self.assertEqual(1, len(kept))
        self.assertEqual(
            "Send Fireflies meeting summary to Jeff Musser",
            kept[0].task,
        )

    def test_filter_action_items_prefers_canonical_variant_per_supporting_turn(self) -> None:
        kept = _filter_action_items(
            [
                ActionItem(
                    task="I'll tell Ryan to get moving on things.",
                    owner="Dwight Erskine",
                    status="open",
                    timestamp="01:07:00",
                    evidence='Dwight Erskine: "All right, well let\'s get this going. I\'ll tell Ryan to get moving on things."',
                ),
                ActionItem(
                    task="Follow up with Jeff Musser regarding the hire",
                    owner="Ryan",
                    status="open",
                    timestamp="01:07:00",
                    evidence='Dwight Erskine: "All right, well let\'s get this going. I\'ll tell Ryan to get moving on things."',
                ),
            ]
        )

        self.assertEqual(1, len(kept))
        self.assertEqual("Follow up with Jeff Musser regarding the hire", kept[0].task)

    def test_source_ref_from_turns_prefers_exact_timestamp_and_speaker(self) -> None:
        turns = [
            SourceTurn(
                turn_id="t1",
                source_id="source-1",
                source_type="meeting_transcript",
                fragment_id="frag-1",
                ordinal=1,
                timestamp="15:39",
                speaker="Dwight Erskine",
                text="At the beginning of the year Ryan and Sarah and I kicked off a project called Spark.",
                source_url="file:///tmp/source.json",
            ),
            SourceTurn(
                turn_id="t2",
                source_id="source-1",
                source_type="meeting_transcript",
                fragment_id="frag-2",
                ordinal=2,
                timestamp="01:07:00",
                speaker="Dwight Erskine",
                text="All right, well let's get this going. I'll tell Ryan to get moving on things.",
                source_url="file:///tmp/source.json",
            ),
        ]

        ref = _source_ref_from_turns(
            "source-1",
            "meeting_transcript",
            turns,
            "01:07:00",
            'Dwight Erskine: "All right, well let\'s get this going. I\'ll tell Ryan to get moving on things."',
        )

        self.assertEqual("01:07:00", ref.timestamp)
        self.assertEqual("frag-2", ref.fragment_id)
        self.assertEqual("Dwight Erskine", ref.speaker)


if __name__ == "__main__":
    unittest.main()

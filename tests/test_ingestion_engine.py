from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fact_query import ask_fact_memory
from fact_schemas import FactBundle, SourceDocument, ThreadView
from ingestion_engine import (
    ConversationLikeProfile,
    DirectoryImportConnector,
    DocumentLikeProfile,
    DocumentSourceNormalizer,
    EmailSourceNormalizer,
    FileImportConnector,
    IngestionOrchestrator,
    MixedWorkItemProfile,
    PullRequestSourceNormalizer,
    SlackThreadNormalizer,
    TicketSourceNormalizer,
    TranscriptSourceNormalizer,
    default_normalizers,
)
from ingestion_file_adapters import (
    DocumentFileAdapter,
    EmailFileAdapter,
    MeetingTranscriptFileAdapter,
    select_file_adapter,
)
from ingestion_schemas import ExtractionResult, IngestionConnectorState, NormalizedSource, RawArtifact, SourceFragment
from schemas import Meeting, Topic


class FakeStore:
    def __init__(self) -> None:
        self.connector_states: dict[tuple[str, str, str], IngestionConnectorState] = {}
        self.runs = []
        self.raw_artifacts: dict[str, RawArtifact] = {}
        self.raw_by_external: dict[tuple[str, str, str, str], RawArtifact] = {}
        self.normalized: dict[str, NormalizedSource] = {}
        self.bundles: dict[str, FactBundle] = {}
        self.views: dict[str, ThreadView] = {}
        self.partial_updates: list[tuple[list[str], list[str], list[str]]] = []

    def get_connector_state(self, *, connector_name: str, source_type: str, workspace_id: str) -> IngestionConnectorState | None:
        return self.connector_states.get((connector_name, source_type, workspace_id))

    def upsert_connector_state(self, state: IngestionConnectorState) -> None:
        self.connector_states[(state.connector_name, state.source_type, state.workspace_id)] = state

    def record_ingestion_run(self, run) -> None:
        self.runs.append(run)

    def upsert_raw_artifact(self, artifact: RawArtifact) -> bool:
        key = (artifact.connector_name, artifact.source_type, artifact.workspace_id, artifact.external_id)
        prior = self.raw_by_external.get(key)
        if prior and prior.content_hash == artifact.content_hash:
            return False
        self.raw_artifacts[artifact.artifact_id] = artifact
        self.raw_by_external[key] = artifact
        return True

    def load_raw_artifact(self, artifact_id: str) -> RawArtifact | None:
        return self.raw_artifacts.get(artifact_id)

    def upsert_normalized_source(self, normalized: NormalizedSource) -> None:
        self.normalized[normalized.source_document.source_id] = normalized

    def load_source_documents(self, *, source_type: str | None = None, source_document_ids: list[str] | None = None):
        docs = [item.source_document for item in self.normalized.values()]
        if source_type:
            docs = [doc for doc in docs if doc.source_type == source_type]
        if source_document_ids:
            wanted = set(source_document_ids)
            docs = [doc for doc in docs if doc.source_id in wanted]
        return docs

    def load_source_fragments(self, source_document_id: str) -> list[SourceFragment]:
        normalized = self.normalized[source_document_id]
        return list(normalized.fragments)

    def upsert_fact_bundle(self, bundle: FactBundle) -> None:
        self.bundles[bundle.source_document.source_id] = bundle

    def load_fact_bundles(self, *, source_ids: list[str] | None = None) -> list[FactBundle]:
        bundles = list(self.bundles.values())
        if source_ids:
            wanted = set(source_ids)
            bundles = [bundle for bundle in bundles if bundle.source_document.source_id in wanted]
        return sorted(bundles, key=lambda bundle: bundle.source_document.source_id)

    def impacted_thread_ids(self, source_ids: list[str]) -> list[str]:
        affected = []
        wanted = set(source_ids)
        for view in self.views.values():
            if wanted & set(view.source_ids):
                affected.append(view.thread_id)
        return sorted(affected)

    def replace_thread_views_partial(self, views: list[ThreadView], *, source_ids: list[str], prior_thread_ids: list[str] | None = None) -> None:
        for thread_id in prior_thread_ids or []:
            self.views.pop(thread_id, None)
        for view in views:
            self.views[view.thread_id] = view
        self.partial_updates.append((sorted(source_ids), sorted(prior_thread_ids or []), sorted(view.thread_id for view in views)))


class IngestionEngineTests(unittest.TestCase):
    def test_directory_connector_respects_cursor(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.json").write_text('{"id":"a","conversation":[]}', encoding="utf-8")
            (base / "b.json").write_text('{"id":"b","conversation":[]}', encoding="utf-8")
            connector = DirectoryImportConnector(
                name="transcripts",
                source_type="meeting_transcript",
                workspace_id="default",
                input_dir=base,
            )

            first = connector.list_changes(None, limit=10)
            second = connector.list_changes(first[0], limit=10)

        self.assertEqual(2, len(first))
        self.assertEqual(1, len(second))
        self.assertTrue(second[0].endswith("b.json"))

    def test_normalizers_generate_expected_fragments(self) -> None:
        transcript = TranscriptSourceNormalizer().normalize(
            RawArtifact(
                artifact_id="a1",
                connector_name="test",
                source_type="meeting_transcript",
                workspace_id="default",
                external_id="meeting-1",
                content_hash="hash-1",
                raw_payload={
                    "title": "Weekly Sync",
                    "conversation": [
                        {"speaker": "Jeff", "timestamp": "00:01", "message": "We will ship Feature A."},
                    ],
                },
            )
        )
        slack = SlackThreadNormalizer().normalize(
            RawArtifact(
                artifact_id="a2",
                connector_name="test",
                source_type="slack_thread",
                workspace_id="default",
                external_id="slack-1",
                content_hash="hash-2",
                raw_payload={
                    "channel_name": "product",
                    "messages": [{"user": "Dwight", "ts": "1", "text": "Ship Feature A behind a flag."}],
                },
            )
        )
        doc = DocumentSourceNormalizer().normalize(
            RawArtifact(
                artifact_id="a3",
                connector_name="test",
                source_type="doc",
                workspace_id="default",
                external_id="doc-1",
                content_hash="hash-3",
                raw_payload={"title": "Project A Plan", "sections": [{"heading": "Implementation", "text": "Use staged rollout."}]},
            )
        )
        ticket = TicketSourceNormalizer().normalize(
            RawArtifact(
                artifact_id="a4",
                connector_name="test",
                source_type="ticket",
                workspace_id="default",
                external_id="ticket-1",
                content_hash="hash-4",
                raw_payload={"title": "Feature A", "description": "Build Feature A", "comments": [{"author": "Jeff", "text": "Need schema work."}]},
            )
        )
        pr = PullRequestSourceNormalizer().normalize(
            RawArtifact(
                artifact_id="a5",
                connector_name="test",
                source_type="pull_request",
                workspace_id="default",
                external_id="pr-1",
                content_hash="hash-5",
                raw_payload={"title": "Implement Feature A", "body": "Adds rollout flag", "reviews": [{"author": "Dwight", "decision": "approve"}]},
            )
        )
        email = EmailSourceNormalizer().normalize(
            RawArtifact(
                artifact_id="a6",
                connector_name="test",
                source_type="email",
                workspace_id="default",
                external_id="email-1",
                content_hash="hash-6",
                raw_payload={"subject": "Feature A", "sender": "Jeff", "recipients": ["Dwight"], "body": "Let's ship Feature A this week."},
            )
        )

        self.assertEqual("meeting_transcript", transcript.source_document.source_type)
        self.assertEqual("transcript_turn", transcript.fragments[0].fragment_type)
        self.assertEqual("slack_message", slack.fragments[0].fragment_type)
        self.assertEqual("doc_section", doc.fragments[0].fragment_type)
        self.assertEqual("work_item_description", ticket.fragments[0].fragment_type)
        self.assertEqual("review", pr.fragments[-1].fragment_type)
        self.assertEqual("email_message", email.fragments[0].fragment_type)

    def test_email_normalizer_canonicalizes_quoted_participant_variants(self) -> None:
        email = EmailSourceNormalizer().normalize(
            RawArtifact(
                artifact_id="a7",
                connector_name="test",
                source_type="email",
                workspace_id="default",
                external_id="email-2",
                content_hash="hash-7",
                raw_payload={
                    "subject": "Feature A",
                    "sender": "\"David Farley (Contractor)\" <david@example.com>",
                    "recipients": ["Daril Fannin <daril@example.com>"],
                    "messages": [
                        {
                            "sender": "From: David Farley (Contractor) <david@example.com>",
                            "timestamp": "Fri, Feb 13, 2026 at 2:26 PM",
                            "body": "Can you help set this up?",
                        }
                    ],
                },
            )
        )

        self.assertEqual(
            [
                "David Farley (Contractor) <david@example.com>",
                "Daril Fannin <daril@example.com>",
            ],
            email.source_document.participants,
        )

    def test_profile_selection_matches_source_type(self) -> None:
        orchestrator = IngestionOrchestrator(
            store=FakeStore(),
            connectors=[],
            normalizers=default_normalizers(),
        )

        self.assertIsInstance(orchestrator._select_profile(SourceDocument(source_id="1", source_type="meeting_transcript")), ConversationLikeProfile)
        self.assertIsInstance(orchestrator._select_profile(SourceDocument(source_id="2", source_type="doc")), DocumentLikeProfile)
        self.assertIsInstance(orchestrator._select_profile(SourceDocument(source_id="3", source_type="ticket")), MixedWorkItemProfile)

    def test_meeting_transcript_file_adapter_parses_plain_text_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "meeting.txt"
            path.write_text(
                "\n".join(
                    [
                        "[00:01] Jeff Musser: We should build Feature A behind a flag.",
                        "[00:02] Dwight Erskine: Agreed. Let's move forward.",
                    ]
                ),
                encoding="utf-8",
            )

            adapter = MeetingTranscriptFileAdapter()
            payload = adapter.build_payload(path)

        self.assertEqual("Meeting", payload["title"])
        self.assertEqual(2, len(payload["conversation"]))
        self.assertEqual("Jeff Musser", payload["conversation"][0]["speaker"])
        self.assertEqual("00:01", payload["conversation"][0]["timestamp"])

    def test_meeting_transcript_file_adapter_parses_block_transcript_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "meeting.txt"
            path.write_text(
                "\n".join(
                    [
                        "Dwight Erskine",
                        "",
                        "00:03",
                        "Hey, Jeff.",
                        "",
                        "Jeff Musser",
                        "",
                        "00:04",
                        "Hey.",
                        "",
                        "Dwight Erskine",
                        "",
                        "00:05",
                        "I prefer calls over long email threads.",
                    ]
                ),
                encoding="utf-8",
            )

            payload = MeetingTranscriptFileAdapter().build_payload(path)

        self.assertEqual(3, len(payload["conversation"]))
        self.assertEqual("Dwight Erskine", payload["conversation"][0]["speaker"])
        self.assertEqual("00:03", payload["conversation"][0]["timestamp"])
        self.assertEqual("Hey, Jeff.", payload["conversation"][0]["message"])
        self.assertEqual("Jeff Musser", payload["conversation"][1]["speaker"])
        self.assertEqual("I prefer calls over long email threads.", payload["conversation"][2]["message"])

    def test_doc_and_email_file_adapters_handle_markdown_eml_and_plaintext_thread(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            doc_path = Path(tmpdir) / "project-a-plan.md"
            doc_path.write_text("# Overview\nFeature A will use a staged rollout.\n\n## Notes\nShip behind a flag.", encoding="utf-8")
            eml_path = Path(tmpdir) / "feature-a.eml"
            eml_path.write_bytes(
                b"From: Jeff Musser <jeff@example.com>\n"
                b"To: Dwight Erskine <dwight@example.com>\n"
                b"Subject: Feature A\n"
                b"Date: Mon, 13 Apr 2026 10:00:00 -0500\n"
                b"Content-Type: text/plain; charset=utf-8\n"
                b"\n"
                b"We should implement Feature A behind a rollout flag.\n"
            )
            email_txt_path = Path(tmpdir) / "thread.txt"
            email_txt_path.write_text(
                "\n".join(
                    [
                        "Jeff Musser <jeff@example.com>",
                        "",
                        "Feature A Setup",
                        "2 messages",
                        "",
                        "Brit MacRae <brit@example.com>",
                        "Fri, Feb 13, 2026 at 5:16 PM",
                        "To: Jeff Musser <jeff@example.com>",
                        "Hey Jeff, can you confirm Tuesday testing?",
                        "",
                        "Jeff Musser <jeff@example.com>",
                        "Fri, Feb 13, 2026 at 5:40 PM",
                        "To: Brit MacRae <brit@example.com>",
                        "We should be good to go for testing on Tuesday either way.",
                    ]
                ),
                encoding="utf-8",
            )

            doc_payload = DocumentFileAdapter().build_payload(doc_path)
            email_payload = EmailFileAdapter().build_payload(eml_path)
            email_txt_payload = EmailFileAdapter().build_payload(email_txt_path)

        self.assertEqual("project-a-plan", doc_payload["id"])
        self.assertEqual(2, len(doc_payload["sections"]))
        self.assertEqual("Feature A", email_payload["subject"])
        self.assertIn("rollout flag", email_payload["body"])
        self.assertEqual(["Dwight Erskine <dwight@example.com>"], email_payload["recipients"])
        self.assertEqual("Feature A Setup", email_txt_payload["subject"])
        self.assertEqual(2, len(email_txt_payload["messages"]))
        self.assertEqual("Brit MacRae <brit@example.com>", email_txt_payload["messages"][0]["sender"])
        self.assertIn("testing on Tuesday", email_txt_payload["messages"][1]["body"])
        self.assertNotIn("[Quoted text hidden]", email_txt_payload["messages"][1]["body"])

    def test_plaintext_email_adapter_strips_from_prefix_and_signature_noise(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            email_txt_path = Path(tmpdir) / "thread.txt"
            email_txt_path.write_text(
                "\n".join(
                    [
                        "Jeff Musser <jeff@example.com>",
                        "",
                        "Feature A Setup",
                        "1 message",
                        "",
                        "From: Brit MacRae <brit@example.com>",
                        "Fri, Feb 13, 2026 at 5:16 PM",
                        "To: Jeff Musser <jeff@example.com>",
                        "Hey Jeff, can you confirm Tuesday testing?",
                        "",
                        "--",
                        "Brit MacRae",
                        "CO-FOUNDER, CEO",
                        "IMPORTANT: The contents of this email and any attachments are confidential.",
                    ]
                ),
                encoding="utf-8",
            )

            email_txt_payload = EmailFileAdapter().build_payload(email_txt_path)

        self.assertEqual("Brit MacRae <brit@example.com>", email_txt_payload["messages"][0]["sender"])
        self.assertEqual(["Jeff Musser <jeff@example.com>"], email_txt_payload["messages"][0]["recipients"])
        self.assertNotIn("IMPORTANT:", email_txt_payload["messages"][0]["body"])
        self.assertNotIn("CO-FOUNDER", email_txt_payload["messages"][0]["body"])

    def test_plaintext_email_adapter_strips_quote_and_signature_tails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            email_txt_path = Path(tmpdir) / "thread.txt"
            email_txt_path.write_text(
                "\n".join(
                    [
                        "Jeff Musser <jeff@example.com>",
                        "",
                        "Feature A Setup",
                        "2 messages",
                        "",
                        "Brit MacRae <brit@example.com>",
                        "Fri, Feb 13, 2026 at 5:16 PM",
                        "To: Jeff Musser <jeff@example.com>",
                        "Hey Jeff, can you confirm Tuesday testing?",
                        "",
                        "Best,",
                        "Brit",
                        "",
                        "Jeff Musser <jeff@example.com>",
                        "Fri, Feb 13, 2026 at 5:40 PM",
                        "To: Brit MacRae <brit@example.com>",
                        "We should be good to go for testing on Tuesday either way.",
                        "",
                        "On Fri, Feb 13, 2026 at 5:16 PM Brit MacRae <brit@example.com> wrote:",
                        "Hey Jeff, can you confirm Tuesday testing?",
                        "",
                        "--",
                        "Jeff Musser",
                    ]
                ),
                encoding="utf-8",
            )

            email_txt_payload = EmailFileAdapter().build_payload(email_txt_path)

        self.assertEqual(2, len(email_txt_payload["messages"]))
        self.assertEqual("Hey Jeff, can you confirm Tuesday testing?", email_txt_payload["messages"][0]["body"])
        self.assertEqual(
            "We should be good to go for testing on Tuesday either way.",
            email_txt_payload["messages"][1]["body"],
        )
        self.assertNotIn("wrote:", email_txt_payload["messages"][1]["body"])

    def test_file_connector_runs_single_raw_file_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "meeting.txt"
            path.write_text(
                "\n".join(
                    [
                        "00:01 Jeff Musser: For Project A, Feature A ships behind a rollout flag.",
                        "00:02 Dwight Erskine: Jeff owns the implementation plan.",
                    ]
                ),
                encoding="utf-8",
            )
            adapter = select_file_adapter("meeting_transcript", path)
            connector = FileImportConnector(
                name="local-file",
                source_type="meeting_transcript",
                workspace_id="default",
                file_paths=[path],
                adapter=adapter,
            )
            store = FakeStore()
            orchestrator = IngestionOrchestrator(
                store=store,
                connectors=[connector],
                normalizers=default_normalizers(),
            )
            meeting = Meeting(
                summary="Project A will implement Feature A behind a rollout flag.",
                topics=[Topic(name="Project A", summary="Feature A rollout implementation")],
                decisions=[],
                action_items=[],
                open_questions=[],
                participants=["Jeff Musser", "Dwight Erskine"],
            )
            with patch("ingestion_engine.extract_meeting", return_value=meeting):
                result = orchestrator.run_connector("local-file")

        self.assertEqual(1, result["changed_artifacts"])
        self.assertEqual(1, len(store.bundles))
        bundle = next(iter(store.bundles.values()))
        self.assertEqual("meeting_transcript", bundle.source_document.source_type)
        self.assertEqual("Jeff Musser", bundle.turns[0].speaker)

    def test_file_connector_ignores_saved_cursor_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "email.txt"
            path.write_text("Subject line\n\nWe should ship Feature A this week.", encoding="utf-8")
            adapter = select_file_adapter("email", path)
            connector = FileImportConnector(
                name="local-file",
                source_type="email",
                workspace_id="default",
                file_paths=[path],
                adapter=adapter,
            )
            store = FakeStore()
            store.upsert_connector_state(
                IngestionConnectorState(
                    connector_name="local-file",
                    source_type="email",
                    workspace_id="default",
                    cursor="zzzzzz",
                )
            )
            orchestrator = IngestionOrchestrator(
                store=store,
                connectors=[connector],
                normalizers=default_normalizers(),
            )
            meeting = Meeting(
                summary="Email about Feature A shipment timing.",
                topics=[Topic(name="Feature A", summary="Ship timing")],
                decisions=[],
                action_items=[],
                open_questions=[],
                participants=[],
            )
            with patch("ingestion_engine.extract_meeting", return_value=meeting):
                result = orchestrator.run_connector("local-file")

        self.assertEqual(1, result["fetched_artifacts"])
        self.assertEqual(1, result["changed_artifacts"])

    def test_select_file_adapter_rejects_unsupported_extension(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "email.unknown"
            path.write_text("hello", encoding="utf-8")

            with self.assertRaises(ValueError):
                select_file_adapter("email", path)

    def test_connector_run_is_idempotent_for_unchanged_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "meeting.json").write_text(
                json.dumps(
                    {
                        "id": "meeting-1",
                        "title": "Project A kickoff",
                        "conversation": [{"speaker": "Jeff", "timestamp": "00:01", "message": "We will build Feature A behind a flag."}],
                    }
                ),
                encoding="utf-8",
            )
            connector = DirectoryImportConnector(
                name="transcripts",
                source_type="meeting_transcript",
                workspace_id="default",
                input_dir=base,
            )
            store = FakeStore()
            orchestrator = IngestionOrchestrator(
                store=store,
                connectors=[connector],
                normalizers=default_normalizers(),
            )
            meeting = Meeting(summary="Project A will build Feature A behind a flag.", topics=[Topic(name="Project A", summary="Feature A rollout plan")], participants=["Jeff"])
            with patch("ingestion_engine.extract_meeting", return_value=meeting):
                first = orchestrator.run_connector("transcripts")
                second = orchestrator.run_connector("transcripts")

        self.assertEqual(1, first["changed_artifacts"])
        self.assertEqual(0, second["changed_artifacts"])
        self.assertEqual(1, len(store.bundles))
        self.assertGreaterEqual(len(store.views), 1)

    def test_extract_stage_retries_and_records_failure_then_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "meeting.json").write_text(
                json.dumps(
                    {
                        "id": "meeting-1",
                        "title": "Project A kickoff",
                        "conversation": [{"speaker": "Jeff", "timestamp": "00:01", "message": "We will build Feature A behind a flag."}],
                    }
                ),
                encoding="utf-8",
            )
            connector = DirectoryImportConnector(
                name="transcripts",
                source_type="meeting_transcript",
                workspace_id="default",
                input_dir=base,
            )
            store = FakeStore()
            orchestrator = IngestionOrchestrator(
                store=store,
                connectors=[connector],
                normalizers=default_normalizers(),
                max_retries=2,
            )
            meeting = Meeting(summary="Project A will build Feature A behind a flag.", topics=[Topic(name="Project A", summary="Feature A rollout plan")], participants=["Jeff"])
            attempts = {"count": 0}

            def flaky_extract(*args, **kwargs):
                attempts["count"] += 1
                if attempts["count"] == 1:
                    raise TimeoutError("temporary timeout")
                return meeting

            with patch("ingestion_engine.extract_meeting", side_effect=flaky_extract):
                orchestrator.run_connector("transcripts")

        extract_runs = [run for run in store.runs if run.stage == "extract"]
        self.assertEqual(2, len(extract_runs))
        self.assertEqual("partial", extract_runs[0].status)
        self.assertEqual("succeeded", extract_runs[1].status)

    def test_transcript_pipeline_builds_fact_views_and_query_answer(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "meeting.json").write_text(
                json.dumps(
                    {
                        "id": "meeting-1",
                        "title": "Project A kickoff",
                        "conversation": [
                            {"speaker": "Jeff", "timestamp": "00:01", "message": "For Project A, Feature A will ship behind a rollout flag."},
                            {"speaker": "Dwight", "timestamp": "00:02", "message": "Jeff owns the implementation plan."},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            connector = DirectoryImportConnector(
                name="transcripts",
                source_type="meeting_transcript",
                workspace_id="default",
                input_dir=base,
            )
            store = FakeStore()
            orchestrator = IngestionOrchestrator(
                store=store,
                connectors=[connector],
                normalizers=default_normalizers(),
            )
            meeting = Meeting(
                summary="Project A will implement Feature A behind a rollout flag.",
                topics=[Topic(name="Project A", summary="Feature A rollout implementation")],
                decisions=[],
                action_items=[],
                open_questions=[],
                participants=["Jeff", "Dwight"],
            )
            with patch("ingestion_engine.extract_meeting", return_value=meeting):
                orchestrator.run_connector("transcripts")

        views = list(store.views.values())
        bundles = store.load_fact_bundles()
        response = ask_fact_memory(views, "How are we implementing Feature A for Project A?", bundles=bundles)

        self.assertIn("Project A", response["answer"])
        self.assertTrue(any(source.get("fragment_id") for source in response.get("sources", [])))
        self.assertTrue(any(source.get("provenance_label", "").startswith("Meeting transcript") for source in response.get("sources", [])))

    def test_rebuild_sources_updates_only_impacted_views(self) -> None:
        store = FakeStore()
        source_document = SourceDocument(source_id="doc-1", source_type="doc", title="Project A Plan")
        store.normalized[source_document.source_id] = NormalizedSource(
            source_document=source_document,
            fragments=[
                SourceFragment(
                    fragment_id="frag-1",
                    source_document_id="doc-1",
                    source_type="doc",
                    fragment_type="doc_section",
                    ordinal=0,
                    text="Implementation: Feature A uses a rollout flag.",
                )
            ],
        )
        store.bundles["other"] = FactBundle(source_document=SourceDocument(source_id="other", source_type="meeting"), claims=[])
        store.views["person-jeff"] = ThreadView(thread_id="person-jeff", display_name="Jeff", thread_type="person", source_ids=["other"])
        orchestrator = IngestionOrchestrator(store=store, connectors=[], normalizers=default_normalizers())
        meeting = Meeting(summary="Project A uses a rollout flag.", topics=[Topic(name="Project A", summary="Feature A implementation")], participants=[])

        with patch("ingestion_engine.extract_meeting", return_value=meeting):
            result = orchestrator.rebuild_sources(source_document_ids=["doc-1"])

        self.assertEqual(["doc-1"], result["rebuilt_sources"])
        self.assertEqual([(["doc-1"], [], ["doc-1-source-context", "project-a"])], store.partial_updates)
        self.assertIn("person-jeff", store.views)


if __name__ == "__main__":
    unittest.main()

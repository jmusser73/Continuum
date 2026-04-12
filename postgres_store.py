from __future__ import annotations

from typing import Any

from fact_schemas import FactBundle, ThreadView


class PostgresMemoryStore:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn.strip()
        if not self.dsn:
            raise ValueError("Postgres DSN must not be empty.")

    def ensure_schema(self) -> None:
        with self._connect() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    create table if not exists fact_source_documents (
                        source_id text primary key,
                        source_type text not null,
                        title text,
                        summary text not null default '',
                        participants jsonb not null default '[]'::jsonb,
                        turn_count integer not null default 0,
                        metadata jsonb not null default '{}'::jsonb,
                        source_document jsonb not null,
                        bundle_payload jsonb not null,
                        updated_at timestamptz not null default now()
                    )
                    """
                )
                conn.execute(
                    """
                    create table if not exists fact_source_turns (
                        turn_id text primary key,
                        source_id text not null references fact_source_documents(source_id) on delete cascade,
                        source_type text not null,
                        ordinal integer not null,
                        timestamp text,
                        speaker text,
                        text text not null,
                        turn_payload jsonb not null
                    )
                    """
                )
                conn.execute(
                    """
                    create index if not exists fact_source_turns_source_ordinal_idx
                    on fact_source_turns (source_id, ordinal)
                    """
                )
                conn.execute(
                    """
                    create table if not exists fact_claims (
                        fact_id text primary key,
                        source_id text not null references fact_source_documents(source_id) on delete cascade,
                        source_type text not null,
                        claim_type text not null,
                        text text not null,
                        topic_hint text,
                        status text,
                        owner text,
                        due_date text,
                        metadata jsonb not null default '{}'::jsonb,
                        source_refs jsonb not null default '[]'::jsonb,
                        claim_payload jsonb not null
                    )
                    """
                )
                conn.execute(
                    """
                    create index if not exists fact_claims_source_type_idx
                    on fact_claims (source_id, claim_type)
                    """
                )
                conn.execute(
                    """
                    create index if not exists fact_claims_claim_type_idx
                    on fact_claims (claim_type)
                    """
                )
                conn.execute(
                    """
                    create table if not exists memory_thread_views (
                        thread_id text primary key,
                        display_name text not null,
                        thread_type text not null,
                        provenance text not null,
                        source_ids jsonb not null default '[]'::jsonb,
                        claim_ids jsonb not null default '[]'::jsonb,
                        participants jsonb not null default '[]'::jsonb,
                        status_snapshot jsonb not null default '{}'::jsonb,
                        current_claims jsonb not null default '[]'::jsonb,
                        history jsonb not null default '[]'::jsonb,
                        unresolved_claim_ids jsonb not null default '[]'::jsonb,
                        notes jsonb not null default '[]'::jsonb,
                        view_payload jsonb not null,
                        updated_at timestamptz not null default now()
                    )
                    """
                )
                conn.execute(
                    """
                    create index if not exists memory_thread_views_thread_type_idx
                    on memory_thread_views (thread_type)
                    """
                )

    def upsert_fact_bundle(self, bundle: FactBundle) -> None:
        source = bundle.source_document
        with self._connect() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    insert into fact_source_documents (
                        source_id,
                        source_type,
                        title,
                        summary,
                        participants,
                        turn_count,
                        metadata,
                        source_document,
                        bundle_payload,
                        updated_at
                    )
                    values (%s, %s, %s, %s, %s, %s, %s, %s, %s, now())
                    on conflict (source_id) do update
                    set source_type = excluded.source_type,
                        title = excluded.title,
                        summary = excluded.summary,
                        participants = excluded.participants,
                        turn_count = excluded.turn_count,
                        metadata = excluded.metadata,
                        source_document = excluded.source_document,
                        bundle_payload = excluded.bundle_payload,
                        updated_at = now()
                    """,
                    (
                        source.source_id,
                        source.source_type,
                        source.title,
                        source.summary,
                        self._jsonb(source.participants),
                        source.turn_count,
                        self._jsonb(source.metadata),
                        self._jsonb(source.to_dict()),
                        self._jsonb(bundle.to_dict()),
                    ),
                )
                conn.execute("delete from fact_source_turns where source_id = %s", (source.source_id,))
                if bundle.turns:
                    with conn.cursor() as cur:
                        cur.executemany(
                            """
                            insert into fact_source_turns (
                                turn_id,
                                source_id,
                                source_type,
                                ordinal,
                                timestamp,
                                speaker,
                                text,
                                turn_payload
                            )
                            values (%s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            [
                                (
                                    turn.turn_id,
                                    turn.source_id,
                                    turn.source_type,
                                    turn.ordinal,
                                    turn.timestamp,
                                    turn.speaker,
                                    turn.text,
                                    self._jsonb(turn.to_dict()),
                                )
                                for turn in bundle.turns
                            ],
                        )
                conn.execute("delete from fact_claims where source_id = %s", (source.source_id,))
                if bundle.claims:
                    with conn.cursor() as cur:
                        cur.executemany(
                            """
                            insert into fact_claims (
                                fact_id,
                                source_id,
                                source_type,
                                claim_type,
                                text,
                                topic_hint,
                                status,
                                owner,
                                due_date,
                                metadata,
                                source_refs,
                                claim_payload
                            )
                            values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            [
                                (
                                    claim.fact_id,
                                    claim.source_id,
                                    claim.source_type,
                                    claim.claim_type,
                                    claim.text,
                                    claim.topic_hint,
                                    claim.status,
                                    claim.owner,
                                    claim.due_date,
                                    self._jsonb(claim.metadata),
                                    self._jsonb([ref.to_dict() for ref in claim.source_refs]),
                                    self._jsonb(claim.to_dict()),
                                )
                                for claim in bundle.claims
                            ],
                        )

    def replace_thread_views(self, views: list[ThreadView]) -> None:
        with self._connect() as conn:
            with conn.transaction():
                conn.execute("delete from memory_thread_views")
                if views:
                    with conn.cursor() as cur:
                        cur.executemany(
                            """
                            insert into memory_thread_views (
                                thread_id,
                                display_name,
                                thread_type,
                                provenance,
                                source_ids,
                                claim_ids,
                                participants,
                                status_snapshot,
                                current_claims,
                                history,
                                unresolved_claim_ids,
                                notes,
                                view_payload,
                                updated_at
                            )
                            values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
                            """,
                            [
                                (
                                    view.thread_id,
                                    view.display_name,
                                    view.thread_type,
                                    view.provenance,
                                    self._jsonb(view.source_ids),
                                    self._jsonb(view.claim_ids),
                                    self._jsonb(view.participants),
                                    self._jsonb(view.status_snapshot),
                                    self._jsonb(view.current_claims),
                                    self._jsonb(view.history),
                                    self._jsonb(view.unresolved_claim_ids),
                                    self._jsonb(view.notes),
                                    self._jsonb(view.to_dict()),
                                )
                                for view in views
                            ],
                        )

    def load_fact_bundles(self, *, source_ids: list[str] | None = None) -> list[FactBundle]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                if source_ids:
                    cur.execute(
                        """
                        select bundle_payload
                        from fact_source_documents
                        where source_id = any(%s)
                        order by source_id
                        """,
                        (source_ids,),
                    )
                else:
                    cur.execute(
                        """
                        select bundle_payload
                        from fact_source_documents
                        order by source_id
                        """
                    )
                rows = cur.fetchall()
        return [FactBundle(**row[0]) for row in rows]

    def load_thread_views(self, *, thread_ids: list[str] | None = None) -> list[ThreadView]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                if thread_ids:
                    cur.execute(
                        """
                        select view_payload
                        from memory_thread_views
                        where thread_id = any(%s)
                        order by display_name
                        """,
                        (thread_ids,),
                    )
                else:
                    cur.execute(
                        """
                        select view_payload
                        from memory_thread_views
                        order by display_name
                        """
                    )
                rows = cur.fetchall()
        return [ThreadView(**row[0]) for row in rows]

    def _connect(self) -> Any:
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(
                "Postgres support requires psycopg. Install dependencies from requirements.txt."
            ) from exc
        return psycopg.connect(self.dsn)

    def _jsonb(self, value: Any) -> Any:
        try:
            from psycopg.types.json import Jsonb
        except ImportError as exc:
            raise RuntimeError(
                "Postgres support requires psycopg. Install dependencies from requirements.txt."
            ) from exc
        return Jsonb(value)

from __future__ import annotations

from typing import Any

from fact_schemas import FactBundle, ThreadView
from ingestion_schemas import (
    IngestionConnectorState,
    IngestionRun,
    NormalizedSource,
    RawArtifact,
    SourceFragment,
)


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
                        fragment_id text,
                        ordinal integer not null,
                        timestamp text,
                        speaker text,
                        text text not null,
                        source_url text,
                        metadata jsonb not null default '{}'::jsonb,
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
                    alter table fact_source_turns
                    add column if not exists fragment_id text
                    """
                )
                conn.execute(
                    """
                    alter table fact_source_turns
                    add column if not exists source_url text
                    """
                )
                conn.execute(
                    """
                    alter table fact_source_turns
                    add column if not exists metadata jsonb not null default '{}'::jsonb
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
                conn.execute(
                    """
                    create table if not exists ingestion_connectors (
                        connector_name text not null,
                        source_type text not null,
                        workspace_id text not null,
                        cursor text,
                        config jsonb not null default '{}'::jsonb,
                        enabled boolean not null default true,
                        updated_at timestamptz not null default now(),
                        primary key (connector_name, source_type, workspace_id)
                    )
                    """
                )
                conn.execute(
                    """
                    create table if not exists ingestion_runs (
                        run_id text primary key,
                        connector_name text not null,
                        source_type text not null,
                        workspace_id text not null,
                        stage text not null,
                        status text not null,
                        source_document_ids jsonb not null default '[]'::jsonb,
                        raw_artifact_ids jsonb not null default '[]'::jsonb,
                        attempt_count integer not null default 1,
                        retryable boolean not null default false,
                        error_class text,
                        error_message text,
                        started_at timestamptz,
                        finished_at timestamptz,
                        metadata jsonb not null default '{}'::jsonb,
                        run_payload jsonb not null,
                        updated_at timestamptz not null default now()
                    )
                    """
                )
                conn.execute(
                    """
                    create index if not exists ingestion_runs_connector_stage_idx
                    on ingestion_runs (connector_name, source_type, workspace_id, stage, updated_at desc)
                    """
                )
                conn.execute(
                    """
                    create table if not exists raw_artifacts (
                        artifact_id text primary key,
                        connector_name text not null,
                        source_type text not null,
                        workspace_id text not null,
                        external_id text not null,
                        source_url text,
                        fetched_at timestamptz,
                        content_hash text not null,
                        payload_schema_version text not null,
                        metadata jsonb not null default '{}'::jsonb,
                        raw_payload jsonb not null,
                        updated_at timestamptz not null default now()
                    )
                    """
                )
                conn.execute(
                    """
                    create unique index if not exists raw_artifacts_connector_external_hash_idx
                    on raw_artifacts (connector_name, source_type, workspace_id, external_id, content_hash)
                    """
                )
                conn.execute(
                    """
                    create table if not exists source_documents (
                        source_document_id text primary key,
                        source_type text not null,
                        external_id text,
                        workspace_id text,
                        title text,
                        participants jsonb not null default '[]'::jsonb,
                        created_at text,
                        updated_at_source text,
                        source_url text,
                        provenance jsonb not null default '{}'::jsonb,
                        payload_schema_version text not null,
                        typed_payload jsonb not null default '{}'::jsonb,
                        content_hash text,
                        status text not null default 'active',
                        summary text not null default '',
                        metadata jsonb not null default '{}'::jsonb,
                        source_document jsonb not null,
                        updated_at timestamptz not null default now()
                    )
                    """
                )
                conn.execute(
                    """
                    create index if not exists source_documents_type_workspace_idx
                    on source_documents (source_type, workspace_id)
                    """
                )
                conn.execute(
                    """
                    create table if not exists source_fragments (
                        fragment_id text primary key,
                        source_document_id text not null references source_documents(source_document_id) on delete cascade,
                        source_type text not null,
                        fragment_type text not null,
                        ordinal integer not null,
                        external_id text,
                        author text,
                        timestamp text,
                        text text not null,
                        source_url text,
                        metadata jsonb not null default '{}'::jsonb,
                        fragment_payload jsonb not null
                    )
                    """
                )
                conn.execute(
                    """
                    create index if not exists source_fragments_document_ordinal_idx
                    on source_fragments (source_document_id, ordinal)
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
                                fragment_id,
                                ordinal,
                                timestamp,
                                speaker,
                                text,
                                source_url,
                                metadata,
                                turn_payload
                            )
                            values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            [
                                (
                                    turn.turn_id,
                                    turn.source_id,
                                    turn.source_type,
                                    turn.fragment_id,
                                    turn.ordinal,
                                    turn.timestamp,
                                    turn.speaker,
                                    turn.text,
                                    turn.source_url,
                                    self._jsonb(turn.metadata),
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

    def current_storage_revision(self) -> dict[str, Any]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select
                        coalesce((select max(updated_at) from fact_source_documents), 'epoch'::timestamptz),
                        coalesce((select max(updated_at) from memory_thread_views), 'epoch'::timestamptz),
                        (select count(*) from fact_source_documents),
                        (select count(*) from memory_thread_views)
                    """
                )
                row = cur.fetchone()
        fact_updated_at, view_updated_at, fact_count, view_count = row
        return {
            "fact_updated_at": fact_updated_at.isoformat(),
            "view_updated_at": view_updated_at.isoformat(),
            "fact_count": int(fact_count),
            "view_count": int(view_count),
        }

    def get_connector_state(
        self,
        *,
        connector_name: str,
        source_type: str,
        workspace_id: str,
    ) -> IngestionConnectorState | None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select connector_name, source_type, workspace_id, cursor, config, enabled
                    from ingestion_connectors
                    where connector_name = %s and source_type = %s and workspace_id = %s
                    """,
                    (connector_name, source_type, workspace_id),
                )
                row = cur.fetchone()
        if not row:
            return None
        return IngestionConnectorState(
            connector_name=row[0],
            source_type=row[1],
            workspace_id=row[2],
            cursor=row[3],
            config=row[4] or {},
            enabled=bool(row[5]),
        )

    def upsert_connector_state(self, state: IngestionConnectorState) -> None:
        with self._connect() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    insert into ingestion_connectors (
                        connector_name,
                        source_type,
                        workspace_id,
                        cursor,
                        config,
                        enabled,
                        updated_at
                    )
                    values (%s, %s, %s, %s, %s, %s, now())
                    on conflict (connector_name, source_type, workspace_id) do update
                    set cursor = excluded.cursor,
                        config = excluded.config,
                        enabled = excluded.enabled,
                        updated_at = now()
                    """,
                    (
                        state.connector_name,
                        state.source_type,
                        state.workspace_id,
                        state.cursor,
                        self._jsonb(state.config),
                        state.enabled,
                    ),
                )

    def record_ingestion_run(self, run: IngestionRun) -> None:
        with self._connect() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    insert into ingestion_runs (
                        run_id,
                        connector_name,
                        source_type,
                        workspace_id,
                        stage,
                        status,
                        source_document_ids,
                        raw_artifact_ids,
                        attempt_count,
                        retryable,
                        error_class,
                        error_message,
                        started_at,
                        finished_at,
                        metadata,
                        run_payload,
                        updated_at
                    )
                    values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
                    on conflict (run_id) do update
                    set status = excluded.status,
                        source_document_ids = excluded.source_document_ids,
                        raw_artifact_ids = excluded.raw_artifact_ids,
                        attempt_count = excluded.attempt_count,
                        retryable = excluded.retryable,
                        error_class = excluded.error_class,
                        error_message = excluded.error_message,
                        started_at = excluded.started_at,
                        finished_at = excluded.finished_at,
                        metadata = excluded.metadata,
                        run_payload = excluded.run_payload,
                        updated_at = now()
                    """,
                    (
                        run.run_id,
                        run.connector_name,
                        run.source_type,
                        run.workspace_id,
                        run.stage,
                        run.status,
                        self._jsonb(run.source_document_ids),
                        self._jsonb(run.raw_artifact_ids),
                        run.attempt_count,
                        run.retryable,
                        run.error_class,
                        run.error_message,
                        run.started_at,
                        run.finished_at,
                        self._jsonb(run.metadata),
                        self._jsonb(run.to_dict()),
                    ),
                )

    def load_ingestion_runs(self, *, limit: int = 10) -> list[dict[str, Any]]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select run_payload
                    from ingestion_runs
                    order by updated_at desc
                    limit %s
                    """,
                    (limit,),
                )
                rows = cur.fetchall()
        return [row[0] for row in rows]

    def upsert_raw_artifact(self, artifact: RawArtifact) -> bool:
        with self._connect() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        select content_hash
                        from raw_artifacts
                        where connector_name = %s and source_type = %s and workspace_id = %s and external_id = %s
                        order by updated_at desc
                        limit 1
                        """,
                        (
                            artifact.connector_name,
                            artifact.source_type,
                            artifact.workspace_id,
                            artifact.external_id,
                        ),
                    )
                    row = cur.fetchone()
                if row and row[0] == artifact.content_hash:
                    return False
                conn.execute(
                    """
                    insert into raw_artifacts (
                        artifact_id,
                        connector_name,
                        source_type,
                        workspace_id,
                        external_id,
                        source_url,
                        fetched_at,
                        content_hash,
                        payload_schema_version,
                        metadata,
                        raw_payload,
                        updated_at
                    )
                    values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
                    on conflict (artifact_id) do update
                    set source_url = excluded.source_url,
                        fetched_at = excluded.fetched_at,
                        content_hash = excluded.content_hash,
                        payload_schema_version = excluded.payload_schema_version,
                        metadata = excluded.metadata,
                        raw_payload = excluded.raw_payload,
                        updated_at = now()
                    """,
                    (
                        artifact.artifact_id,
                        artifact.connector_name,
                        artifact.source_type,
                        artifact.workspace_id,
                        artifact.external_id,
                        artifact.source_url,
                        artifact.fetched_at,
                        artifact.content_hash,
                        artifact.payload_schema_version,
                        self._jsonb(artifact.metadata),
                        self._jsonb(artifact.to_dict()),
                    ),
                )
        return True

    def load_raw_artifact(self, artifact_id: str) -> RawArtifact | None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select raw_payload
                    from raw_artifacts
                    where artifact_id = %s
                    """,
                    (artifact_id,),
                )
                row = cur.fetchone()
        if not row:
            return None
        return RawArtifact(**row[0])

    def upsert_normalized_source(self, normalized: NormalizedSource) -> None:
        document = normalized.source_document
        with self._connect() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    insert into source_documents (
                        source_document_id,
                        source_type,
                        external_id,
                        workspace_id,
                        title,
                        participants,
                        created_at,
                        updated_at_source,
                        source_url,
                        provenance,
                        payload_schema_version,
                        typed_payload,
                        content_hash,
                        status,
                        summary,
                        metadata,
                        source_document,
                        updated_at
                    )
                    values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
                    on conflict (source_document_id) do update
                    set source_type = excluded.source_type,
                        external_id = excluded.external_id,
                        workspace_id = excluded.workspace_id,
                        title = excluded.title,
                        participants = excluded.participants,
                        created_at = excluded.created_at,
                        updated_at_source = excluded.updated_at_source,
                        source_url = excluded.source_url,
                        provenance = excluded.provenance,
                        payload_schema_version = excluded.payload_schema_version,
                        typed_payload = excluded.typed_payload,
                        content_hash = excluded.content_hash,
                        status = excluded.status,
                        summary = excluded.summary,
                        metadata = excluded.metadata,
                        source_document = excluded.source_document,
                        updated_at = now()
                    """,
                    (
                        document.source_id,
                        document.source_type,
                        document.external_id,
                        document.workspace_id,
                        document.title,
                        self._jsonb(document.participants),
                        document.created_at,
                        document.updated_at,
                        document.source_url,
                        self._jsonb(document.provenance),
                        document.payload_schema_version,
                        self._jsonb(document.typed_payload),
                        document.content_hash,
                        document.status,
                        document.summary,
                        self._jsonb(document.metadata),
                        self._jsonb(document.to_dict()),
                    ),
                )
                conn.execute(
                    "delete from source_fragments where source_document_id = %s",
                    (document.source_id,),
                )
                if normalized.fragments:
                    with conn.cursor() as cur:
                        cur.executemany(
                            """
                            insert into source_fragments (
                                fragment_id,
                                source_document_id,
                                source_type,
                                fragment_type,
                                ordinal,
                                external_id,
                                author,
                                timestamp,
                                text,
                                source_url,
                                metadata,
                                fragment_payload
                            )
                            values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            [
                                (
                                    fragment.fragment_id,
                                    fragment.source_document_id,
                                    fragment.source_type,
                                    fragment.fragment_type,
                                    fragment.ordinal,
                                    fragment.external_id,
                                    fragment.author,
                                    fragment.timestamp,
                                    fragment.text,
                                    fragment.source_url,
                                    self._jsonb(fragment.metadata),
                                    self._jsonb(fragment.to_dict()),
                                )
                                for fragment in normalized.fragments
                            ],
                        )

    def load_source_document(self, source_document_id: str) -> Any | None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select source_document
                    from source_documents
                    where source_document_id = %s
                    """,
                    (source_document_id,),
                )
                row = cur.fetchone()
        if not row:
            return None
        from fact_schemas import SourceDocument

        return SourceDocument(**row[0])

    def load_source_documents(
        self,
        *,
        source_type: str | None = None,
        source_document_ids: list[str] | None = None,
    ) -> list[Any]:
        query = """
            select source_document
            from source_documents
        """
        params: list[Any] = []
        clauses: list[str] = []
        if source_type:
            clauses.append("source_type = %s")
            params.append(source_type)
        if source_document_ids:
            clauses.append("source_document_id = any(%s)")
            params.append(source_document_ids)
        if clauses:
            query += " where " + " and ".join(clauses)
        query += " order by source_document_id"
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query, tuple(params))
                rows = cur.fetchall()
        from fact_schemas import SourceDocument

        return [SourceDocument(**row[0]) for row in rows]

    def load_source_fragments(self, source_document_id: str) -> list[SourceFragment]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select fragment_payload
                    from source_fragments
                    where source_document_id = %s
                    order by ordinal
                    """,
                    (source_document_id,),
                )
                rows = cur.fetchall()
        return [SourceFragment(**row[0]) for row in rows]

    def impacted_thread_ids(self, source_ids: list[str]) -> list[str]:
        if not source_ids:
            return []
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select distinct thread_id
                    from memory_thread_views
                    where exists (
                        select 1
                        from jsonb_array_elements_text(source_ids) as sid(value)
                        where sid.value = any(%s)
                    )
                    order by thread_id
                    """,
                    (source_ids,),
                )
                rows = cur.fetchall()
        return [row[0] for row in rows]

    def replace_thread_views_partial(
        self,
        views: list[ThreadView],
        *,
        source_ids: list[str],
        prior_thread_ids: list[str] | None = None,
    ) -> None:
        new_thread_ids = [view.thread_id for view in views]
        stale_thread_ids = set(prior_thread_ids or []) - set(new_thread_ids)
        target_thread_ids = set(prior_thread_ids or []) | set(new_thread_ids)
        with self._connect() as conn:
            with conn.transaction():
                if target_thread_ids:
                    conn.execute(
                        "delete from memory_thread_views where thread_id = any(%s)",
                        (list(target_thread_ids),),
                    )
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

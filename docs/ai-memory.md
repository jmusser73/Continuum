# ai-memory

`ai-memory` is the current operator-facing entrypoint for the Postgres-backed fact/view/query stack.

It sits on top of the canonical architecture:

`raw sources -> canonical source documents -> fact bundles -> derived views -> exact-first query/MCP`

## What It Covers

The `ai-memory` surface currently supports:

- one-time setup of the Postgres DSN
- ingest of meeting transcripts
- ingest of email
- ingest of documents and markdown product/project files
- grounded query through the fact-query layer
- listing available threads
- installation of a global command

Primary implementation files:

- [memory_cli.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/memory_cli.py)
- [memory](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/memory)
- [fact_query.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/fact_query.py)
- [mcp_fact_memory_server.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/mcp_fact_memory_server.py)

## Recommended Local Setup

Typical local setup now uses:

- Docker Postgres on `localhost:54329`
- database `ai_memory_live`
- global config at `~/.config/memory/config.json`
- global command `ai-memory`

Example Docker DSN:

```bash
postgresql://postgres:postgres@localhost:54329/ai_memory_live
```

One-time setup:

```bash
ai-memory setup --postgres-dsn 'postgresql://postgres:postgres@localhost:54329/ai_memory_live'
```

Check status:

```bash
ai-memory status
```

## Ingest

Single-file ingest:

```bash
ai-memory meeting /abs/path/note.json
ai-memory email /abs/path/thread.eml
ai-memory doc /abs/path/project.md
```

Directory ingest:

```bash
ai-memory meetings /abs/path/meeting-notes
ai-memory emails /abs/path/email-threads
ai-memory docs /abs/path/product-docs
```

`doc` is the right ingest type for markdown product/project documents. Markdown headings are parsed into sections through the document adapter.

## Query

Typical query flow:

```bash
ai-memory ask "Who is Lena?"
ai-memory ask --query-mode auto "What changed with billing alerts?"
ai-memory ask --format json "What is Shield Base?"
ai-memory list-threads
```

Notes:

- `auto` keeps exact-first routing and only escalates semantically when the exact path is structurally weak.
- `query_fact_memory.py` still exists for lower-level debugging, but `ai-memory ask` is the normal operator path.

## MCP

The matching MCP server is:

- server name: `ai-memory`
- implementation: [mcp_fact_memory_server.py](/Users/jeffmusser/WebstormProjects/ai-knowledge-base/mcp_fact_memory_server.py)

Typical launch:

```bash
.venv/bin/python mcp_fact_memory_server.py \
  --postgres-dsn postgresql://postgres:postgres@localhost:54329/ai_memory_live \
  --query-mode auto
```

Current canonical MCP tools:

- `ai-memory.ask`
- `ai-memory.list_threads`
- `ai-memory.get_thread`
- `ai-memory.list_sources`
- `ai-memory.get_source`
- `ai-memory.reload`
- `ai-memory.rebuild`
- `ai-memory.ingestion_status`

Compatibility note:

- legacy `memory.*` tool aliases still work

Current MCP resources:

- `ai-memory://usage`
- `ai-memory://source/{source_id}`
- `ai-memory://thread/{thread_id}`

## Current Scope

This is the current working slice, not full product completeness.

Strong today:

- exact-first grounded retrieval
- Postgres-backed ingest/rebuild/query
- meeting/email/document ingest
- MCP exposure over the same read path
- simple local operator flow

Still weak:

- held-out semantic validation under naming drift
- mixed-context identity answers
- broader entity coverage beyond the current people-first slice
- broader source types beyond the current meeting/email/document path

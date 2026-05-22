from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from ingestion_engine import (
    DirectoryImportConnector,
    FileImportConnector,
    IngestionOrchestrator,
    default_normalizers,
)
from fact_query import ask_fact_memory, list_threads, load_fact_bundles, load_thread_views
from ingestion_file_adapters import select_file_adapter
from postgres_store import PostgresMemoryStore
from vector_index import load_vector_index

LEGACY_CONFIG_PATH = Path(__file__).resolve().with_name(".memory-cli.json")
REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_VIEWS_DIR = REPO_ROOT / "memory_views"
DEFAULT_FACT_DIR = REPO_ROOT / "fact_base"
DEFAULT_VECTOR_INDEX_DIR = REPO_ROOT / "vector_index"
DEFAULT_WORKSPACE_ID = "default"
DEFAULT_GLOBAL_COMMAND_NAME = "ai-memory"
SOURCE_TYPE_ALIASES = {
    "meeting": "meeting_transcript",
    "meetings": "meeting_transcript",
    "doc": "doc",
    "docs": "doc",
    "email": "email",
    "emails": "email",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simple front door for memory ingest.",
    )
    parser.add_argument(
        "--config-file",
        default=None,
        help="Path to memory CLI config file. Defaults to your home config directory.",
    )
    parser.add_argument(
        "--postgres-dsn",
        default=None,
        help="Override Postgres DSN for this run.",
    )
    parser.add_argument(
        "--workspace-id",
        default=None,
        help="Override workspace id for this run.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    setup_parser = subparsers.add_parser("setup", help="Save local defaults so daily ingest is short.")
    setup_parser.add_argument("--postgres-dsn", required=True, help="Postgres DSN to save locally.")
    setup_parser.add_argument(
        "--workspace-id",
        default=DEFAULT_WORKSPACE_ID,
        help="Workspace id to save locally.",
    )

    subparsers.add_parser("status", help="Show current local memory CLI config.")
    subparsers.add_parser("list-threads", help="List queryable memory threads.")

    doc_parser = subparsers.add_parser("doc", help="Ingest one product or project document file.")
    doc_parser.add_argument("file", help="Path to document file.")

    ask_parser = subparsers.add_parser("ask", help="Ask a question against stored memory.")
    ask_parser.add_argument("question", help="Natural-language question.")
    ask_parser.add_argument(
        "--query-mode",
        choices=("exact", "semantic", "auto"),
        default=None,
        help="Read-time query mode. Defaults to exact.",
    )
    ask_parser.add_argument(
        "--format",
        choices=("json", "text"),
        default="text",
        help="Output format.",
    )

    install_parser = subparsers.add_parser(
        "install-global",
        help="Install a global command for this memory tool into a bin directory on your PATH.",
    )
    install_parser.add_argument(
        "--bin-dir",
        default=None,
        help="Bin directory to install into. Defaults to a common user bin dir.",
    )
    install_parser.add_argument(
        "--command-name",
        default=DEFAULT_GLOBAL_COMMAND_NAME,
        help="Command name to install.",
    )
    install_parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing file or symlink at the target command path.",
    )

    meeting_parser = subparsers.add_parser("meeting", help="Ingest one meeting note or transcript file.")
    meeting_parser.add_argument("file", help="Path to meeting file.")

    email_parser = subparsers.add_parser("email", help="Ingest one email thread file.")
    email_parser.add_argument("file", help="Path to email file.")

    meetings_parser = subparsers.add_parser("meetings", help="Ingest all meeting files in one directory.")
    meetings_parser.add_argument("input_dir", help="Directory containing meeting files.")
    meetings_parser.add_argument("--limit", type=int, default=1000, help="Max files to process.")

    docs_parser = subparsers.add_parser("docs", help="Ingest all product or project documents in one directory.")
    docs_parser.add_argument("input_dir", help="Directory containing document files.")
    docs_parser.add_argument("--limit", type=int, default=1000, help="Max files to process.")

    emails_parser = subparsers.add_parser("emails", help="Ingest all email files in one directory.")
    emails_parser.add_argument("input_dir", help="Directory containing email files.")
    emails_parser.add_argument("--limit", type=int, default=1000, help="Max files to process.")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = _resolve_config_path(args.config_file)
    if args.config_file is None:
        _maybe_migrate_legacy_config(config_path)

    if args.command == "setup":
        _save_config(
            config_path,
            {
                "postgres_dsn": args.postgres_dsn,
                "workspace_id": args.workspace_id or DEFAULT_WORKSPACE_ID,
            },
        )
        print(f"Saved memory config to {config_path}")
        return 0

    if args.command == "status":
        config = _load_config(config_path)
        _print_status(config_path, config)
        return 0

    if args.command == "list-threads":
        config = _load_config(config_path)
        settings = _resolve_runtime_settings(
            config=config,
            postgres_dsn_override=args.postgres_dsn,
            workspace_id_override=args.workspace_id,
        )
        threads = list_threads(load_thread_views(DEFAULT_VIEWS_DIR, postgres_dsn=settings["postgres_dsn"]))
        for thread in threads:
            print(f"- {thread['display_name']} ({thread['thread_type']})")
        return 0

    if args.command == "install-global":
        result = _install_global_command(
            bin_dir=Path(args.bin_dir).expanduser() if args.bin_dir else _default_global_bin_dir(),
            command_name=str(args.command_name).strip() or DEFAULT_GLOBAL_COMMAND_NAME,
            force=bool(args.force),
        )
        _print_result(result)
        return 0

    config = _load_config(config_path)

    settings = _resolve_runtime_settings(
        config=config,
        postgres_dsn_override=args.postgres_dsn,
        workspace_id_override=args.workspace_id,
    )

    if args.command in {"meeting", "doc", "email"}:
        result = _ingest_file(
            source_type_alias=args.command,
            file_path=Path(args.file),
            postgres_dsn=settings["postgres_dsn"],
            workspace_id=settings["workspace_id"],
        )
        _print_result(result)
        return 0

    if args.command in {"meetings", "docs", "emails"}:
        result = _ingest_directory(
            source_type_alias=args.command,
            input_dir=Path(args.input_dir),
            limit=int(args.limit),
            postgres_dsn=settings["postgres_dsn"],
            workspace_id=settings["workspace_id"],
        )
        _print_result(result)
        return 0

    if args.command == "ask":
        _run_memory_query(
            question=args.question,
            postgres_dsn=settings["postgres_dsn"],
            query_mode=args.query_mode,
            output_format=args.format,
        )
        return 0

    raise SystemExit(f"Unknown command: {args.command}")


def _load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_config(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _print_status(config_path: Path, config: dict[str, Any]) -> None:
    postgres_dsn = str(config.get("postgres_dsn") or os.getenv("FACT_MEMORY_POSTGRES_DSN") or "").strip()
    workspace_id = str(config.get("workspace_id") or DEFAULT_WORKSPACE_ID)
    print(
        json.dumps(
            {
                "config_file": str(config_path),
                "configured": bool(postgres_dsn),
                "postgres_dsn": _mask_dsn(postgres_dsn) if postgres_dsn else None,
                "workspace_id": workspace_id,
                "usage_examples": [
                    "ai-memory ask 'Who is Lena?'",
                    "ai-memory meeting /abs/path/note.json",
                    "ai-memory doc /abs/path/project.md",
                    "ai-memory email /abs/path/thread.eml",
                    "ai-memory meetings /abs/path/meeting-notes",
                    "ai-memory docs /abs/path/product-docs",
                    "ai-memory emails /abs/path/email-threads",
                ],
            },
            indent=2,
        )
    )


def _resolve_runtime_settings(
    *,
    config: dict[str, Any],
    postgres_dsn_override: str | None,
    workspace_id_override: str | None,
) -> dict[str, str]:
    postgres_dsn = (
        str(postgres_dsn_override or "").strip()
        or str(os.getenv("FACT_MEMORY_POSTGRES_DSN") or "").strip()
        or str(config.get("postgres_dsn") or "").strip()
    )
    if not postgres_dsn:
        raise SystemExit(
            "No Postgres DSN configured. Run `memory setup --postgres-dsn 'postgresql://...'` first."
        )
    workspace_id = (
        str(workspace_id_override or "").strip()
        or str(config.get("workspace_id") or "").strip()
        or DEFAULT_WORKSPACE_ID
    )
    return {
        "postgres_dsn": postgres_dsn,
        "workspace_id": workspace_id,
    }


def _ingest_file(
    *,
    source_type_alias: str,
    file_path: Path,
    postgres_dsn: str,
    workspace_id: str,
) -> dict[str, Any]:
    path = file_path.expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"File not found: {path}")

    source_type = SOURCE_TYPE_ALIASES[source_type_alias]
    adapter = select_file_adapter(source_type, path)
    connector = FileImportConnector(
        name=f"memory-{source_type_alias}",
        source_type=source_type,
        workspace_id=workspace_id,
        file_paths=[path],
        adapter=adapter,
    )
    orchestrator = _build_orchestrator(postgres_dsn=postgres_dsn, connector=connector)
    result = orchestrator.run_connector(connector.name, limit=1)
    return {
        "mode": "file",
        "source_type": source_type,
        "input": str(path),
        **result,
    }


def _ingest_directory(
    *,
    source_type_alias: str,
    input_dir: Path,
    limit: int,
    postgres_dsn: str,
    workspace_id: str,
) -> dict[str, Any]:
    path = input_dir.expanduser().resolve()
    if not path.is_dir():
        raise SystemExit(f"Directory not found: {path}")

    source_type = SOURCE_TYPE_ALIASES[source_type_alias]
    connector = DirectoryImportConnector(
        name=f"memory-{source_type_alias}",
        source_type=source_type,
        workspace_id=workspace_id,
        input_dir=path,
    )
    orchestrator = _build_orchestrator(postgres_dsn=postgres_dsn, connector=connector)
    result = orchestrator.run_connector(connector.name, limit=limit)
    return {
        "mode": "directory",
        "source_type": source_type,
        "input": str(path),
        **result,
    }


def _build_orchestrator(
    *,
    postgres_dsn: str,
    connector: FileImportConnector | DirectoryImportConnector,
) -> IngestionOrchestrator:
    store = PostgresMemoryStore(postgres_dsn)
    store.ensure_schema()
    return IngestionOrchestrator(
        store=store,
        connectors=[connector],
        normalizers=default_normalizers(),
    )


def _run_memory_query(
    *,
    question: str,
    postgres_dsn: str,
    query_mode: str | None,
    output_format: str,
) -> None:
    views = load_thread_views(DEFAULT_VIEWS_DIR, postgres_dsn=postgres_dsn)
    bundles = load_fact_bundles(DEFAULT_FACT_DIR, postgres_dsn=postgres_dsn)
    vector_index = load_vector_index(DEFAULT_VECTOR_INDEX_DIR)
    prior_mode = os.getenv("FACT_QUERY_MODE")
    if query_mode:
        os.environ["FACT_QUERY_MODE"] = query_mode
    try:
        result = ask_fact_memory(views, question, bundles=bundles, vector_index=vector_index)
        result["query_mode"] = os.getenv("FACT_QUERY_MODE", "exact")
    finally:
        if query_mode:
            if prior_mode is None:
                os.environ.pop("FACT_QUERY_MODE", None)
            else:
                os.environ["FACT_QUERY_MODE"] = prior_mode

    if output_format == "json":
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    print(result.get("answer", ""))
    if result.get("retrieval_path"):
        print()
        print(
            f"Retrieval: {result.get('retrieval_path')} "
            f"(confidence={result.get('retrieval_confidence', 'unknown')}, "
            f"escalated={str(result.get('escalated', False)).lower()})"
        )
    if result.get("timing_ms"):
        total_ms = result["timing_ms"].get("total")
        if total_ms is not None:
            print(f"Latency: {total_ms:.1f} ms")


def _print_result(result: dict[str, Any]) -> None:
    changed = int(result.get("changed_artifacts") or 0)
    touched = int(result.get("touched_source_documents") or 0)
    derived = int(result.get("derived_views") or 0)
    source_type = str(result.get("source_type") or "")
    mode = str(result.get("mode") or "")
    input_path = str(result.get("input") or "")
    print(
        json.dumps(
            {
                "ok": True,
                **_result_payload(
                    mode=mode,
                    source_type=source_type,
                    input_path=input_path,
                    changed=changed,
                    touched=touched,
                    derived=derived,
                    result=result,
                ),
            },
            indent=2,
        )
    )


def _result_payload(
    *,
    mode: str,
    source_type: str,
    input_path: str,
    changed: int,
    touched: int,
    derived: int,
    result: dict[str, Any],
) -> dict[str, Any]:
    if mode == "install":
        payload = dict(result)
        payload.setdefault("summary", "Installed global memory command.")
        return payload
    return {
        "mode": mode,
        "source_type": source_type,
        "input": input_path,
        "changed_artifacts": changed,
        "touched_source_documents": touched,
        "derived_views": derived,
        "summary": (
            f"Ingested {changed} changed {source_type} artifact(s), "
            f"touched {touched} source document(s), derived {derived} view(s)."
        ),
    }


def _default_global_bin_dir() -> Path:
    home = Path.home()
    preferred = [home / ".local" / "bin", home / "bin"]
    path_dirs = {
        Path(entry).expanduser().resolve()
        for entry in os.getenv("PATH", "").split(os.pathsep)
        if entry.strip()
    }
    for candidate in preferred:
        try:
            resolved = candidate.expanduser().resolve()
        except OSError:
            resolved = candidate.expanduser()
        if resolved in path_dirs:
            return candidate
    return preferred[0]


def _resolve_config_path(config_file: str | None) -> Path:
    if config_file:
        return Path(config_file).expanduser().resolve()
    return _default_config_path()


def _default_config_path() -> Path:
    xdg_config_home = str(os.getenv("XDG_CONFIG_HOME") or "").strip()
    base_dir = Path(xdg_config_home).expanduser() if xdg_config_home else Path.home() / ".config"
    return (base_dir / "memory" / "config.json").resolve()


def _maybe_migrate_legacy_config(config_path: Path) -> None:
    legacy_path = LEGACY_CONFIG_PATH
    if config_path.exists() or not legacy_path.is_file():
        return
    legacy_config = _load_config(legacy_path)
    if not legacy_config:
        return
    _save_config(config_path, legacy_config)


def _install_global_command(*, bin_dir: Path, command_name: str, force: bool) -> dict[str, Any]:
    target = Path(__file__).resolve().with_name("memory")
    install_dir = bin_dir.expanduser().resolve()
    command_path = install_dir / command_name
    install_dir.mkdir(parents=True, exist_ok=True)

    if command_path.exists() or command_path.is_symlink():
        if _same_target(command_path, target):
            status = "already_installed"
        elif not force:
            raise SystemExit(
                f"Refusing to replace existing path: {command_path}. "
                "Re-run with `--force` if you want this command name."
            )
        else:
            if command_path.is_dir() and not command_path.is_symlink():
                raise SystemExit(f"Refusing to replace directory: {command_path}")
            command_path.unlink()
            os.symlink(target, command_path)
            status = "replaced"
    else:
        os.symlink(target, command_path)
        status = "installed"

    on_path = _dir_on_path(install_dir)
    summary = f"Installed `{command_name}` to {command_path}."
    if not on_path:
        summary += f" Add {install_dir} to your PATH once."
    return {
        "mode": "install",
        "status": status,
        "command_name": command_name,
        "command_path": str(command_path),
        "target": str(target),
        "bin_dir": str(install_dir),
        "on_path": on_path,
        "summary": summary,
    }


def _same_target(path: Path, target: Path) -> bool:
    try:
        return path.resolve() == target.resolve()
    except OSError:
        return False


def _dir_on_path(path: Path) -> bool:
    target = path.expanduser().resolve()
    for entry in os.getenv("PATH", "").split(os.pathsep):
        if not entry.strip():
            continue
        try:
            candidate = Path(entry).expanduser().resolve()
        except OSError:
            candidate = Path(entry).expanduser()
        if candidate == target:
            return True
    return False


def _mask_dsn(value: str) -> str:
    if "@" not in value:
        return value
    prefix, suffix = value.rsplit("@", 1)
    if "://" in prefix:
        scheme, rest = prefix.split("://", 1)
        if ":" in rest:
            user, _ = rest.split(":", 1)
            return f"{scheme}://{user}:***@{suffix}"
    return f"***@{suffix}"


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from memory_cli import (
    DEFAULT_FACT_DIR,
    DEFAULT_VECTOR_INDEX_DIR,
    DEFAULT_VIEWS_DIR,
    SOURCE_TYPE_ALIASES,
    _default_config_path,
    _default_global_bin_dir,
    _dir_on_path,
    _install_global_command,
    _load_config,
    _mask_dsn,
    _maybe_migrate_legacy_config,
    _resolve_runtime_settings,
    _save_config,
)


class MemoryCliTests(unittest.TestCase):
    def test_save_and_load_config_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / ".memory-cli.json"
            payload = {
                "postgres_dsn": "postgresql://user:secret@localhost:5432/ai_memory",
                "workspace_id": "jeff",
            }

            _save_config(path, payload)
            loaded = _load_config(path)

        self.assertEqual(payload, loaded)

    def test_runtime_settings_precedence(self) -> None:
        config = {
            "postgres_dsn": "postgresql://config:secret@localhost:5432/config_db",
            "workspace_id": "config-workspace",
        }

        with patch.dict(
            "os.environ",
            {"FACT_MEMORY_POSTGRES_DSN": "postgresql://env:secret@localhost:5432/env_db"},
            clear=False,
        ):
            settings = _resolve_runtime_settings(
                config=config,
                postgres_dsn_override="postgresql://cli:secret@localhost:5432/cli_db",
                workspace_id_override="cli-workspace",
            )

        self.assertEqual("postgresql://cli:secret@localhost:5432/cli_db", settings["postgres_dsn"])
        self.assertEqual("cli-workspace", settings["workspace_id"])

    def test_mask_dsn_hides_password(self) -> None:
        masked = _mask_dsn("postgresql://jeff:supersecret@localhost:5432/ai_memory")
        self.assertEqual("postgresql://jeff:***@localhost:5432/ai_memory", masked)

    def test_doc_aliases_map_to_doc_source_type(self) -> None:
        self.assertEqual("doc", SOURCE_TYPE_ALIASES["doc"])
        self.assertEqual("doc", SOURCE_TYPE_ALIASES["docs"])

    def test_repo_relative_query_paths(self) -> None:
        self.assertEqual("memory_views", DEFAULT_VIEWS_DIR.name)
        self.assertEqual("fact_base", DEFAULT_FACT_DIR.name)
        self.assertEqual("vector_index", DEFAULT_VECTOR_INDEX_DIR.name)

    def test_default_config_path_uses_home_config_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            home = Path(tmp_dir) / "home"
            home.mkdir()
            with patch("pathlib.Path.home", return_value=home):
                self.assertEqual((home / ".config" / "memory" / "config.json").resolve(), _default_config_path())

    def test_default_config_path_uses_xdg_config_home(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            xdg_dir = Path(tmp_dir) / "xdg"
            xdg_dir.mkdir()
            with patch.dict("os.environ", {"XDG_CONFIG_HOME": str(xdg_dir)}, clear=False):
                self.assertEqual((xdg_dir / "memory" / "config.json").resolve(), _default_config_path())

    def test_default_global_bin_dir_prefers_path_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            preferred = Path(tmp_dir) / ".local" / "bin"
            preferred.mkdir(parents=True)
            with patch("pathlib.Path.home", return_value=Path(tmp_dir)):
                with patch.dict("os.environ", {"PATH": str(preferred)}, clear=False):
                    self.assertEqual(preferred, _default_global_bin_dir())

    def test_install_global_command_creates_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            bin_dir = Path(tmp_dir) / "bin"
            with patch("memory_cli.__file__", str(Path(tmp_dir) / "memory_cli.py")):
                wrapper = Path(tmp_dir) / "memory"
                wrapper.write_text("#!/bin/zsh\n", encoding="utf-8")

                result = _install_global_command(bin_dir=bin_dir, command_name="memory", force=False)

            command_path = bin_dir / "memory"
            self.assertTrue(command_path.is_symlink())
            self.assertEqual(wrapper.resolve(), command_path.resolve())
            self.assertEqual("installed", result["status"])

    def test_dir_on_path_checks_resolved_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path_dir = Path(tmp_dir) / "bin"
            path_dir.mkdir()
            with patch.dict("os.environ", {"PATH": str(path_dir)}, clear=False):
                self.assertTrue(_dir_on_path(path_dir))

    def test_migrate_legacy_config_copies_when_global_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "home" / ".config" / "memory" / "config.json"
            legacy_path = Path(tmp_dir) / "repo" / ".memory-cli.json"
            legacy_path.parent.mkdir(parents=True)
            _save_config(
                legacy_path,
                {
                    "postgres_dsn": "postgresql://user:secret@localhost:5432/ai_memory",
                    "workspace_id": "jeff",
                },
            )

            with patch("memory_cli.LEGACY_CONFIG_PATH", legacy_path):
                _maybe_migrate_legacy_config(config_path)

            self.assertEqual(_load_config(legacy_path), _load_config(config_path))


if __name__ == "__main__":
    unittest.main()

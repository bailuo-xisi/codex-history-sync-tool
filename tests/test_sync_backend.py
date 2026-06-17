from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
import uuid
from contextlib import closing
from pathlib import Path

from sync_backend import get_status, make_backup, resolve_paths, restore_backup, sync_to_current_provider


def write_config(codex_home, provider: str = "new_provider", model: str = "gpt-new") -> None:
    (codex_home / "config.toml").write_text(
        f'model_provider = "{provider}"\nmodel = "{model}"\n',
        encoding="utf-8",
    )


def write_official_account_config_without_provider(codex_home, model: str = "gpt-new") -> None:
    (codex_home / "config.toml").write_text(
        f'model = "{model}"\npreferred_auth_method = "apikey"\n',
        encoding="utf-8",
    )


def create_threads_db(codex_home, *, with_model: bool = True) -> None:
    conn = sqlite3.connect(codex_home / "state_5.sqlite")
    if with_model:
        conn.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, model_provider TEXT NOT NULL, model TEXT)")
        conn.executemany(
            "INSERT INTO threads (id, model_provider, model) VALUES (?, ?, ?)",
            [
                ("old-provider-old-model", "old_provider", "gpt-old"),
                ("new-provider-old-model", "new_provider", "gpt-old"),
                ("already-current", "new_provider", "gpt-new"),
            ],
        )
    else:
        conn.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, model_provider TEXT NOT NULL)")
        conn.executemany(
            "INSERT INTO threads (id, model_provider) VALUES (?, ?)",
            [
                ("old-provider", "old_provider"),
                ("already-current", "new_provider"),
            ],
        )
    conn.commit()
    conn.close()


def create_session_file(codex_home, thread_id: str, provider: str = "freemodel") -> Path:
    sessions_dir = codex_home / "sessions" / "2026" / "05" / "14"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    file_id = uuid.uuid5(uuid.NAMESPACE_DNS, thread_id)
    path = sessions_dir / f"rollout-2026-05-14T00-00-00-000Z-{file_id}.jsonl"
    first_line = {
        "type": "session_meta",
        "payload": {
            "id": thread_id,
            "timestamp": "2026-05-14T00:00:00Z",
            "cwd": str(codex_home),
            "originator": "Codex Desktop",
            "cli_version": "0.0.0-test",
            "model_provider": provider,
        },
    }
    path.write_text(json.dumps(first_line, separators=(",", ":")) + "\n", encoding="utf-8")
    return path


def read_index_ids(codex_home) -> list[str]:
    index_path = codex_home / "session_index.jsonl"
    return [json.loads(line)["id"] for line in index_path.read_text(encoding="utf-8").splitlines() if line]


class SyncBackendTests(unittest.TestCase):
    def test_sync_updates_provider_and_model_for_newer_codex_schema(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            codex_home = Path(temp_dir)
            write_config(codex_home)
            create_threads_db(codex_home, with_model=True)
            paths = resolve_paths(str(codex_home))

            status = get_status(paths)

            self.assertEqual(status["provider_movable_threads"], 1)
            self.assertEqual(status["model_movable_threads"], 2)
            self.assertEqual(status["movable_threads"], 2)

            result = sync_to_current_provider(paths)

            self.assertEqual(result["synced_fields"], ["model_provider", "model"])
            self.assertEqual(result["updated_rows"], 2)

            with closing(sqlite3.connect(codex_home / "state_5.sqlite")) as conn:
                rows = conn.execute(
                    "SELECT model_provider, model, COUNT(*) FROM threads GROUP BY model_provider, model"
                ).fetchall()

            self.assertEqual(rows, [("new_provider", "gpt-new", 3)])

    def test_sync_defaults_to_openai_when_official_account_config_has_no_provider(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            codex_home = Path(temp_dir)
            write_official_account_config_without_provider(codex_home)
            create_threads_db(codex_home, with_model=True)
            session_path = create_session_file(codex_home, "api-session")
            create_session_file(codex_home, "old-provider-old-model", provider="old_provider")
            create_session_file(codex_home, "new-provider-old-model", provider="new_provider")
            create_session_file(codex_home, "already-current", provider="new_provider")
            paths = resolve_paths(str(codex_home))

            status = get_status(paths)

            self.assertEqual(status["current_provider"], "openai")
            self.assertEqual(status["current_provider_source"], "default")
            self.assertEqual(status["current_auth_method"], "apikey")
            self.assertEqual(status["provider_movable_threads"], 3)
            self.assertEqual(status["model_movable_threads"], 2)
            self.assertEqual(status["movable_session_threads"], 4)
            self.assertEqual(status["movable_threads"], 4)

            result = sync_to_current_provider(paths)

            self.assertEqual(result["synced_fields"], ["model_provider", "model"])
            self.assertEqual(result["updated_rows"], 3)
            self.assertEqual(result["updated_session_files"], 4)

            with closing(sqlite3.connect(codex_home / "state_5.sqlite")) as conn:
                rows = conn.execute(
                    "SELECT model_provider, model, COUNT(*) FROM threads GROUP BY model_provider, model"
                ).fetchall()

            self.assertEqual(rows, [("openai", "gpt-new", 3)])
            first_line = session_path.read_text(encoding="utf-8").splitlines()[0]
            session_payload = json.loads(first_line)["payload"]
            self.assertEqual(session_payload["model_provider"], "openai")
            self.assertEqual(session_payload["model"], "gpt-new")

    def test_sync_does_not_resurface_removed_session_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            codex_home = Path(temp_dir)
            write_config(codex_home)
            create_threads_db(codex_home, with_model=True)
            create_session_file(codex_home, "old-provider-old-model", provider="old_provider")
            removed_path = create_session_file(codex_home, "new-provider-old-model", provider="new_provider")
            removed_path.unlink()
            (codex_home / "session_index.jsonl").write_text(
                "\n".join(
                    json.dumps(
                        {"id": thread_id, "thread_name": thread_id, "updated_at": "2026-05-14T00:00:00Z"},
                        separators=(",", ":"),
                    )
                    for thread_id in (
                        "old-provider-old-model",
                        "new-provider-old-model",
                        "already-current",
                    )
                )
                + "\n",
                encoding="utf-8",
            )
            paths = resolve_paths(str(codex_home))

            status = get_status(paths)

            self.assertEqual(status["provider_movable_threads"], 1)
            self.assertEqual(status["model_movable_threads"], 1)
            self.assertEqual(status["movable_database_threads"], 1)
            self.assertEqual(status["stale_session_index_entries"], 2)
            self.assertEqual(status["movable_threads"], 3)

            result = sync_to_current_provider(paths)

            self.assertEqual(result["updated_rows"], 1)
            self.assertEqual(result["updated_session_files"], 1)
            self.assertEqual(result["skipped_missing_session_file_threads"], 1)
            self.assertEqual(result["pruned_session_index_entries"], 2)
            self.assertEqual(read_index_ids(codex_home), ["old-provider-old-model"])
            with closing(sqlite3.connect(codex_home / "state_5.sqlite")) as conn:
                rows = conn.execute(
                    "SELECT id, model_provider, model FROM threads ORDER BY id"
                ).fetchall()

            self.assertEqual(
                rows,
                [
                    ("already-current", "new_provider", "gpt-new"),
                    ("new-provider-old-model", "new_provider", "gpt-old"),
                    ("old-provider-old-model", "new_provider", "gpt-new"),
                ],
            )

    def test_sync_still_supports_legacy_schema_without_model_column(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            codex_home = Path(temp_dir)
            write_config(codex_home)
            create_threads_db(codex_home, with_model=False)
            paths = resolve_paths(str(codex_home))

            status = get_status(paths)

            self.assertEqual(status["provider_movable_threads"], 1)
            self.assertIsNone(status["model_movable_threads"])
            self.assertEqual(status["movable_threads"], 1)

            result = sync_to_current_provider(paths)

            self.assertEqual(result["synced_fields"], ["model_provider"])
            self.assertEqual(result["updated_rows"], 1)

            with closing(sqlite3.connect(codex_home / "state_5.sqlite")) as conn:
                rows = conn.execute("SELECT model_provider, COUNT(*) FROM threads GROUP BY model_provider").fetchall()

            self.assertEqual(rows, [("new_provider", 2)])

    def test_restore_backup_restores_previous_database_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            codex_home = Path(temp_dir)
            write_config(codex_home)
            create_threads_db(codex_home, with_model=True)
            paths = resolve_paths(str(codex_home))
            backup_path = make_backup(paths, "manual")

            sync_to_current_provider(paths)
            result = restore_backup(paths, str(backup_path))

            self.assertEqual(result["restored_from"], str(backup_path))
            with closing(sqlite3.connect(codex_home / "state_5.sqlite")) as conn:
                rows = conn.execute(
                    "SELECT model_provider, model, COUNT(*) FROM threads GROUP BY model_provider, model ORDER BY model_provider, model"
                ).fetchall()

            self.assertEqual(
                rows,
                [
                    ("new_provider", "gpt-new", 1),
                    ("new_provider", "gpt-old", 1),
                    ("old_provider", "gpt-old", 1),
                ],
            )


if __name__ == "__main__":
    unittest.main()

"""Tests for SQLite storage foundation."""

from pathlib import Path
import sqlite3
import sys
from unittest.mock import patch
import pytest

from amane.storage.db import (
    connect_db,
    get_connection,
    get_default_db_path,
    init_db,
)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows LOCALAPPDATA behavior")
def test_default_db_path_when_localappdata_set(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify get_default_db_path uses %LOCALAPPDATA%\\Amane\\amane.db when set."""
    custom_appdata = r"C:\CustomPath\AppData\Local"
    monkeypatch.setenv("LOCALAPPDATA", custom_appdata)

    resolved = get_default_db_path()
    assert resolved == Path(custom_appdata) / "Amane" / "amane.db"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows LOCALAPPDATA behavior")
def test_default_db_path_when_localappdata_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify get_default_db_path falls back to ~/.amane/amane.db when LOCALAPPDATA is absent."""
    monkeypatch.delenv("LOCALAPPDATA", raising=False)

    resolved = get_default_db_path()
    assert resolved == Path.home() / ".amane" / "amane.db"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows LOCALAPPDATA behavior")
def test_default_db_path_when_localappdata_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify get_default_db_path falls back to ~/.amane/amane.db when LOCALAPPDATA is empty or spaces."""
    monkeypatch.setenv("LOCALAPPDATA", "")
    assert get_default_db_path() == Path.home() / ".amane" / "amane.db"

    monkeypatch.setenv("LOCALAPPDATA", "   ")
    assert get_default_db_path() == Path.home() / ".amane" / "amane.db"


def test_connect_db_creates_parent_directory(tmp_path: Path) -> None:
    """Verify connect_db creates intermediate parent directories for file-backed databases."""
    db_file = tmp_path / "sub1" / "sub2" / "test.db"
    assert not db_file.parent.exists()

    conn = connect_db(db_file)
    try:
        assert db_file.parent.exists()
        assert db_file.exists()
        row = conn.execute("SELECT 1 AS val;").fetchone()
        assert row["val"] == 1
    finally:
        conn.close()


def test_connect_db_memory() -> None:
    """Verify connect_db supports in-memory databases without filesystem access."""
    conn = connect_db(":memory:")
    try:
        row = conn.execute("SELECT 42 AS answer;").fetchone()
        assert row["answer"] == 42
    finally:
        conn.close()


def test_get_connection_alias() -> None:
    """Verify get_connection functions identically as connect_db."""
    conn = get_connection(":memory:")
    try:
        row = conn.execute("SELECT 1 AS ok;").fetchone()
        assert row["ok"] == 1
    finally:
        conn.close()


def test_schema_initialization_idempotent() -> None:
    """Verify schema tables and indexes are created and repeated initialization does not error."""
    conn = connect_db(":memory:")
    try:
        # Call init_db repeatedly to verify idempotence
        init_db(conn)
        init_db(conn)

        table_rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table';"
        ).fetchall()
        tables = {r["name"] for r in table_rows}
        assert "conversations" in tables
        assert "messages" in tables
        assert "memories" in tables

        index_rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index';"
        ).fetchall()
        indexes = {r["name"] for r in index_rows}
        assert "idx_messages_conversation_id_id" in indexes
        assert "idx_conversations_updated_at" in indexes
        assert "idx_memories_category" in indexes
        assert "idx_memories_updated_at" in indexes
    finally:
        conn.close()


def test_existing_database_schema_idempotence_and_compatibility() -> None:
    """Verify existing databases without memories table continue working and upgrade idempotently."""
    conn = connect_db(":memory:", init_schema=False)
    try:
        # Create legacy schema without memories table
        conn.executescript("""
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY,
            title TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """)
        # Insert legacy conversation and message
        conn.execute(
            "INSERT INTO conversations VALUES ('c1', 'Old Session', '2026-01-01', '2026-01-01');"
        )
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES ('c1', 'user', 'hello', '2026-01-01');"
        )
        conn.commit()

        # Run init_db (simulating connecting with new version)
        init_db(conn)

        # Verify legacy data preserved
        c = conn.execute("SELECT title FROM conversations WHERE id = 'c1';").fetchone()
        assert c["title"] == "Old Session"
        m = conn.execute("SELECT content FROM messages WHERE conversation_id = 'c1';").fetchone()
        assert m["content"] == "hello"

        # Verify memories table is created and operational
        conn.execute(
            "INSERT INTO memories (category, content, created_at, updated_at) VALUES ('profile', 'Prefers Python', '2026-01-02', '2026-01-02');"
        )
        conn.commit()
        mem = conn.execute("SELECT category, content FROM memories;").fetchone()
        assert mem["category"] == "profile"
        assert mem["content"] == "Prefers Python"

        # Verify invalid category is rejected by table CHECK constraint
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO memories (category, content, created_at, updated_at) VALUES ('invalid', 'content', '2026-01-02', '2026-01-02');"
            )

        # Run init_db again to confirm idempotence on upgraded database
        init_db(conn)
    finally:
        conn.close()



def test_connect_db_with_init_schema_false() -> None:
    """Verify init_schema=False skips table creation until init_db is invoked."""
    conn = connect_db(":memory:", init_schema=False)
    try:
        table_rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table';"
        ).fetchall()
        tables = {r["name"] for r in table_rows}
        assert "conversations" not in tables
        assert "messages" not in tables

        init_db(conn)

        table_rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table';"
        ).fetchall()
        tables = {r["name"] for r in table_rows}
        assert "conversations" in tables
        assert "messages" in tables
    finally:
        conn.close()


def test_row_access_by_column_name() -> None:
    """Verify rows can be accessed by column name and index using sqlite3.Row."""
    conn = connect_db(":memory:")
    try:
        conn.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?);",
            ("conv-001", "Chat Title", "2026-10-15T12:00:00Z", "2026-10-15T12:00:00Z"),
        )
        row = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE id = 'conv-001';"
        ).fetchone()

        assert row is not None
        assert row["id"] == "conv-001"
        assert row["title"] == "Chat Title"
        assert row["created_at"] == "2026-10-15T12:00:00Z"
        assert row["updated_at"] == "2026-10-15T12:00:00Z"
        assert row[0] == "conv-001"
        assert row[1] == "Chat Title"
        assert set(row.keys()) == {"id", "title", "created_at", "updated_at"}
    finally:
        conn.close()


def test_foreign_key_enforcement() -> None:
    """Verify PRAGMA foreign_keys is enabled and rejects non-existent conversation references."""
    conn = connect_db(":memory:")
    try:
        fk_status = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_status == 1

        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY constraint failed"):
            conn.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?);",
                ("non-existent-id", "user", "Hello", "2026-10-15T12:00:00Z"),
            )
    finally:
        conn.close()


def test_valid_message_roles() -> None:
    """Verify user, assistant, and system roles are accepted."""
    conn = connect_db(":memory:")
    try:
        conn.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?);",
            ("c1", "Test", "2026-10-15T12:00:00Z", "2026-10-15T12:00:00Z"),
        )
        for role in ("user", "assistant", "system"):
            conn.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?);",
                ("c1", role, f"Message for {role}", "2026-10-15T12:00:00Z"),
            )

        count = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE conversation_id = 'c1';"
        ).fetchone()[0]
        assert count == 3
    finally:
        conn.close()


def test_invalid_message_roles_rejected() -> None:
    """Verify roles other than user, assistant, system violate CHECK constraint."""
    conn = connect_db(":memory:")
    try:
        conn.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?);",
            ("c1", "Test", "2026-10-15T12:00:00Z", "2026-10-15T12:00:00Z"),
        )
        for invalid_role in ("admin", "tool", "function", "bot", "", "User", "ASSISTANT"):
            with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
                conn.execute(
                    "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?);",
                    ("c1", invalid_role, "Content", "2026-10-15T12:00:00Z"),
                )
    finally:
        conn.close()


def test_cascading_deletion() -> None:
    """Verify deleting a conversation cascades to delete all its messages."""
    conn = connect_db(":memory:")
    try:
        conn.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?);",
            ("c1", "Test", "2026-10-15T12:00:00Z", "2026-10-15T12:00:00Z"),
        )
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?);",
            ("c1", "user", "Message 1", "2026-10-15T12:00:00Z"),
        )
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?);",
            ("c1", "assistant", "Message 2", "2026-10-15T12:00:01Z"),
        )

        assert (
            conn.execute(
                "SELECT COUNT(*) FROM messages WHERE conversation_id = 'c1';"
            ).fetchone()[0]
            == 2
        )

        conn.execute("DELETE FROM conversations WHERE id = 'c1';")

        assert (
            conn.execute(
                "SELECT COUNT(*) FROM messages WHERE conversation_id = 'c1';"
            ).fetchone()[0]
            == 0
        )
    finally:
        conn.close()


def test_busy_timeout_configured() -> None:
    """Verify busy_timeout PRAGMA is configured based on timeout argument."""
    conn = connect_db(":memory:", timeout=3.5)
    try:
        timeout_ms = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        assert timeout_ms == 3500
    finally:
        conn.close()


def test_connection_cleanup_on_setup_failure(tmp_path: Path) -> None:
    """Verify that a partially initialized connection is closed if setup fails."""
    db_file = tmp_path / "fail.db"
    captured_connections: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def spy_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        captured_connections.append(conn)
        return conn

    with patch("sqlite3.connect", side_effect=spy_connect), \
         patch("amane.storage.db.init_db", side_effect=RuntimeError("Simulated schema failure")):
        with pytest.raises(RuntimeError, match="Simulated schema failure"):
            connect_db(db_file)

    assert len(captured_connections) == 1
    leaked_conn = captured_connections[0]
    # In sqlite3, performing an operation on a closed connection raises ProgrammingError
    with pytest.raises(sqlite3.ProgrammingError, match="Cannot operate on a closed database"):
        leaked_conn.execute("SELECT 1;")


def test_file_backed_db_uses_wal_mode(tmp_path: Path) -> None:
    """Verify file-backed SQLite databases are configured with WAL journal mode."""
    db_file = tmp_path / "wal_mode.db"
    conn = connect_db(db_file)
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert mode.lower() == "wal"
        foreign_keys = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert foreign_keys == 1
        busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        assert busy_timeout == 5000
    finally:
        conn.close()


def test_memory_db_preserves_memory_journal_mode() -> None:
    """Verify in-memory SQLite connections preserve memory journal mode without error."""
    conn = connect_db(":memory:")
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert mode.lower() == "memory"
        foreign_keys = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert foreign_keys == 1
    finally:
        conn.close()


def test_wal_failure_surfaces_operational_error(tmp_path: Path) -> None:
    """Verify a failure to set WAL mode raises OperationalError and closes the connection."""
    db_file = tmp_path / "wal_fail.db"

    class FailingCursor:
        def fetchone(self) -> tuple[str]:
            return ("delete",)  # Declined WAL

    class MockConn:
        def __init__(self, real_conn: sqlite3.Connection) -> None:
            self._real = real_conn
            self.row_factory = None
            self.closed = False

        def execute(self, sql: str, *args: object) -> object:
            if "journal_mode = WAL" in sql:
                return FailingCursor()
            return self._real.execute(sql, *args)

        def close(self) -> None:
            self.closed = True
            self._real.close()

    mock_inst: list[MockConn] = []
    real_connect = sqlite3.connect

    def mock_connect(*args: object, **kwargs: object) -> MockConn:
        mc = MockConn(real_connect(":memory:"))
        mock_inst.append(mc)
        return mc

    with patch("sqlite3.connect", side_effect=mock_connect):
        with pytest.raises(sqlite3.OperationalError, match="Failed to enable SQLite WAL mode"):
            connect_db(db_file)

    assert len(mock_inst) == 1
    assert mock_inst[0].closed is True

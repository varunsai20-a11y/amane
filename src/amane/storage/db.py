"""SQLite connection and schema foundation for Amane."""

import os
from pathlib import Path
import sqlite3

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL CHECK (category IN ('profile', 'project')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation_id_id
    ON messages (conversation_id, id ASC);

CREATE INDEX IF NOT EXISTS idx_conversations_updated_at
    ON conversations (updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_memories_category
    ON memories (category);

CREATE INDEX IF NOT EXISTS idx_memories_updated_at
    ON memories (updated_at DESC);
"""


def get_default_db_path() -> Path:
    """Return the default database path on local disk.

    Uses %LOCALAPPDATA%\\Amane\\amane.db if LOCALAPPDATA is set and non-empty.
    Otherwise falls back safely to ~/.amane/amane.db.
    """
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data is not None and local_app_data.strip():
        return Path(local_app_data) / "Amane" / "amane.db"
    return Path.home() / ".amane" / "amane.db"


def init_db(conn: sqlite3.Connection) -> None:
    """Initialize database tables and indexes idempotently."""
    conn.executescript(SCHEMA_SQL)
    from amane.storage.career_schema import init_career_schema
    init_career_schema(conn)
    from amane.agent.memory import AGENT_SCHEMA_SQL
    conn.executescript(AGENT_SCHEMA_SQL)


def connect_db(
    db_path: Path | str | None = None,
    init_schema: bool = True,
    timeout: float = 5.0,
    check_same_thread: bool = True,
) -> sqlite3.Connection:
    """Create and return a configured SQLite connection.

    Args:
        db_path: Path or string to the database file, or ':memory:'.
            If None, uses get_default_db_path().
        init_schema: Whether to automatically initialize tables and indexes.
        timeout: SQLite busy timeout in seconds.

    Returns:
        Configured sqlite3.Connection with foreign keys enabled and Row factory.
    """
    if db_path is None:
        target_path = get_default_db_path()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        conn_target = str(target_path)
    elif str(db_path) == ":memory:":
        conn_target = ":memory:"
    else:
        target_path = Path(db_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        conn_target = str(target_path)

    busy_timeout_ms = int(timeout * 1000)
    conn = sqlite3.connect(conn_target, timeout=timeout, check_same_thread=check_same_thread)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(f"PRAGMA busy_timeout = {busy_timeout_ms};")
        if conn_target != ":memory:":
            cursor = conn.execute("PRAGMA journal_mode = WAL;")
            mode = cursor.fetchone()
            if mode is None or str(mode[0]).lower() != "wal":
                current_mode = str(mode[0]) if mode else "unknown"
                raise sqlite3.OperationalError(
                    f"Failed to enable SQLite WAL mode on {conn_target}; current journal_mode is '{current_mode}'."
                )
        if init_schema:
            init_db(conn)
        return conn
    except Exception:
        conn.close()
        raise


get_connection = connect_db

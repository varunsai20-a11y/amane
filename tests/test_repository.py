"""Tests for conversation repository."""

from pathlib import Path
import sqlite3
import time
import pytest

from amane.storage.db import connect_db
from amane.storage.repository import (
    AmbiguousConversationIdError,
    Conversation,
    ConversationNotFoundError,
    ConversationRepository,
    ConversationSummary,
    Memory,
    MemoryNotFoundError,
    MemoryRepository,
    Message,
    StorageError,
    StorageValidationError,
    VALID_MEMORY_CATEGORIES,
    derive_default_title,
)


@pytest.fixture
def repo() -> ConversationRepository:
    """Fixture providing a repository with an in-memory SQLite database."""
    conn = connect_db(":memory:")
    repository = ConversationRepository(conn)
    yield repository
    conn.close()


def test_create_and_get_conversation(repo: ConversationRepository) -> None:
    """Verify creating a conversation with default values and retrieving it."""
    created = repo.create_conversation()
    assert isinstance(created, Conversation)
    assert len(created.id) > 0
    assert created.title is None
    assert created.created_at == created.updated_at

    fetched = repo.get_conversation(created.id)
    assert fetched is not None
    assert fetched.id == created.id
    assert fetched.title is None
    assert fetched.created_at == created.created_at
    assert fetched.updated_at == created.updated_at


def test_create_conversation_custom_id_and_title(repo: ConversationRepository) -> None:
    """Verify creating a conversation with custom ID and title."""
    created = repo.create_conversation(
        conversation_id="custom-conv-1",
        title="Project Planning",
    )
    assert created.id == "custom-conv-1"
    assert created.title == "Project Planning"

    fetched = repo.get_conversation("custom-conv-1")
    assert fetched is not None
    assert fetched.id == "custom-conv-1"
    assert fetched.title == "Project Planning"


def test_create_conversation_duplicate_id_raises_storage_error(repo: ConversationRepository) -> None:
    """Verify creating a conversation with an existing ID raises StorageError."""
    repo.create_conversation(conversation_id="conv-dup")

    with pytest.raises(StorageError, match="already exists"):
        repo.create_conversation(conversation_id="conv-dup")


def test_create_conversation_invalid_id(repo: ConversationRepository) -> None:
    """Verify invalid conversation ID types and empty strings raise StorageValidationError."""
    with pytest.raises(StorageValidationError, match="conversation_id must be a non-empty string"):
        repo.create_conversation(conversation_id="")

    with pytest.raises(StorageValidationError, match="conversation_id must be a non-empty string"):
        repo.create_conversation(conversation_id="   ")

    with pytest.raises(StorageValidationError, match="conversation_id must be a non-empty string"):
        repo.create_conversation(conversation_id=123)  # type: ignore[arg-type]


def test_unique_generated_ids(repo: ConversationRepository) -> None:
    """Verify repeatedly creating conversations without explicit ID produces unique UUIDs."""
    ids = {repo.create_conversation().id for _ in range(25)}
    assert len(ids) == 25


def test_get_conversation_nonexistent_and_invalid(repo: ConversationRepository) -> None:
    """Verify get_conversation returns None for unknown or empty IDs."""
    assert repo.get_conversation("non-existent-id") is None
    assert repo.get_conversation("") is None
    assert repo.get_conversation("   ") is None


def test_list_conversations_ordering_and_limit(repo: ConversationRepository) -> None:
    """Verify list_conversations orders by updated_at descending and respects limit."""
    c1 = repo.create_conversation(conversation_id="c1", title="First")
    c2 = repo.create_conversation(conversation_id="c2", title="Second")
    c3 = repo.create_conversation(conversation_id="c3", title="Third")

    # Add message to c1, which updates its updated_at timestamp
    repo.add_message(conversation_id="c1", role="user", content="Bump c1")

    conversations = repo.list_conversations()
    assert len(conversations) == 3
    # c1 was updated most recently, so it should be first
    assert conversations[0].id == "c1"

    # Test limit
    limited = repo.list_conversations(limit=2)
    assert len(limited) == 2
    assert limited[0].id == "c1"


def test_list_conversations_limit_validation(repo: ConversationRepository) -> None:
    """Verify non-positive or non-integer limits raise StorageValidationError."""
    for invalid_limit in (0, -1, -50, True, False, "10"):
        with pytest.raises(StorageValidationError, match="Limit must be a positive integer"):
            repo.list_conversations(limit=invalid_limit)  # type: ignore[arg-type]


def test_add_and_get_messages_ordering(repo: ConversationRepository) -> None:
    """Verify messages are stored and retrieved in stable insertion order."""
    repo.create_conversation(conversation_id="c1")

    m1 = repo.add_message("c1", "user", "Hello assistant")
    m2 = repo.add_message("c1", "assistant", "Hello user, how can I help?")
    m3 = repo.add_message("c1", "system", "System note")

    assert isinstance(m1, Message)
    assert m1.id is not None
    assert m1.role == "user"
    assert m1.content == "Hello assistant"

    messages = repo.get_messages("c1")
    assert len(messages) == 3
    assert [m.id for m in messages] == [m1.id, m2.id, m3.id]
    assert [m.role for m in messages] == ["user", "assistant", "system"]
    assert [m.content for m in messages] == [
        "Hello assistant",
        "Hello user, how can I help?",
        "System note",
    ]


def test_add_message_valid_roles(repo: ConversationRepository) -> None:
    """Verify user, assistant, and system roles are accepted."""
    repo.create_conversation(conversation_id="c1")

    for role in ("user", "assistant", "system"):
        msg = repo.add_message("c1", role, f"Message for {role}")
        assert msg.role == role


def test_add_message_invalid_roles(repo: ConversationRepository) -> None:
    """Verify roles outside user, assistant, system raise StorageValidationError."""
    repo.create_conversation(conversation_id="c1")

    for invalid_role in ("admin", "tool", "function", "bot", "", "User", "ASSISTANT"):
        with pytest.raises(StorageValidationError, match="Invalid role"):
            repo.add_message("c1", invalid_role, "Valid content")


def test_add_message_content_validation(repo: ConversationRepository) -> None:
    """Verify blank, whitespace, or non-string content raises StorageValidationError."""
    repo.create_conversation(conversation_id="c1")

    for invalid_content in ("", "   ", "\t\n", None, 123):
        with pytest.raises(StorageValidationError, match="Message content cannot be empty"):
            repo.add_message("c1", "user", invalid_content)  # type: ignore[arg-type]


def test_add_message_nonexistent_conversation(repo: ConversationRepository) -> None:
    """Verify adding message to nonexistent conversation raises ConversationNotFoundError."""
    with pytest.raises(ConversationNotFoundError, match="not found"):
        repo.add_message("missing-id", "user", "Hello")


def test_get_messages_nonexistent_conversation(repo: ConversationRepository) -> None:
    """Verify get_messages raises ConversationNotFoundError if conversation does not exist."""
    with pytest.raises(ConversationNotFoundError, match="not found"):
        repo.get_messages("missing-id")


def test_get_messages_empty_conversation(repo: ConversationRepository) -> None:
    """Verify get_messages returns empty list when conversation has no messages."""
    repo.create_conversation(conversation_id="empty-conv")
    messages = repo.get_messages("empty-conv")
    assert messages == []


def test_add_message_updates_conversation_updated_at(repo: ConversationRepository) -> None:
    """Verify adding a message updates conversation's updated_at timestamp."""
    conv = repo.create_conversation(conversation_id="c1")
    initial_updated_at = conv.updated_at

    repo.add_message("c1", "user", "First prompt")
    updated_conv = repo.get_conversation("c1")
    assert updated_conv is not None
    assert updated_conv.updated_at >= initial_updated_at


def test_atomic_rollback_on_message_insert_failure(tmp_path: Path) -> None:
    """Verify rollback ensures conversation updated_at and messages remain intact if write fails."""
    db_file = tmp_path / "rollback.db"
    conn = connect_db(db_file)
    repo = ConversationRepository(conn)

    conv = repo.create_conversation(conversation_id="c1", title="Original Title")
    original_updated_at = conv.updated_at

    # Simulate failure on message INSERT using a SQLite trigger
    conn.execute(
        "CREATE TRIGGER test_fail_insert BEFORE INSERT ON messages "
        "BEGIN SELECT RAISE(ABORT, 'Simulated insert failure'); END;"
    )

    with pytest.raises(StorageError, match="Simulated insert failure"):
        repo.add_message("c1", "user", "This should fail and roll back")

    # Drop trigger so we can verify the database remains operational
    conn.execute("DROP TRIGGER test_fail_insert;")

    # Verify atomic rollback: conversation updated_at was not committed to new timestamp
    restored_conv = repo.get_conversation("c1")
    assert restored_conv is not None
    assert restored_conv.updated_at == original_updated_at

    # Verify no message was persisted
    messages = repo.get_messages("c1")
    assert messages == []

    conn.close()


def test_privacy_in_error_messages(repo: ConversationRepository) -> None:
    """Verify error messages never leak sensitive message content."""
    repo.create_conversation(conversation_id="c1")
    sensitive_content = "SECRET_TOKEN_DO_NOT_LEAK_XYZ"

    # Simulate an error by corrupting messages schema or forcing error
    with pytest.raises(StorageValidationError) as exc_info:
        repo.add_message("c1", "invalid_role", sensitive_content)

    assert sensitive_content not in str(exc_info.value)


def test_connection_ownership_borrowed(tmp_path: Path) -> None:
    """Verify repo does not close a caller-owned connection by default."""
    conn = connect_db(":memory:")
    repo = ConversationRepository(conn, own_connection=False)

    repo.close()
    # Connection should still be open and usable
    row = conn.execute("SELECT 1 AS val;").fetchone()
    assert row["val"] == 1
    conn.close()


def test_connection_ownership_owned(tmp_path: Path) -> None:
    """Verify repo closes connection when own_connection=True."""
    conn = connect_db(":memory:")
    repo = ConversationRepository(conn, own_connection=True)

    repo.close()
    # Operating on the connection or repo should now fail
    with pytest.raises(sqlite3.ProgrammingError, match="Cannot operate on a closed database"):
        conn.execute("SELECT 1;")

    with pytest.raises(StorageError, match="Cannot operate on a closed repository"):
        repo.get_conversation("c1")


def test_context_manager(tmp_path: Path) -> None:
    """Verify repository works as a context manager."""
    conn = connect_db(":memory:")
    with ConversationRepository(conn, own_connection=True) as repo:
        conv = repo.create_conversation(conversation_id="cm-1")
        assert conv.id == "cm-1"

    # After with block exit, connection should be closed
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1;")


def test_create_memory_profile_and_project(repo: ConversationRepository) -> None:
    """Verify memory creation for both profile and project categories with timestamps."""
    m_profile = repo.create_memory("profile", "User prefers dark mode and Python.")
    assert m_profile.id == 1
    assert m_profile.category == "profile"
    assert m_profile.content == "User prefers dark mode and Python."
    assert m_profile.created_at == m_profile.updated_at
    assert m_profile.created_at != ""

    m_project = repo.create_memory("project", "Amane uses Windows-native Pixi.")
    assert m_project.id == 2
    assert m_project.category == "project"
    assert m_project.content == "Amane uses Windows-native Pixi."
    assert m_project.created_at == m_project.updated_at


def test_create_memory_invalid_categories(repo: ConversationRepository) -> None:
    """Verify only 'profile' and 'project' categories are allowed."""
    for invalid_cat in ("work", "personal", "general", "", "   ", None, 123):  # type: ignore[arg-type]
        with pytest.raises(StorageValidationError, match="Invalid memory category"):
            repo.create_memory(invalid_cat, "Some content")  # type: ignore[arg-type]


def test_create_memory_empty_content(repo: ConversationRepository) -> None:
    """Verify empty or whitespace-only content is rejected."""
    for invalid_content in ("", "   ", "\t\n", None):  # type: ignore[arg-type]
        with pytest.raises(StorageValidationError, match="Memory content cannot be empty"):
            repo.create_memory("profile", invalid_content)  # type: ignore[arg-type]


def test_get_memory_success_and_unknown_ids(repo: ConversationRepository) -> None:
    """Verify get_memory retrieves existing memory and returns None for unknown or invalid IDs."""
    created = repo.create_memory("profile", "User speaks English and Japanese.")
    retrieved = repo.get_memory(created.id)
    assert retrieved == created

    # Unknown ID
    assert repo.get_memory(999999) is None

    # Invalid ID types / values
    assert repo.get_memory(0) is None
    assert repo.get_memory(-5) is None
    assert repo.get_memory("1") is None  # type: ignore[arg-type]
    assert repo.get_memory(True) is None  # type: ignore[arg-type]


def test_update_memory_content_and_timestamps(repo: ConversationRepository) -> None:
    """Verify update_memory updates content and updated_at while preserving created_at and id."""
    created = repo.create_memory("project", "Initial architecture: SQLite and Ollama.")
    original_created_at = created.created_at

    # Update content
    updated = repo.update_memory(created.id, content="Updated architecture: SQLite, Ollama, Pixi.")
    assert updated.id == created.id
    assert updated.category == "project"
    assert updated.content == "Updated architecture: SQLite, Ollama, Pixi."
    assert updated.created_at == original_created_at

    # Update category
    updated_cat = repo.update_memory(created.id, category="profile")
    assert updated_cat.category == "profile"
    assert updated_cat.content == "Updated architecture: SQLite, Ollama, Pixi."


def test_update_memory_validation_and_unknown_ids(repo: ConversationRepository) -> None:
    """Verify update_memory validates inputs and raises MemoryNotFoundError for unknown IDs."""
    created = repo.create_memory("profile", "Some info")

    # Unknown ID
    with pytest.raises(MemoryNotFoundError, match="Memory with ID 999999 not found"):
        repo.update_memory(999999, content="New content")

    # Invalid ID
    for invalid_id in (0, -1, "1", True, None):  # type: ignore[arg-type]
        with pytest.raises(StorageValidationError, match="memory_id must be a positive integer"):
            repo.update_memory(invalid_id, content="New content")  # type: ignore[arg-type]

    # No fields provided
    with pytest.raises(StorageValidationError, match="At least one of content or category must be provided"):
        repo.update_memory(created.id)

    # Empty content
    with pytest.raises(StorageValidationError, match="Memory content cannot be empty"):
        repo.update_memory(created.id, content="   ")

    # Invalid category
    with pytest.raises(StorageValidationError, match="Invalid memory category"):
        repo.update_memory(created.id, category="invalid_cat")


def test_delete_memory_and_unknown_ids(repo: ConversationRepository) -> None:
    """Verify delete_memory removes memory and raises MemoryNotFoundError for unknown IDs."""
    m1 = repo.create_memory("profile", "Fact 1")
    m2 = repo.create_memory("project", "Fact 2")

    # Delete existing
    repo.delete_memory(m1.id)
    assert repo.get_memory(m1.id) is None
    assert repo.get_memory(m2.id) is not None

    # Delete unknown ID raises MemoryNotFoundError
    with pytest.raises(MemoryNotFoundError, match="Memory with ID 999999 not found"):
        repo.delete_memory(999999)

    # Deleting already deleted ID raises MemoryNotFoundError
    with pytest.raises(MemoryNotFoundError, match=f"Memory with ID {m1.id} not found"):
        repo.delete_memory(m1.id)

    # Invalid ID raises StorageValidationError
    for invalid_id in (0, -1, "abc", False, None):  # type: ignore[arg-type]
        with pytest.raises(StorageValidationError, match="memory_id must be a positive integer"):
            repo.delete_memory(invalid_id)  # type: ignore[arg-type]


def test_list_memories_filtering_and_limits(repo: ConversationRepository) -> None:
    """Verify list_memories filtering by category, ordering by ID, and limit enforcement."""
    m1 = repo.create_memory("profile", "Profile A")
    m2 = repo.create_memory("project", "Project A")
    m3 = repo.create_memory("profile", "Profile B")
    m4 = repo.create_memory("project", "Project B")

    # List all
    all_memories = repo.list_memories()
    assert [m.id for m in all_memories] == [m1.id, m2.id, m3.id, m4.id]

    # Filter profile
    profiles = repo.list_memories(category="profile")
    assert [m.id for m in profiles] == [m1.id, m3.id]

    # Filter project
    projects = repo.list_memories(category="project")
    assert [m.id for m in projects] == [m2.id, m4.id]

    # Limit
    limited = repo.list_memories(limit=2)
    assert [m.id for m in limited] == [m1.id, m2.id]

    # Invalid category
    with pytest.raises(StorageValidationError, match="Invalid memory category"):
        repo.list_memories(category="other")

    # Invalid limit
    with pytest.raises(StorageValidationError, match="Limit must be a positive integer"):
        repo.list_memories(limit=0)


def test_retrieve_memories_bounded_and_deterministic(repo: ConversationRepository) -> None:
    """Verify retrieve_memories retrieves at most `limit` memories ordered by updated_at desc, id desc."""
    # Create 7 memories
    m_ids: list[int] = []
    for i in range(1, 8):
        cat = "profile" if i % 2 == 1 else "project"
        m = repo.create_memory(cat, f"Memory number {i}")
        m_ids.append(m.id)

    # Default retrieval limit is 5
    retrieved_default = repo.retrieve_memories()
    assert len(retrieved_default) == 5

    # Should be the 5 most recent (IDs 7, 6, 5, 4, 3)
    assert [m.id for m in retrieved_default] == [7, 6, 5, 4, 3]

    # Custom bounded limit
    retrieved_2 = repo.retrieve_memories(limit=2)
    assert len(retrieved_2) == 2
    assert [m.id for m in retrieved_2] == [7, 6]

    # Update an older memory (ID 2), it should become most recently updated
    time.sleep(0.02)
    repo.update_memory(2, content="Updated memory number 2")
    retrieved_after_update = repo.retrieve_memories(limit=3)
    assert [m.id for m in retrieved_after_update] == [2, 7, 6]

    # Invalid limit
    with pytest.raises(StorageValidationError, match="Limit must be a positive integer"):
        repo.retrieve_memories(limit=-1)


def test_memory_repository_standalone() -> None:
    """Verify MemoryRepository works as a standalone repository without ConversationRepository."""
    conn = connect_db(":memory:")
    mem_repo = MemoryRepository(conn)

    mem = mem_repo.create_memory("profile", "Standalone memory")
    assert mem.id == 1
    assert mem_repo.get_memory(1) == mem

    mem_repo.close()
    conn.close()


def test_privacy_in_memory_error_messages(repo: ConversationRepository) -> None:
    """Verify sensitive memory content is never leaked in exception messages."""
    sensitive = "SUPER_SECRET_USER_CREDENTIAL_98765"
    with pytest.raises(StorageValidationError) as exc_info:
        repo.create_memory("invalid_category", sensitive)
    assert sensitive not in str(exc_info.value)


def test_memory_persistence_across_connections(tmp_path: Path) -> None:
    """Verify memories persist across independent database connections."""
    db_file = tmp_path / "persistence.db"

    # Connection 1: write
    conn1 = connect_db(db_file)
    repo1 = ConversationRepository(conn1)
    m1 = repo1.create_memory("profile", "Persistent Profile Info")
    m2 = repo1.create_memory("project", "Persistent Project Info")
    conn1.close()

    # Connection 2: read
    conn2 = connect_db(db_file)
    repo2 = ConversationRepository(conn2)
    loaded1 = repo2.get_memory(m1.id)
    loaded2 = repo2.get_memory(m2.id)

    assert loaded1 is not None and loaded1.content == "Persistent Profile Info"
    assert loaded2 is not None and loaded2.content == "Persistent Project Info"
    conn2.close()


def test_update_conversation_title_success(repo: ConversationRepository) -> None:
    """Verify updating a conversation title persists and updates updated_at."""
    conv = repo.create_conversation(title="Initial Title")
    time.sleep(0.01)

    updated = repo.update_conversation_title(conv.id, "Refined Architecture Title")
    assert updated.id == conv.id
    assert updated.title == "Refined Architecture Title"
    assert updated.created_at == conv.created_at
    assert updated.updated_at >= conv.updated_at

    fetched = repo.get_conversation(conv.id)
    assert fetched is not None
    assert fetched.title == "Refined Architecture Title"


def test_update_conversation_title_validation(repo: ConversationRepository) -> None:
    """Verify invalid titles or IDs raise StorageValidationError."""
    conv = repo.create_conversation()

    # Empty string
    with pytest.raises(StorageValidationError, match="Conversation title cannot be empty"):
        repo.update_conversation_title(conv.id, "")

    # Whitespace only
    with pytest.raises(StorageValidationError, match="Conversation title cannot be empty"):
        repo.update_conversation_title(conv.id, "   \n\t  ")

    # Non-string title
    with pytest.raises(StorageValidationError, match="Conversation title cannot be empty"):
        repo.update_conversation_title(conv.id, None)  # type: ignore[arg-type]

    # Invalid ID
    with pytest.raises(StorageValidationError, match="conversation_id must be a non-empty string"):
        repo.update_conversation_title("", "Valid Title")


def test_update_conversation_title_not_found(repo: ConversationRepository) -> None:
    """Verify updating a nonexistent conversation raises ConversationNotFoundError."""
    with pytest.raises(ConversationNotFoundError, match="not found"):
        repo.update_conversation_title("nonexistent-conv-uuid", "New Title")


def test_list_conversation_summaries_with_counts_and_pagination(repo: ConversationRepository) -> None:
    """Verify list_conversation_summaries accurately computes message counts and supports pagination."""
    # Create 3 conversations
    c1 = repo.create_conversation(conversation_id="conv-1", title="First")
    time.sleep(0.01)
    c2 = repo.create_conversation(conversation_id="conv-2", title="Second")
    time.sleep(0.01)
    c3 = repo.create_conversation(conversation_id="conv-3", title="Third")

    # Add messages: c1 has 0, c2 has 1, c3 has 2
    repo.add_message(c2.id, "user", "Hello in c2")
    time.sleep(0.01)
    repo.add_message(c3.id, "user", "Hello in c3")
    time.sleep(0.01)
    repo.add_message(c3.id, "assistant", "Response in c3")

    # Order should be c3 (most recently updated due to add_message), c2, c1
    summaries = repo.list_conversation_summaries(limit=10)
    assert len(summaries) == 3
    assert isinstance(summaries[0], ConversationSummary)

    # c3 was updated last
    assert summaries[0].id == "conv-3"
    assert summaries[0].title == "Third"
    assert summaries[0].message_count == 2

    # c2 was updated second
    assert summaries[1].id == "conv-2"
    assert summaries[1].title == "Second"
    assert summaries[1].message_count == 1

    # c1 has 0 messages
    assert summaries[2].id == "conv-1"
    assert summaries[2].title == "First"
    assert summaries[2].message_count == 0

    # Test limit and offset pagination
    page1 = repo.list_conversation_summaries(limit=2, offset=0)
    assert len(page1) == 2
    assert [s.id for s in page1] == ["conv-3", "conv-2"]

    page2 = repo.list_conversation_summaries(limit=2, offset=2)
    assert len(page2) == 1
    assert [s.id for s in page2] == ["conv-1"]


def test_list_conversation_summaries_validation(repo: ConversationRepository) -> None:
    """Verify validation on limit and offset arguments."""
    with pytest.raises(StorageValidationError, match="Limit must be a positive integer"):
        repo.list_conversation_summaries(limit=0)

    with pytest.raises(StorageValidationError, match="Limit must be a positive integer"):
        repo.list_conversation_summaries(limit=-5)

    with pytest.raises(StorageValidationError, match="Offset must be a non-negative integer"):
        repo.list_conversation_summaries(offset=-1)


def test_resolve_conversation_exact_and_prefix(repo: ConversationRepository) -> None:
    """Verify resolve_conversation handles exact matches, unique prefixes, collisions, and missing sessions."""
    c1 = repo.create_conversation(conversation_id="abc12345-0001", title="Unique Alpha")
    c2 = repo.create_conversation(conversation_id="abc12345-0002", title="Unique Beta")
    c3 = repo.create_conversation(conversation_id="xyz99999-0001", title="Unique Zeta")

    # Exact match
    res_exact = repo.resolve_conversation("abc12345-0001")
    assert res_exact is not None
    assert res_exact.id == "abc12345-0001"
    assert res_exact.title == "Unique Alpha"

    # Unique prefix match (xyz99)
    res_prefix = repo.resolve_conversation("xyz99")
    assert res_prefix is not None
    assert res_prefix.id == "xyz99999-0001"

    # Ambiguous prefix match (abc12345 matches c1 and c2)
    with pytest.raises(AmbiguousConversationIdError, match="matches 2 conversations"):
        repo.resolve_conversation("abc12345")

    # Prefix too short (< 4 chars) and not exact
    assert repo.resolve_conversation("xyz") is None

    # Unknown prefix
    assert repo.resolve_conversation("nonexistent-prefix") is None

    # Empty string validation
    with pytest.raises(StorageValidationError, match="Identifier must be a non-empty string"):
        repo.resolve_conversation("   ")


def test_deterministic_ordering_on_tied_updated_at(repo: ConversationRepository) -> None:
    """Regression test: Verify deterministic ordering when multiple conversations share identical updated_at."""
    tied_timestamp = "2026-10-16T12:00:00.000000+00:00"

    # Insert conversations with identical timestamps
    repo.create_conversation(conversation_id="conv-alpha", title="Alpha")
    repo.create_conversation(conversation_id="conv-beta", title="Beta")
    repo.create_conversation(conversation_id="conv-gamma", title="Gamma")

    # Force identical updated_at across all rows
    with repo._conn:
        repo._conn.execute("UPDATE conversations SET updated_at = ?;", (tied_timestamp,))

    # list_conversations() should deterministically order by id DESC on tie
    list_convs = repo.list_conversations()
    assert [c.id for c in list_convs] == ["conv-gamma", "conv-beta", "conv-alpha"]

    # list_conversation_summaries() should produce the exact same deterministic ordering
    summaries = repo.list_conversation_summaries()
    assert [s.id for s in summaries] == ["conv-gamma", "conv-beta", "conv-alpha"]


def test_add_turn_success_and_monotonic_timestamps(repo: ConversationRepository) -> None:
    """Verify add_turn atomically inserts user and assistant messages with monotonic timestamps."""
    conv = repo.create_conversation(conversation_id="conv-turn-1")
    initial_updated_at = conv.updated_at

    user_msg, asst_msg = repo.add_turn(
        conversation_id="conv-turn-1",
        user_content="What is Python?",
        assistant_content="Python is a programming language.",
    )

    assert user_msg.role == "user"
    assert user_msg.content == "What is Python?"
    assert user_msg.conversation_id == "conv-turn-1"

    assert asst_msg.role == "assistant"
    assert asst_msg.content == "Python is a programming language."
    assert asst_msg.conversation_id == "conv-turn-1"

    # User message timestamp is strictly earlier than assistant message timestamp
    assert user_msg.created_at < asst_msg.created_at

    # Conversation updated_at was bumped to the assistant message timestamp
    refreshed_conv = repo.get_conversation("conv-turn-1")
    assert refreshed_conv is not None
    assert refreshed_conv.updated_at == asst_msg.created_at
    assert refreshed_conv.updated_at > initial_updated_at

    # Messages retrieved from repository match insertion order
    msgs = repo.get_messages("conv-turn-1")
    assert len(msgs) == 2
    assert msgs[0] == user_msg
    assert msgs[1] == asst_msg


def test_add_turn_validation(repo: ConversationRepository) -> None:
    """Verify add_turn validates arguments and checks conversation existence."""
    repo.create_conversation(conversation_id="conv-val-1")

    # Invalid / empty conversation ID
    with pytest.raises(StorageValidationError, match="conversation_id must be a non-empty string"):
        repo.add_turn("", "Hello", "Hi")

    with pytest.raises(StorageValidationError, match="conversation_id must be a non-empty string"):
        repo.add_turn("   ", "Hello", "Hi")

    # Empty user content
    with pytest.raises(StorageValidationError, match="User message content cannot be empty"):
        repo.add_turn("conv-val-1", "", "Hi")

    with pytest.raises(StorageValidationError, match="User message content cannot be empty"):
        repo.add_turn("conv-val-1", "   ", "Hi")

    # Empty assistant content
    with pytest.raises(StorageValidationError, match="Assistant message content cannot be empty"):
        repo.add_turn("conv-val-1", "Hello", "")

    with pytest.raises(StorageValidationError, match="Assistant message content cannot be empty"):
        repo.add_turn("conv-val-1", "Hello", "   ")

    # Non-existent conversation
    with pytest.raises(ConversationNotFoundError, match="Conversation 'nonexistent' not found"):
        repo.add_turn("nonexistent", "Hello", "Hi")


def test_add_turn_atomic_rollback_on_failure(repo: ConversationRepository) -> None:
    """Verify that failure during assistant insertion rolls back the entire turn atomically."""
    conv = repo.create_conversation(conversation_id="conv-rollback-1")
    initial_updated_at = conv.updated_at

    # Temporarily add a check constraint trigger or simulate error on assistant insert
    with repo._conn:
        repo._conn.execute(
            """
            CREATE TRIGGER fail_assistant_insert
            BEFORE INSERT ON messages
            WHEN NEW.role = 'assistant' AND NEW.content = 'FAIL_TRIGGER'
            BEGIN
                SELECT RAISE(FAIL, 'Simulated assistant insert failure');
            END;
            """
        )

    with pytest.raises(StorageError, match="Simulated assistant insert failure"):
        repo.add_turn(
            conversation_id="conv-rollback-1",
            user_content="Valid user prompt",
            assistant_content="FAIL_TRIGGER",
        )

    # Verify atomic rollback: neither message exists in database
    messages = repo.get_messages("conv-rollback-1")
    assert messages == []

    # Verify conversation updated_at was not changed
    refreshed_conv = repo.get_conversation("conv-rollback-1")
    assert refreshed_conv is not None
    assert refreshed_conv.updated_at == initial_updated_at


def test_resolve_conversation_literal_wildcards(repo: ConversationRepository) -> None:
    """Verify resolve_conversation treats '%' and '_' wildcards literally in prefix matching."""
    # Create conversations with hyphens, underscores, percent signs, and standard UUIDs
    repo.create_conversation(conversation_id="conv_under_alpha", title="Under Alpha")
    repo.create_conversation(conversation_id="conv-hyphen-beta", title="Hyphen Beta")
    repo.create_conversation(conversation_id="100%_complete_gamma", title="Percent Gamma")
    repo.create_conversation(conversation_id="uuid1234-5678-abcd", title="UUID Standard")

    # 1. Prefix with underscore: 'conv_und' should match 'conv_under_alpha' only
    # It must NOT match 'conv-hyphen-beta' (which would happen if '_' was a wildcard)
    res_under = repo.resolve_conversation("conv_und")
    assert res_under is not None
    assert res_under.id == "conv_under_alpha"

    # 2. Prefix with hyphen: 'conv-hyp' should match 'conv-hyphen-beta' only
    res_hyphen = repo.resolve_conversation("conv-hyp")
    assert res_hyphen is not None
    assert res_hyphen.id == "conv-hyphen-beta"

    # 3. Prefix with percent: '100%_' should match '100%_complete_gamma' literally
    res_percent = repo.resolve_conversation("100%_")
    assert res_percent is not None
    assert res_percent.id == "100%_complete_gamma"

    # 4. Underscore-only prefix '____' (4 underscores) must NOT match non-underscore IDs
    # Without escaping, '____' would match 'uuid1234-5678-abcd' or 'conv-hyphen-beta'
    res_wildcard_underscores = repo.resolve_conversation("____")
    assert res_wildcard_underscores is None

    # 5. Ordinary UUID prefix continues to work
    res_uuid = repo.resolve_conversation("uuid123")
    assert res_uuid is not None
    assert res_uuid.id == "uuid1234-5678-abcd"


def test_get_recent_messages_empty_conversation(repo: ConversationRepository) -> None:
    """Verify get_recent_messages returns an empty list for a conversation with no messages."""
    repo.create_conversation(conversation_id="c-empty")
    assert repo.get_recent_messages("c-empty", limit=5) == []


def test_get_recent_messages_fewer_than_limit(repo: ConversationRepository) -> None:
    """Verify conversations with fewer messages than limit return all messages in chronological order."""
    repo.create_conversation(conversation_id="c-fewer")
    m1 = repo.add_message("c-fewer", "user", "Message 1")
    m2 = repo.add_message("c-fewer", "assistant", "Message 2")

    recent = repo.get_recent_messages("c-fewer", limit=5)
    assert len(recent) == 2
    assert [m.id for m in recent] == [m1.id, m2.id]
    assert [m.role for m in recent] == ["user", "assistant"]
    assert [m.content for m in recent] == ["Message 1", "Message 2"]


def test_get_recent_messages_more_than_limit(repo: ConversationRepository) -> None:
    """Verify conversations with more messages than limit return exactly the newest limit in chronological order."""
    repo.create_conversation(conversation_id="c-more")
    messages = [
        repo.add_message("c-more", "user" if i % 2 == 1 else "assistant", f"Turn {i}")
        for i in range(1, 6)
    ]

    # Limit = 3 should return the 3 newest messages (Turns 3, 4, 5) in chronological order
    recent = repo.get_recent_messages("c-more", limit=3)
    assert len(recent) == 3
    assert [m.id for m in recent] == [messages[2].id, messages[3].id, messages[4].id]
    assert [m.content for m in recent] == ["Turn 3", "Turn 4", "Turn 5"]


def test_get_recent_messages_conversation_isolation(repo: ConversationRepository) -> None:
    """Verify messages from another conversation are never returned by get_recent_messages."""
    repo.create_conversation(conversation_id="c-target")
    repo.create_conversation(conversation_id="c-other")

    repo.add_message("c-other", "user", "Other user message")
    repo.add_message("c-other", "assistant", "Other assistant message")
    target_msg = repo.add_message("c-target", "user", "Target message")

    recent = repo.get_recent_messages("c-target", limit=10)
    assert len(recent) == 1
    assert recent[0].id == target_msg.id
    assert recent[0].content == "Target message"
    assert recent[0].conversation_id == "c-target"


def test_get_recent_messages_invalid_limits(repo: ConversationRepository) -> None:
    """Verify non-positive or non-integer limits raise StorageValidationError."""
    repo.create_conversation(conversation_id="c-valid")
    for invalid_limit in (0, -1, -50, True, False, "5", None, 3.14):
        with pytest.raises(StorageValidationError, match="Limit must be a positive integer"):
            repo.get_recent_messages("c-valid", limit=invalid_limit)  # type: ignore[arg-type]


def test_get_recent_messages_nonexistent_and_invalid_conversation(repo: ConversationRepository) -> None:
    """Verify nonexistent ID raises ConversationNotFoundError and invalid ID raises StorageValidationError."""
    with pytest.raises(ConversationNotFoundError, match="not found"):
        repo.get_recent_messages("nonexistent-conv", limit=5)

    for invalid_id in ("", "   ", None, 123):
        with pytest.raises(StorageValidationError, match="conversation_id must be a non-empty string"):
            repo.get_recent_messages(invalid_id, limit=5)  # type: ignore[arg-type]


def test_derive_default_title_whitespace_and_truncation() -> None:
    """Verify derive_default_title normalizes whitespace and cleanly bounds length."""
    # Whitespace normalization
    raw = "   \n\t  How    does   SQLite   \n\n  WAL mode   work?  \t "
    title = derive_default_title(raw)
    assert title == "How does SQLite WAL mode work?"
    assert len(title) <= 32

    # Under 32 characters
    short_prompt = "Hello Amane"
    assert derive_default_title(short_prompt) == "Hello Amane"

    # Exactly 32 characters
    exact_32 = "12345678901234567890123456789012"
    assert len(exact_32) == 32
    assert derive_default_title(exact_32) == exact_32

    # Over 32 characters: truncated to at most 32 chars without trailing whitespace
    long_prompt = "What are the core differences between rollback journals and WAL?"
    truncated = derive_default_title(long_prompt)
    assert len(truncated) <= 32
    assert not truncated.endswith(" ")
    assert truncated == "What are the core differences be"


def test_derive_default_title_unicode_and_emoji() -> None:
    """Verify derive_default_title preserves Unicode, Japanese characters, and emoji."""
    jp_text = "日本語のプログラミング環境について質問があります。"
    jp_title = derive_default_title(jp_text)
    assert len(jp_title) <= 32
    assert "日本語のプログラミング" in jp_title

    emoji_text = "✨ Amane (天音) Windows-native Assistant ✨"
    emoji_title = derive_default_title(emoji_text)
    assert len(emoji_title) <= 32
    assert emoji_title.startswith("✨ Amane (天音)")

    accent_text = "Café résumé et naïve façade"
    assert derive_default_title(accent_text) == "Café résumé et naïve façade"


def test_derive_default_title_edge_cases() -> None:
    """Verify edge cases like empty, whitespace-only, and non-string inputs return empty string."""
    assert derive_default_title("") == ""
    assert derive_default_title("    \t\n  ") == ""
    assert derive_default_title(None) == ""  # type: ignore[arg-type]
    assert derive_default_title(12345) == ""  # type: ignore[arg-type]


def test_add_turn_automatic_title_on_untitled_conversation(repo: ConversationRepository) -> None:
    """Verify add_turn automatically generates a title from the first prompt and does not overwrite it on subsequent turns."""
    conv = repo.create_conversation(conversation_id="conv-auto-title", title=None)
    assert conv.title is None

    # First turn sets title from user prompt
    repo.add_turn(
        conversation_id="conv-auto-title",
        user_content="  How do SQLite write-ahead logs work under the hood?  ",
        assistant_content="WAL mode writes changes to a separate log file before checkpointing.",
    )

    refreshed = repo.get_conversation("conv-auto-title")
    assert refreshed is not None
    assert refreshed.title == "How do SQLite write-ahead logs w"
    assert len(refreshed.title) <= 32

    # Second turn does NOT overwrite the title
    repo.add_turn(
        conversation_id="conv-auto-title",
        user_content="Can you show me an example query?",
        assistant_content="Here is a query: PRAGMA journal_mode=WAL;",
    )

    refreshed_second = repo.get_conversation("conv-auto-title")
    assert refreshed_second is not None
    assert refreshed_second.title == "How do SQLite write-ahead logs w"


def test_add_turn_preserves_explicit_title(repo: ConversationRepository) -> None:
    """Verify add_turn does not overwrite an existing explicit title."""
    conv = repo.create_conversation(conversation_id="conv-explicit-title", title="Database Research")
    assert conv.title == "Database Research"

    repo.add_turn(
        conversation_id="conv-explicit-title",
        user_content="What is SQLite?",
        assistant_content="SQLite is an embedded relational database.",
    )

    refreshed = repo.get_conversation("conv-explicit-title")
    assert refreshed is not None
    assert refreshed.title == "Database Research"


def test_add_turn_atomic_rollback_preserves_title_state(repo: ConversationRepository) -> None:
    """Verify that a failed turn transaction rolls back both messages and any attempted title update atomically."""
    conv = repo.create_conversation(conversation_id="conv-title-rollback", title=None)
    assert conv.title is None

    # Create trigger that forces assistant message insertion to fail
    with repo._conn:
        repo._conn.execute(
            """
            CREATE TRIGGER fail_assistant_title_test
            BEFORE INSERT ON messages
            WHEN NEW.role = 'assistant' AND NEW.content = 'TRIGGER_FAIL'
            BEGIN
                SELECT RAISE(FAIL, 'Simulated failure during turn insertion');
            END;
            """
        )

    with pytest.raises(StorageError, match="Simulated failure during turn insertion"):
        repo.add_turn(
            conversation_id="conv-title-rollback",
            user_content="This prompt should not leave a title behind",
            assistant_content="TRIGGER_FAIL",
        )

    # Verify atomic rollback: title remains None, no messages inserted
    refreshed = repo.get_conversation("conv-title-rollback")
    assert refreshed is not None
    assert refreshed.title is None
    assert repo.get_messages("conv-title-rollback") == []

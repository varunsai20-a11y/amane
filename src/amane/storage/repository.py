"""Conversation and message repository for SQLite persistence."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import re
import sqlite3
import threading
import uuid

VALID_ROLES = frozenset({"user", "assistant", "system"})
VALID_MEMORY_CATEGORIES = frozenset({"profile", "project"})

_last_timestamp: datetime | None = None
_timestamp_lock = threading.Lock()


def _get_utc_now_iso() -> str:
    """Return a strictly monotonic ISO 8601 UTC timestamp string.

    Guarantees that successive calls return strictly advancing timestamps
    even within high-speed sub-millisecond execution loops on Windows.
    """
    global _last_timestamp
    with _timestamp_lock:
        now = datetime.now(timezone.utc)
        if _last_timestamp is not None and now <= _last_timestamp:
            now = _last_timestamp + timedelta(microseconds=1)
        _last_timestamp = now
        return now.isoformat()


def derive_default_title(text: str, max_chars: int = 32) -> str:
    """Derive a concise conversation title from prompt text.

    Collapses repeated whitespace, trims leading/trailing whitespace,
    and truncates cleanly to approximately `max_chars` characters while
    preserving Unicode (including Japanese characters and emoji).

    Args:
        text: Input prompt text string.
        max_chars: Maximum character length for the title (default: 32).

    Returns:
        Cleaned, single-line title string.
    """
    if not isinstance(text, str):
        return ""
    clean = " ".join(text.split()).strip()
    if len(clean) <= max_chars:
        return clean
    return clean[:max_chars].rstrip()



class StorageError(Exception):
    """Base exception for repository and storage errors."""


class StorageValidationError(StorageError, ValueError):
    """Raised when repository input arguments fail validation."""


class ConversationNotFoundError(StorageError):
    """Raised when targeting a conversation that does not exist."""


class AmbiguousConversationIdError(StorageError):
    """Raised when an identifier matches multiple conversations."""


class MemoryNotFoundError(StorageError):
    """Raised when targeting a memory record that does not exist."""


@dataclass(frozen=True)
class Conversation:
    """Domain model representing a conversation session."""

    id: str
    title: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ConversationSummary:
    """Domain model representing a conversation summary with message count."""

    id: str
    title: str | None
    created_at: str
    updated_at: str
    message_count: int


@dataclass(frozen=True)
class Message:
    """Domain model representing an individual message in a conversation."""

    id: int
    conversation_id: str
    role: str
    content: str
    created_at: str


@dataclass(frozen=True)
class HistoryExcerpt:
    """A bounded text excerpt and its source message."""

    message_id: int
    role: str
    text: str


@dataclass(frozen=True)
class Memory:
    """Domain model representing a stored long-term memory."""

    id: int
    category: str
    content: str
    created_at: str
    updated_at: str


class MemoryRepository:
    """Repository for managing memory persistence in SQLite.

    Connection ownership:
        By default, MemoryRepository borrows an existing SQLite connection
        managed by the caller (own_connection=False). In this mode, close()
        is a safe no-op to avoid closing caller-owned resources.
        If own_connection=True, close() will close the underlying connection.
    """

    def __init__(
        self,
        connection: sqlite3.Connection,
        *,
        own_connection: bool = False,
    ) -> None:
        self._conn = connection
        self._own_connection = own_connection
        self._closed = False

    def create_memory(self, category: str, content: str) -> Memory:
        """Create and store a new long-term memory.

        Args:
            category: Exactly 'profile' or 'project'.
            content: Non-empty memory text content.

        Returns:
            Created Memory domain object with assigned ID and timestamps.

        Raises:
            StorageValidationError: If category is invalid or content is empty.
            StorageError: If insertion into database fails.
        """
        self._ensure_open()

        if not isinstance(category, str) or category.strip() not in VALID_MEMORY_CATEGORIES:
            raise StorageValidationError(
                f"Invalid memory category {category!r}. Must be one of: {sorted(VALID_MEMORY_CATEGORIES)}."
            )
        clean_cat = category.strip()

        if not isinstance(content, str) or not content.strip():
            raise StorageValidationError("Memory content cannot be empty.")
        clean_content = content.strip()

        now = _get_utc_now_iso()

        try:
            with self._conn:
                cursor = self._conn.cursor()
                cursor.execute(
                    "INSERT INTO memories (category, content, created_at, updated_at) VALUES (?, ?, ?, ?);",
                    (clean_cat, clean_content, now, now),
                )
                mem_id = cursor.lastrowid
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to create memory for category '{clean_cat}': {exc}") from exc

        return Memory(
            id=mem_id,
            category=clean_cat,
            content=clean_content,
            created_at=now,
            updated_at=now,
        )

    def get_memory(self, memory_id: int) -> Memory | None:
        """Retrieve a memory by its ID.

        Args:
            memory_id: Positive integer ID of the memory.

        Returns:
            Memory domain object if found, otherwise None.

        Raises:
            StorageError: If database read operation fails.
        """
        self._ensure_open()

        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= 0:
            return None

        try:
            cursor = self._conn.execute(
                "SELECT id, category, content, created_at, updated_at FROM memories WHERE id = ?;",
                (memory_id,),
            )
            row = cursor.fetchone()
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to retrieve memory with ID {memory_id}: {exc}") from exc

        if row is None:
            return None

        return Memory(
            id=row["id"],
            category=row["category"],
            content=row["content"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def update_memory(
        self,
        memory_id: int,
        content: str | None = None,
        category: str | None = None,
    ) -> Memory:
        """Update an existing memory's content or category.

        Args:
            memory_id: Positive integer ID of the memory to update.
            content: Optional new non-empty content string.
            category: Optional new category ('profile' or 'project').

        Returns:
            Updated Memory domain object with refreshed updated_at timestamp.

        Raises:
            StorageValidationError: If ID, content, or category fail validation.
            MemoryNotFoundError: If the specified memory does not exist.
            StorageError: If database update operation fails.
        """
        self._ensure_open()

        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= 0:
            raise StorageValidationError(f"memory_id must be a positive integer, got {memory_id!r}.")

        if content is None and category is None:
            raise StorageValidationError("At least one of content or category must be provided for update.")

        clean_category: str | None = None
        if category is not None:
            if not isinstance(category, str) or category.strip() not in VALID_MEMORY_CATEGORIES:
                raise StorageValidationError(
                    f"Invalid memory category {category!r}. Must be one of: {sorted(VALID_MEMORY_CATEGORIES)}."
                )
            clean_category = category.strip()

        clean_content: str | None = None
        if content is not None:
            if not isinstance(content, str) or not content.strip():
                raise StorageValidationError("Memory content cannot be empty.")
            clean_content = content.strip()

        existing = self.get_memory(memory_id)
        if existing is None:
            raise MemoryNotFoundError(f"Memory with ID {memory_id} not found.")

        target_cat = clean_category if clean_category is not None else existing.category
        target_content = clean_content if clean_content is not None else existing.content
        now = _get_utc_now_iso()

        try:
            with self._conn:
                self._conn.execute(
                    "UPDATE memories SET category = ?, content = ?, updated_at = ? WHERE id = ?;",
                    (target_cat, target_content, now, memory_id),
                )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to update memory with ID {memory_id}: {exc}") from exc

        return Memory(
            id=memory_id,
            category=target_cat,
            content=target_content,
            created_at=existing.created_at,
            updated_at=now,
        )

    def delete_memory(self, memory_id: int) -> None:
        """Delete a memory by its ID.

        Args:
            memory_id: Positive integer ID of the memory to delete.

        Raises:
            StorageValidationError: If memory_id is not a positive integer.
            MemoryNotFoundError: If the memory does not exist.
            StorageError: If database operation fails.
        """
        self._ensure_open()

        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= 0:
            raise StorageValidationError(f"memory_id must be a positive integer, got {memory_id!r}.")

        try:
            with self._conn:
                cursor = self._conn.cursor()
                cursor.execute("DELETE FROM memories WHERE id = ?;", (memory_id,))
                if cursor.rowcount == 0:
                    raise MemoryNotFoundError(f"Memory with ID {memory_id} not found.")
        except MemoryNotFoundError:
            raise
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to delete memory with ID {memory_id}: {exc}") from exc

    def list_memories(
        self,
        category: str | None = None,
        limit: int | None = None,
    ) -> list[Memory]:
        """List stored memories, optionally filtered by category and bounded by limit.

        Args:
            category: Optional category filter ('profile' or 'project').
            limit: Optional positive integer limit.

        Returns:
            List of Memory domain objects ordered by ID ascending.

        Raises:
            StorageValidationError: If category or limit fail validation.
            StorageError: If database query fails.
        """
        self._ensure_open()

        clean_cat: str | None = None
        if category is not None:
            if not isinstance(category, str) or category.strip() not in VALID_MEMORY_CATEGORIES:
                raise StorageValidationError(
                    f"Invalid memory category {category!r}. Must be one of: {sorted(VALID_MEMORY_CATEGORIES)}."
                )
            clean_cat = category.strip()

        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
                raise StorageValidationError(f"Limit must be a positive integer, got {limit!r}.")

        query = "SELECT id, category, content, created_at, updated_at FROM memories"
        params: list[object] = []
        if clean_cat is not None:
            query += " WHERE category = ?"
            params.append(clean_cat)
        query += " ORDER BY id ASC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        try:
            cursor = self._conn.execute(query, params)
            rows = cursor.fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to list memories: {exc}") from exc

        return [
            Memory(
                id=row["id"],
                category=row["category"],
                content=row["content"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def retrieve_memories(self, limit: int = 5) -> list[Memory]:
        """Retrieve up to `limit` active memories ordered deterministically by updated_at descending, id descending.

        Args:
            limit: Maximum number of memories to retrieve (must be positive integer).

        Returns:
            List of Memory domain objects in recency order.

        Raises:
            StorageValidationError: If limit is not a positive integer.
            StorageError: If database query fails.
        """
        self._ensure_open()

        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise StorageValidationError(f"Limit must be a positive integer, got {limit!r}.")

        try:
            cursor = self._conn.execute(
                "SELECT id, category, content, created_at, updated_at FROM memories ORDER BY updated_at DESC, id DESC LIMIT ?;",
                (limit,),
            )
            rows = cursor.fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to retrieve active memories: {exc}") from exc

        return [
            Memory(
                id=row["id"],
                category=row["category"],
                content=row["content"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def close(self) -> None:
        """Close connection if owned by this repository instance."""
        if not self._closed:
            if self._own_connection:
                self._conn.close()
            self._closed = True

    def __enter__(self) -> "MemoryRepository":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _ensure_open(self) -> None:
        """Ensure the repository has not been closed if owning connection."""
        if self._closed and self._own_connection:
            raise StorageError("Cannot operate on a closed repository.")


class ConversationRepository(MemoryRepository):
    """Repository for managing conversation, message, and memory persistence in SQLite.

    Connection ownership:
        By default, ConversationRepository borrows an existing SQLite connection
        managed by the caller (own_connection=False). In this mode, close()
        is a safe no-op to avoid closing caller-owned resources.
        If own_connection=True, close() will close the underlying connection.
    """

    def __init__(
        self,
        connection: sqlite3.Connection,
        *,
        own_connection: bool = False,
    ) -> None:
        super().__init__(connection, own_connection=own_connection)

    def create_conversation(
        self,
        conversation_id: str | None = None,
        title: str | None = None,
    ) -> Conversation:
        """Create and store a new conversation.

        Args:
            conversation_id: Optional string ID. If None, a UUID4 string is generated.
            title: Optional title string for the conversation.

        Returns:
            Created Conversation domain object.

        Raises:
            StorageValidationError: If conversation_id is an invalid string.
            StorageError: If insertion fails or conversation ID already exists.
        """
        self._ensure_open()

        if conversation_id is None:
            conv_id = str(uuid.uuid4())
        else:
            if not isinstance(conversation_id, str) or not conversation_id.strip():
                raise StorageValidationError("conversation_id must be a non-empty string.")
            conv_id = conversation_id.strip()

        clean_title = title.strip() if isinstance(title, str) and title.strip() else (title if title is None else "")
        if clean_title == "":
            clean_title = None

        now = _get_utc_now_iso()

        try:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?);",
                    (conv_id, clean_title, now, now),
                )
        except sqlite3.IntegrityError as exc:
            raise StorageError(f"Conversation with ID '{conv_id}' already exists.") from exc
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to create conversation '{conv_id}': {exc}") from exc

        return Conversation(
            id=conv_id,
            title=clean_title,
            created_at=now,
            updated_at=now,
        )

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        """Retrieve a conversation by its ID.

        Args:
            conversation_id: Unique string ID of the conversation.

        Returns:
            Conversation domain object if found, otherwise None.

        Raises:
            StorageError: If database read operation fails.
        """
        self._ensure_open()

        if not isinstance(conversation_id, str) or not conversation_id.strip():
            return None

        try:
            cursor = self._conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?;",
                (conversation_id.strip(),),
            )
            row = cursor.fetchone()
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to retrieve conversation '{conversation_id}': {exc}") from exc

        if row is None:
            return None

        return Conversation(
            id=row["id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_conversations(self, limit: int = 50) -> list[Conversation]:
        """List conversations ordered by most recently updated.

        Args:
            limit: Maximum number of conversations to return. Must be a positive integer.

        Returns:
            List of Conversation objects ordered by updated_at descending.

        Raises:
            StorageValidationError: If limit is not a positive integer.
            StorageError: If database query fails.
        """
        self._ensure_open()

        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise StorageValidationError(f"Limit must be a positive integer, got {limit!r}.")

        try:
            cursor = self._conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations ORDER BY updated_at DESC, id DESC LIMIT ?;",
                (limit,),
            )
            rows = cursor.fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to list conversations: {exc}") from exc

        return [
            Conversation(
                id=row["id"],
                title=row["title"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def update_conversation_title(
        self,
        conversation_id: str,
        title: str,
    ) -> Conversation:
        """Update the title of an existing conversation.

        Args:
            conversation_id: Unique string ID of the conversation.
            title: Non-empty string title.

        Returns:
            Updated Conversation domain object.

        Raises:
            StorageValidationError: If conversation_id is invalid or title is empty/whitespace.
            ConversationNotFoundError: If the conversation does not exist.
            StorageError: If database update fails.
        """
        self._ensure_open()

        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise StorageValidationError("conversation_id must be a non-empty string.")
        clean_id = conversation_id.strip()

        if not isinstance(title, str) or not title.strip():
            raise StorageValidationError("Conversation title cannot be empty.")
        clean_title = title.strip()

        now = _get_utc_now_iso()

        try:
            with self._conn:
                cursor = self._conn.cursor()
                cursor.execute(
                    "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?;",
                    (clean_title, now, clean_id),
                )
                if cursor.rowcount == 0:
                    raise ConversationNotFoundError(f"Conversation with ID '{clean_id}' not found.")
        except ConversationNotFoundError:
            raise
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to update title for conversation '{clean_id}': {exc}") from exc

        conv = self.get_conversation(clean_id)
        if conv is None:
            raise ConversationNotFoundError(f"Conversation with ID '{clean_id}' not found.")
        return conv

    def list_conversation_summaries(
        self,
        limit: int = 20,
        offset: int = 0,
    ) -> list[ConversationSummary]:
        """List recent conversations with message counts and timestamps.

        Args:
            limit: Maximum number of conversations to return (must be positive integer).
            offset: Number of conversations to skip (must be non-negative integer).

        Returns:
            List of ConversationSummary domain objects ordered by updated_at descending.

        Raises:
            StorageValidationError: If limit or offset fail validation.
            StorageError: If database query fails.
        """
        self._ensure_open()

        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise StorageValidationError(f"Limit must be a positive integer, got {limit!r}.")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise StorageValidationError(f"Offset must be a non-negative integer, got {offset!r}.")

        query = """
            SELECT c.id, c.title, c.created_at, c.updated_at,
                   (SELECT COUNT(m.id) FROM messages m WHERE m.conversation_id = c.id) AS message_count
            FROM conversations c
            ORDER BY c.updated_at DESC, c.id DESC
            LIMIT ? OFFSET ?;
        """
        try:
            cursor = self._conn.execute(query, (limit, offset))
            rows = cursor.fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to list conversation summaries: {exc}") from exc

        return [
            ConversationSummary(
                id=row["id"],
                title=row["title"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                message_count=int(row["message_count"]),
            )
            for row in rows
        ]

    def resolve_conversation(self, identifier: str) -> Conversation | None:
        """Resolve a conversation by exact ID or unambiguous prefix (>= 4 chars).

        Args:
            identifier: Full UUID string or prefix string (at least 4 characters).

        Returns:
            Conversation domain object if exactly one match is found, None if no matches.

        Raises:
            StorageValidationError: If identifier is empty or not a string.
            AmbiguousConversationIdError: If identifier prefix matches more than one conversation.
            StorageError: If database query fails.
        """
        self._ensure_open()

        if not isinstance(identifier, str) or not identifier.strip():
            raise StorageValidationError("Identifier must be a non-empty string.")
        clean_id = identifier.strip()

        # 1. Try exact match first
        exact_match = self.get_conversation(clean_id)
        if exact_match is not None:
            return exact_match

        # 2. Try prefix match if prefix is at least 4 characters
        if len(clean_id) < 4:
            return None

        # Escape LIKE wildcards so '%' and '_' in clean_id are treated literally
        escaped_prefix = clean_id.replace("/", "//").replace("%", "/%").replace("_", "/_")

        try:
            cursor = self._conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations "
                "WHERE id LIKE (? || '%') ESCAPE '/' ORDER BY updated_at DESC, id DESC;",
                (escaped_prefix,),
            )
            rows = cursor.fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to resolve conversation '{clean_id}': {exc}") from exc

        if len(rows) == 0:
            return None
        if len(rows) == 1:
            row = rows[0]
            return Conversation(
                id=row["id"],
                title=row["title"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )

        matching_ids = [row["id"] for row in rows]
        raise AmbiguousConversationIdError(
            f"Ambiguous conversation identifier '{clean_id}' matches {len(rows)} conversations: {matching_ids}"
        )

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
    ) -> Message:
        """Add a message to a conversation and update conversation updated_at in one transaction.

        Args:
            conversation_id: ID of the existing conversation.
            role: One of 'user', 'assistant', or 'system'.
            content: Non-empty text content of the message.

        Returns:
            Created Message domain object with assigned ID.

        Raises:
            StorageValidationError: If role or content fails validation.
            ConversationNotFoundError: If the specified conversation does not exist.
            StorageError: If database insertion or transaction fails.
        """
        self._ensure_open()

        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise StorageValidationError("conversation_id must be a non-empty string.")

        clean_conv_id = conversation_id.strip()

        if not isinstance(role, str) or role not in VALID_ROLES:
            raise StorageValidationError(
                f"Invalid role {role!r}. Role must be one of: {sorted(VALID_ROLES)}."
            )

        if not isinstance(content, str) or not content.strip():
            raise StorageValidationError("Message content cannot be empty.")

        now = _get_utc_now_iso()

        try:
            with self._conn:
                cursor = self._conn.cursor()
                cursor.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?;",
                    (now, clean_conv_id),
                )
                if cursor.rowcount == 0:
                    raise ConversationNotFoundError(
                        f"Conversation '{clean_conv_id}' not found."
                    )

                cursor.execute(
                    "INSERT INTO messages (conversation_id, role, content, created_at) "
                    "VALUES (?, ?, ?, ?);",
                    (clean_conv_id, role, content, now),
                )
                msg_id = cursor.lastrowid
        except (StorageValidationError, ConversationNotFoundError):
            raise
        except sqlite3.IntegrityError as exc:
            raise StorageError(
                f"Integrity error adding message to conversation '{clean_conv_id}': {exc}"
            ) from exc
        except sqlite3.Error as exc:
            raise StorageError(
                f"Failed to add message to conversation '{clean_conv_id}': {exc}"
            ) from exc

        return Message(
            id=msg_id,
            conversation_id=clean_conv_id,
            role=role,
            content=content,
            created_at=now,
        )

    def add_turn(
        self,
        conversation_id: str,
        user_content: str,
        assistant_content: str,
    ) -> tuple[Message, Message]:
        """Atomically persist a user message and assistant reply turn in a single transaction.

        Args:
            conversation_id: ID of the existing conversation.
            user_content: Non-empty user prompt text.
            assistant_content: Non-empty assistant response text.

        Returns:
            Tuple of (user Message, assistant Message) domain objects.

        Raises:
            StorageValidationError: If validation fails.
            ConversationNotFoundError: If the conversation does not exist.
            StorageError: If database insertion or transaction fails.
        """
        self._ensure_open()

        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise StorageValidationError("conversation_id must be a non-empty string.")
        clean_conv_id = conversation_id.strip()

        if not isinstance(user_content, str) or not user_content.strip():
            raise StorageValidationError("User message content cannot be empty.")

        if not isinstance(assistant_content, str) or not assistant_content.strip():
            raise StorageValidationError("Assistant message content cannot be empty.")

        now_user = _get_utc_now_iso()
        now_asst = _get_utc_now_iso()

        try:
            with self._conn:
                cursor = self._conn.cursor()
                cursor.execute(
                    "SELECT title FROM conversations WHERE id = ?;",
                    (clean_conv_id,),
                )
                row = cursor.fetchone()
                if row is None:
                    raise ConversationNotFoundError(
                        f"Conversation '{clean_conv_id}' not found."
                    )

                current_title = row["title"]
                if current_title is None or (isinstance(current_title, str) and not current_title.strip()):
                    derived_title = derive_default_title(user_content)
                    cursor.execute(
                        "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?;",
                        (derived_title, now_asst, clean_conv_id),
                    )
                else:
                    cursor.execute(
                        "UPDATE conversations SET updated_at = ? WHERE id = ?;",
                        (now_asst, clean_conv_id),
                    )

                cursor.execute(
                    "INSERT INTO messages (conversation_id, role, content, created_at) "
                    "VALUES (?, ?, ?, ?);",
                    (clean_conv_id, "user", user_content, now_user),
                )
                user_msg_id = cursor.lastrowid

                cursor.execute(
                    "INSERT INTO messages (conversation_id, role, content, created_at) "
                    "VALUES (?, ?, ?, ?);",
                    (clean_conv_id, "assistant", assistant_content, now_asst),
                )
                asst_msg_id = cursor.lastrowid
        except (StorageValidationError, ConversationNotFoundError):
            raise
        except sqlite3.IntegrityError as exc:
            raise StorageError(
                f"Integrity error adding turn to conversation '{clean_conv_id}': {exc}"
            ) from exc
        except sqlite3.Error as exc:
            raise StorageError(
                f"Failed to add turn to conversation '{clean_conv_id}': {exc}"
            ) from exc

        return (
            Message(
                id=user_msg_id,
                conversation_id=clean_conv_id,
                role="user",
                content=user_content,
                created_at=now_user,
            ),
            Message(
                id=asst_msg_id,
                conversation_id=clean_conv_id,
                role="assistant",
                content=assistant_content,
                created_at=now_asst,
            ),
        )

    def get_messages(self, conversation_id: str) -> list[Message]:
        """Retrieve all messages for a conversation ordered by message ID.

        Args:
            conversation_id: ID of the existing conversation.

        Returns:
            List of Message domain objects in chronological insertion order.

        Raises:
            ConversationNotFoundError: If the conversation does not exist.
            StorageValidationError: If conversation_id is not a valid non-empty string.
            StorageError: If database query fails.
        """
        self._ensure_open()

        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise StorageValidationError("conversation_id must be a non-empty string.")

        clean_conv_id = conversation_id.strip()

        # Consistent behavior: verify conversation exists first
        if self.get_conversation(clean_conv_id) is None:
            raise ConversationNotFoundError(
                f"Conversation '{clean_conv_id}' not found."
            )

        try:
            cursor = self._conn.execute(
                "SELECT id, conversation_id, role, content, created_at "
                "FROM messages WHERE conversation_id = ? ORDER BY id ASC;",
                (clean_conv_id,),
            )
            rows = cursor.fetchall()
        except sqlite3.Error as exc:
            raise StorageError(
                f"Failed to retrieve messages for conversation '{clean_conv_id}': {exc}"
            ) from exc

        return [
            Message(
                id=row["id"],
                conversation_id=row["conversation_id"],
                role=row["role"],
                content=row["content"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def get_recent_messages(self, conversation_id: str, limit: int) -> list[Message]:
        """Retrieve up to `limit` most recent messages for a conversation in chronological order.

        Queries newest messages using descending ID order with SQL LIMIT,
        then reverses them to return in chronological insertion order.

        Args:
            conversation_id: ID of the existing conversation.
            limit: Maximum number of recent messages to return (must be positive integer).

        Returns:
            List of Message domain objects in chronological order (oldest to newest).

        Raises:
            ConversationNotFoundError: If the conversation does not exist.
            StorageValidationError: If conversation_id or limit fails validation.
            StorageError: If database query fails.
        """
        self._ensure_open()

        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise StorageValidationError("conversation_id must be a non-empty string.")

        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise StorageValidationError(f"Limit must be a positive integer, got {limit!r}.")

        clean_conv_id = conversation_id.strip()

        # Consistent behavior: verify conversation exists first
        if self.get_conversation(clean_conv_id) is None:
            raise ConversationNotFoundError(
                f"Conversation '{clean_conv_id}' not found."
            )

        try:
            cursor = self._conn.execute(
                "SELECT id, conversation_id, role, content, created_at "
                "FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?;",
                (clean_conv_id, limit),
            )
            rows = cursor.fetchall()
        except sqlite3.Error as exc:
            raise StorageError(
                f"Failed to retrieve recent messages for conversation '{clean_conv_id}': {exc}"
            ) from exc

        return [
            Message(
                id=row["id"],
                conversation_id=row["conversation_id"],
                role=row["role"],
                content=row["content"],
                created_at=row["created_at"],
            )
            for row in reversed(rows)
        ]

    def search_recent_history(self, conversation_id: str, query: str) -> list[HistoryExcerpt]:
        """Search a selected conversation locally, within 500 recent user/assistant messages."""
        self._ensure_open()
        term = query.strip()
        if not 1 <= len(term) <= 120:
            raise StorageValidationError("Search text must contain between 1 and 120 characters.")
        pattern = re.compile(re.escape(term), re.IGNORECASE)
        try:
            rows = self._conn.execute(
                "SELECT id, role, substr(content, 1, 8192) AS excerpt_source FROM messages "
                "WHERE conversation_id = ? AND role IN ('user', 'assistant') "
                "ORDER BY created_at DESC, id DESC LIMIT 500",
                (conversation_id,),
            )
            results = []
            for row in rows:
                content = row["excerpt_source"]
                match = pattern.search(content)
                if match:
                    start, end = max(0, match.start() - 60), min(len(content), match.end() + 100)
                    excerpt = ("…" if start else "") + content[start:end] + ("…" if end < len(content) else "")
                    results.append(HistoryExcerpt(row["id"], row["role"], excerpt))
                    if len(results) == 10:
                        break
            return results
        except sqlite3.Error as exc:
            raise StorageError("Could not search the selected conversation.") from exc

    def close(self) -> None:
        """Close connection if owned by this repository instance."""
        if not self._closed:
            if self._own_connection:
                self._conn.close()
            self._closed = True

    def __enter__(self) -> "ConversationRepository":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _ensure_open(self) -> None:
        """Ensure the repository has not been closed if owning connection."""
        if self._closed and self._own_connection:
            raise StorageError("Cannot operate on a closed repository.")

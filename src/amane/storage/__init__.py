"""SQLite storage foundation for Amane."""

from amane.storage.db import (
    SCHEMA_SQL,
    connect_db,
    get_connection,
    get_default_db_path,
    init_db,
)
from amane.storage.repository import (
    VALID_MEMORY_CATEGORIES,
    VALID_ROLES,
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
    derive_default_title,
)

__all__ = [
    "SCHEMA_SQL",
    "AmbiguousConversationIdError",
    "Conversation",
    "ConversationNotFoundError",
    "ConversationRepository",
    "ConversationSummary",
    "Memory",
    "MemoryNotFoundError",
    "MemoryRepository",
    "Message",
    "StorageError",
    "StorageValidationError",
    "VALID_MEMORY_CATEGORIES",
    "VALID_ROLES",
    "connect_db",
    "derive_default_title",
    "get_connection",
    "get_default_db_path",
    "init_db",
]

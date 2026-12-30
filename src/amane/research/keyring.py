"""Search provider credentials scoped to the current Amane configuration root."""

import hashlib
import os
import sys

from amane.paths import config_dir

PROVIDERS = ("tavily", "endless")


class SearchKeyringError(RuntimeError):
    pass


def search_key(provider: str, *, store: str | None = None) -> str | None:
    if provider not in PROVIDERS:
        raise ValueError("Unknown search provider.")
    if sys.platform != "linux":
        if store is not None:
            raise SearchKeyringError("Use the process environment for search credentials on this platform.")
        return None

    try:
        import secretstorage
        from secretstorage.collection import get_collection_by_alias

        scope = hashlib.sha256(os.fsencode(config_dir().resolve())).hexdigest()
        attributes = {"application": "amane", "purpose": "search", "provider": provider, "profile": scope}
        with secretstorage.dbus_init() as connection:
            collection = get_collection_by_alias(connection, "default")
            collection.ensure_not_locked()
            items = list(collection.search_items(attributes))
            if len(items) > 1:
                raise SearchKeyringError("The keyring has duplicate entries for this provider.")
            if store is not None:
                if len(store) > 512 or not store or not store.isascii() or any(c.isspace() for c in store):
                    raise SearchKeyringError("Enter a nonempty API key without spaces.")
                collection.create_item(
                    f"Amane {provider.title()} API key", attributes, store.encode(), replace=True,
                )
                return None
            return items[0].get_secret().decode("utf-8") if items else None
    except SearchKeyringError:
        raise
    except Exception:
        raise SearchKeyringError("Unlock the KDE wallet or default Secret Service collection.") from None

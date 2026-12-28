"""Browser routing policy for approved public retrieval and assisted sessions."""

from dataclasses import dataclass
from enum import Enum


class BrowserRoute(str, Enum):
    HTTP = "http"
    OBSCURA = "obscura"
    CHROMIUM = "chromium"


@dataclass(frozen=True)
class BrowserNeed:
    structured_api: bool = False
    javascript: bool = False
    authenticated: bool = False
    interactive: bool = False
    upload: bool = False


class UnsupportedDocument(RuntimeError):
    """A permitted route lacks a required feature or cannot read this format."""


class BrowserUnavailable(RuntimeError):
    """The chosen browser dependency has not been configured."""


def candidate_routes(need: BrowserNeed, *, obscura_enabled=False):
    """Keep credentialed or interactive work in the existing assisted browser."""
    if need.authenticated or need.interactive or need.upload:
        return (BrowserRoute.CHROMIUM,)
    if need.structured_api or not need.javascript:
        return (BrowserRoute.HTTP,)
    if obscura_enabled:
        return (BrowserRoute.OBSCURA, BrowserRoute.CHROMIUM)
    return (BrowserRoute.CHROMIUM,)


async def dispatch_browser(need, adapters, *, obscura_enabled=False):
    """Dispatch approved adapters. Denial, auth failures and network errors propagate."""
    for route in candidate_routes(need, obscura_enabled=obscura_enabled):
        adapter = adapters.get(route)
        if adapter is None:
            continue
        try:
            return route, await adapter()
        except (UnsupportedDocument, BrowserUnavailable):
            continue
    raise BrowserUnavailable("No configured browser route supports this request.")

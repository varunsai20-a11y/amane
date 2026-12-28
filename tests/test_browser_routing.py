import asyncio

import pytest

from amane.browser.routing import BrowserNeed, BrowserRoute, UnsupportedDocument, candidate_routes, dispatch_browser


def test_public_api_and_sensitive_form_routes():
    assert candidate_routes(BrowserNeed(structured_api=True), obscura_enabled=True) == (BrowserRoute.HTTP,)
    assert candidate_routes(BrowserNeed(javascript=True, upload=True), obscura_enabled=True) == (BrowserRoute.CHROMIUM,)
    assert candidate_routes(BrowserNeed(javascript=True)) == (BrowserRoute.CHROMIUM,)


def test_browser_fallback_only_for_unsupported_document():
    async def unsupported():
        raise UnsupportedDocument()

    async def denied():
        raise PermissionError("Site denied access.")

    async def chromium():
        return "public text"

    needs = BrowserNeed(javascript=True)
    adapters = {BrowserRoute.OBSCURA: unsupported, BrowserRoute.CHROMIUM: chromium}
    assert asyncio.run(dispatch_browser(needs, adapters, obscura_enabled=True)) == (BrowserRoute.CHROMIUM, "public text")
    adapters[BrowserRoute.OBSCURA] = denied
    with pytest.raises(PermissionError):
        asyncio.run(dispatch_browser(needs, adapters, obscura_enabled=True))


def test_optional_public_reader_requires_configured_host_and_dynamic_binary(monkeypatch):
    from amane.browser.public_document import read_public_document
    from amane.browser.routing import BrowserUnavailable
    from amane.discovery.base import DiscoverySecurityError

    monkeypatch.delenv("AMANE_PUBLIC_WEB_HOSTS", raising=False)
    with pytest.raises(BrowserUnavailable):
        asyncio.run(read_public_document("https://example.com/"))
    monkeypatch.setenv("AMANE_PUBLIC_WEB_HOSTS", "example.com")
    monkeypatch.delenv("AMANE_OBSCURA_EXECUTABLE", raising=False)
    with pytest.raises(DiscoverySecurityError):
        asyncio.run(read_public_document("https://elsewhere.example/"))
    with pytest.raises(BrowserUnavailable):
        asyncio.run(read_public_document("https://example.com/", javascript=True))

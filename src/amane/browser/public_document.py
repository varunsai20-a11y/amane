"""Explicit public page reading without credentials, storage or model submission."""

import asyncio
from html.parser import HTMLParser
import os
from pathlib import Path

from amane.browser.routing import BrowserNeed, BrowserRoute, BrowserUnavailable, dispatch_browser
from amane.discovery.network import SafeHttpClient, validate_target_url


class PageText(HTMLParser):
    hidden = {"script", "style", "template", "noscript"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self.ignored = []

    def handle_starttag(self, tag, attrs):
        if tag in self.hidden:
            self.ignored.append(tag)

    def handle_endtag(self, tag):
        if self.ignored and self.ignored[-1] == tag:
            self.ignored.pop()

    def handle_data(self, text):
        if not self.ignored:
            self.parts.append(text)


async def http_page_text(url, hosts):
    client = SafeHttpClient(max_response_bytes=1024 * 1024)
    raw = await asyncio.to_thread(client.get_raw, url, hosts, {
        "Accept": "text/html, text/plain;q=0.9",
        "Accept-Encoding": "identity",
    })
    parser = PageText()
    parser.feed(raw.decode("utf-8", errors="replace"))
    return " ".join(parser.parts)


async def read_public_document(url: str, *, javascript: bool = False):
    hosts = {host.strip().lower() for host in os.environ.get("AMANE_PUBLIC_WEB_HOSTS", "").split(";")
             if host.strip()}
    if not hosts:
        raise BrowserUnavailable("Public page reading requires an explicit AMANE_PUBLIC_WEB_HOSTS allowlist.")
    target = validate_target_url(url, hosts, allow_dns_resolution=False)
    if target.port not in (None, 443):
        raise ValueError("Public pages must use the standard HTTPS port.")
    executable = os.environ.get("AMANE_OBSCURA_EXECUTABLE")
    adapters = {BrowserRoute.HTTP: lambda: http_page_text(target.geturl(), hosts)}
    if javascript:
        if not executable:
            raise BrowserUnavailable("JavaScript page reading requires an explicit AMANE_OBSCURA_EXECUTABLE.")
        from amane.browser.obscura import ObscuraTextReader

        reader = ObscuraTextReader(Path(executable), hosts)
        adapters[BrowserRoute.OBSCURA] = lambda: reader.fetch(target.geturl())
    route, text = await dispatch_browser(BrowserNeed(javascript=javascript), adapters,
                                         obscura_enabled=bool(executable))
    return route, " ".join(text.split())[:10000]

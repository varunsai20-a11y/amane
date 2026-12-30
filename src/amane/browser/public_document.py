"""Explicit public page reading without credentials, storage or model submission."""

import asyncio
from html.parser import HTMLParser
from pathlib import Path

from amane.browser.configuration import BrowserConfiguration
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


async def public_html(url, hosts):
    client = SafeHttpClient(max_response_bytes=1024 * 1024)
    return await asyncio.to_thread(client.get_raw, url, hosts, {
        "Accept": "text/html, text/plain;q=0.9",
        "Accept-Encoding": "identity",
    })


async def http_page_text(url, hosts):
    raw = await public_html(url, hosts)
    parser = PageText()
    parser.feed(raw.decode("utf-8", errors="replace"))
    return " ".join(parser.parts)


async def chromium_page_text(url, hosts, executable):
    """Render only the approved HTTP response in an offline Chromium context."""
    from amane.browser.linux_session import LinuxBrowserSession

    try:
        async with asyncio.timeout(15):
            raw = await public_html(url, hosts)
            async with LinuxBrowserSession(executable or None, headless=True,
                                           block_service_workers=True, offline=True) as page:
                await page.context.route("**/*", lambda route: route.abort())
                await page.set_content(raw.decode("utf-8", errors="replace"), wait_until="domcontentloaded")
                return await page.locator("body").inner_text(timeout=4000)
    except TimeoutError:
        raise BrowserUnavailable("Offline Chromium did not complete before its deadline.") from None
    except (ImportError, OSError) as exc:
        raise BrowserUnavailable("The installed Chromium runtime could not start.") from exc


async def read_public_document(url: str, *, javascript: bool = False, chromium: bool = False):
    config = BrowserConfiguration.load().effective()
    hosts = config.hosts
    if not hosts:
        raise BrowserUnavailable("Set allowed public hosts in Browser and Search Settings.")
    target = validate_target_url(url, hosts, allow_dns_resolution=False)
    if target.port not in (None, 443):
        raise ValueError("Public pages must use the standard HTTPS port.")
    url = target.geturl()
    if chromium:
        return BrowserRoute.CHROMIUM, " ".join((await chromium_page_text(url, hosts, config.chromium)).split())[:10000]
    obscura_ready = config.available(config.obscura)
    adapters = {
        BrowserRoute.HTTP: lambda: http_page_text(url, hosts),
        BrowserRoute.CHROMIUM: lambda: chromium_page_text(url, hosts, config.chromium),
    }
    if javascript and obscura_ready:
        from amane.browser.obscura import ObscuraTextReader

        reader = ObscuraTextReader(Path(config.obscura), hosts)
        adapters[BrowserRoute.OBSCURA] = lambda: reader.fetch(url)
    route, text = await dispatch_browser(BrowserNeed(javascript=javascript), adapters,
                                         obscura_enabled=obscura_ready)
    return route, " ".join(text.split())[:10000]

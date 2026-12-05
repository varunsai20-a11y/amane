"""Linux Playwright sessions with a private, disposable Chromium profile."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from tempfile import TemporaryDirectory


class LinuxBrowserSession:
    def __init__(self, browser_path: str | None = None):
        self.browser_path = browser_path
        self._resources: AsyncExitStack | None = None

    async def start(self):
        from playwright.async_api import async_playwright

        if self._resources is not None:
            raise RuntimeError("The browser session is already active.")
        resources = AsyncExitStack()
        self._resources = resources
        try:
            profile = resources.enter_context(TemporaryDirectory(prefix="amane-chromium-"))
            playwright = await resources.enter_async_context(async_playwright())
            browser = await playwright.chromium.launch_persistent_context(
                profile,
                executable_path=self.browser_path,
                headless=False,
                chromium_sandbox=True,
                accept_downloads=False,
            )
            resources.push_async_callback(browser.close)
            return browser.pages[0] if browser.pages else await browser.new_page()
        except BaseException:
            await self.stop()
            raise

    async def stop(self) -> None:
        resources, self._resources = self._resources, None
        if resources is None:
            return
        cleanup = asyncio.create_task(resources.aclose())
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise

    async def __aenter__(self):
        return await self.start()

    async def __aexit__(self, *_):
        await self.stop()

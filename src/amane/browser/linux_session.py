"""Linux Playwright sessions with a private, disposable Chromium profile."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, suppress
import os
from pathlib import Path
from tempfile import TemporaryDirectory


class LinuxBrowserSession:
    def __init__(self, browser_path: str | None = None, *, headless=False, block_service_workers=False, offline=False):
        from amane.browser.configuration import BrowserConfiguration

        configured_path = browser_path or BrowserConfiguration.load().effective().chromium
        if configured_path:
            executable = Path(configured_path)
            if not executable.is_absolute() or not executable.is_file() or not os.access(executable, os.X_OK):
                raise ValueError("The configured Chromium executable must be an absolute executable file.")
        self.browser_path = configured_path
        self.headless = headless
        self.offline = offline
        self.block_service_workers = block_service_workers
        self._resources: AsyncExitStack | None = None

    async def start(self):
        from playwright._impl._errors import TargetClosedError
        from playwright.async_api import async_playwright

        if self._resources is not None:
            raise RuntimeError("The browser session is already active.")
        resources = AsyncExitStack()
        self._resources = resources
        try:
            profile = resources.enter_context(TemporaryDirectory(prefix="amane-chromium-"))
            playwright = await resources.enter_async_context(async_playwright())
            extra = {"service_workers": "block"} if self.block_service_workers else {}
            browser = await playwright.chromium.launch_persistent_context(
                profile,
                executable_path=self.browser_path,
                headless=self.headless,
                chromium_sandbox=True,
                accept_downloads=False,
                offline=self.offline,
                java_script_enabled=not self.offline,
                **extra,
            )
            async def close_browser():
                # The context may report a lost target before its close event is routed.
                with suppress(TargetClosedError):
                    await browser.close()

            resources.push_async_callback(close_browser)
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

"""Select a dedicated browser session for the host platform."""

from __future__ import annotations

import sys


def ContainedBrowserSession(browser_path: str | None = None):
    """Create a fresh session without loading native libraries until requested."""
    if sys.platform == "win32":
        from amane.browser.windows_session import ContainedBrowserSession as WindowsBrowserSession

        return WindowsBrowserSession(browser_path)
    if sys.platform == "linux":
        from amane.browser.linux_session import LinuxBrowserSession

        return LinuxBrowserSession(browser_path)
    raise RuntimeError(f"Amane browser sessions are unavailable on {sys.platform}.")

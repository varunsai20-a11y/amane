"""Two bounded, individually cancellable public reads for the desktop."""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event, Lock
from uuid import uuid4

from amane.desktop.local_tools import public_page

logger = logging.getLogger(__name__)


@dataclass
class PublicRead:
    cancelled: Event
    loop: asyncio.AbstractEventLoop | None = None
    running: asyncio.Task | None = None


class BackgroundReads:
    def __init__(self, notify):
        self.notify = notify
        self._lock = Lock()
        self._active: dict[str, PublicRead] = {}
        self._workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="AmanePublicRead")

    def start(self, argument: str) -> None:
        if not argument:
            self.notify("Usage: /run-public [--javascript] <HTTPS URL>")
            return
        with self._lock:
            if len(self._active) >= 2:
                self.notify("Two background reads are already running.")
                return
            key = uuid4().hex[:10]
            read = self._active[key] = PublicRead(Event())
            self.notify(f"Background read {key} started.")
            self._workers.submit(self._run, key, read, argument)

    def _run(self, key: str, read: PublicRead, argument: str) -> None:
        async def execute():
            with self._lock:
                read.loop = asyncio.get_running_loop()
                read.running = asyncio.current_task()
                if read.cancelled.is_set():
                    return ""
            return await public_page(argument)

        try:
            result = asyncio.run(execute())
        except asyncio.CancelledError:
            result = None
        except (OSError, RuntimeError, ValueError) as exc:
            result = str(exc)
        except Exception:
            logger.exception("Public background read failed")
            result = "The public read could not complete."
        else:
            result = result[:1200]
        finally:
            with self._lock:
                self._active.pop(key, None)
                cancelled = read.cancelled.is_set()
        if not cancelled and result is not None:
            self.notify(f"Background read {key} finished.\n{result}")

    def command(self, argument: str) -> None:
        if not argument or argument == "list":
            with self._lock:
                keys = tuple(self._active)
            self.notify("Active background reads: " + (", ".join(keys) or "none"))
        elif argument.startswith("cancel "):
            key = argument.split(maxsplit=1)[1]
            self.notify(f"Cancelled background read {key}." if self._cancel(key)
                        else f"No active background read {key}.")
        else:
            self.notify("Usage: /tasks [list|cancel <id>]")

    def _cancel(self, key: str) -> bool:
        with self._lock:
            read = self._active.get(key)
            if read is None or read.cancelled.is_set():
                return False
            read.cancelled.set()
            if read.loop is not None and read.running is not None and not read.loop.is_closed():
                try:
                    read.loop.call_soon_threadsafe(read.running.cancel)
                except RuntimeError:
                    pass  # The loop completed during cancellation.
            return True

    def close(self) -> None:
        with self._lock:
            keys = tuple(self._active)
        for key in keys:
            self._cancel(key)
        self._workers.shutdown(wait=False)

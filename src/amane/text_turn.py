"""Headless text turns shared by terminal and desktop clients."""

import asyncio
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Event, RLock
from typing import Any
from uuid import uuid4

from amane.providers.base import LLMProvider
from amane.providers.ollama import inference_cancellation


class TurnCancelled(Exception):
    """The client cancelled the turn before it completed."""


@dataclass(frozen=True)
class TurnEvent:
    turn_id: str
    kind: str
    payload: dict[str, Any]


class TextTurn:
    def __init__(self, on_event: Callable[[TurnEvent], None] | None = None):
        self.id = uuid4().hex
        self._on_event = on_event
        self._lock = RLock()
        self._cancelled = False
        self._cancel_callbacks: list[Callable[[], None]] = []
        self._completed = False
        self._approval_id: str | None = None
        self._approval_event = Event()
        self._approved = False

    def publish(self, kind: str, **payload: Any) -> None:
        with self._lock:
            if not self._cancelled and not self._completed:
                self._emit(kind, payload)

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self._on_event is not None:
            self._on_event(TurnEvent(self.id, kind, payload))

    def check_cancelled(self) -> None:
        with self._lock:
            if self._cancelled:
                raise TurnCancelled()

    def cancel(self) -> None:
        with self._lock:
            if self._cancelled or self._completed:
                return
            self._cancelled = True
            self._approval_event.set()
            for callback in self._cancel_callbacks:
                callback()
            self._emit("cancelled", {})

    @contextmanager
    def cancelling(self, callback: Callable[[], None]):
        with self._lock:
            self.check_cancelled()
            self._cancel_callbacks.append(callback)
        try:
            yield
        finally:
            with self._lock:
                self._cancel_callbacks.remove(callback)

    def request_approval(self, prompt: str, context: dict[str, Any], *, timeout: float = 30) -> bool:
        with self._lock:
            if self._cancelled or self._completed or self._approval_id is not None:
                return False
            self._approval_event.clear()
            self._approved = False
            self._approval_id = uuid4().hex
            self._emit("approval_requested", {**context, "prompt": prompt, "approval_id": self._approval_id})
        signaled = self._approval_event.wait(timeout)
        with self._lock:
            self._approval_id = None
            return signaled and self._approved and not self._cancelled

    def resolve_approval(self, approval_id: str, approved: bool) -> bool:
        with self._lock:
            if self._cancelled or self._completed or self._approval_id != approval_id or self._approval_event.is_set():
                return False
            self._approved = approved
            self._approval_event.set()
            return True

    def run(self, operation: Callable[[], str], *, commit: Callable[[str], None] | None = None) -> str:
        self.check_cancelled()
        try:
            with inference_cancellation(self.check_cancelled):
                reply = operation()
            with self._lock:
                self.check_cancelled()
                if commit is not None:
                    commit(reply)
                self._completed = True
                self._emit("reply", {"text": reply})
                self._emit("completed", {})
            return reply
        except (TurnCancelled, KeyboardInterrupt):
            self.cancel()
            raise
        except Exception as exc:
            with self._lock:
                self.check_cancelled()
                self._completed = True
                self._emit("error", {"message": str(exc)})
            raise


def model_reply(provider: LLMProvider, messages: list[dict[str, str]], system: str | None,
                fallback_prompt: Callable[[], str], *, turn: TextTurn | None = None) -> str:
    """Use the common chat boundary, with compatibility for generate-only models."""
    stream_chat = getattr(provider, "stream_chat", None)
    if turn is not None and callable(stream_chat):
        async def collect():
            loop = asyncio.get_running_loop()
            task = asyncio.current_task()
            parts = []
            with turn.cancelling(lambda: loop.call_soon_threadsafe(task.cancel)):
                async for text in stream_chat(messages, system=system):
                    parts.append(text)
                    turn.publish("reply_delta", text=text)
            return "".join(parts)

        try:
            return asyncio.run(collect())
        except asyncio.CancelledError:
            raise TurnCancelled() from None

    chat = getattr(provider, "chat", None)
    if callable(chat):
        return chat(messages, system=system)
    return provider.generate(fallback_prompt())

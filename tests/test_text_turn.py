import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from amane.text_turn import TextTurn, TurnCancelled, model_reply


def test_cancellation_closes_stream_and_discards_reply():
    started, closed = Event(), Event()
    events = []
    commits = []

    class Provider:
        async def stream_chat(self, messages, system):
            try:
                yield "partial"
                started.set()
                await asyncio.Future()
            finally:
                closed.set()

    turn = TextTurn(events.append)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(
            turn.run,
            lambda: model_reply(Provider(), [], None, lambda: "", turn=turn),
            commit=commits.append,
        )
        assert started.wait(3)
        turn.cancel()
        with pytest.raises(TurnCancelled):
            future.result(timeout=3)
    assert closed.is_set()
    assert commits == []
    assert [event.kind for event in events] == ["reply_delta", "cancelled"]


def test_approval_is_scoped_to_its_request_and_denied_on_cancel():
    started = Event()
    requests = []

    def receive(event):
        if event.kind == "approval_requested":
            requests.append(event.payload["approval_id"])
            started.set()

    turn = TextTurn(receive)
    with ThreadPoolExecutor(1) as pool:
        answer = pool.submit(turn.request_approval, "Delete draft", {}, timeout=3)
        assert started.wait(3)
        assert not turn.resolve_approval("stale", True)
        assert turn.resolve_approval(requests[-1], True)
        assert answer.result(timeout=3)
        started.clear()
        answer = pool.submit(turn.request_approval, "Delete second draft", {}, timeout=3)
        assert started.wait(3)
        assert not turn.resolve_approval(requests[0], True)
        turn.cancel()
        assert not answer.result(timeout=3)
        assert not turn.resolve_approval(requests[-1], True)

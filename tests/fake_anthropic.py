"""A stand-in for ``anthropic.AsyncAnthropic`` that records requests and replays canned
responses built with the installed SDK's own response types (so block shapes are real)."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

from anthropic.types.beta import BetaMessage


def msg(content: list[dict[str, Any]], stop_reason: str = "end_turn", **extra: Any) -> BetaMessage:
    usage = extra.pop("usage", {"input_tokens": 1000, "output_tokens": 200,
                                "cache_read_input_tokens": 800, "cache_creation_input_tokens": 0})
    return BetaMessage.model_validate({
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": content, "stop_reason": stop_reason, "stop_sequence": None, "usage": usage, **extra,
    })


def text(t: str, citations: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    block: dict[str, Any] = {"type": "text", "text": t}
    if citations is not None:
        block["citations"] = citations
    return block


def thinking(sig: str = "sig-abc") -> dict[str, Any]:
    return {"type": "thinking", "thinking": "", "signature": sig}


def tool_use(id_: str, name: str, inp: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": id_, "name": name, "input": inp}


class _Stream:
    def __init__(self, item: Any) -> None:
        self._item = item

    async def __aenter__(self) -> _Stream:
        if isinstance(self._item, Exception):
            raise self._item
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def get_final_message(self) -> Any:
        return self._item


class _Messages:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def _record(self, kw: dict[str, Any]) -> None:
        snap = dict(kw)
        snap["messages"] = [copy.copy(m) for m in kw["messages"]]  # later appends don't leak in
        self.calls.append(snap)

    async def create(self, **kw: Any) -> Any:
        self._record(kw)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def stream(self, **kw: Any) -> _Stream:
        self._record(kw)
        return _Stream(self.responses.pop(0))


class FakeAnthropic:
    def __init__(self, responses: list[Any]) -> None:
        self.messages = _Messages(responses)
        self.beta = SimpleNamespace(messages=self.messages)

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self.messages.calls

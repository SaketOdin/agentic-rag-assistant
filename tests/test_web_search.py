"""Server-side web search adapter (``web_search_20260318``) and the domain policy."""

from __future__ import annotations

import pytest

from ara.accounting import Pricing, UsageMeter
from ara.adapters.web_search import ClaudeWebSearch, DomainPolicy, FakeWebSearch, parse_web_blocks
from ara.llm.errors import ModelRefusal, WebSearchError
from tests.conftest import ROOT
from tests.fake_anthropic import FakeAnthropic, msg, text, thinking

STATUS = "https://status.cloudvendor.example/incidents/2026-12-14"
SPAM = "https://blog.spam-seo.example/x"


def meter() -> UsageMeter:
    return UsageMeter(Pricing(4, 20, 5, 0.2, 10))


def server_tool_use(id_: str = "srvtoolu_1") -> dict[str, object]:
    return {"type": "server_tool_use", "id": id_, "name": "web_search", "input": {"query": "q"}}


def search_result(urls: list[str], id_: str = "srvtoolu_1") -> dict[str, object]:
    return {"type": "web_search_tool_result", "tool_use_id": id_, "content": [
        {"type": "web_search_result", "url": u, "title": f"title {u}", "encrypted_content": "enc",
         "page_age": None} for u in urls]}


def cited(url: str, quote: str) -> dict[str, object]:
    return {"type": "web_search_result_location", "url": url, "title": "Status", "cited_text": quote,
            "encrypted_index": "idx"}


def test_policy_allow_and_block() -> None:
    block = DomainPolicy(blocked=["spam-seo.example"])
    assert block.permits(STATUS) and not block.permits(SPAM) and not block.permits("not a url")
    allow = DomainPolicy(allowed=["cloudvendor.example"])
    assert allow.permits(STATUS) and not allow.permits("https://evil.example/")
    with pytest.raises(ValueError):
        DomainPolicy(allowed=["a.example"], blocked=["b.example"])


def test_tool_definition_uses_server_web_search_with_domain_filter() -> None:
    ws = ClaudeWebSearch("claude-opus-5-5", "medium", 4096, 3, DomainPolicy(blocked=["spam-seo.example"]),
                         client=FakeAnthropic([]))
    tool = ws._kwargs()["tools"][0]
    assert tool["type"] == "web_search_20260318" and tool["name"] == "web_search"
    assert tool["max_uses"] == 3 and tool["blocked_domains"] == ["spam-seo.example"]
    assert "allowed_domains" not in tool and "eager_input_streaming" not in tool


def test_parse_prefers_cited_passages_and_reports_errors() -> None:
    m = msg([
        server_tool_use(),
        search_result([STATUS, "https://other.example/"]),
        text("It lasted 47 minutes.", citations=[cited(STATUS, "resolved after 47 minutes")]),
        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_2",
         "content": {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"}},
    ])
    results, errors = parse_web_blocks(list(m.content))
    assert results[0].url == STATUS and results[0].snippet == "resolved after 47 minutes"
    assert [r.url for r in results] == [STATUS, "https://other.example/"]
    assert errors == ["max_uses_exceeded"]


async def test_pause_turn_is_resumed_without_extra_user_message() -> None:
    paused = msg([thinking(), server_tool_use()], "pause_turn",
                 container={"id": "cntr_1", "expires_at": "2026-12-20T00:00:00Z"})
    final = msg([search_result([STATUS, SPAM]),
                 text("Resolved after 47 minutes.", citations=[cited(STATUS, "resolved after 47 minutes"),
                                                                cited(SPAM, "lasted 9 hours")])],
                usage={"input_tokens": 500, "output_tokens": 50,
                       "server_tool_use": {"web_search_requests": 2, "web_fetch_requests": 0}})
    client = FakeAnthropic([paused, final])
    ws = ClaudeWebSearch("claude-opus-5-5", "medium", 4096, 3, DomainPolicy(blocked=["spam-seo.example"]),
                         client=client)
    m = meter()
    results = await ws.search("CloudVendor incident", 5, m)

    second = client.calls[1]
    assert [x["role"] for x in second["messages"]] == ["user", "assistant"]
    assert second["messages"][1]["content"] is paused.content  # sent back unchanged
    assert second["container"] == "cntr_1"
    assert second["thinking"] == {"type": "adaptive"} and second["fallbacks"] == "default"
    assert [r.url for r in results] == [STATUS]  # blocked domain filtered locally too
    assert m.summary().total["web_search_requests"] == 2


async def test_only_errors_raises() -> None:
    client = FakeAnthropic([msg([{"type": "web_search_tool_result", "tool_use_id": "s",
                                  "content": {"type": "web_search_tool_result_error",
                                              "error_code": "too_many_requests"}}])])
    ws = ClaudeWebSearch("claude-opus-5-5", "medium", 4096, 3, DomainPolicy(), client=client)
    with pytest.raises(WebSearchError):
        await ws.search("q", 5, meter())


async def test_refusal_raises() -> None:
    client = FakeAnthropic([msg([], "refusal")])
    ws = ClaudeWebSearch("claude-opus-5-5", "medium", 4096, 3, DomainPolicy(), client=client)
    with pytest.raises(ModelRefusal):
        await ws.search("q", 5, meter())


async def test_fake_web_search_applies_policy() -> None:
    policy = DomainPolicy(blocked=["spam-seo.example"])
    fake = FakeWebSearch.from_file(ROOT / "data" / "web_fixtures.json", policy)
    results = await fake.search("CloudVendor eu-west incident", 5, meter())
    urls = [r.url for r in results]
    assert STATUS in urls and not any("spam-seo" in u for u in urls)

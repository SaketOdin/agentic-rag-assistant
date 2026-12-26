from __future__ import annotations

import json

import httpx
import pytest

from ara.accounting import Pricing, UsageMeter
from ara.agent.evidence import EvidenceStore
from ara.agent.tools import ToolExecutor
from ara.config import Settings
from ara.container import Container
from ara.domain import ToolCall
from ara.rerank import VoyageReranker
from tests.conftest import ALICE


class _Reversed:
    async def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(i) for i in range(len(texts))]


class _Broken:
    async def score(self, query: str, texts: list[str]) -> list[float]:
        raise httpx.ConnectError("down")


async def _search(c: Container, reranker: object) -> list[str]:
    from ara.agent.tools import build_tool_specs

    store = EvidenceStore()
    ex = ToolExecutor(build_tool_specs(c.registry), c.index, c.embedder, c.web, c.registry, store, ALICE,
                      UsageMeter(Pricing(1, 1, 1, 1, 1)), max_calls=5, default_top_k=3, web_max_results=3,
                      reranker=reranker, rerank_candidates=6)  # type: ignore[arg-type]
    [(result, record)] = await ex.run_all(
        [ToolCall(id="1", name="vector_search", input={"query": "days per employees within", "top_k": 3})])
    assert not result.is_error
    return record.evidence_ids


async def test_reranker_reorders_more_candidates_than_it_returns(container: Container) -> None:
    plain = await _search(container, None)
    reordered = await _search(container, _Reversed())
    assert len(plain) == len(reordered) == 3
    assert not set(plain) & set(reordered)  # the last three of six candidates came first


async def test_failing_reranker_keeps_the_search_order(container: Container) -> None:
    assert await _search(container, _Broken()) == await _search(container, None)


async def test_voyage_request_and_order() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body == {"model": "m", "query": "q", "documents": ["a", "b"]}
        assert request.headers["authorization"] == "Bearer k"
        return httpx.Response(200, json={"data": [{"index": 1, "relevance_score": 0.9},
                                                  {"index": 0, "relevance_score": 0.2}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert await VoyageReranker("k", "m", client).score("q", ["a", "b"]) == [0.2, 0.9]


def test_settings_choose_a_reranker_that_fits_the_embeddings() -> None:
    assert Settings(embedding_provider="fastembed").reranker == "local"
    assert Settings(embedding_provider="hashing").reranker == "none"
    with pytest.raises(ValueError, match="VOYAGE"):
        Settings(reranker="voyage")

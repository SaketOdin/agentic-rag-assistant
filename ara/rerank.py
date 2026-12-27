"""Second look at the search results: read the query and a passage together and score the match.

Search ranks thousands of passages quickly but roughly. A reranker orders the best few better.

* ``LocalReranker`` - a small cross-encoder that runs on your own CPU through ``fastembed``
  (the ``embeddings`` extra; downloads the model once, no API key).
* ``VoyageReranker`` - Voyage AI's hosted model (needs a key, sends passages to Voyage).
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import httpx


class LocalReranker:
    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: Any = None
        self._lock = threading.Lock()

    def _run(self, query: str, texts: list[str]) -> list[float]:
        with self._lock:
            if self._model is None:
                try:
                    from fastembed.rerank.cross_encoder import TextCrossEncoder
                except ImportError as exc:
                    raise RuntimeError(
                        "fastembed is not installed. `pip install .[embeddings]` or set ARA_RERANKER=none"
                    ) from exc
                self._model = TextCrossEncoder(model_name=self._model_name)
        return [float(s) for s in self._model.rerank(query, texts)]

    async def score(self, query: str, texts: list[str]) -> list[float]:
        return await asyncio.to_thread(self._run, query, texts)


class VoyageReranker:
    URL = "https://api.voyageai.com/v1/rerank"

    def __init__(self, api_key: str, model: str, client: httpx.AsyncClient | None = None) -> None:
        self._model = model
        self._client = client or httpx.AsyncClient(timeout=10)
        self._headers = {"Authorization": f"Bearer {api_key}"}

    async def score(self, query: str, texts: list[str]) -> list[float]:
        resp = await self._client.post(
            self.URL, headers=self._headers,
            json={"model": self._model, "query": query, "documents": texts},
        )
        resp.raise_for_status()
        scores = [0.0] * len(texts)
        for item in resp.json()["data"]:
            scores[item["index"]] = float(item["relevance_score"])
        return scores

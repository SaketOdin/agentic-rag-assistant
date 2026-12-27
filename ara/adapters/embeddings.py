"""Embedding adapters behind the ``Embedder`` port.

* ``FastEmbedEmbedder`` - the default: a small local ONNX model (``BAAI/bge-small-en-v1.5``,
  384 dims) via ``fastembed``. Runs on CPU, no API key. Install with ``pip install .[embeddings]``.
* ``HashingEmbedder`` - deterministic signed feature hashing. No model download; used in
  tests, CI and the offline eval.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
from typing import Any

from ara.text import tokens


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class HashingEmbedder:
    """Unigram + bigram feature hashing, L2-normalised. Deterministic across runs."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _embed(self, text: str) -> list[float]:
        toks = tokens(text)
        features = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
        vec = [0.0] * self.dim
        for feat in features:
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return _normalize(vec)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FastEmbedEmbedder:
    """Local sentence embeddings with fastembed. The model is loaded lazily on first use
    (fastembed downloads it once into its cache directory) and inference runs in a worker
    thread so it never blocks the event loop."""

    def __init__(self, model_name: str, dim: int) -> None:
        self.dim = dim
        self.name = model_name
        self._model_name = model_name
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise RuntimeError(
                    "fastembed is not installed. `pip install .[embeddings]` or set "
                    "ARA_EMBEDDING_PROVIDER=hashing"
                ) from exc
            self._model = TextEmbedding(model_name=self._model_name)
        return self._model

    def _run(self, texts: list[str], kind: str) -> list[list[float]]:
        model = self._load()
        fn = model.query_embed if kind == "query" else model.passage_embed
        out = [list(map(float, v)) for v in fn(texts)]
        if out and len(out[0]) != self.dim:
            raise RuntimeError(
                f"{self._model_name} returns {len(out[0])}-dim vectors; set ARA_EMBEDDING_DIM"
            )
        return out

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._run, texts, "passage")

    async def embed_query(self, text: str) -> list[float]:
        return (await asyncio.to_thread(self._run, [text], "query"))[0]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))

"""Search quality on its own: is the right passage first, and is it in the top three?

    python -m evals.retrieval_eval                      # the configured embedder and reranker
    python -m evals.retrieval_eval --compare            # offline and local models side by side
    python -m evals.retrieval_eval --min-first 0.8      # fail below this share of right-first (CI)

The questions are worded differently from the documents on purpose; that is what separates real
embeddings from the offline hashing ones, which only see shared words. ``--compare`` needs the
``embeddings`` extra and downloads two small models once. No API key, no cost.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from ara.config import Settings
from ara.container import ROOT, build_container, build_reranker
from ara.domain import EVERYONE
from ara.ingest import load_directory

QUESTIONS = Path(__file__).with_name("retrieval_questions.jsonl")
ALL_GROUPS = frozenset({EVERYONE, "employees", "engineering", "exec"})


async def evaluate(settings: Settings) -> dict[str, Any]:
    items = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    c = build_container(settings)
    reranker = build_reranker(settings)
    await c.start()
    ranks: list[int | None] = []
    try:
        await c.ingestion.ingest(load_directory(ROOT / "data" / "sample"))
        for item in items:
            question = item["question"]
            hits = await c.index.search(question, await c.embedder.embed_query(question), ALL_GROUPS,
                                        settings.rerank_candidates)
            chunks = [chunk for chunk, _ in hits]
            if reranker:
                scores = await reranker.score(question, [f"{h.title}\n{h.text}" for h in chunks])
                order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
                chunks = [chunks[i] for i in order]
            ranks.append(next((n for n, h in enumerate(chunks, start=1)
                               if h.doc_id == item["doc"] and item["contains"] in h.text), None))
    finally:
        await c.close()
    return {
        "first": sum(r == 1 for r in ranks) / len(ranks),
        "top3": sum(r is not None and r <= 3 for r in ranks) / len(ranks),
        "mrr": sum(1 / r for r in ranks if r) / len(ranks),
        "missed": [i["question"] for i, r in zip(items, ranks, strict=True) if r is None or r > 3],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--min-first", type=float, default=0.0)
    args = parser.parse_args()
    runs: list[tuple[str, str]] = [("", "")]
    if args.compare:
        runs = [("hashing", "none"), ("hashing", "local"), ("fastembed", "none"), ("fastembed", "local")]
    print(f"{'embeddings':<12} {'reranker':<9} {'first':>6} {'top 3':>6} {'mrr':>6}")
    failed = False
    for embedder, reranker in runs:
        overrides: dict[str, Any] = {"llm_provider": "fake", "web_provider": "fake"}
        if embedder:
            overrides |= {"embedding_provider": embedder, "reranker": reranker, "vector_backend": "memory"}
        settings = Settings(**overrides)
        r = asyncio.run(evaluate(settings))
        print(f"{settings.embedding_provider:<12} {settings.reranker:<9} "
              f"{r['first']:>6.0%} {r['top3']:>6.0%} {r['mrr']:>6.2f}")
        for question in r["missed"]:
            print(f"    not in the top 3: {question}")
        failed |= r["first"] < args.min_first
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())

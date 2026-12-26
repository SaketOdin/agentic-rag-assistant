"""Offline / live evaluation of the agent over the bundled sample corpus.

    python -m evals.run_eval                 # offline: fake model, fake web, hashing embedder (CI gate)
    python -m evals.run_eval --live          # real Claude for every reasoning step (costs money)
    python -m evals.run_eval --live --web claude   # also use the real server-side web search
    python -m evals.run_eval --database-url postgresql://...   # Postgres; adds the sample docs to it

The web fixtures describe fictional sites (``*.example``), so ``--live`` keeps the fake web
search unless ``--web claude`` is given; with real web search the needs-web questions are
expected to fail because those pages don't exist.

Offline mode exits non-zero if any metric falls below its gate. Live mode only reports.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ara.config import Settings
from ara.container import ROOT, build_container
from ara.domain import Principal
from ara.ingest import load_directory
from evals.metrics import ItemScore, aggregate, score_item

DATASET = Path(__file__).with_name("dataset.jsonl")

# Regression gates for the offline (fake-model) run. They guard the pipeline - routing,
# ACLs, assembly, citation mapping, verification, abstention - not a model's intelligence.
GATES = {
    "answer_correctness": 0.90,
    "citation_precision": 0.90,
    "citation_recall": 0.90,
    "faithfulness": 0.95,
    "refusal_accuracy": 0.95,
}


def load_dataset(path: Path = DATASET) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def eval_settings(live: bool, web: str, database_url: str | None = None) -> Settings:
    base: dict[str, Any] = {
        "env": "test",
        "vector_backend": "memory",
        "web_blocked_domains": "spam-seo.example",
        "web_provider": web,
    }
    if database_url:
        base |= {"vector_backend": "postgres", "database_url": database_url}
    if live:
        return Settings(llm_provider="claude", **base)
    return Settings(llm_provider="fake", embedding_provider="hashing", **base)


async def run_eval(live: bool = False, web: str = "fake",
                   dataset: list[dict[str, Any]] | None = None,
                   database_url: str | None = None) -> tuple[list[ItemScore], dict[str, Any]]:
    items = dataset or load_dataset()
    c = build_container(eval_settings(live, web, database_url))
    await c.start()
    try:
        await c.ingestion.ingest(load_directory(ROOT / "data" / "sample"))
        scores = []
        for item in items:
            principal = Principal(user_id=f"eval-{item['id']}", groups=frozenset(item["groups"]))
            trace = await c.agent.run(item["question"], principal)
            scores.append(score_item(item, trace))
    finally:
        await c.close()
    return scores, aggregate(scores)


def _fmt(v: float | None) -> str:
    return "  -  " if v is None else f"{v:.2f}"


def print_report(scores: list[ItemScore], summary: dict[str, Any]) -> None:
    print(f"{'id':<4} {'category':<13} {'outcome':<10} {'ok':<3} {'c.prec':>6} {'c.rec':>6} "
          f"{'faith':>6} {'steps':>5} {'rq':>3}")
    for s in scores:
        print(f"{s.id:<4} {s.category:<13} {s.outcome:<10} {'Y' if s.correct else 'N':<3} "
              f"{_fmt(s.citation_precision):>6} {_fmt(s.citation_recall):>6} {_fmt(s.faithfulness):>6} "
              f"{s.steps:>5} {s.requery_rounds:>3}")
    print()
    for k in ("answer_correctness", "citation_precision", "citation_recall", "faithfulness",
              "refusal_accuracy", "mean_steps"):
        gate = f"  (gate >= {GATES[k]:.2f})" if k in GATES else ""
        print(f"{k:<20} {_fmt(summary[k])}{gate}")
    print(f"{'total_cost_usd':<20} {summary['total_cost_usd']:.4f}")
    print("by category:", json.dumps({k: round(v, 2) if v is not None else None
                                       for k, v in summary["by_category"].items()}))


def check_gates(summary: dict[str, Any]) -> list[str]:
    return [f"{k}={summary[k]} < {g}" for k, g in GATES.items() if summary[k] is None or summary[k] < g]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--live", action="store_true", help="use the real Claude API (not for CI)")
    parser.add_argument("--web", choices=["fake", "claude"], default="fake")
    parser.add_argument("--out", help="write per-item scores and the summary as JSON")
    parser.add_argument("--database-url", help="use the Postgres index of a test database")
    args = parser.parse_args(argv)

    scores, summary = asyncio.run(run_eval(live=args.live, web=args.web, database_url=args.database_url))
    print_report(scores, summary)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"mode": "live" if args.live else "offline", "summary": summary,
             "items": [asdict(s) for s in scores]}, indent=2), encoding="utf-8")
    if args.live:
        return 0
    failures = check_gates(summary)
    if failures:
        print("\nEVAL GATE FAILED: " + "; ".join(failures), file=sys.stderr)
        return 1
    print("\nEval gate passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
